// Copyright © 2026 Eigen Labs.
//
// ContinuousBatchingV2 — WS-B: the execution loop.
//
// Single engine thread (serial GCD queue, the EngineCore idiom): the loop
// does graph-build + `asyncEval` ONLY. Tokenization/detokenization state
// machines are pluggable (WS-E), prefix-cache donation and SSD I/O live
// elsewhere. Decode is rectangular [B, 1]; prefill runs per-request
// [1, chunk] under the shared token budget. There is no left padding, no
// shared frontier, and no batch-wide trim anywhere in this file.
//
// Chained async decode (SGLang-MLX pattern, report 09 §7): step N+1's [B, 1]
// forward is built ON TOP of step N's still-lazy sampled-token array and
// `asyncEval`ed BEFORE the loop blocks on step N's tokens for stop detection.
// Tokens are therefore inspected one step late; a finished request wastes at
// most one slot-step, and its extra token + KV tail are rolled back
// (`CBv2SequenceKV.rollback(1)`). The chain breaks on ANY membership change
// (prefill completion into a different set, finish, cancel, join, pause).
// Token-constrained rows chain only when their constraint and the sampler
// opt in, and never on a native-tracked engine: N+1 is masked speculatively
// and, if N's confirmed token changed the mask, redrawn from its retained
// logits before anything consumes it (`redrawInvalidatedConstrainedSuccessor`).

import Cmlx
import Foundation
import MLX

#if canImport(os)
import os
#endif

// MARK: - Model interface (WS-F adapters / WS-G fixtures conform)

/// Minimal steppable-model surface the loop drives. `tokens` is [B, L] int32
/// ([B, 1] decode, [1, chunk] prefill); `caches` has one entry per model
/// layer with rows matching batch rows. Returns logits [B, L, vocab].
public protocol CBv2SteppableModel: AnyObject {
    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray
}

/// Builds per-layer batch-facing cache views for a set of rows
/// (`rowStates[b][layer]`, row order == batch row order). WS-A's
/// `LayerCacheV2` conforms; see CONTRACT-ISSUES-B-scheduler.md §1.
public protocol CBv2LayerCacheProvider: AnyObject {
    func layerCaches(rowStates: [[CBv2SequenceKV?]]) -> [CBv2AttendingLayerCache]
    /// True when EVERY cache this provider vends honors span-mask contexts
    /// (`CBv2SpanMaskBinding`), so vision prefill chunks can carry their
    /// causal-plus-bidirectional-within-span masks. Fail-safe default is
    /// false: providers that cannot vouch (paged backend, custom caches)
    /// reject multimodal requests at submit rather than silently serving
    /// them with plain causal masks.
    var supportsMultimodalSpans: Bool { get }
    /// True only when EVERY layer cache this provider vends keeps rows
    /// independent under a rectangular `[B > 1, L > 1]` prompt pass, so
    /// equal-length text chunks may be coalesced into one layer-major
    /// forward. Fail-safe default false (paged/custom providers).
    var supportsPackedPrefill: Bool { get }
    /// True only when every layer cache can bind one optional span context
    /// per rectangular row. This is stricter than single-row multimodal
    /// support and fails closed for paged/custom providers.
    var supportsPackedMultimodalSpans: Bool { get }
    /// True only when every layer cache can serialize the columns of one
    /// rectangular recurrent MTP verification window without cross-column
    /// attention. Stateful Qwen drafting fails closed without this seam.
    var supportsMTPRectangularVerification: Bool { get }
}

extension CBv2LayerCacheProvider {
    public var supportsMultimodalSpans: Bool { false }
    public var supportsPackedPrefill: Bool { false }
    public var supportsPackedMultimodalSpans: Bool { false }
    public var supportsMTPRectangularVerification: Bool { false }
}

// MARK: - Sampler interface (WS-E's CBv2DefaultSampler is the production impl)

/// Samples next tokens from last-position logits [B, vocab] → lazy token
/// array [B] (int32). MUST NOT host-sync; see
/// CONTRACT-ISSUES-B-scheduler.md §2 and CONTRACT-DECISIONS.md.
///
/// Stateful samplers (penalties, keyed RNG) reconfigure on membership
/// change using `rowContext` and track per-request progress:
///  - `params`/`requestIDs`: per-row, row order == logits row order.
///  - `stepIndex`: global engine step (telemetry only — per-request RNG must
///    key on per-request progress, never on this).
///  - `pendingSampledTokens`: lazy [B] tokens sampled for exactly these rows
///    by the still-in-flight previous step (chained decode), row-aligned;
///    nil when every row's history is fully confirmed. A sampler that
///    reconfigures from `rowContext` (confirmed history only) must fold
///    these in on-device to stay exact.
///  - `rowContext`: materializes full per-row context (id, params, prompt,
///    CONFIRMED output tokens). Copies token arrays — only call it on
///    membership change, never on the chained fast path.
public protocol CBv2StepSampler: AnyObject {
    /// True only when this sampler implements the full token-constraint
    /// lifecycle: configure, hard-mask, confirm, failure reporting, and
    /// request-id retirement. EngineV2 rejects constrained requests unless
    /// the installed sampler opts in.
    var supportsTokenConstraints: Bool { get }
    /// Implements confirmed-token thought budgets, including retirement and failure reporting.
    var supportsReasoningBudgets: Bool { get }
    func reasoningBudgetFailure(for id: CBv2RequestID) -> String?

    func sample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepIndex: Int, pendingSampledTokens: MLXArray?,
        rowContext: () -> [CBv2SamplerRow]
    ) -> MLXArray

    /// Consume the LAZY logprob gather built by the immediately preceding
    /// `sample` call (raw pre-transform logprobs; contract rule), or nil when
    /// no row of that call requested `topLogprobs > 0`. Graph-only handles:
    /// the loop adds them to the step's `asyncEval` set and materializes them
    /// at the finalize boundary alongside the sampled tokens — never an extra
    /// host sync on the chained decode path. Called at most once per `sample`
    /// (take semantics). Default: nil (samplers without logprob support).
    func takeStepLogprobs() -> CBv2StepLogprobs?

    /// The request left the engine for good (finish, cancel, error). Its id
    /// may legally be REUSED by a FUTURE request, so stateful samplers must
    /// drop any per-request configured state: without this, a later request
    /// whose row-id fingerprint matches the retired one exactly (e.g. the
    /// same id resubmitted solo) would skip reconfiguration and inherit the
    /// finished request's penalty counts and RNG step index (PR#62 review).
    /// NOT called on preemption — a preempted request is the SAME request
    /// and its sampler state remains a pure function of its history.
    /// Default: no-op (stateless samplers).
    func requestDidFinish(_ id: CBv2RequestID)

    /// Confirm host-materialized samples at the existing finalization
    /// boundary. Stateful token constraints advance here; unconstrained
    /// samplers use the no-op default.
    func confirmSampledTokens(_ tokens: [Int], requestIDs: [CBv2RequestID])

    /// Typed constraint failure latched while masking or advancing a row.
    func tokenConstraintFailure(for id: CBv2RequestID) -> String?

    /// True when this sampler implements constrained chained decode: a
    /// `sample` with `pendingSampledTokens` masks constrained rows
    /// speculatively (confirmed state, successor budget, nothing latched),
    /// `confirmSampledTokens` reports rows whose speculative mask the
    /// confirmed token invalidated, and `redrawChainedSuccessor` replays
    /// that sample exactly. Default false: constrained rows never chain.
    var supportsConstrainedChainedDecode: Bool { get }

    /// Rows reported by `confirmSampledTokens` since the last speculative
    /// `sample` whose chained successor must be redrawn (take semantics).
    func takeInvalidatedChainedRows() -> [CBv2RequestID]

    /// Redraw the most recent speculative `sample` from its retained raw
    /// logits, restoring the sampler state it started from, with masks from
    /// the now-confirmed constraint state. Must be bitwise the draw the
    /// unchained path makes for that step. nil when `requestIDs` do not
    /// match an outstanding speculation.
    func redrawChainedSuccessor(logits: MLXArray, requestIDs: [CBv2RequestID]) -> MLXArray?

    /// True when `mtpVerifySample` reproduces this sampler's ordinary
    /// per-token draws (same transform pipeline, same keyed RNG stream) for
    /// MTP-eligible rows. Gates target-prefix acceptance: with it, verify
    /// acceptance compares drafts against genuine target samples, which is
    /// exact for the output distribution at any temperature.
    var supportsMTPTargetPrefix: Bool { get }

    /// Pre-sample the target token at every MTP verify position with each
    /// row's REAL sampler semantics. `logits` is `[B, W, vocab]` raw target
    /// logits for the verify window; `stepBases[r]` is row r's per-request
    /// output-step index at window position 0 (its confirmed generated-token
    /// count), so position j draws with the exact RNG key the ordinary path
    /// would use for output index `stepBases[r] + j`. Rows admitted here
    /// satisfy the MTP eligibility gates (no constraints/bias/penalties/
    /// logprobs), so the transform is the stateless temperature → top-k/
    /// top-p/min-p pipeline. Greedy rows yield plain argmax. Pure: MUST NOT
    /// mutate sampler state or host-sync; returns lazy `[B, W]` int32, or
    /// nil when unsupported (callers then use argmax acceptance).
    func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> MLXArray?

    /// `mtpVerifySample` plus the typical-acceptance decision
    /// (`CBv2MTPAcceptance.typical`). `draftIDs` is `[B, D]` int32 with
    /// `D <= W`: the draft proposed at each of the first `D` window
    /// positions. Returns the same lazy `[B, W]` tokens `mtpVerifySample`
    /// would return, plus a lazy `[B, D]` bool mask: true where the draft is
    /// kept. Stochastic rows keep a draft when the filtered target row gives
    /// it probability strictly above `min(1, delta * exp(-H))`; greedy rows
    /// keep a draft only when it equals the argmax. Same purity contract as
    /// `mtpVerifySample`. nil when unsupported (callers then fall back to
    /// `mtpVerifySample` and exact acceptance).
    func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float,
        params: [CBv2SamplingParams], requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> (tokens: MLXArray, accept: MLXArray)?

    /// Coupled draft proposals for draft logits `[B, 1, vocab]`, row r for
    /// output index `stepBases[r]`: the keyed race `mtpVerifySample` runs at
    /// that index (same transforms, same noise) over the draft's row. Same
    /// purity contract as `mtpVerifySample`. Lazy `[B, 1]` int32, or nil when
    /// unsupported (the drafter then keeps its own proposals).
    func mtpCoupledDraftProposal(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> MLXArray?

    /// An MTP round confirmed tokens for `requestIDs` OUTSIDE `sample`
    /// (verify rows never pass through it). Stateful samplers must drop the
    /// affected row configuration so the next `sample` reconfigures from
    /// confirmed history — penalty counts and RNG step indices stay a pure
    /// function of each request's history. Default: no-op.
    func mtpRoundDidCommit(requestIDs: [CBv2RequestID])

    /// True when the penalty-aware verify entry points below re-derive
    /// presence/frequency penalties at every window position exactly as the
    /// ordinary pipeline would apply them after the window's preceding
    /// drafts were sampled. Gates MTP for penalty rows. Default false.
    var supportsMTPPenaltyVerification: Bool { get }

    /// True when the penalty-aware verify entry points below also re-derive
    /// the repetition penalty at every window position exactly as the
    /// ordinary pipeline would apply it: over the last
    /// `repetitionContextSize` tokens of prompt, confirmed output and the
    /// window's preceding drafts (`CBv2MTPVerifyPenalties.promptTokens`).
    /// Gates MTP for repetition-penalty rows. Default false.
    var supportsMTPRepetitionPenaltyVerification: Bool { get }

    /// True when the verify entry points add each row's `logitBias` at every
    /// window position before the other transforms, exactly as the ordinary
    /// pipeline's first stage does. Gates MTP for bias rows. Default false.
    var supportsMTPLogitBiasVerification: Bool { get }

    /// `mtpVerifySample` with presence/frequency penalties (and the
    /// repetition penalty where `supportsMTPRepetitionPenaltyVerification`).
    /// nil `penalties` is exactly `mtpVerifySample`.
    func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int], penalties: CBv2MTPVerifyPenalties?
    ) -> MLXArray?

    /// `mtpVerifyTypical` with presence/frequency penalties. Rows with a
    /// penalty use exact acceptance (keep iff the draft equals the target
    /// draw). nil `penalties` is exactly `mtpVerifyTypical`.
    func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float,
        params: [CBv2SamplingParams], requestIDs: [CBv2RequestID], stepBases: [Int],
        penalties: CBv2MTPVerifyPenalties?
    ) -> (tokens: MLXArray, accept: MLXArray)?
}

/// Penalty context of one MTP verify call. Window position `j` of row `r`
/// (output index `stepBases[r] + j`) is penalized with the row's confirmed
/// output tokens plus the drafts that precede it in the round:
/// `drafts[r, 0 ..< columnOffset + j]`.
public struct CBv2MTPVerifyPenalties {
    /// Confirmed output tokens per row (the round's seed included).
    public let outputTokens: [ArraySlice<Int>]
    /// The round's whole draft chain `[B, D]` int32, or nil when it has none.
    public let drafts: MLXArray?
    /// Global window position of this call's first logits column.
    public let columnOffset: Int
    /// Prompt tokens per row, the start of the repetition-penalty window's
    /// history (prompt, then confirmed output, then drafts). Required, so no
    /// caller can leave a repetition row without its window history; read
    /// only when some row's `appliesRepetition` holds, and then it must hold
    /// one entry per row (may be empty when no row has a repetition penalty).
    public let promptTokens: [ArraySlice<Int>]

    public init(
        outputTokens: [ArraySlice<Int>], drafts: MLXArray?, columnOffset: Int = 0,
        promptTokens: [ArraySlice<Int>]
    ) {
        self.outputTokens = outputTokens
        self.drafts = drafts
        self.columnOffset = columnOffset
        self.promptTokens = promptTokens
    }

    /// Rows whose sampling applies presence or frequency penalties.
    public static func applies(_ params: CBv2SamplingParams) -> Bool {
        params.presencePenalty != 0 || params.frequencyPenalty != 0
    }

    /// Rows whose sampling applies a repetition penalty: the condition under
    /// which `LogitsPipelineV2` penalizes the row's window.
    public static func appliesRepetition(_ params: CBv2SamplingParams) -> Bool {
        params.repetitionPenalty != 1 && params.repetitionContextSize > 0
    }

    /// Rows whose verify positions need any penalty re-derived.
    public static func appliesAny(_ params: CBv2SamplingParams) -> Bool {
        applies(params) || appliesRepetition(params)
    }
}

extension CBv2StepSampler {
    public var supportsTokenConstraints: Bool { false }
    public var supportsReasoningBudgets: Bool { false }
    public func reasoningBudgetFailure(for id: CBv2RequestID) -> String? { nil }
    public func takeStepLogprobs() -> CBv2StepLogprobs? { nil }
    public func requestDidFinish(_ id: CBv2RequestID) {}
    public func confirmSampledTokens(_ tokens: [Int], requestIDs: [CBv2RequestID]) {}
    public func tokenConstraintFailure(for id: CBv2RequestID) -> String? { nil }
    public var supportsConstrainedChainedDecode: Bool { false }
    public func takeInvalidatedChainedRows() -> [CBv2RequestID] { [] }
    public func redrawChainedSuccessor(
        logits: MLXArray, requestIDs: [CBv2RequestID]
    ) -> MLXArray? { nil }
    public var supportsMTPTargetPrefix: Bool { false }
    public func mtpCoupledDraftProposal(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> MLXArray? { nil }
    public func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> MLXArray? { nil }
    public func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float,
        params: [CBv2SamplingParams], requestIDs: [CBv2RequestID], stepBases: [Int]
    ) -> (tokens: MLXArray, accept: MLXArray)? { nil }
    public func mtpRoundDidCommit(requestIDs: [CBv2RequestID]) {}
    public var supportsMTPPenaltyVerification: Bool { false }
    public var supportsMTPRepetitionPenaltyVerification: Bool { false }
    public var supportsMTPLogitBiasVerification: Bool { false }
    public func mtpVerifySample(
        logits: MLXArray, params: [CBv2SamplingParams],
        requestIDs: [CBv2RequestID], stepBases: [Int], penalties: CBv2MTPVerifyPenalties?
    ) -> MLXArray? {
        guard penalties == nil else { return nil }
        return mtpVerifySample(
            logits: logits, params: params, requestIDs: requestIDs, stepBases: stepBases)
    }
    public func mtpVerifyTypical(
        logits: MLXArray, draftIDs: MLXArray, delta: Float,
        params: [CBv2SamplingParams], requestIDs: [CBv2RequestID], stepBases: [Int],
        penalties: CBv2MTPVerifyPenalties?
    ) -> (tokens: MLXArray, accept: MLXArray)? {
        guard penalties == nil else { return nil }
        return mtpVerifyTypical(
            logits: logits, draftIDs: draftIDs, delta: delta, params: params,
            requestIDs: requestIDs, stepBases: stepBases)
    }
}

/// Greedy stub — vectorized argmax, batch-composition invariant by
/// construction (per-row reduction, no cross-row ops). Kept as the
/// deterministic fallback for scheduler/loop tests; production uses
/// `CBv2DefaultSampler`.
public final class CBv2GreedySampler: CBv2StepSampler, CBv2FreeSpanSampler {
    private let constraintSampler = CBv2TokenConstraintSampler()
    private var configuredIDs: [CBv2RequestID] = []

    public var supportsTokenConstraints: Bool { true }

    public init() {}
    public func sample(
        logits: MLXArray, params: [CBv2SamplingParams], requestIDs: [CBv2RequestID],
        stepIndex: Int, pendingSampledTokens: MLXArray?,
        rowContext: () -> [CBv2SamplerRow]
    ) -> MLXArray {
        if requestIDs != configuredIDs {
            constraintSampler.configure(rowContext())
            configuredIDs = requestIDs
        }
        return argMax(
            constraintSampler.mask(logits, requestIDs: requestIDs),
            axis: -1
        ).asType(.int32)
    }

    public func requestDidFinish(_ id: CBv2RequestID) {
        constraintSampler.requestDidFinish(id)
        if configuredIDs.contains(id) {
            configuredIDs = []
        }
    }

    public func confirmSampledTokens(
        _ tokens: [Int], requestIDs: [CBv2RequestID]
    ) {
        constraintSampler.confirm(tokens: tokens, requestIDs: requestIDs)
    }

    public func tokenConstraintFailure(for id: CBv2RequestID) -> String? {
        constraintSampler.failure(for: id)
    }

    func confirmedConstraintState(for id: CBv2RequestID, outputTokenCount: Int) -> Int? {
        constraintSampler.confirmedState(for: id, outputTokenCount: outputTokenCount)
    }

    func maskFreeSpanVerification(_ logits: MLXArray, requestIDs: [CBv2RequestID]) -> MLXArray {
        constraintSampler.mask(logits, requestIDs: requestIDs)
    }
}

// MARK: - Detokenizer interface (WS-E conforms; null stub until then)

/// Incremental per-request detokenizer with UTF-8 + stop-string holdback.
/// See CONTRACT-ISSUES-B-scheduler.md §3.
public protocol CBv2IncrementalDetokenizer: AnyObject {
    /// Append confirmed tokens; returns text now safe to emit.
    func push(_ tokens: [Int]) -> String
    /// True once a stop string has matched (engine finishes with `.stop`).
    var matchedStopString: Bool { get }
    /// Held-back text still emittable at finish (excludes matched stop text).
    func flush() -> String
}

public protocol CBv2DetokenizerFactory: AnyObject {
    func makeDetokenizer(stopStrings: [String]) -> CBv2IncrementalDetokenizer
    func makeDetokenizer(
        stopStrings: [String], scope: CBv2StopStringScope?
    ) -> CBv2IncrementalDetokenizer
}

extension CBv2DetokenizerFactory {
    /// Factories without stop matching of their own ignore the scope.
    public func makeDetokenizer(
        stopStrings: [String], scope: CBv2StopStringScope?
    ) -> CBv2IncrementalDetokenizer {
        makeDetokenizer(stopStrings: stopStrings)
    }
}

/// Default until WS-E lands: deltas carry token ids with empty text, stop
/// strings never match (stop tokens / maxTokens / deadlines still work).
public final class CBv2NullDetokenizerFactory: CBv2DetokenizerFactory {
    final class NullDetokenizer: CBv2IncrementalDetokenizer {
        let matchedStopString = false
        func push(_ tokens: [Int]) -> String { "" }
        func flush() -> String { "" }
    }
    public init() {}
    public func makeDetokenizer(stopStrings: [String]) -> CBv2IncrementalDetokenizer {
        NullDetokenizer()
    }
}

// MARK: - Loop configuration

public struct CBv2EngineLoopConfig: Sendable {
    /// LEGACY single total-lifetime wall (seconds), used ONLY when
    /// `useLegacyRequestTimeout` is true (the rollback kill-switch). In the
    /// default new-lease behavior this value is inert — the monotonic
    /// admission/prefill/decode/backpressure leases and the safety ceiling
    /// below govern request lifetime instead. See `CBv2DeadlineLeases.swift`.
    public var requestTimeout: TimeInterval
    /// Kill-switch: when true, restore the legacy behavior — one
    /// `requestTimeout`-second wall over the entire engine lifetime, expiring
    /// with the original `.error("request exceeded Ns deadline")` string.
    /// Default false = the new independent monotonic leases.
    public var useLegacyRequestTimeout: Bool
    /// Admission-only lease (seconds): bounds time before the request begins
    /// engine work. Ends permanently at first admission; never re-arms after
    /// preemption. Expiry cause `.admissionTimeout`.
    public var admissionLease: TimeInterval
    /// Prefill progress lease (seconds): expires a prompt prefill that stops
    /// making confirmed finalized progress. Cause `.prefillStall`.
    public var prefillProgressLease: TimeInterval
    /// Decode progress lease (seconds): expires decode that stops producing
    /// confirmed token progress. A generation that keeps producing tokens
    /// NEVER expires. Cause `.decodeStall`.
    public var decodeProgressLease: TimeInterval
    /// Backpressure lease (seconds): bounds how long a request may sit paused
    /// on downstream buffer pressure. Health-neutral. Cause
    /// `.backpressureTimeout`.
    public var backpressureLease: TimeInterval
    /// Conservative decode throughput floor (tokens/second) for the absolute
    /// request-derived safety ceiling. Deliberately far below any real model
    /// (~30–120 tok/s) so the ceiling only catches pathology, never a healthy
    /// long generation. Cause `.safetyDeadline`.
    public var safetyCeilingDecodeFloorTPS: Double
    /// Injectable monotonic clock. Production uses `ContinuousClock`; tests
    /// inject a fake to drive lease expiry with no real sleeps. Never `Date`.
    public var clock: CBv2Clock
    /// Single-step watchdog: a step (graph build + blocking eval) exceeding
    /// this marks the engine unhealthy, terminal-finishes all live streams
    /// with cause `.watchdog` (carrying the reconciled usage observed before
    /// the wedge), and fires `onStepWedge`.
    public var stepTimeout: TimeInterval
    /// Watchdog polling interval.
    public var watchdogInterval: TimeInterval
    /// Idle re-check interval when there is no work.
    public var idleRecheckInterval: TimeInterval
    /// Per-request event buffer before backpressure pauses scheduling.
    public var eventBufferCapacity: Int
    /// Upper bound on a graceful drain. `shutdown()` waits for running
    /// requests to finish naturally; if the engine queue is wedged (a step
    /// blocked inside an eval), the drain would otherwise never complete —
    /// after this timeout every live stream is force-finished with
    /// `.error` and `shutdown()` returns. The wedged step may still be
    /// executing in the background; the process-level owner decides
    /// whether to exit.
    public var shutdownTimeout: TimeInterval
    /// Early layer submission stride for steps that do not chain
    /// (`CBv2LayerSubmission`): 0 is off, N > 0 submits at every N-th layer.
    /// nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT` (unset: off).
    public var layerSubmissionStride: Int? = nil
    /// Whether early layer submission also runs in steps that carry prompt
    /// work. false keeps it to decode work (MTP rounds, decode-only steps).
    /// nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL` (unset: false; `1`: true).
    public var layerSubmissionIncludesPrefill: Bool? = nil
    /// Whether a positive-depth MTP plan that holds both carry-ready rows and
    /// rows that must seed keeps its selected depth: carry-ready rows verify
    /// while carry-missing rows seed in the same step (`CBv2MTPMixedCarryRounds`).
    /// nil takes `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS` (default on; `0`/`false`/`no`/`off` disables).
    public var mtpMixedCarryRounds: Bool? = nil
    /// Whether equal-length prompt chunks may share one packed rectangular
    /// forward when only some of them sample this step. nil takes
    /// `DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE` (unset: false; `1`,
    /// `true`, `yes` or `on`: true). Default off keeps the parent grouping,
    /// which packs only equal-length chunks with the same samples flag.
    public var packedPrefillMixesSamples: Bool? = nil
    /// Whether this engine's prompts ask other engines of the process for room,
    /// or give it (`CBv2PromptRoom`).
    public var promptRoom: CBv2PromptRoomRole = .none
    /// Whether other engines of the process may know that this one has requests.
    public var announcesRequests = false
    /// Whether rounds sample constrained rows at finalize instead of under
    /// masks in the step (`CBv2MTPStepGrammarSource`) while an announcing
    /// engine has requests: the GPU then has gaps between this engine's steps.
    public var stepMasksMakeWay = false
    /// Per-engine phase profiler and counters (`EngineProfilerV2`). nil takes
    /// `DARKBLOOM_CBV2_ENGINE_PROFILE` (unset: off); an explicit config
    /// with `enabled == false` forces it off.
    public var engineProfile: CBv2EngineProfileConfig? = nil

    public init(
        requestTimeout: TimeInterval = 120, stepTimeout: TimeInterval = 30,
        watchdogInterval: TimeInterval = 0.25, idleRecheckInterval: TimeInterval = 0.001,
        eventBufferCapacity: Int = 256, shutdownTimeout: TimeInterval = 10,
        useLegacyRequestTimeout: Bool = false,
        admissionLease: TimeInterval = 120,
        prefillProgressLease: TimeInterval = 120,
        decodeProgressLease: TimeInterval = 120,
        backpressureLease: TimeInterval = 120,
        safetyCeilingDecodeFloorTPS: Double = 5,
        clock: CBv2Clock = .continuous
    ) {
        self.requestTimeout = requestTimeout
        self.stepTimeout = stepTimeout
        self.watchdogInterval = watchdogInterval
        self.idleRecheckInterval = idleRecheckInterval
        self.eventBufferCapacity = eventBufferCapacity
        self.shutdownTimeout = shutdownTimeout
        self.useLegacyRequestTimeout = useLegacyRequestTimeout
        self.admissionLease = admissionLease
        self.prefillProgressLease = prefillProgressLease
        self.decodeProgressLease = decodeProgressLease
        self.backpressureLease = backpressureLease
        self.safetyCeilingDecodeFloorTPS = safetyCeilingDecodeFloorTPS
        self.clock = clock
    }
}

// MARK: - In-flight step

/// One launched-but-not-finalized step. Its sampled tokens are still lazy;
/// finalization materializes them (the ONE host sync per step, overlapped
/// with the next step's GPU work when chained).
final class CBv2InFlightStep {
    /// Process-only diagnostic for non-sampling work, emitted at finalization.
    var promptSkewReceipt: String?
    var nativeRootIDs: [UInt64] = []
    var mimoKeyRangeWork: [MiMoV26NAXKeyRangeWork] = []
    /// Exact scheduler work launched by this step. Scheduler records already
    /// contain these optimistic advances; deadline projection subtracts them
    /// to recover confirmed cursors, then charges the full work once.
    let assignments: [(id: CBv2RequestID, numTokens: Int)]
    /// Every request that computed anything this step (KV release for any of
    /// these must be deferred until finalization — see CONTRACT-ISSUES §4).
    let participants: Set<CBv2RequestID>
    /// Exact token ranges whose KV work THIS step launched. Scheduler records
    /// may already include a chained successor when this step finalizes, so
    /// prefix publication must use these immutable bounds instead.
    let computedRanges: [CBv2RequestID: Range<Int>]
    /// Rows that sampled a token, in plan order (== row order of
    /// `sampledTokens`).
    let sampledRows: [CBv2RequestID]
    /// Lazy [K] int32, or nil when no row sampled (all mid-prefill chunks).
    var sampledTokens: MLXArray?
    /// Lazy [2K] int32: `sampledTokens`, then each row's non-finite-logits
    /// flag (`CBv2NonFiniteLogits`). Finalize reads THIS at its host sync;
    /// nil exactly when `sampledTokens` is nil.
    var sampledReadback: MLXArray?
    /// Sampled rows whose logits were non-finite, set at the host sync.
    var nonFiniteFailures: Set<CBv2RequestID> = []
    /// Cheap handles that force evaluation of non-sampling prefill chunks.
    var evalTargets: [MLXArray]
    /// True when a layer-sliced prompt row ran in this step (continuation or
    /// finished chunk). Its slice carries live cache/recurrent state that the
    /// next step mutates, so finalize must synchronize evalTargets even when
    /// decode rows sampled.
    var mixedPrefillSliceRan = false
    var pagedAttentionWork: CBv2PagedAttentionStepOwner?
    var nativePagedMTPWork: CBv2NativePagedMTPWork?
    /// Rows finished/cancelled AFTER launch: their sampled token is
    /// discarded at finalization (the ≤1 wasted slot-step).
    var discard: Set<CBv2RequestID> = []
    /// A cancelled final prefill still performed real work. Retain only its
    /// numeric observation until this exact step's device readback succeeds;
    /// output and terminal token accounting remain discarded.
    var cancelledPrefillCompletions: [CBv2CancelledPrefillCompletion] = []
    /// Lazy per-step logprob gathers (rows that requested topLogprobs > 0
    /// exist in the batch). Graph-only until finalization, where they are
    /// materialized at the SAME boundary as the sampled tokens.
    var logprobSegments: [CBv2StepLogprobs] = []
    /// Host wall clock captured before graph construction for controller
    /// attribution at the existing finalize boundary.
    let wallStartedNanos: UInt64
    /// The ONE unconditional timing read in `finalize`, taken right after
    /// the host readback; every per-row stamp of that finalize reuses it.
    var readbackDoneNanos: UInt64 = 0
    /// Launched on the chained-decode fast path (per-request
    /// `chainedDecodeSteps` telemetry).
    var chained = false
    /// Chained step over constrained rows: its sample used speculative
    /// masks. The raw logits and non-finite flags stay referenced until the
    /// predecessor's finalization decides whether to redraw (at most once).
    var constrainedRedraw: (logits: MLXArray, nonFinite: MLXArray)?
    /// Rows that confirm tokens when this step finalizes: sampled rows plus
    /// MTP verify rows (confirmed by the accept walk, not the sampler).
    var tokenProducingRows: Int { sampledRows.count + (mtpRound?.verify?.rows.count ?? 0) }
    var mtpMeasurement: CBv2MTPStepMeasurement?
    /// KV states whose release is fenced behind this step's completion.
    /// `rollbackOne` scrubs the wasted-token KV tail before release;
    /// `donation` (non-nil for natural finishes with prefix caching on)
    /// routes the retired state through the donation queue. Normal terminal
    /// delivery follows retirement so observing it also means the request ID
    /// is reusable; watchdog terminals remain the explicit exception.
    fileprivate var deferredReleases:
        [(
            id: CBv2RequestID, state: [CBv2SequenceKV?], rollbackOne: Bool,
            donation: CBv2DonationIntent?, recurrent: CBv2RecurrentRequestState?,
            hybridPublication: CBv2DonationIntent?,
            earlyRetiredReservation: CBv2CheckpointReservation?,
            detachedEarlyPublication: CBv2EarlyCheckpointPublication?,
            ownership: CBv2OutputStream?, terminalDelivery: (() -> Void)?,
            terminalPrecedesPublication: Bool
        )] = []
    /// One recurrent transaction per participating row. A normal finalized
    /// step commits it; a one-step-late discarded chained decode rolls it
    /// back before the request state is released.
    var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
    var forwardShapes: CBv2ForwardShapeStep?
    var recurrentCheckpointChunkSizes: [CBv2RequestID: Int] = [:]
    /// Rows that read two prompt pieces in this step.
    var promptPieceBoundaries: [CBv2RequestID: CBv2PromptPieceBoundary] = [:]
    var historicalCheckpoints: [CBv2RequestID: [CBv2CapturedCompleteCheckpoint]] = [:]
    var nativeHistoricalCheckpointWork: [CBv2RequestID: CBv2NativeCompletePrefixWork] = [:]
    var permitsChainedSuccessor: Bool {
        mtpRound == nil && historicalCheckpoints.isEmpty && attentionPacket == nil
    }
    var packedPrefixRows: Set<CBv2RequestID> = []
    /// Non-nil marks this step as an MTP round (verify and/or seed work,
    /// finalized by `finalizeMTPRound`). MTP rounds NEVER chain: the
    /// chained path's finalize loop and `deferredReleases` assume exactly
    /// one sample per row, so `engineStep` guards on this before offering
    /// the step as a chain base.
    var mtpRound: CBv2MTPRoundInFlight?
    /// Ordinary decode rows feeding persistent MTP history at finalize. Not
    /// an MTP round: the step still permits a chained successor.
    var mtpOrdinaryHistory: CBv2MTPOrdinaryDecodeHistory?
    /// Offline-only compact observations, evaluated with this step's graph.
    var logitDiagnostics: [CBv2LogitDiagnosticPacket] = []
    var attentionMetadata: CBv2AttentionMetadataForward?
    var attentionPacket: CBv2AttentionPacketForward?

    init(
        assignments: [(id: CBv2RequestID, numTokens: Int)],
        participants: Set<CBv2RequestID>, sampledRows: [CBv2RequestID],
        sampledTokens: MLXArray?, sampledReadback: MLXArray? = nil, evalTargets: [MLXArray],
        computedRanges: [CBv2RequestID: Range<Int>] = [:],
        wallStartedNanos: UInt64
    ) {
        precondition(
            (sampledTokens == nil) == (sampledReadback == nil),
            "CBv2 sampled tokens need their non-finite readback")
        self.assignments = assignments
        self.computedRanges = computedRanges
        self.participants = participants
        self.sampledRows = sampledRows
        self.sampledTokens = sampledTokens
        self.sampledReadback = sampledReadback
        self.evalTargets = evalTargets
        self.wallStartedNanos = wallStartedNanos
    }
}

// MARK: - Prefix adoption handoff

/// A prefix-cache hit prepared on the submit thread (lookup + graph-only
/// slicing) and applied on the engine thread at enqueue. The typed plan owns
/// M/C/R, backend support, and accounting facts. Ordinary safe layouts carry
/// full snapshots through C; frozen-full layouts carry them through M while
/// sliding rows begin empty at C. The lookup's in-use pin is
/// balanced by exactly one `endAdoption(tokens:matched:)` when the adoption
/// is consumed or abandoned.
/// `@unchecked Sendable`: immutable value handed off exactly once, submit
/// thread → engine queue; the MLXArray views are graph-only until adopted.
struct CBv2PrefixAdoption: @unchecked Sendable {
    /// Correlation identity used by the lookup that owns this pin. This is
    /// the request's receipt id when supplied, otherwise its scheduler id.
    let requestID: CBv2RequestID
    let tokens: [Int]
    let matched: Int
    let plan: CBv2PrefixReusePlan
    let prefix: [(keys: MLXArray, values: MLXArray, offset: Int)?]
    /// Request-scoped salt the lookup used (TB-007); the pin release and any
    /// fallback paths must carry the SAME salt or the pin leaks.
    let cacheSalt: String?
    var recurrentCheckpoint: CBv2RecurrentCheckpoint? = nil
    var hybridPin: UInt64? = nil
    var completeCheckpoint: CBv2StagedCompleteCheckpoint? = nil
}

/// Submit-thread lookup result handed to the engine queue. `outcome` is
/// provisional when `adoption != nil`; `applyAdoption` resolves it to a real
/// hit or a precise adoption failure before usage is emitted.
struct CBv2PrefixLookup: @unchecked Sendable {
    let adoption: CBv2PrefixAdoption?
    let outcome: CBv2PrefixCacheOutcome
    let matchedTokens: Int
    /// Submit-thread lookup duration (`CBv2RequestTiming.prefixLookupNanos`).
    var lookupNanos: UInt64 = 0
}

struct CBv2PrefixUsage {
    var outcome: CBv2PrefixCacheOutcome
    var tier: CBv2PrefixCacheTier?
    var matchedTokens: Int
    var prefillTokensSaved: Int
    var strategy: CBv2PrefixReuseStrategy?
    var replayTokens: Int
    var boundarySplits: Int

    static let disabled = CBv2PrefixUsage(
        outcome: .disabled,
        tier: nil,
        matchedTokens: 0,
        prefillTokensSaved: 0,
        strategy: nil,
        replayTokens: 0,
        boundarySplits: 0)
}

enum CBv2FirstTokenDeadlineEnqueueOutcome: Sendable {
    case admitted(
        CBv2FirstTokenProjectedWork,
        admittedAt: ContinuousClock.Instant
    )
    case deadlineUnreachable(CBv2FirstTokenProjectedWork)
    case cancelled
    case schedulerRejected(CBv2SchedulerError)
    case mediaRejected(any Error)
    case capacityRejected
}

/// Exactly-once handoff for async deadline submission. The engine queue,
/// caller cancellation, and watchdog/shutdown failure paths can race; the
/// winner resumes the caller and releases its pending-submit gauge.
private final class CBv2FirstTokenDeadlineWaiter: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<CBv2FirstTokenDeadlineEnqueueOutcome, Never>?
    private let onResume: @Sendable () -> Void

    init(
        _ continuation: CheckedContinuation<CBv2FirstTokenDeadlineEnqueueOutcome, Never>,
        onResume: @escaping @Sendable () -> Void
    ) {
        self.continuation = continuation
        self.onResume = onResume
    }

    @discardableResult
    func resume(returning outcome: CBv2FirstTokenDeadlineEnqueueOutcome) -> Bool {
        lock.lock()
        let continuation = continuation
        self.continuation = nil
        lock.unlock()
        guard let continuation else { return false }
        onResume()
        continuation.resume(returning: outcome)
        return true
    }
}

/// Lock-confined ownership state for one asynchronous deadline admission.
///
/// Cancellation is a requested transition, not completion: only the engine
/// queue may acknowledge it after discarding any scheduler/KV state it could
/// have created. Stream generation ownership stays live until that
/// acknowledgement, preventing immediate ID reuse from colliding with stale
/// queued work.
private final class CBv2FirstTokenDeadlineOperation: @unchecked Sendable {
    enum Phase: Equatable {
        case queued
        case executing
        case cancellationRequested
        /// Watchdog/shutdown already resumed the caller, but the engine queue
        /// still owns cleanup if it later makes progress.
        case failedExternally
        case completed
    }

    let generation: UInt64
    let waiter: CBv2FirstTokenDeadlineWaiter
    var phase: Phase = .queued

    init(generation: UInt64, waiter: CBv2FirstTokenDeadlineWaiter) {
        self.generation = generation
        self.waiter = waiter
    }
}

/// A request's donation intent: which exact token prefix to donate and under
/// which salt scope (TB-007 — the entry must be indexed with the same salt
/// its donor request carried, or a differently-salted request could hit it).
struct CBv2DonationIntent {
    let requestID: CBv2RequestID
    let tokens: [Int]
    /// Complete export can include the final sample, which has no resident KV.
    var confirmedTokens: [Int]? = nil
    let cacheSalt: String?
    var receiptID: CBv2RequestID? = nil
    var allowsCompletePublication = true
    var allowsHybridPublication = false
    var sharedMediaPrefix: CBv2HybridSharedMediaPrefix? = nil
    var retiredReservation: CBv2CheckpointReservation? = nil
}

/// Engine-queue completion barrier when a retiring donor publishes to both L1
/// RAM (`CBv2HybridPrefixCache`) and L2 SSD (`CBv2CompleteCheckpointCapture`).
/// Keeps `state` and its detached admission reservation alive until every
/// queued consumer finishes reading from the retired rows.
private final class CBv2HybridRetirementBarrier: @unchecked Sendable {
    private var remaining: Int
    private var completePositions: [Int]?
    private let retired: CBv2CompleteCheckpointRetiredState
    private let retiredReservation: CBv2CheckpointReservation?
    private let receiptID: CBv2RequestID?
    private let completeCapture: CBv2CompleteCheckpointCapture?
    private let afterPublication: () -> Void

    init(
        count: Int, state: [CBv2SequenceKV?],
        retiredReservation: CBv2CheckpointReservation?,
        receiptID: CBv2RequestID?,
        completeCapture: CBv2CompleteCheckpointCapture?,
        afterPublication: @escaping () -> Void
    ) {
        self.remaining = count
        self.retired = CBv2CompleteCheckpointRetiredState(state: state)
        self.retiredReservation = retiredReservation
        self.receiptID = receiptID
        self.completeCapture = completeCapture
        self.afterPublication = afterPublication
    }

    func finish(completePositions: [Int]? = nil, backend: any CBv2KVBackend) {
        if let completePositions { self.completePositions = completePositions }
        remaining -= 1
        guard remaining == 0 else { return }
        retired.release(backend: backend)
        retiredReservation?.release()
        if let completeCapture, let positions = self.completePositions {
            completeCapture.reportPublication(receiptID: receiptID, positions: positions)
        }
        afterPublication()
    }
}

/// Tracks an in-flight checkpoint publication launched at prefill completion
/// while the request continues decoding. If the request finishes or is
/// preempted before early publication finishes, its state release, detached
/// admission reservation, and stream ownership retirement attach here so donor
/// KV stays live until publication finishes, with zero double-publish.
private final class CBv2EarlyCheckpointPublication: @unchecked Sendable {
    private var remaining: Int
    private(set) var isFinished = false
    private(set) var ownsDeferredRetirement = false
    private var completePositions: [Int]?
    private let receiptID: CBv2RequestID?
    private let completeCapture: CBv2CompleteCheckpointCapture?
    private var deferredStates: [CBv2CompleteCheckpointRetiredState] = []
    private var deferredDonorActions: [() -> Void] = []
    private var retiredReservations: [CBv2CheckpointReservation] = []
    private var afterPublication: (() -> Void)?

    init(
        count: Int, receiptID: CBv2RequestID?,
        completeCapture: CBv2CompleteCheckpointCapture?
    ) {
        self.remaining = count
        self.receiptID = receiptID
        self.completeCapture = completeCapture
    }

    func attachDeferredState(_ state: [CBv2SequenceKV?]) {
        guard !state.isEmpty else { return }
        deferredStates.append(CBv2CompleteCheckpointRetiredState(state: state))
    }

    func attachRetiredReservation(_ reservation: CBv2CheckpointReservation) {
        retiredReservations.append(reservation)
    }

    func attachCompletion(_ callback: @escaping () -> Void) {
        let previous = self.afterPublication
        self.afterPublication = {
            previous?()
            callback()
        }
    }

    func attachRetirement(
        state: [CBv2SequenceKV?],
        retiredReservation: CBv2CheckpointReservation?,
        donorAction: (() -> Void)? = nil,
        afterPublication: @escaping () -> Void
    ) {
        ownsDeferredRetirement = true
        if let donorAction {
            deferredDonorActions.append(donorAction)
        } else {
            attachDeferredState(state)
        }
        if let retiredReservation {
            retiredReservations.append(retiredReservation)
        }
        attachCompletion(afterPublication)
    }

    /// Returns `true` when the final publication leg completed.
    @discardableResult
    func finish(completePositions: [Int]? = nil, backend: any CBv2KVBackend) -> Bool {
        if let completePositions { self.completePositions = completePositions }
        remaining -= 1
        guard remaining == 0 else { return false }
        isFinished = true
        for retired in deferredStates { retired.release(backend: backend) }
        deferredStates.removeAll()
        let actions = deferredDonorActions
        deferredDonorActions.removeAll()
        for action in actions { action() }
        for reservation in retiredReservations { reservation.release() }
        retiredReservations.removeAll()
        if let completeCapture, let positions = self.completePositions {
            completeCapture.reportPublication(receiptID: receiptID, positions: positions)
        }
        let callback = afterPublication
        afterPublication = nil
        callback?()
        return true
    }
}

/// Single-consumer cross-queue handoff of engine-owned values (KV state,
/// donation snapshots). Safe by ownership transfer: the sender never
/// touches the value after enqueueing.
private struct CBv2Handoff<Value>: @unchecked Sendable {
    let value: Value
}

/// Resume-exactly-once wrapper for a drain continuation: the engine queue
/// (natural drain completion) and the shutdown-timeout timer race to
/// resume it; whichever wins consumes the continuation, the loser no-ops.
private final class CBv2DrainWaiter: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Never>?

    init(_ continuation: CheckedContinuation<Void, Never>) {
        self.continuation = continuation
    }

    /// Resume if not already resumed; returns true when this call won.
    @discardableResult
    func resume() -> Bool {
        lock.lock()
        let c = continuation
        continuation = nil
        lock.unlock()
        c?.resume()
        return c != nil
    }
}

// MARK: - EngineLoopV2

/// The engine thread. All scheduler and MLX mutations happen on
/// `engineQueue` (serial, self-rescheduling — the EngineCore idiom that
/// keeps the GPU pipeline full with only GCD dispatch overhead between
/// steps). Cross-thread surface: `requestCancel`, `setPaused`, stream
/// registration, and the watchdog — all lock-protected.
public final class EngineLoopV2: @unchecked Sendable {
    let nativeShutdownState: CBv2NativeShutdownState?
    /// Set before `start()` when the issued native contract qualifies
    /// grammar-aware MTP verification (`grammarMTPEnabled`).
    var nativeConstrainedMTPVerification = false
    private let blockBatchBudget: MiMoV26BlockBatchBudget?
    private let rectangularDenseBudget: MiMoV26RectangularDenseBudget?
    // Build-to-step handoff only; real ownership remains the existing native
    // root/loan. No process registry, second ledger or destructor refund.
    private var buildingMiMoKeyRangeWork: [UInt64: MiMoV26NAXKeyRangeWork] = [:]
    private var pendingMiMoKeyRangeByRequest: [CBv2RequestID: Int] = [:]
    private var nativePagedBinding: CBv2NativePagedModelBinding?
    private var pendingNativePagedByRequest: [CBv2RequestID: Int] = [:]
    var mimoKeyRangeWorkCreatedForTesting: ((MiMoV26NAXKeyRangeWork) -> Void)?
    // Confined to engineQueue, including unsubmitted prepared handoffs.
    private var nativePreparedMedia: [UUID: CBv2PreparedNativeMediaToken] = [:]

    func prepareNativeMedia(
        processor: AnyObject, owner: AnyObject,
        _ body: (CBv2NativeMediaPreparation) throws -> CBv2Request
    ) throws -> CBv2Request {
        try onEngineQueueSync {
            guard let tracking = nativeShutdownState else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
            let loan = try tracking.beginLoan(owner: owner)
            let work = CBv2NativeMediaPreparation(tracking: tracking, loan: loan)
            work.onRequiredFailure = { [weak self] in self?.failNativeCompletion(.nativeWorkFailed)
            }
            work.retain(processor)
            work.retain(owner)
            work.rootIDs.append(tracking.retain(owners: [work]))
            do {
                var request = try body(work)
                guard work.preparationCompleted, request.maxTokens > 0,
                    !request.promptTokens.isEmpty, let input = request.multimodal,
                    input.attention == .causal, input.positionState == nil,
                    input.deepstackEmbeddings == nil
                else {
                    throw CBv2NativeShutdownError.unsupportedConsumer
                }
                let blocks = try CBv2MultimodalPlan.validate(
                    input,
                    promptTokenCount: request.promptTokens.count, model: model,
                    cacheProvider: cacheProvider,
                    maxBatchedTokensPerStep: scheduler.config.maxBatchedTokensPerStep)
                // The exact package producer has already checked hidden width
                // and dtype against its loaded target. Do not run the generic
                // embedPromptTokens shape probe or expose feature aliases.
                let arrays = try input.embeddings()
                guard arrays.count == input.spans.count,
                    zip(arrays, input.spans).allSatisfy({
                        $0.0.ndim == 2 && $0.0.dim(0) == $0.1.length
                    })
                else {
                    throw CBv2NativeShutdownError.unsupportedConsumer
                }
                try work.beforeNativeWork(arrays)
                let normalized = arrays.map { $0.expandedDimensions(axis: 0) }
                let resolved = CBv2ResolvedMultimodal(
                    spans: input.spans, attention: .causal,
                    blocks: blocks, embeddings: normalized, deepstackEmbeddings: [])
                try work.beforeNativeWork(normalized)
                do { try withError { eval(normalized) } } catch {
                    work.requiredCompletionFailed()
                    throw error
                }
                try tracking.requireWork()
                work.resolved = resolved
                // No raw feature alias survives in a caller-held closure.
                var sealed = CBv2MultimodalInput(spans: input.spans, attention: .causal) {
                    // Even a caller invoking the public closure cannot borrow
                    // an unpriced alias. Only the exact engine consumes the seal.
                    throw CBv2NativeShutdownError.unsupportedConsumer
                }
                let token = CBv2PreparedNativeMediaToken(work: work, request: request)
                sealed.nativeMediaToken = token
                request.multimodal = sealed
                guard tracking.commitIfHealthy({ nativePreparedMedia[token.id] = token }) else {
                    throw CBv2NativeShutdownError.operationClosed
                }
                return request
            } catch {
                // Required completion errors are already sealed before cleanup.
                // Ordinary cancellation/refusal may dispose only proven work.
                if work.didStartNativeWork && !work.preparationCompleted {
                    work.requiredCompletionFailed()
                }
                var release: (() throws -> Void)?
                if tracking.commitIfHealthy({ release = work.detachAfterCompletion() }) {
                    do {
                        try release?()  // never under the first-winner/registry lock
                        tracking.endLoan(loan)
                    } catch { work.requiredCompletionFailed() }
                }
                throw error
            }
        }
    }

    func bindPreparedMedia(
        _ token: CBv2PreparedNativeMediaToken, request: CBv2Request,
        stream: CBv2OutputStream
    ) throws -> CBv2ResolvedMultimodal {
        try onEngineQueueSync {
            let value = try validatedUnboundPreparedMedia(token, request: request)
            guard nativeShutdownState?.commitIfHealthy({ token.stream = stream }) == true else {
                throw CBv2NativeShutdownError.operationClosed
            }
            return value
        }
    }

    /// Engine queue, outside the first-winner lock. No array construction,
    /// materialization or consumption: a refused deadline keeps an unbound
    /// seal for the caller's explicit discard or a later genuine retry.
    private func validatedUnboundPreparedMedia(
        _ token: CBv2PreparedNativeMediaToken,
        request: CBv2Request
    ) throws -> CBv2ResolvedMultimodal {
        guard let tracking = nativeShutdownState else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try tracking.requireWork()
        guard nativePreparedMedia[token.id] === token, token.stream == nil,
            token.work.generation == tracking.generation,
            token.work.executionContractID == tracking.contractID,
            token.matches(request, engineID: tracking.engineID), let value = token.work.resolved,
            request.multimodal?.spans == value.spans,
            request.multimodal?.deepstackEmbeddings == nil
        else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try token.work.validateBinding()
        return value
    }

    func discardPreparedMedia(_ token: CBv2PreparedNativeMediaToken) {
        onEngineQueueSync {
            guard nativePreparedMedia[token.id] === token, token.stream == nil else { return }
            finishPreparedMedia(token, acknowledging: nil)
        }
    }
    private func finishPreparedMedia(
        _ token: CBv2PreparedNativeMediaToken,
        acknowledging stream: CBv2OutputStream?
    ) {
        guard let tracking = nativeShutdownState else { return }
        var release: (() throws -> Void)?
        guard
            tracking.commitIfHealthy({
                token.disposed = true
                token.stream = nil
                nativePreparedMedia.removeValue(forKey: token.id)
                release = token.work.detachAfterCompletion()
            })
        else { return }
        // Arrays/row aliases are gone, but the original loan remains armed
        // through this reviewed host-only accounting consumer.
        do { try release?() } catch {
            token.work.requiredCompletionFailed()
            return
        }
        tracking.endLoan(token.work.loan)
        if stream != nil {
            _ = tracking.commitIfHealthy { stream?.releaseEngineOwnership() }
        }
        completeDrainIfReady()
    }
    private let nativeQuiescentCleanup: (@Sendable () -> Void)?
    // Engine-queue-only, bounded by registered stream generations. Keep each
    // generation registered until its execution stack and tracked group owners
    // have retired; terminal delivery alone is not a shared-C release signal.
    private var nativePendingRetirements:
        [(
            id: CBv2RequestID, stream: CBv2OutputStream,
            terminal: (() -> Void)?, terminalIsConsumer: Bool,
            terminalStarted: Bool
        )] = []
    private var nativeRetirementAcknowledgementQueued = false
    private var nativeRetirementGroupDepth = 0
    private var nativeRetiredRowOwners: [CBv2RequestID: [[CBv2SequenceKV?]]] = [:]
    var nativeRetirementBoundaryForTesting: ((String, CBv2InFlightStep?) -> Void)?
    /// Root installs historical assistant capture here AFTER settled native
    /// MTP observation, BEFORE required-copy fences and the metadata commit.
    /// Root must retain/charge every attached copy before its execution.
    var nativeHistoricalMTPCaptureBeforeCommit: ((CBv2InFlightStep) throws -> Void)?
    var nativeSubmittedWorkFailureForTesting: (() throws -> Void)?
    var mtpGrammarColumnSubmittedForTesting: ((Int) throws -> Void)?
    var nativeRequiredAssistantFenceForTesting: ((any CBv2MTPRequestState) throws -> Void)?
    var nativePendingRetirementCountForTesting: Int { nativePendingRetirements.count }
    /// Engine-queue-confined fact only. Call within the existing test boundary;
    /// this getter deliberately does not nest onEngineQueueSync.
    var hasInFlightStepForTesting: Bool { inFlight != nil }
    let scheduler: SchedulerV2
    let capacity: CBv2StepCapacity?
    let backend: CBv2KVBackend
    /// A requested profile can resolve entirely native; only packed owners need retirement.
    var quantizedStoragePool: PagedKVPool? {
        guard let paged = backend as? PagedKVBackend, paged.usesQuantizedStorage else { return nil }
        return paged.pool
    }
    let cacheProvider: CBv2LayerCacheProvider
    let model: CBv2SteppableModel
    /// Universal idle wake (`CBv2IdleWakeModel`, `DARKBLOOM_CBV2_IDLE_WAKE`):
    /// enqueue wakes an idle loop directly (zero extra dispatch hop) and the
    /// idle recheck backs off (25 ms after 100 ms, 200 ms after 1 s). On by
    /// default for all CBv2 models unless explicitly opted out via protocol or
    /// environment.
    lazy var idleWake: Bool =
        Self.envIdleWakeOverride
        ?? (model as? any CBv2IdleWakeModel)?.cbv2WakesIdleEngine ?? true
    /// Second idle backoff stage (`CBv2IdleWakeModel.cbv2IdleWakeLongBackoff`,
    /// `DARKBLOOM_CBV2_IDLE_WAKE_LONG_BACKOFF`), on by default under `idleWake`.
    lazy var idleWakeLongBackoff: Bool =
        idleWake
        && (Self.envIdleWakeLongBackoffOverride
            ?? (model as? any CBv2IdleWakeModel)?.cbv2IdleWakeLongBackoff ?? true)
    /// Burst coalescing (`CBv2IdleWakeModel.cbv2IdleWakeCoalesce`,
    /// `DARKBLOOM_CBV2_IDLE_WAKE_COALESCE`), off by default under `idleWake`;
    /// the open window after a kick woke the idle engine (its start, the step
    /// count it was opened at, its generation), and the enqueues that joined
    /// windows.
    lazy var idleWakeCoalesce: Bool =
        idleWake
        && (Self.envIdleWakeCoalesceOverride
            ?? (model as? any CBv2IdleWakeModel)?.cbv2IdleWakeCoalesce ?? false)
    var idleKickWindowOpen = false
    /// The open window is a preparation hold (`prepHoldNanos`).
    var prepHoldOpen = false
    /// Longest an idle loop holds a first step for concurrent preparations
    /// (`DARKBLOOM_CBV2_PREP_HOLD_MAX_MS`); 0 disables the hold.
    var prepHoldNanos: UInt64 = EngineLoopV2.envPrepHoldNanos
    /// Skip the hold when tail alignment can absorb a one-cell head start
    /// (`DARKBLOOM_CBV2_PREP_HOLD_DEFER_TO_TAIL_ALIGN`, on unless an off word).
    var prepHoldDefersToTailAlign: Bool = EngineLoopV2.envPrepHoldDefersToTailAlign
    var prepHoldDeferredCount = 0
    var prepHoldCount = 0
    var prepHoldCapReleaseCount = 0
    /// Requests announced by `beginPromptPreparation` and not yet queued or
    /// ended. Any thread, under the lock.
    let promptPreparationLock = NSLock()
    var promptPreparationCount = 0
    var idleKickWindowStartNanos: UInt64 = 0
    var idleKickWindowStepMark = -1
    var idleKickWindowGeneration: UInt64 = 0
    var idleKickJoinCount = 0
    /// The window's strict timer on the engine queue (made on first use).
    var idleKickWindowTimer: DispatchSourceTimer?
    /// For deterministic tests only: this loop's coalescing window (quiet gap,
    /// cap) in place of the defaults. Internal (`@testable import`), never env.
    var idleKickWindowForTesting: (quietNanos: UInt64, capNanos: UInt64)?
    var idleRecheckGeneration: UInt64 = 0
    var idleRecheckPending = false
    var idleWakeStepMark = -1
    var idleWakeSinceNanos: UInt64 = 0
    var enqueueKickCount = 0
    var idleRecheckFireCount = 0
    /// Idle residency heartbeat (`setIdleResidencyHeartbeat`): 0 is off.
    var idleHeartbeatNanos: UInt64 = 0
    var idleHeartbeatLastNanos: UInt64 = 0
    var idleHeartbeatStepMark = -1
    var idleHeartbeatCount = 0
    var idleHeartbeatScratch: MLXArray?
    /// Whole-process idle MLX buffer-cache trim
    /// (`CBv2IdleAllocatorCacheTrimConfig`): 0 is off.
    var idleAllocatorCacheTrimNanos: UInt64 =
        CBv2IdleAllocatorCacheTrimConfig.processEnabled
        ? CBv2IdleAllocatorCacheTrimConfig.idleDelayNanoseconds : 0
    var idleAllocatorCacheTrimRegistered = false
    var idleAllocatorCacheTrimCount = 0
    var idleAllocatorCacheTrimDelayForTesting: UInt64?
    var idleAllocatorCacheTrimForTesting: (() -> Void)?
    /// `CBv2PromptLayerSubmissionModel` (Qwen4 A3B,
    /// `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT`): steps carrying prompt work submit
    /// their layers early when neither the config nor the shared environment set
    /// a stride. False for every model that does not opt in.
    lazy var submitsPromptLayersEarly: Bool =
        (model as? any CBv2PromptLayerSubmissionModel)?.cbv2SubmitsPromptLayersEarly ?? false
    /// Reference rows of the prefill-row scope for `.prefill` forwards; 0 when off.
    let prefillRowInvarianceRows: Int
    let sampler: CBv2StepSampler
    let detokenizerFactory: CBv2DetokenizerFactory
    let layerKinds: [CBv2LayerKind]
    /// Non-nil only when prefix caching is active (instance supplied AND
    /// `CBv2SchedulerConfig.enablePrefixCache`).
    let prefixCache: CBv2PrefixCache?
    let residentPrefixBackend: (any CBv2PagedPrefixSharingBackend)?
    let prefixReuseCapability: CBv2PrefixReuseCapability
    let nominalFullKVBytesPerToken: Int
    /// MTP (speculative decoding) driver state, or nil (byte-identical
    /// plain-decode behavior). Round logic lives in EngineLoopV2+MTP.swift.
    let mtp: CBv2MTPRoundDriver?
    let config: CBv2EngineLoopConfig
    let gauges: CBv2EngineGauges
    /// Nil unless profiling is explicitly configured or enabled by environment.
    let engineProfiler: CBv2EngineProfiler?

    /// Request interactive scheduling. Set DARKBLOOM_CBV2_ENGINE_QOS=initiated to revert.
    static let engineQoS: DispatchQoS = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_ENGINE_QOS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["initiated", "userinitiated", "0", "off"].contains(raw ?? "")
            ? .userInitiated : .userInteractive
    }()

    let workInterval = CBv2EngineWorkInterval.make()
    private let engineQueue = DispatchQueue(
        label: "com.eigen.cbv2.engine", qos: EngineLoopV2.engineQoS)
    private let nativePrefixQueueKey = DispatchSpecificKey<UInt8>()
    private let watchdogQueue = DispatchQueue(
        label: "com.eigen.cbv2.watchdog", qos: .utility)
    /// Prefix-cache donation runs here (hashing + indexing + optional device
    /// materialization) — never on the engine step thread (invariant 6).
    /// Safe to eval CONCURRENTLY with engine-step evals over the same paged
    /// slabs: the snapshot views were graph-built on the engine thread, so
    /// MLX array versioning pins them to the slab contents as of that step
    /// (later slab writes produce new versions, never mutating pinned
    /// ones), and the release-after-donate ordering in `retire` keeps the
    /// donor's pages out of the pool until the donation has materialized.
    private let donationQueue = DispatchQueue(
        label: "com.eigen.cbv2.donation", qos: .utility)
    /// Detokenization (Tokenizer.decode + UTF-8 holdback) + stream emission
    /// for PASSTHROUGH requests (no stop strings) runs here, OFF the serial
    /// step thread — that host string work is bounded per token but at B>1
    /// it otherwise sits on the critical path between GPU steps for every
    /// row (PR#62 review). A single serial queue preserves global FIFO
    /// order, so each request's deltas + trailing flush + terminal event
    /// stay ordered (per-request order is a subsequence of global order).
    /// Requests WITH stop strings keep the fully synchronous engine-thread
    /// path: their holdback scan gates the deterministic one-step-late
    /// stop-string finish, which cannot be deferred without generating text
    /// past the stop (contract) or breaking the parity suites.
    let detokQueue = DispatchQueue(
        label: "com.eigen.cbv2.detok", qos: .userInitiated)

    // Cross-thread state (stateLock).
    private let stateLock = NSLock()
    private var streams: [CBv2RequestID: CBv2OutputStream] = [:]
    private var streamGenerations: [CBv2RequestID: UInt64] = [:]
    private var nextStreamGeneration: UInt64 = 0
    /// Cancellation is bound to the monotonic token assigned to the current
    /// stream. An id may be reused after that stream retires; a late callback
    /// from the old stream must never cancel the new generation.
    private var pendingCancels: [CBv2RequestID: UInt64] = [:]
    private var deadlineAdmissionOperations: [CBv2RequestID: CBv2FirstTokenDeadlineOperation] = [:]
    private var stepStartedNanos: UInt64 = 0
    private var wedgeReported = false
    private var _healthy = true
    /// Reconciled per-request usage (prompt/completion counts) snapshotted at
    /// enqueue and refreshed at each finalize. Lock-protected so the watchdog
    /// thread — which fires while the engine thread is wedged inside a blocking
    /// eval and therefore cannot read engine-confined state — can attach the
    /// usage observed before the wedge instead of injecting raw zero usage.
    private var usageSnapshots: [CBv2RequestID: CBv2Usage] = [:]
    /// Prompt-frontier logit capture (`CBv2Engine.prefillLogitDigest`).
    /// Installed around ONE probe request and cleared immediately after, so
    /// every ordinary step pays a single uncontended lock read at the two
    /// sites where a prompt chunk actually samples. It is deliberately NOT
    /// a "digest is supported" flag: nothing reads it except the frontier
    /// itself, and when it never fires the digest call throws rather than
    /// reporting a capability.
    private var prefillFrontierCaptureHook: (@Sendable (CBv2RequestID, MLXArray) -> Void)?
    /// One-shot seam after real stream registration but before its deadline
    /// operation is installed. Invoked on the submit caller outside both locks.
    private var deadlineAdmissionBeforeRegistrationHookForTesting:
        (@Sendable (CBv2RequestID) -> Void)?
    /// One-shot deterministic seam fired after a deadline closure has claimed
    /// its operation but before enqueue/adoption. Tests use it to place a
    /// cancellation in the exact formerly-orphaning window.
    private var deadlineAdmissionInitialGuardHookForTesting: (@Sendable (CBv2RequestID) -> Void)?
    /// One-shot seam after commit has made the scheduler row authoritative
    /// but before the admission waiter is resumed.
    private var deadlineAdmissionCommittedHookForTesting: (@Sendable (CBv2RequestID) -> Void)?

    // Engine-thread-confined state (internal, not private: the MTP round
    // driver in EngineLoopV2+MTP.swift is part of the loop).
    var detokenizers: [CBv2RequestID: CBv2IncrementalDetokenizer] = [:]
    var kvStates: [CBv2RequestID: [CBv2SequenceKV?]] = [:]
    var recurrentStates: [CBv2RequestID: CBv2RecurrentRequestState] = [:]
    /// Layer-sliced prefill chunks currently mid-flight (Q14, default OFF).
    var pendingPrefillSlices: [CBv2RequestID: CBv2PendingPrefillSlice] = [:]
    var forwardShapeRecorder: CBv2ForwardShapeRecorder?
    var buildingForwardShapes: CBv2ForwardShapeStep?
    /// Tokens skipped via prefix-cache adoption, reported in usage.
    var prefixHitTokens: [CBv2RequestID: Int] = [:]
    /// Lookup/adoption outcome carried to terminal usage.
    var prefixUsageByID: [CBv2RequestID: CBv2PrefixUsage] = [:]
    /// Per-request incremental hash/publication state for the page-native L1.
    /// Entries exist only for eligible text requests and are engine-confined.
    var residentPrefixCursorByID: [CBv2RequestID: CBv2PagedPrefixCursor] = [:]
    let hybridPrefixCache: CBv2HybridPrefixCache?
    let completeCheckpointCapture: CBv2CompleteCheckpointCapture?
    var recurrentCheckpointGeometry: [CBv2RequestID: CBv2RecurrentCheckpointGeometry] = [:]
    /// The fixed prefill chunk recurrent checkpoints must align to, for a
    /// model whose prefill output depends on the chunk partition; nil keeps
    /// the chunk-agnostic stride rule.
    let recurrentCheckpointChunkGrid: Int?
    /// The model's `supportsCausalMediaCheckpointReuse`, for the resident bank.
    let causalMediaCheckpoints: Bool
    /// Donation work that currently owns a retired backend state. Natural
    /// drain cannot complete until each terminal donation releases its state
    /// back on the engine queue.
    private var pendingDonationReleaseCount = 0
    /// In-flight checkpoint publications triggered on prefill completion while
    /// requests continue decoding (engine-queue confined).
    private var earlyCheckpointPublications: [CBv2RequestID: CBv2EarlyCheckpointPublication] = [:]
    /// Kill-switch (`DARKBLOOM_CBV2_PREFILL_COMPLETION_PUBLISH`): on by default;
    /// `0/false/no/off` defers checkpoint publication back to `finishRequest()`.
    static let envPrefillCompletionCheckpointPublish: Bool =
        parseIdleWakeEnvOverride(
            "DARKBLOOM_CBV2_PREFILL_COMPLETION_PUBLISH",
            environment: ProcessInfo.processInfo.environment) ?? true
    /// Test seam: overrides `envPrefillCompletionCheckpointPublish` on this loop.
    var prefillCompletionCheckpointPublishOverrideForTesting: Bool?
    var prefillCompletionCheckpointPublishEnabled: Bool {
        prefillCompletionCheckpointPublishOverrideForTesting
            ?? Self.envPrefillCompletionCheckpointPublish
    }
    /// Test metric: number of early prefill-completion checkpoint publications started.
    private var earlyPrefillPublicationCount = 0
    var earlyPrefillPublicationCountForTesting: Int {
        onEngineQueueSync { earlyPrefillPublicationCount }
    }
    private var nativeCompletePrefixContract: CBv2NativeExecutionContract?
    private var nativePrefixPendingByRequest: [CBv2RequestID: Int] = [:]
    private var nativePrefixRetiredRows: [UUID: CBv2NativeCompletePrefixRetiredRows] = [:]
    // Also holds the optional scalar-dense target charge in prefix-OFF
    // native profiles, until the existing exact stream retirement boundary.
    private var nativePrefixReservations: [CBv2RequestID: CBv2CheckpointReservation] = [:]
    private var nativePrefixStoreCloseStarted = false
    private var nativePrefixStoreCloseFinished = false
    private var nativePrefixStoreCloseJoin: CBv2NativeCompletePrefixStoreCloseJoin?
    /// Resolved vision inputs (validated spans + materialized embeddings),
    /// keyed by request. Kept across PREEMPTION (a full re-prefill replays
    /// the span chunks and needs the embeddings again); dropped at finish.
    var multimodalByID: [CBv2RequestID: CBv2ResolvedMultimodal] = [:]
    /// Monotonic per-request deadline leases (admission / prefill / decode /
    /// backpressure / safety, or the legacy single wall under the kill-switch).
    /// Engine-thread-confined. See `CBv2DeadlineLeases.swift`.
    var leasesByID: [CBv2RequestID: CBv2RequestLeaseState] = [:]
    /// Rollback-path preemption victims whose lease rewind (`markPreempted`)
    /// is deferred until after the pending finalize confirms their in-flight
    /// sample — finalization's progress refresh would otherwise flip the lease
    /// back to `.decode` and undo the rewind (PR#82 review). Engine-thread-
    /// confined; drained at the finalize site every step.
    var leasePreemptionsPendingFinalize: [CBv2RequestID] = []
    private var inFlight: CBv2InFlightStep?
    private var running = false
    /// Nil in production. Configuration and records are engine-queue confined.
    var logitDiagnostic: CBv2LogitDiagnosticState?
    var attentionMetadata: CBv2AttentionMetadataState?
    var attentionPacket: CBv2AttentionPacketState?
    private var draining = false
    var isDrainingForTesting: Bool { draining }  // engine queue only, read-only
    private var drainWaiters: [CBv2DrainWaiter] = []
    /// True after a rejecting MTP round advanced rows OUTSIDE the eager
    /// provider's caches' host truth: the next eager bind must be forced to
    /// rebuild `positionOffsets` from host truth (see `eagerCaches`).
    /// Sole writer: `mtpFinalize` in EngineLoopV2+MTPFinalize.swift.
    var eagerCompositionStale = false
    /// Deferred non-critical post-finalize bookkeeping for an active continuing
    /// single-stream MTP round so the next round's `draftBlock` `asyncEval`
    /// submits with minimal exposed GPU idle time. Always flushed inside the
    /// same `engineStep()` (immediately after early draft submission, or before
    /// any idle/error/drain/step return).
    var pendingMTPPostFinalize: (() -> Void)?
    /// Test-only `@TaskLocal` scope captured at `EngineLoopV2.init` and re-entered
    /// on `engineQueue` during `engineStep()` so concurrent async Swift Testing
    /// suites can override SDK switches without process-global mutable statics.
    @TaskLocal public static var stepTaskLocalScopeForTesting: (@Sendable (() -> Void) -> Void)? =
        nil

    private let capturedStepTaskLocalScope: (@Sendable (() -> Void) -> Void)?

    /// Per-plan cached `mtpStorageEligible` result (set at the start of
    /// `beginMTPPlan` and read by `mtpPlanSpeculation` in the same plan) to
    /// avoid re-scanning all 48 KV layers four times per round.
    var mtpPlanSingleStorageEligible: (id: CBv2RequestID, eligible: Bool)?
    /// This plan's `mtpHoldsMediaRow` verdict: another request runs.
    var mtpMediaRowsHeld = false
    var mtpPlanStorageEligibleByID: [CBv2RequestID: Bool] = [:]

    func flushPendingMTPPostFinalize(clearOnly: Bool = false) {
        guard let work = pendingMTPPostFinalize else { return }
        pendingMTPPostFinalize = nil
        guard !clearOnly, nativeShutdownState?.mayExecute != false else { return }
        work()
    }

    func flushPendingMTPPostFinalizeOnStepExit(nativeCommitHeld: Bool) {
        flushPendingMTPPostFinalize(clearOnly: nativeShutdownState != nil && !nativeCommitHeld)
    }

    /// Speculative pre-computed leading pure-DeltaNet layers (0..1) of the next
    /// predicted long-match copy verify window. Engine-queue only. Single-use:
    /// popped at the next verify or cleared on non-MTP steps / request finish.
    var pendingMTPCopyPrefix: (any CBv2MTPSpeculativeVerifyPrefix)?

    /// Host-gap reorder (opt-in: `DARKBLOOM_MTP_DEFER_RECURRENT_COMMIT=1`): an
    /// MTP round's captured recurrent commits (device-side slices of the
    /// accepted position) are queued at finalize and run just before the next
    /// verify binds its recurrent transaction, so the next round's draft work
    /// is submitted to the GPU first. Engine-queue only. Always flushed before
    /// any new transaction is bound, any recurrent release, any preemption and
    /// at the end of the engine step.
    var deferredRecurrentCommits: [() -> Void] = []
    var pendingBeforeHiddenBindForTesting: ((Int) -> Void)?
    static let envDefersRecurrentCommits =
        ProcessInfo.processInfo.environment["DARKBLOOM_MTP_DEFER_RECURRENT_COMMIT"] == "1"
    /// The engine's own setting (`CBv2MTPConfig.defersRecurrentCommits`), else
    /// the process switch.
    var defersRecurrentCommits: Bool {
        mtp?.config.defersRecurrentCommits ?? Self.envDefersRecurrentCommits
    }

    func flushDeferredRecurrentCommits() {
        guard !deferredRecurrentCommits.isEmpty else { return }
        let pending = deferredRecurrentCommits
        deferredRecurrentCommits.removeAll(keepingCapacity: true)
        for commit in pending { commit() }
    }

    /// Frees what recurrent commits dropped during this step
    /// (`CBv2MTPGapReorder`), after the step's work was submitted.
    func releaseHeldRecurrentArrays() {
        for state in recurrentStates.values where state.holdsReleasedArrays {
            state.releaseHeldArrays()
        }
    }

    /// Telemetry / test hooks.
    // Engine-queue-only. Opt-in observation, never a stream/device override.
    private var reportedFirstCheckedForwardStream = false

    public private(set) var stepCount = 0
    public private(set) var chainedStepCount = 0
    /// Unchained steps whose graph ran inside a layer-submission scope, and
    /// steps with prompt work that decode-only submission kept whole-graph.
    public internal(set) var layerSubmissionScopeSteps = 0
    public internal(set) var layerSubmissionPromptStepsKept = 0
    /// Chained constrained successors redrawn because the predecessor's
    /// confirmed token changed a row's mask.
    public private(set) var constrainedChainRedrawCount = 0
    public private(set) var preemptionCount = 0
    /// Requests failed on non-finite logits (`CBv2NonFiniteLogits`): sampled
    /// rows (plain, chained, MTP seed/decode and prefill) and MTP verify rows.
    /// Engine-thread owned; the MTP accept walk counts verify rows.
    var nonFiniteSampledFailures = 0
    /// Decode steps and rows whose tokens a model chose through
    /// `CBv2CertifiedTokenRequest` instead of the full logits.
    public internal(set) var certifiedTokenSteps = 0
    public internal(set) var certifiedTokenRows = 0
    var nonFiniteVerifyFailures = 0
    /// Cumulative step telemetry published on `CBv2CapacitySnapshot`
    /// (`publishGauges`): Σ launch→readback-done wall nanos over finalized
    /// steps, and Σ rows that confirmed a non-first token. Engine-thread
    /// owned, monotonic, two plain `+=` per finalize. (internal(set): the
    /// MTP accept walk in EngineLoopV2+MTPFinalize.swift counts here too.)
    public private(set) var stepWallNanosTotal: UInt64 = 0
    public internal(set) var decodeRowsTotal: UInt64 = 0
    /// Timing-read reuse windows (engine thread only). `launchClockNanos`
    /// is the in-progress launch's `wallStartedNanos` (so `ensureKVState`
    /// stamps KV allocation without its own read); `finalizeClockNanos` is
    /// the in-progress finalize's readback-done instant (so finishes
    /// driven by that finalize stamp `finishedNanos` without a read).
    /// Zero outside those windows, where a fresh read is taken instead.
    /// `boundaryClockNanos` covers step-boundary finishes (cancel / lease
    /// expiry): ONE lazily-taken read per step shared by every row finished
    /// there, none when nothing finishes; reset at the top of `engineStep`.
    var launchClockNanos: UInt64 = 0
    var finalizeClockNanos: UInt64 = 0
    var boundaryClockNanos: UInt64 = 0

    @inline(__always)
    private func boundaryFinishNanos() -> UInt64 {
        if boundaryClockNanos == 0 {
            boundaryClockNanos = DispatchTime.now().uptimeNanoseconds
        }
        return boundaryClockNanos
    }
    /// Instruments "step" intervals. Zero cost unless a signpost consumer is
    /// attached (`isEnabled` guards both ends).
    #if canImport(os)
    static let signposter = OSSignposter(subsystem: "com.darkbloom.engine", category: "cbv2")
    #else
    static let signposter = LinuxSignposter(subsystem: "com.darkbloom.engine", category: "cbv2")
    #endif
    /// Packed-prefill EXECUTION evidence (`CBv2PackedPrefillActivity`).
    /// Incremented in `executeMixed` at the rectangular forward itself, so a
    /// capability that is claimed but never exercised leaves both at zero.
    /// Two plain `+=` per packed group — no allocation, no locking on the
    /// step path. Engine-thread owned, monotonic; read at quiescent points.
    public private(set) var packedPrefillRowsExecuted = 0
    public private(set) var packedPrefillGroupsExecuted = 0
    /// The two capability gates `executeMixed` consults before it packs —
    /// the caches vouch for per-row independence AND the model's prompt
    /// forward is batch-generic. Sole reader of the gates, so the flag the
    /// engine reports and the flag it acts on cannot drift. Configuration
    /// only: see the counters above for whether anything packed.
    var packedPrefillSupported: Bool {
        cacheProvider.supportsPackedPrefill
            && (model as? CBv2PackedPrefillSteppableModel)?.supportsPackedPrefill == true
    }

    /// Engine-queue-only idle predicate for the profiler extension, which
    /// cannot see the private `inFlight` property.
    var isEngineProfileIdle: Bool {
        !scheduler.hasWork && inFlight == nil && buildingForwardShapes == nil
    }

    /// Engine-queue-only completeness predicate for profiler receipts.
    var isEngineProfileReceiptComplete: Bool {
        !scheduler.hasWork && inFlight == nil
    }

    /// Engine-queue-only packed-prefill evidence; never re-enters the queue.
    func packedPrefillActivityOnEngineQueue() -> CBv2PackedPrefillActivity {
        CBv2PackedPrefillActivity(
            isSupported: packedPrefillSupported,
            rowsExecuted: packedPrefillRowsExecuted,
            groupsExecuted: packedPrefillGroupsExecuted)
    }

    /// Capability + cumulative execution evidence, as `EngineV2` republishes
    /// it to out-of-module callers.
    func packedPrefillActivity() -> CBv2PackedPrefillActivity {
        engineQueue.sync { packedPrefillActivityOnEngineQueue() }
    }

    /// Teacher-forced scoring EXECUTION evidence (`teacherForcedTop1`).
    /// Incremented at the forwards themselves — the prompt's chunked
    /// prefill and the continuation's one-token decodes — so a witness that
    /// scored positions OUTSIDE the engine (batched offline logits, a
    /// reference implementation) leaves them at zero while still returning
    /// plausible argmaxes. The counters are the only proof the continuation
    /// really travelled the engine's own caches, chunking, and masks.
    /// Engine-thread owned, monotonic; read at quiescent points.
    private(set) var teacherForcedPrefillChunks = 0
    private(set) var teacherForcedDecodeForwards = 0

    /// Cumulative teacher-forced execution evidence, as `EngineV2`
    /// republishes it to out-of-module callers.
    func teacherForcedScoringActivity() -> CBv2TeacherForcedScoringActivity {
        engineQueue.sync {
            CBv2TeacherForcedScoringActivity(
                prefillChunksExecuted: teacherForcedPrefillChunks,
                decodeForwardsExecuted: teacherForcedDecodeForwards)
        }
    }

    /// Requests demoted back to waiting after a capacityExhausted at first
    /// allocation (test/telemetry hook), and the per-request attempt cap.
    private(set) var capacityRequeueCount = 0
    private var capacityRequeues: [CBv2RequestID: Int] = [:]
    static let maxCapacityRequeues = 64
    /// Steps deferred by a pre-mutation `CBv2StepScratchRefusal` instead of
    /// failing their rows, and the per-request requeues those deferrals made
    /// (bounded by `maxCapacityRequeues`; KV allocation never resets them).
    private(set) var stepScratchDeferralCount = 0
    private var stepScratchRequeues: [CBv2RequestID: Int] = [:]
    /// An issued GLM pool returns its free segments only here
    /// (`PagedKVPool.releaseIssuedNativeFreeSegments`): once the engine has
    /// been idle this long, and before a lone row whose step scratch was
    /// refused while the pool held free segments is retried. Negative disables
    /// both (kill switch `DARKBLOOM_NATIVE_SEGMENT_RELEASE=0`). Engine-queue owned.
    var nativeSegmentReleaseIdleNanos: Int64 = EngineLoopV2.nativeSegmentReleaseIdleNanosDefault()
    /// How long such a lone row may wait for the release while other native
    /// work (a finished request's checkpoint publication, a retirement) keeps
    /// the pool busy, before it fails as it did without the release.
    var nativeSegmentReleaseWaitNanos: UInt64 = 10_000_000_000
    private var nativeIdleSinceNanos: UInt64?
    private var nativeNextIdleReleaseNanos: UInt64 = 0
    private var nativeSegmentReleaseRequested = false
    /// Lone rows waiting for a release, by the instant they started waiting.
    private var nativeSegmentReleaseWaiters: [CBv2RequestID: UInt64] = [:]
    /// Lone rows a release has run for: their next refusal fails them.
    private var nativeSegmentReleaseRanFor: Set<CBv2RequestID> = []
    /// A waiting lone row's deferred step: the next step starts after a short
    /// backoff instead of at once, so the wait does not spin the engine queue.
    private var nativeSegmentReleaseBackoff = false
    /// Releases that returned backing, and the bytes they returned (test/telemetry hook).
    private(set) var nativeSegmentReleaseCount = 0
    private(set) var nativeSegmentReleasedBytes = 0

    static let nativeSegmentReleaseEnvironmentKey = "DARKBLOOM_NATIVE_SEGMENT_RELEASE"

    /// Unset: release after 30 s idle, the idle sweep other pools' retained
    /// segments already use. A positive number below a day: the idle seconds.
    /// Any other value (`0`, `off`, `-1`, empty, unparseable) never releases:
    /// the pool keeps its backing until it retires, as before.
    static func nativeSegmentReleaseIdleNanosDefault(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int64 {
        guard let raw = environment[nativeSegmentReleaseEnvironmentKey] else {
            return 30_000_000_000
        }
        guard let seconds = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            seconds.isFinite, seconds > 0, seconds < 86_400
        else { return -1 }
        return Int64(seconds * 1e9)
    }
    /// Steps that submitted eager layer-cache inner state (the offset chain +
    /// KV buffers) into the step's `asyncEval` set. The DAR-325 guard:
    /// evaluating the offset chain every eager step keeps its lazy `+ L`
    /// advance from accumulating O(steps) of graph. Zero for caches that
    /// vend no inner state (mocks). Test hook. (internal(set): MTP round
    /// steps in EngineLoopV2+MTP.swift count here too.)
    public internal(set) var offsetChainEvalSteps = 0
    /// Fired (from the watchdog thread) when a step exceeds `stepTimeout`.
    public var onStepWedge: (@Sendable (TimeInterval) -> Void)?
    /// Test hook: artificial delay at the START of the enqueue engine block,
    /// before the request reaches the scheduler. Widens the early-cancel race
    /// window (a cancel arriving after `submit` registered the stream but
    /// before enqueue ran) so the regression is deterministic. Zero in
    /// production. Set before submitting.
    var enqueueStartDelayForTesting: TimeInterval = 0
    /// Whether this engine's Qwen4 decode steps take the canonical text
    /// positions (`decodeStepPositionIds`): the process switch
    /// `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` (`qwen4DecodeTextPositions`).
    /// Tests set it before the first submission.
    var qwen4DecodeTextPositionsActive = EngineLoopV2.qwen4DecodeTextPositions
    /// Engine-queue-only, OUTSIDE native commit. Observe the actual completed
    /// page preparation or inject refusal/cancellation; never supply a receipt.
    var nativePagedPrefixPreparedForTesting:
        ((CBv2RequestID, CBv2PreparedNativePagedCheckpoint) -> Void)?
    /// Borrow-only post-adoption test boundary, after required fences. The
    /// observer may copy bounded host bytes/metadata, never construct/evaluate
    /// arrays, mutate state or retain a native alias beyond this invocation.
    var nativePagedPrefixAdoptedForTesting:
        ((CBv2RequestID, [CBv2SequenceKV?], (any CBv2MTPRequestState)?) -> Void)?
    /// Engine-queue test gate. Once `stepCount` reaches this value, scheduled
    /// step callbacks yield through the idle recheck path without finalizing
    /// or planning more work; admission closures on the same queue still run.
    /// nil in production. Set and clear only through `onEngineQueueSync`.
    var suspendStepExecutionAtCountForTesting: Int?
    /// Test seam: true restores the old retention of finished steps' Metal
    /// events by assistant history (`CBv2MTPHistoryEvents`), for A/B tests.
    /// false in production. Set only through `onEngineQueueSync`.
    var mtpHistoryEventReleaseDisabledForTesting = false
    /// Test seam: observes every computed range the recurrent capture pass
    /// sees. Called on the engine queue with (request, range, planned chunk
    /// cap, packed, phase, outcome). `phase` is "range" for every computed
    /// range and "record" after the geometry rule ran, where `outcome` is
    /// "capture", "skip" (armed, no boundary) or "disarm". nil in production.
    var recurrentGeometryObserverForTesting:
        ((CBv2RequestID, Range<Int>, Int?, Bool, String, String) -> Void)?
    /// Test seam: called on the engine queue with (donor, bytes) each time the
    /// resident bank keeps a paged donor and its prompt KV is gathered, before
    /// that copy is scheduled. A throw stands in for a failed gather. nil in
    /// production.
    var hybridPublicationGatherForTesting: ((CBv2RequestID, Int) throws -> Void)?

    public var isHealthy: Bool {
        let healthy = stateLock.withLock { _healthy }
        return healthy && nativeShutdownState?.isIncomplete != true
    }

    init(
        model: CBv2SteppableModel,
        layerKinds: [CBv2LayerKind],
        backend: CBv2KVBackend,
        cacheProvider: CBv2LayerCacheProvider,
        sampler: CBv2StepSampler,
        detokenizerFactory: CBv2DetokenizerFactory,
        scheduler: SchedulerV2,
        capacity: CBv2StepCapacity?,
        prefixCache: CBv2PrefixCache? = nil,
        residentPrefixBackend: (any CBv2PagedPrefixSharingBackend)? = nil,
        hybridPrefixCache: CBv2HybridPrefixCache? = nil,
        completeCheckpointCapture: CBv2CompleteCheckpointCapture? = nil,
        recurrentCheckpointChunkGrid: Int? = nil,
        causalMediaCheckpoints: Bool = false,
        prefixReuseCapability: CBv2PrefixReuseCapability? = nil,
        nominalFullKVBytesPerToken: Int? = nil,
        mtp: CBv2MTPRoundDriver? = nil,
        config: CBv2EngineLoopConfig,
        gauges: CBv2EngineGauges,
        nativeShutdownState: CBv2NativeShutdownState? = nil,
        blockBatchBudget: MiMoV26BlockBatchBudget? = nil,
        rectangularDenseBudget: MiMoV26RectangularDenseBudget? = nil,
        nativeQuiescentCleanup: (@Sendable () -> Void)? = nil
    ) {
        self.nativeShutdownState = nativeShutdownState
        self.blockBatchBudget = blockBatchBudget
        self.rectangularDenseBudget = rectangularDenseBudget
        self.nativeQuiescentCleanup = nativeQuiescentCleanup
        self.model = model
        self.prefillRowInvarianceRows = CBv2PrefillRowInvariance.engineRows(
            model: model, config: scheduler.config)
        self.layerKinds = layerKinds
        self.backend = backend
        self.cacheProvider = cacheProvider
        self.sampler = sampler
        self.detokenizerFactory = detokenizerFactory
        self.scheduler = scheduler
        self.capacity = capacity
        self.prefixCache = prefixCache
        self.residentPrefixBackend = residentPrefixBackend
        self.hybridPrefixCache = hybridPrefixCache
        if let hybridPrefixCache {
            let type = (model as? any CBv2CheckpointStorageModel)?.checkpointStorageModelType
            hybridPrefixCache.leafFirst = CBv2CheckpointStoragePolicy(modelType: type).leafFirst
        }
        self.completeCheckpointCapture = completeCheckpointCapture
        self.recurrentCheckpointChunkGrid = recurrentCheckpointChunkGrid
        self.causalMediaCheckpoints = causalMediaCheckpoints
        let resolvedPrefixCapability =
            prefixReuseCapability
            ?? CBv2PrefixReuseCapability.derive(
                layerKinds: layerKinds, backend: backend.prefixReuseBackend)
        self.prefixReuseCapability = resolvedPrefixCapability
        self.nominalFullKVBytesPerToken =
            nominalFullKVBytesPerToken ?? resolvedPrefixCapability.fullKVBytesPerToken
        self.mtp = mtp
        self.config = config
        self.gauges = gauges
        self.engineProfiler =
            (config.engineProfile ?? CBv2EngineProfileConfig.processEnvironment)
            .flatMap { $0.enabled ? CBv2EngineProfiler(configuration: $0) : nil }
        scheduler.layerSlicedPrefillMaxPendingChunks =
            CBv2LayerSlicedPrefillConfig.maxPendingChunks
        let slicingLayers =
            (model as? any CBv2LayerSlicedPrefillSteppableModel)?
            .cbv2PrefillLayerCount ?? 0
        scheduler.layerSlicedPrefillEnabled =
            slicingLayers > 1 && CBv2LayerSlicedPrefillConfig.layers > 0
            && CBv2LayerSlicedPrefillConfig.layers < slicingLayers
        if scheduler.config.prefillDecodeBudget != nil, scheduler.layerSlicedPrefillEnabled {
            let layers = CBv2LayerSlicedPrefillConfig.layers
            if layers > 0, slicingLayers > 0 {
                scheduler.prefillSliceLayers = layers
                scheduler.prefillModelLayerCount = slicingLayers
            }
        }
        let customScope = Self.stepTaskLocalScopeForTesting
        let overlapOverride = CBv2MTPPostVerifyOverlap.enabledOverride
        let samOverride = CBv2PromptSAM.enabledOverride
        let partitionOverride = PagedAttentionKernel.partitionTargetOverrideForTesting
        let sibPromoteOverride = PagedSequenceKV.siblingPromotionBatchedOverride
        let prelaunchOverride = CBv2MTPPrelaunchedDraft.enabledOverride
        let promptLookupOverride = Self.mtpPromptLookupOverride
        let samLookupOverride = Self.mtpSAMLookupOverride
        let lookupAgreeOverride = Self.mtpLookupAgreeOverride
        let postVerifySpecOverride = Self.mtpPostVerifySpeculationOverride
        let certifiedVerifyOverride = Self.mtpCertifiedVerifyOverride
        if customScope != nil || overlapOverride != nil || samOverride != nil
            || partitionOverride != nil || sibPromoteOverride != nil || prelaunchOverride != nil
            || promptLookupOverride != nil || samLookupOverride != nil
            || lookupAgreeOverride != nil || postVerifySpecOverride != nil
            || certifiedVerifyOverride != nil
        {
            self.capturedStepTaskLocalScope = { body in
                CBv2MTPPostVerifyOverlap.$enabledOverride.withValue(overlapOverride) {
                    CBv2PromptSAM.$enabledOverride.withValue(samOverride) {
                        PagedAttentionKernel.$partitionTargetOverrideForTesting.withValue(
                            partitionOverride
                        ) {
                            PagedSequenceKV.$siblingPromotionBatchedOverride.withValue(
                                sibPromoteOverride
                            ) {
                                CBv2MTPPrelaunchedDraft.$enabledOverride.withValue(
                                    prelaunchOverride
                                ) {
                                    EngineLoopV2.$mtpPromptLookupOverride.withValue(
                                        promptLookupOverride
                                    ) {
                                        EngineLoopV2.$mtpSAMLookupOverride.withValue(
                                            samLookupOverride
                                        ) {
                                            EngineLoopV2.$mtpLookupAgreeOverride.withValue(
                                                lookupAgreeOverride
                                            ) {
                                                EngineLoopV2.$mtpPostVerifySpeculationOverride
                                                    .withValue(postVerifySpecOverride) {
                                                        EngineLoopV2.$mtpCertifiedVerifyOverride
                                                            .withValue(certifiedVerifyOverride) {
                                                                if let customScope {
                                                                    customScope(body)
                                                                } else {
                                                                    body()
                                                                }
                                                            }
                                                    }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            self.capturedStepTaskLocalScope = nil
        }
        engineQueue.setSpecific(key: nativePrefixQueueKey, value: 1)
        // Early prefill-completion publication pins donor KV until its async
        // publish completes; if the scheduler preempts that row mid-publish,
        // detach its admission reservation onto the publication barrier so
        // AdmissionV2 never under-accounts pinned KV pages.
        scheduler.onPreemptWillRelease = { [unowned self] id in
            guard let early = self.earlyCheckpointPublications[id],
                let admission = self.completeCheckpointCapture?.codec.admission
                    ?? (self.capacity as? AdmissionV2)
            else { return false }
            early.attachRetiredReservation(admission.detachReservation(id: id))
            return true
        }
        // MTP: the scheduler consults the loop for 1+k decode assignments.
        // `unowned` is safe (and cycle-free): the loop owns the scheduler
        // and both live exactly as long as the engine.
        if let mtp {
            scheduler.speculationPlanner = { [unowned self] rec in
                self.mtpPlanSpeculation(for: rec)
            }
            Self.wireSpeculationProjection(scheduler, to: mtp)
        }
    }

    /// The first-token deadline projection's view of `mtp`: the draft tokens
    /// it charges per decoding row and the same depth gates `beginMTPPlan`
    /// applies to every planned step.
    static func wireSpeculationProjection(_ scheduler: SchedulerV2, to mtp: CBv2MTPRoundDriver) {
        scheduler.speculationDraftTokenUpperBound = mtp.projectionDraftTokenUpperBound
        scheduler.speculationDepthCeiling = { [unowned mtp] decodeRows in
            mtp.speculationDepthCeiling(decodeRows: decodeRows)
        }
    }

    // MARK: Lifecycle

    func start() {
        engineQueue.async { [self] in
            guard nativeShutdownState?.mayExecute != false else { return }
            nativeShutdownState?.captureStreams()
            guard !running else { return }
            running = true
            ensureIdleAllocatorCacheTrimRegistered(
                nowNanos: DispatchTime.now().uptimeNanoseconds)
            startWatchdog()
            engineQueue.async { [weak self] in self?.engineStep() }
        }
    }

    /// Graceful drain: waiting requests are cancelled, running requests
    /// finish naturally, then the loop stops. Idempotent.
    ///
    /// Bounded by `config.shutdownTimeout`: the drain waits on the engine
    /// queue, so a wedged queue (a step blocked inside an eval) would hang
    /// it forever. The timeout runs on the watchdog queue; when it wins,
    /// every live stream is force-finished with `.error`, live requests
    /// are marked for cancellation (cleaned up if the loop ever resumes),
    /// and `drain()` returns — the wedged step may still be executing.
    func drain() async {
        if nativeShutdownState != nil {
            _ = await drainReportingNativeCompletion()
            return
        }
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let waiter = CBv2DrainWaiter(c)
            watchdogQueue.asyncAfter(deadline: .now() + config.shutdownTimeout) { [weak self] in
                guard let self else {
                    waiter.resume()
                    return
                }
                if waiter.resume() {
                    self.forceFinishStreamsOnShutdownTimeout()
                }
            }
            engineQueue.async { [self] in
                guard running else {
                    waiter.resume()
                    return
                }
                draining = true
                // One read (per clock domain) for every waiting row the
                // drain cancels.
                let drainNanos = DispatchTime.now().uptimeNanoseconds
                let drainNow = config.clock.now()
                for rec in scheduler.waiting {
                    finishRequest(
                        rec.id, reason: .cancelled, nowNanos: drainNanos, now: drainNow)
                }
                publishGauges()
                drainWaiters.append(waiter)
                completeDrainIfReady()
            }
        }
    }

    func drainReportingNativeCompletion() async -> CBv2NativeShutdownOutcome {
        guard let tracking = nativeShutdownState else {
            preconditionFailure("reporting is available only on tracked loops")
        }
        return await withCheckedContinuation { continuation in
            guard tracking.register(continuation) else { return }
            watchdogQueue.asyncAfter(deadline: .now() + config.shutdownTimeout) { [weak self] in
                guard let self else { return }
                if tracking.fail(.shutdownTimedOut) { self.forceFinishStreamsOnShutdownTimeout() }
            }
            engineQueue.async { [self] in
                guard tracking.mayExecute else { return }
                tracking.captureStreams()
                beginNativeCompletePrefixStoreClose()
                // The short commit arbitrates metadata/ownership retirement
                // against timeout. No native wait is performed under its lock.
                guard
                    tracking.commitIfHealthy({
                        draining = true
                        let nanos = DispatchTime.now().uptimeNanoseconds
                        let now = config.clock.now()
                        for rec in scheduler.waiting {
                            finishRequest(rec.id, reason: .cancelled, nowNanos: nanos, now: now)
                        }
                        publishGauges()
                    })
                else { return }
                completeDrainIfReady()
            }
        }
    }

    /// Register real roots BEFORE eval/asyncEval. Even a result delivered after
    /// a winning fault remains retained; requireWork then vetoes further work.
    @discardableResult
    @inline(__always)
    func retainNativeWork(
        _ arrays: @autoclosure () -> [MLXArray], owners: @autoclosure () -> [AnyObject] = []
    ) -> UInt64? {
        guard let tracking = nativeShutdownState else { return nil }
        tracking.captureStreams()
        return tracking.retain(arrays(), owners: owners())
    }
    func requireNativeWork() throws { try nativeShutdownState?.requireWork() }
    func nativeWorkSubmitted() throws {
        try nativeShutdownState?.didSubmit()
        if nativeShutdownState != nil { try nativeSubmittedWorkFailureForTesting?() }
    }
    func failNativeCompletion(_ reason: CBv2NativeShutdownFault.Reason) {
        if nativeShutdownState?.fail(reason) == true { forceFinishStreamsOnShutdownTimeout() }
    }
    /// Wrap the already-required readback, without adding an evaluation or a
    /// stream fence. A native error cannot become cleanup authority.
    func completedNativeReadback(_ body: () -> Void) -> Bool {
        guard let tracking = nativeShutdownState else {
            body()
            return true
        }
        guard tracking.mayExecute else { return false }
        do {
            try withError { error in
                body()
                try error.check()
            }
            return tracking.mayExecute
        } catch {
            if tracking.fail(.nativeWorkFailed) { forceFinishStreamsOnShutdownTimeout() }
            return false
        }
    }
    @discardableResult
    func nativeCommit(_ body: () -> Void) -> Bool {
        if let tracking = nativeShutdownState { return tracking.commitIfHealthy(body) }
        body()
        return true
    }
    func nativeCommitThrowing(_ body: () throws -> Void) throws -> Bool {
        if let tracking = nativeShutdownState { return try tracking.commitIfHealthyThrowing(body) }
        try body()
        return true
    }
    func nativeDiagnosticLoanEnded(_ id: UUID?) {
        guard let id, let tracking = nativeShutdownState else { return }
        tracking.endLoan(id)
        engineQueue.async { [weak self] in self?.completeDrainIfReady() }
    }

    // MARK: Exact native complete-prefix consumers

    func configureNativeCompletePrefix(contract: CBv2NativeExecutionContract) {
        guard let capture = completeCheckpointCapture, nativeShutdownState != nil,
            capture.store is any CBv2NativeCompletePrefixCache
        else {
            failNativeCompletion(.unsupportedExecutionContract)
            return
        }
        do { try contract.validateCompletePrefix(store: capture.store, codec: capture.codec) } catch
        {
            failNativeCompletion(.unsupportedExecutionContract)
            return
        }
        nativeCompletePrefixContract = contract
        capture.nativeFailure = { [weak self] in self?.failNativeCompletion(.nativeWorkFailed) }
        capture.nativeWorkFactory = { [weak self] requestID in
            guard let self else { throw CBv2NativeShutdownError.operationClosed }
            let operationStreams = [StreamOrDevice.cpu.stream, StreamOrDevice.default.stream]
            // Capture runs on this engine queue; deferred retirement can call
            // from another queue. Never synchronously dispatch onto ourselves.
            if DispatchQueue.getSpecific(key: self.nativePrefixQueueKey) == 1 {
                return try self.makeNativeCompletePrefixWork(
                    purpose: .discard,
                    requestID: requestID, operationStreams: operationStreams)
            }
            return try self.onEngineQueueSync {
                try self.makeNativeCompletePrefixWork(
                    purpose: .discard,
                    requestID: requestID, operationStreams: operationStreams)
            }
        }
    }

    /// Engine queue only. The import factory arrives here BEFORE allocation.
    func makeNativeCompletePrefixWork(
        purpose: CBv2NativeCompletePrefixPurpose,
        request: CBv2Request? = nil, requestID: CBv2RequestID? = nil,
        operationStreams: [MLX.Stream] = []
    ) throws -> CBv2NativeCompletePrefixWork {
        guard let tracking = nativeShutdownState, let contract = nativeCompletePrefixContract,
            let capture = completeCheckpointCapture,
            let store = capture.store as? any CBv2NativeCompletePrefixCache
        else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try contract.validateCompletePrefix(store: store, codec: capture.codec)
        if let request {
            guard request.multimodal == nil, request.positionState == nil,
                request.maxTokens > 0, request.promptTokens.count > 1,
                request.allowsSharedPrefixCache,
                request.prefixCacheReceiptID != nil
            else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
        }
        let id = requestID ?? request?.id
        let streams =
            tracking.streamsForPrefixWork + operationStreams
            + [StreamOrDevice.cpu.stream, StreamOrDevice.default.stream]
        let work = try CBv2NativeCompletePrefixWork(
            tracking: tracking,
            codec: capture.codec, store: store, request: request,
            purpose: purpose,
            streams: streams, duringDrain: purpose != .importing,
            queue: capture.queue, completionQueue: engineQueue,
            wake: { [weak self] in
                guard let self else { return }
                if let id, let count = self.nativePrefixPendingByRequest[id] {
                    if count == 1 {
                        self.nativePrefixPendingByRequest.removeValue(forKey: id)
                    } else {
                        self.nativePrefixPendingByRequest[id] = count - 1
                    }
                }
                self.acknowledgeNativeRetirements()
                self.completeDrainIfReady()
            },
            failure: { [weak self] in self?.forceFinishStreamsOnShutdownTimeout() },
            validateBinding: {
                try contract.validateCompletePrefix(store: store, codec: capture.codec)
            })
        if let id { nativePrefixPendingByRequest[id, default: 0] += 1 }
        return work
    }

    private func beginNativeCompletePrefixStoreClose() {
        guard nativeCompletePrefixContract != nil, !nativePrefixStoreCloseStarted,
            let tracking = nativeShutdownState, let capture = completeCheckpointCapture,
            let store = capture.store as? any CBv2NativeCompletePrefixCache
        else { return }
        nativePrefixStoreCloseStarted = true
        capture.close()  // no new captures/donations; existing jobs still retire.
        let join = CBv2NativeCompletePrefixStoreCloseJoin(store: store)
        nativePrefixStoreCloseJoin = join
        do {
            let loan = try tracking.beginLoan(owner: join, duringDrain: true)
            join.start { [weak self] in
                guard let self else { return }
                self.engineQueue.async { [weak self] in
                    guard let self, tracking.mayExecute else { return }
                    self.nativePrefixStoreCloseFinished = true
                    self.nativePrefixStoreCloseJoin = nil
                    tracking.endLoan(loan)
                    self.completeDrainIfReady()
                }
            }
        } catch { failNativeCompletion(.nativeWorkFailed) }
    }

    private func finishAfterCompletePrefixPublication(
        _ id: CBv2RequestID,
        ownership: CBv2OutputStream?, terminal: (() -> Void)?
    ) {
        if nativeShutdownState != nil, let ownership {
            retireStream(
                id, matching: ownership, afterRetirement: terminal,
                waitsForTerminalConsumer: terminal != nil)
        } else {
            if let ownership { retireStream(id, matching: ownership) }
            terminal?()
        }
    }

    private func beginNativeCompletePrefixRetirement(_ entry: CBv2NativeCompletePrefixRetiredRows) {
        guard let capture = completeCheckpointCapture else {
            failNativeCompletion(.unsupportedExecutionContract)
            return
        }
        do {
            let work = try makeNativeCompletePrefixWork(
                purpose: .publication,
                requestID: entry.requestID)
            try work.retain(owners: [entry])
            pendingDonationReleaseCount += 1
            let completed: @Sendable ([Int]) -> Void = { [weak self, entry] positions in
                guard let self else { return }
                self.engineQueue.async { [weak self, entry] in
                    guard let self, let tracking = self.nativeShutdownState else { return }
                    var authorized = false
                    guard
                        tracking.commitIfHealthy({
                            authorized =
                                self.nativePrefixRetiredRows.removeValue(forKey: entry.id) === entry
                        }), authorized
                    else { return }
                    // Real donor/source consumers have drained and their aliases
                    // have unwound. Accounting is outside the outcome lock.
                    entry.releaseRowsAndReservation(backend: self.backend)
                    self.pendingDonationReleaseCount -= 1
                    if let intent = entry.intent {
                        capture.reportPublication(receiptID: intent.receiptID, positions: positions)
                    }
                    entry.complete()
                    self.publishGauges()
                    self.completeDrainIfReady()
                }
            }
            if let intent = entry.intent {
                capture.publish(
                    intent: intent, state: entry.state,
                    nativeWork: work, completion: completed)
            } else {
                work.finishAfterDroppingConsumers { completed([]) }
            }
        } catch { failNativeCompletion(.nativeWorkFailed) }
    }

    /// Host-only detokenization is a counted SDK consumer. Its queue must join
    /// the barrier even though it submits no MLX work under the native profile.
    func enqueueDetokenization(owner: AnyObject? = nil, _ body: @escaping () -> Void) {
        // The closure is transferred once to the serial detokenization queue,
        // not made concurrently callable. Passthrough push/flush all use that
        // queue; stop-string flush transfers only after engine-thread pushes
        // have finished. The mutable detokenizer itself is not Sendable.
        let handoff = CBv2Handoff(value: body)
        guard let tracking = nativeShutdownState else {
            detokQueue.async { handoff.value() }
            return
        }
        guard let loan = try? tracking.beginLoan(owner: owner, duringDrain: true) else { return }
        let completionQueue = engineQueue
        detokQueue.async { [weak self] in
            handoff.value()
            // Host-only body no longer needs an engine owner. Retire its loan
            // on the engine queue, without a delayed strong loop/model alias.
            completionQueue.async { [weak self] in
                tracking.endLoan(loan)
                self?.completeDrainIfReady()
            }
        }
    }

    /// Shutdown-timeout path (watchdog queue): the engine queue is not
    /// making progress, so touch ONLY lock-protected state and the
    /// (thread-safe) streams — the same discipline as `watchdogTick()`.
    /// Stream `finish` is idempotent, so a later natural finish (if the
    /// loop ever resumes) is a harmless no-op.
    private func forceFinishStreamsOnShutdownTimeout() {
        stateLock.lock()
        let liveStreams = streams
        let deadlineOperations = Array(deadlineAdmissionOperations.values)
        for operation in deadlineOperations where operation.phase != .completed {
            operation.phase = .failedExternally
        }
        for id in liveStreams.keys {
            if let generation = streamGenerations[id] {
                pendingCancels[id] = generation
            }
        }
        stateLock.unlock()
        for (_, stream) in liveStreams {
            stream.finish(
                reason: .error(
                    "engine shutdown timed out after \(Int(config.shutdownTimeout))s"),
                usage: CBv2Usage(promptTokens: 0, completionTokens: 0))
        }
        for operation in deadlineOperations {
            operation.waiter.resume(returning: .capacityRejected)
        }
    }

    private func completeStop() {
        mtp?.removeAllRequestState()
        logitDiagnostic = nil
        attentionMetadata?.discardPendingForward()
        attentionMetadata = nil
        attentionPacket?.discardPendingForward()
        attentionPacket = nil
        unregisterIdleAllocatorCacheTrim()
        running = false
        draining = false
        stopWatchdog()
    }

    /// Natural shutdown barrier. Donation completion hops back to the engine
    /// queue and calls this, so a drain with no scheduler work wakes promptly
    /// instead of waiting for another polling step.
    private func completeDrainIfReady() {
        guard draining, !scheduler.hasWork, inFlight == nil,
            pendingDonationReleaseCount == 0, nativePrefixRetiredRows.isEmpty,
            buildingMiMoKeyRangeWork.isEmpty, pendingMiMoKeyRangeByRequest.isEmpty,
            nativePrefixReservations.isEmpty,
            nativeCompletePrefixContract == nil || nativePrefixStoreCloseFinished
        else { return }
        if let tracking = nativeShutdownState {
            let loansReady =
                nativePagedBinding.map {
                    $0.poolRetired ? !tracking.hasLoans : $0.canStartPoolRetirement
                } ?? !tracking.hasLoans
            guard tracking.mayExecute, loansReady, !gauges.hasPendingSubmissions,
                nativePendingRetirements.isEmpty, pendingNativePagedByRequest.isEmpty
            else { return }
            do {
                try tracking.fenceCapturedStreams()
                if let binding = nativePagedBinding, !binding.poolRetired {
                    try (backend as? PagedKVBackend)?.pool.retireIssuedNativePool()
                }
            } catch {
                if tracking.fail(.capturedFenceFailed) { forceFinishStreamsOnShutdownTimeout() }
                return
            }
            guard !tracking.hasLoans else { return }
            tracking.completeQuiescent {
                completeStop()
                nativeQuiescentCleanup?()
            }
            return
        }
        completeStop()
        let waiters = drainWaiters
        drainWaiters = []
        for waiter in waiters { waiter.resume() }
    }

    // MARK: Submission (from EngineV2)

    /// Register the stream for a new request. Fails (returns false, state
    /// untouched) when a stream with the same id is still live: a duplicate
    /// `submit` must never REPLACE the original request's stream — the
    /// scheduler would later reject the duplicate id, and the rejection
    /// path's `takeStream` would tear down the replacement, leaving the
    /// FIRST request's deltas and terminal event with nowhere to go
    /// (PR#62 review). Ids only become reusable after backend ownership
    /// retirement removes the previous stream generation.
    func register(stream: CBv2OutputStream) -> Bool {
        registerWithGeneration(stream: stream) != nil
    }

    /// Canonical grid: a resident page hit adopts only through a canonical
    /// position (a grid multiple or a message boundary) on a page boundary,
    /// so its replay and the rest of its prefill run the cold run's cells.
    /// Off the grid the match is unchanged; with no such position, none.
    func canonicalResidentMatch(
        _ match: CBv2PagedPrefixMatch?, partition: CBv2CanonicalPartition?
    ) -> CBv2PagedPrefixMatch? {
        guard let match, let partition, match.blockSize > 0 else { return match }
        guard
            let tokens = partition.deepestCanonical(
                atOrBelow: match.matchedTokens, multipleOf: match.blockSize)
        else { return nil }
        guard tokens != match.matchedTokens else { return match }
        return CBv2PagedPrefixMatch(
            chainHashes: Array(match.chainHashes.prefix(tokens / match.blockSize)),
            matchedTokens: tokens, blockSize: match.blockSize)
    }

    /// Requests from registration until ownership retirement, the engine's
    /// idle test for an Exact Turn Continuation.
    func registeredStreamCount() -> Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return streams.count
    }

    func registerWithGeneration(stream: CBv2OutputStream) -> UInt64? {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard streams[stream.id] == nil else { return nil }
        nextStreamGeneration &+= 1
        if nextStreamGeneration == 0 { nextStreamGeneration = 1 }
        streams[stream.id] = stream
        streamGenerations[stream.id] = nextStreamGeneration
        return nextStreamGeneration
    }

    /// Submit-side unwind: remove a stream registered by `submit` whose
    /// request never reached `enqueue` (multimodal materialization failed
    /// after registration — PR#63 review). Only legal BEFORE `enqueue`; a
    /// live request's stream is removed when backend ownership retires.
    func unregister(_ id: CBv2RequestID) {
        stateLock.lock()
        let stream = streams.removeValue(forKey: id)
        streamGenerations.removeValue(forKey: id)
        stateLock.unlock()
        stream?.releaseEngineOwnership()
    }

    @discardableResult
    private func registerDeadlineAdmissionOperation(
        _ operation: CBv2FirstTokenDeadlineOperation,
        for id: CBv2RequestID
    ) -> Bool {
        // The stream is already registered, but no enqueue/adoption/native work
        // for this generation can start before this operation is accepted.
        // Outcome -> stateLock matches submit/commit ordering. Either insertion
        // wins and the fault snapshot finds this waiter, or the sealed outcome
        // wins and this exact never-enqueued generation is refused below.
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else {
                refuseUnregisteredDeadlineAdmission(operation, for: id)
                return false
            }
        }
        defer { nativeShutdownState?.endCommit() }
        stateLock.lock()
        precondition(
            deadlineAdmissionOperations[id] == nil,
            "deadline admission operation already registered for \(id)")
        guard let currentStream = streams[id],
            streamGenerations[id] == operation.generation
        else {
            stateLock.unlock()
            operation.waiter.resume(returning: .cancelled)
            return false
        }
        if !_healthy {
            streams.removeValue(forKey: id)
            streamGenerations.removeValue(forKey: id)
            if pendingCancels[id] == operation.generation {
                pendingCancels.removeValue(forKey: id)
            }
            stateLock.unlock()
            currentStream.releaseEngineOwnership()
            currentStream.finish(
                reason: .error("engine is unhealthy"),
                usage: CBv2Usage(promptTokens: 0, completionTokens: 0))
            operation.waiter.resume(returning: .capacityRejected)
            return false
        }
        if pendingCancels[id] == operation.generation {
            operation.phase = .cancellationRequested
        } else {
            // Discard cancellation state left by an older stream generation.
            pendingCancels.removeValue(forKey: id)
        }
        deadlineAdmissionOperations[id] = operation
        stateLock.unlock()
        return true
    }

    /// Cold loss of native registration only, not cleanup of admitted work.
    /// No scheduler/backend/retained group owner exists for this operation:
    /// enqueue is scheduled only after registerDeadlineAdmissionOperation wins.
    /// Keep unrelated/faulted generations and every native fault owner intact.
    private func refuseUnregisteredDeadlineAdmission(
        _ operation: CBv2FirstTokenDeadlineOperation,
        for id: CBv2RequestID
    ) {
        let refused: CBv2OutputStream?
        stateLock.lock()
        if deadlineAdmissionOperations[id] == nil,
            streamGenerations[id] == operation.generation
        {
            refused = streams.removeValue(forKey: id)
            streamGenerations.removeValue(forKey: id)
            if pendingCancels[id] == operation.generation {
                pendingCancels.removeValue(forKey: id)
            }
        } else {
            refused = nil
        }
        stateLock.unlock()
        refused?.releaseEngineOwnership()
        refused?.finish(
            reason: .error("engine is shutting down"),
            usage: CBv2Usage(promptTokens: 0, completionTokens: 0))
        // The real waiter balances pendingSubmits once, outside stateLock.
        // It never issues an admitted/retirement result for a cold refusal.
        operation.waiter.resume(returning: .capacityRejected)
    }

    private enum DeadlineAdmissionStart: Equatable {
        case execute
        case cancellationRequested
        case failedExternally
        case notCurrent
    }

    private func beginDeadlineAdmission(
        _ operation: CBv2FirstTokenDeadlineOperation,
        for id: CBv2RequestID
    ) -> DeadlineAdmissionStart {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard deadlineAdmissionOperations[id] === operation,
            streamGenerations[id] == operation.generation
        else {
            return .notCurrent
        }
        switch operation.phase {
        case .queued:
            operation.phase = .executing
            return .execute
        case .cancellationRequested:
            return .cancellationRequested
        case .failedExternally:
            return .failedExternally
        case .executing, .completed:
            return .notCurrent
        }
    }

    private enum DeadlineAdmissionCommit {
        case admitted
        case cancellationRequested
        case failedExternally
        case notCurrent
    }

    /// Atomically publish admission while retaining stream ownership. If a
    /// cancellation won the lock first, the engine queue must clean the row
    /// and acknowledge cancellation instead.
    private func commitDeadlineAdmission(
        _ operation: CBv2FirstTokenDeadlineOperation,
        for id: CBv2RequestID,
        preparedMedia: (
            token: CBv2PreparedNativeMediaToken,
            value: CBv2ResolvedMultimodal
        )? = nil
    ) -> DeadlineAdmissionCommit {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard deadlineAdmissionOperations[id] === operation,
            streamGenerations[id] == operation.generation
        else {
            return .notCurrent
        }
        switch operation.phase {
        case .executing:
            if let preparedMedia {
                guard let stream = streams[id], preparedMedia.token.stream == nil else {
                    return .notCurrent
                }
                // This same healthy admission commit owns the actual stream
                // generation and already-evaluated features. Cold refusal
                // never binds a token that its cleanup cannot retire.
                preparedMedia.token.stream = stream
                multimodalByID[id] = preparedMedia.value
            }
            operation.phase = .completed
            deadlineAdmissionOperations.removeValue(forKey: id)
            return .admitted
        case .cancellationRequested:
            return .cancellationRequested
        case .failedExternally:
            return .failedExternally
        case .queued, .completed:
            return .notCurrent
        }
    }

    private func deadlineAdmissionInterruption(
        _ operation: CBv2FirstTokenDeadlineOperation,
        for id: CBv2RequestID
    ) -> DeadlineAdmissionStart? {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard deadlineAdmissionOperations[id] === operation,
            streamGenerations[id] == operation.generation
        else {
            return .notCurrent
        }
        switch operation.phase {
        case .executing:
            return nil
        case .cancellationRequested:
            return .cancellationRequested
        case .failedExternally:
            return .failedExternally
        case .queued, .completed:
            return .notCurrent
        }
    }

    /// Complete a non-admitted operation after engine-owned state has already
    /// been discarded. Cancellation wins over a simultaneous policy outcome.
    /// Only here are the stream generation and pending-cancel token released.
    private func completeDeadlineAdmission(
        _ id: CBv2RequestID,
        operation: CBv2FirstTokenDeadlineOperation,
        outcome intendedOutcome: CBv2FirstTokenDeadlineEnqueueOutcome
    ) {
        stateLock.lock()
        guard deadlineAdmissionOperations[id] === operation else {
            stateLock.unlock()
            operation.waiter.resume(returning: intendedOutcome)
            return
        }
        let outcome: CBv2FirstTokenDeadlineEnqueueOutcome
        switch operation.phase {
        case .cancellationRequested:
            outcome = .cancelled
        case .failedExternally:
            outcome = .capacityRejected
        case .queued, .executing, .completed:
            outcome = intendedOutcome
        }
        operation.phase = .completed
        deadlineAdmissionOperations.removeValue(forKey: id)
        let releasedStream: CBv2OutputStream?
        if streamGenerations[id] == operation.generation {
            releasedStream = streams.removeValue(forKey: id)
            streamGenerations.removeValue(forKey: id)
        } else {
            releasedStream = nil
        }
        if pendingCancels[id] == operation.generation {
            pendingCancels.removeValue(forKey: id)
        }
        stateLock.unlock()
        releasedStream?.releaseEngineOwnership()
        if case .cancelled = outcome {
            releasedStream?.finish(
                reason: .cancelled,
                usage: CBv2Usage(promptTokens: 0, completionTokens: 0))
        } else {
            // Rejected streams normally have no consumer, but terminal
            // acknowledgement is still required when task cancellation races
            // the rejection handoff.
            releasedStream?.finish(
                reason: .error("deadline admission rejected"),
                usage: CBv2Usage(promptTokens: 0, completionTokens: 0))
        }
        operation.waiter.resume(returning: outcome)
    }

    func setDeadlineAdmissionBeforeRegistrationHookForTesting(
        _ hook: (@Sendable (CBv2RequestID) -> Void)?
    ) {
        stateLock.lock()
        deadlineAdmissionBeforeRegistrationHookForTesting = hook
        stateLock.unlock()
    }

    var deadlineAdmissionRegistrationSnapshotForTesting: (operationCount: Int, legacyHealthy: Bool)
    {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (deadlineAdmissionOperations.count, _healthy)
    }

    private func invokeDeadlineAdmissionBeforeRegistrationHookForTesting(
        _ id: CBv2RequestID
    ) {
        stateLock.lock()
        let hook = deadlineAdmissionBeforeRegistrationHookForTesting
        deadlineAdmissionBeforeRegistrationHookForTesting = nil
        stateLock.unlock()
        hook?(id)
    }

    func setDeadlineAdmissionInitialGuardHookForTesting(
        _ hook: (@Sendable (CBv2RequestID) -> Void)?
    ) {
        stateLock.lock()
        deadlineAdmissionInitialGuardHookForTesting = hook
        stateLock.unlock()
    }

    func setDeadlineAdmissionCommittedHookForTesting(
        _ hook: (@Sendable (CBv2RequestID) -> Void)?
    ) {
        stateLock.lock()
        deadlineAdmissionCommittedHookForTesting = hook
        stateLock.unlock()
    }

    private func invokeDeadlineAdmissionInitialGuardHookForTesting(
        _ id: CBv2RequestID
    ) {
        stateLock.lock()
        let hook = deadlineAdmissionInitialGuardHookForTesting
        deadlineAdmissionInitialGuardHookForTesting = nil
        stateLock.unlock()
        hook?(id)
    }

    private func invokeDeadlineAdmissionCommittedHookForTesting(
        _ id: CBv2RequestID
    ) {
        stateLock.lock()
        let hook = deadlineAdmissionCommittedHookForTesting
        deadlineAdmissionCommittedHookForTesting = nil
        stateLock.unlock()
        hook?(id)
    }

    /// Install (nil clears) the prompt-frontier logit capture. Cross-thread
    /// safe; the loop reads it on the engine queue at the two prefill
    /// sampling sites.
    func setPrefillFrontierCapture(
        _ capture: (@Sendable (CBv2RequestID, MLXArray) -> Void)?
    ) {
        stateLock.lock()
        prefillFrontierCaptureHook = capture
        stateLock.unlock()
    }

    /// Engine-queue read of the installed capture. nil on every ordinary
    /// step.
    func prefillFrontierCapture() -> (@Sendable (CBv2RequestID, MLXArray) -> Void)? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return prefillFrontierCaptureHook
    }

    /// Run `body` on the engine queue, serialized against steps. Callers
    /// holding a captured MLX handle use this so their `eval` never races a
    /// live step's graph build on another thread. MUST NOT be called from
    /// the engine queue itself.
    func onEngineQueueSync<T>(_ body: () throws -> T) rethrows -> T {
        try engineQueue.sync(execute: body)
    }

    func configureAttentionPacket(_ configuration: CBv2AttentionPacketConfig?) throws {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2AttentionPacketError.engineBusy
            }
            if let configuration {
                guard mtp == nil, layerKinds.indices.contains(configuration.storageLayerIndex)
                else { throw CBv2AttentionPacketError.unsupportedModelOrMTP }
                let kind = layerKinds[configuration.storageLayerIndex]
                guard kind.attention == .full, kind.sharesKVWithLayer == nil,
                    !kind.hasSinks, !kind.isBidirectional
                else {
                    throw CBv2AttentionPacketError.unsupportedModelOrMTP
                }
                attentionPacket = try CBv2AttentionPacketState(configuration)
            } else {
                attentionPacket?.discardPendingForward()
                attentionPacket = nil
            }
        }
    }

    func takeAttentionPacketSnapshot() throws -> CBv2AttentionPacketSnapshot? {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2AttentionPacketError.engineBusy
            }
            return attentionPacket?.takeSnapshot()
        }
    }

    func configureAttentionMetadata(_ configuration: CBv2AttentionMetadataConfig?) throws {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2AttentionMetadataError.engineBusy
            }
            if let configuration {
                guard mtp == nil, !layerKinds.isEmpty,
                    layerKinds.count <= configuration.maximumRecords,
                    layerKinds.allSatisfy({
                        $0.attention == .full && $0.sharesKVWithLayer == nil
                            && !$0.hasSinks && !$0.isBidirectional
                    })
                else { throw CBv2AttentionMetadataError.unsupportedModelOrMTP }
                attentionMetadata = CBv2AttentionMetadataState(
                    configuration, expectedOwners: Set(layerKinds.indices))
            } else {
                attentionMetadata?.discardPendingForward()
                attentionMetadata = nil
            }
        }
    }

    func takeAttentionMetadataSnapshot() throws -> CBv2AttentionMetadataSnapshot? {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2AttentionMetadataError.engineBusy
            }
            return attentionMetadata?.takeSnapshot()
        }
    }

    /// A stopped scheduler may still own a discarded chained successor.
    /// The first observation scope has no recorder pending-count to expose it.
    func requireIdleForwardShapeBoundary() throws {
        guard !scheduler.hasWork, inFlight == nil, buildingForwardShapes == nil else {
            throw CBv2ForwardShapeError.engineBusy
        }
    }

    /// See `EngineV2.resetMTPCostLearning()`. False while the engine has work
    /// or no MTP driver.
    func resetMTPCostLearning() -> Bool {
        onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil, let mtp else { return false }
            mtp.resetCostLearning()
            return true
        }
    }

    func configureLogitDiagnostic(_ configuration: CBv2LogitDiagnosticConfig?) throws {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2LogitDiagnosticError.engineBusy
            }
            logitDiagnostic = configuration.map(CBv2LogitDiagnosticState.init)
        }
    }

    func takeLogitDiagnosticSnapshot() throws -> CBv2LogitDiagnosticSnapshot? {
        try onEngineQueueSync {
            guard !scheduler.hasWork, inFlight == nil else {
                throw CBv2LogitDiagnosticError.engineBusy
            }
            return logitDiagnostic?.takeSnapshot()
        }
    }

    /// Runs on the engine queue. The stream must already be registered.
    /// `multimodal` is the submit-thread resolution of the request's vision
    /// input (nil for text requests) — mutually exclusive with `adoption`
    /// (vision requests never do prefix-cache lookup).
    func enqueue(
        _ request: CBv2Request,
        prefixLookup: CBv2PrefixLookup = CBv2PrefixLookup(
            adoption: nil, outcome: .disabled, matchedTokens: 0),
        residentPrefixProbe: CBv2PagedPrefixProbe? = nil,
        multimodal: CBv2ResolvedMultimodal? = nil,
        endsPromptPreparation: Bool = false
    ) {
        let enqueueCalledNanos = DispatchTime.now().uptimeNanoseconds
        engineQueue.async { [self] in
            // The request is queued in this frame, so its preparation ends
            // before the idle kick counts the others.
            if endsPromptPreparation { promptPreparationEnded(recheck: false) }
            var shouldStepDirectly = false
            do {
                defer {
                    gauges.endSubmit()
                    publishGauges()
                }
                if enqueueStartDelayForTesting > 0 {
                    Thread.sleep(forTimeInterval: enqueueStartDelayForTesting)
                }
                // Suffix/native page preparation must not run under the outcome
                // lock. The same serial frame publishes or refuses its maps below.
                if running, !draining, nativeShutdownState?.mayExecute != false {
                    do {
                        try prepareNativePagedCompletePrefix(
                            prefixLookup.adoption, request: request)
                    } catch { prefixLookup.adoption?.completeCheckpoint?.close() }
                }
                if let tracking = nativeShutdownState {
                    guard tracking.beginCommit() else { return }
                }
                defer { nativeShutdownState?.endCommit() }
                prefixUsageByID[request.id] = CBv2PrefixUsage(
                    outcome: prefixLookup.outcome,
                    tier: nil,
                    matchedTokens: prefixLookup.matchedTokens,
                    prefillTokensSaved: 0,
                    strategy: nil,
                    replayTokens: 0,
                    boundarySplits: 0)
                guard running, !draining else {
                    releaseAbandonedAdoption(prefixLookup.adoption)
                    takeStream(request.id)?.finish(
                        reason: .error("engine is shutting down"),
                        usage: takePrefixUsage(
                            requestID: request.id, promptTokens: request.promptTokens.count,
                            completionTokens: 0))
                    return
                }
                // Early-cancel race: a cancel can arrive after `submit` registered
                // the stream but BEFORE this block runs — at which point the
                // scheduler has no record for it, so `processCancellations` cannot
                // act. A pending cancel is remembered until this point and
                // consumed here so the request is never started (PR#62 review).
                if consumeEarlyCancel(request.id) {
                    releaseAbandonedAdoption(prefixLookup.adoption)
                    takeStream(request.id)?.finish(
                        reason: .cancelled,
                        usage: takePrefixUsage(
                            requestID: request.id, promptTokens: request.promptTokens.count,
                            completionTokens: 0))
                    return
                }
                do {
                    let record = try scheduler.enqueue(request)
                    publishPromptRoom()
                    record.timing.prefixLookupNanos = prefixLookup.lookupNanos
                    record.timing.enqueueBacklogNanos =
                        record.enqueuedNanos &- min(record.enqueuedNanos, enqueueCalledNanos)
                    armLease(for: request)
                    detokenizers[request.id] =
                        detokenizerFactory.makeDetokenizer(
                            stopStrings: request.stopStrings, scope: request.stopStringScope)
                    if let multimodal {
                        multimodalByID[request.id] = multimodal
                    }
                    if let residentPrefixProbe {
                        residentPrefixCursorByID[request.id] = CBv2PagedPrefixCursor(
                            hasher: residentPrefixProbe.hasher,
                            chainHashes: residentPrefixProbe.chainHashes,
                            publishedBlockCount: 0,
                            mediaKey: residentPrefixProbe.mediaKey)
                    }
                    let residentMatch = canonicalResidentMatch(
                        residentPrefixProbe.flatMap {
                            residentPrefixBackend?.longestResidentPrefix(for: $0)
                        }, partition: record.canonicalPartition)
                    let snapshotMatched = prefixLookup.adoption?.matched ?? 0
                    if let residentMatch, residentMatch.matchedTokens >= snapshotMatched {
                        switch applyResidentAdoption(residentMatch, requestID: request.id) {
                        case .adopted:
                            // The snapshot/SSD lookup may own a staging pin. L1 won
                            // the tie, so balance the losing tier immediately.
                            releaseAbandonedAdoption(prefixLookup.adoption)
                        case .refused:
                            if let adoption = prefixLookup.adoption {
                                prefixUsageByID[request.id]?.matchedTokens = adoption.matched
                                applyAdoption(adoption, requestID: request.id)
                            }
                        }
                    } else if let adoption = prefixLookup.adoption {
                        applyAdoption(adoption, requestID: request.id)
                    }
                    if idleWake { shouldStepDirectly = kickIdleEngineIfPending() }
                } catch let error as CBv2SchedulerError {
                    releaseAbandonedAdoption(prefixLookup.adoption)
                    // Contract violation (duplicate live request id) — surfaced
                    // distinctly from capacity backpressure.
                    takeStream(request.id)?.finish(
                        reason: .error("scheduler rejected request: \(error)"),
                        usage: takePrefixUsage(
                            requestID: request.id, promptTokens: request.promptTokens.count,
                            completionTokens: 0))
                } catch {
                    releaseAbandonedAdoption(prefixLookup.adoption)
                    // Precise maxWaiting enforcement (the submit-side gauge check
                    // is the fast path; this is the authoritative one). The
                    // MESSAGE IS A CONTRACT: it must classify exactly like
                    // `EngineV2.submit`'s thrown queue-full sentinel
                    // (`capacityExhausted(needed: 1, available: 0)`), which the
                    // provider renders as this canonical string and maps to a
                    // retryable 429 (`MultiModelBatchSchedulerEngineError
                    // .fromSchedulerMessage` matches "queue full"). A divergent
                    // wording here classified the SAME condition as a 500
                    // (PR#62 review).
                    takeStream(request.id)?.finish(
                        reason: .error("token_budget_exhausted: request queue full"),
                        usage: takePrefixUsage(
                            requestID: request.id, promptTokens: request.promptTokens.count,
                            completionTokens: 0))
                }
            }
            if shouldStepDirectly {
                engineQueue.async { [weak self] in self?.engineStep() }
            }
        }
    }

    /// Atomic first-token deadline admission.
    ///
    /// The queue position is load-bearing: enqueue establishes authoritative
    /// priority/FCFS order. Prefix metadata establishes the replay start for a
    /// non-materializing projection; paged slabs and KV reservations are
    /// touched only after that projection is accepted. A reachable row is
    /// activated before this block returns; an unreachable row is removed
    /// before any later `engineStep` can plan GPU work for it.
    func enqueueForFirstTokenDeadline(
        _ request: CBv2Request,
        prefixLookup: CBv2PrefixLookup,
        residentPrefixProbe: CBv2PagedPrefixProbe? = nil,
        admission: CBv2FirstTokenDeadlineAdmission
    ) async -> CBv2FirstTokenDeadlineEnqueueOutcome {
        let enqueueCalledNanos = DispatchTime.now().uptimeNanoseconds
        guard let submissionGeneration = registeredStreamGeneration(for: request.id) else {
            releaseAbandonedAdoption(prefixLookup.adoption)
            gauges.endSubmit()
            return .cancelled
        }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let waiter = CBv2FirstTokenDeadlineWaiter(
                    continuation,
                    onResume: { [gauges] in gauges.endSubmit() })
                let operation = CBv2FirstTokenDeadlineOperation(
                    generation: submissionGeneration,
                    waiter: waiter)
                invokeDeadlineAdmissionBeforeRegistrationHookForTesting(request.id)
                guard registerDeadlineAdmissionOperation(operation, for: request.id) else {
                    releaseAbandonedAdoption(prefixLookup.adoption)
                    return
                }

                engineQueue.async { [self] in
                    var nativeCommitHeld = false
                    func releaseNativeAdmissionCommit() {
                        if nativeCommitHeld {
                            nativeShutdownState?.endCommit()
                            nativeCommitHeld = false
                        }
                    }
                    func acquireNativeAdmissionCommit() -> Bool {
                        if let tracking = nativeShutdownState {
                            guard tracking.beginCommit() else { return false }
                            nativeCommitHeld = true
                        }
                        return true
                    }
                    guard acquireNativeAdmissionCommit() else { return }
                    defer { releaseNativeAdmissionCommit() }
                    func complete(
                        _ outcome: CBv2FirstTokenDeadlineEnqueueOutcome
                    ) {
                        completeDeadlineAdmission(
                            request.id,
                            operation: operation,
                            outcome: outcome)
                        // The waiter synchronously retires pendingSubmits
                        // before resuming its caller. Publish only afterward,
                        // so a committed scheduler row is never double-counted
                        // as both pending and waiting.
                        publishGauges()
                    }

                    switch beginDeadlineAdmission(operation, for: request.id) {
                    case .execute:
                        break
                    case .cancellationRequested:
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        complete(.cancelled)
                        return
                    case .failedExternally, .notCurrent:
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        complete(.capacityRejected)
                        return
                    }

                    // The operation is now owned by this closure, but no
                    // scheduler/prefix state exists yet. Cancellation in this
                    // exact window used to remove the stream and let a reused
                    // ID race the stale closure.
                    releaseNativeAdmissionCommit()
                    invokeDeadlineAdmissionInitialGuardHookForTesting(request.id)
                    var preparedMedia:
                        (
                            token: CBv2PreparedNativeMediaToken,
                            value: CBv2ResolvedMultimodal
                        )?
                    var mediaError: (any Error)?
                    if let input = request.multimodal {
                        do {
                            guard let token = input.nativeMediaToken else {
                                throw CBv2NativeShutdownError.unsupportedConsumer
                            }
                            preparedMedia = (
                                token, try validatedUnboundPreparedMedia(token, request: request)
                            )
                        } catch {
                            mediaError = error
                        }
                    }
                    guard acquireNativeAdmissionCommit() else { return }
                    if let interruption = deadlineAdmissionInterruption(
                        operation, for: request.id)
                    {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        complete(
                            interruption == .cancellationRequested
                                ? .cancelled : .capacityRejected)
                        return
                    }
                    if let mediaError {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        complete(.mediaRejected(mediaError))
                        return
                    }

                    prefixUsageByID[request.id] = CBv2PrefixUsage(
                        outcome: prefixLookup.outcome,
                        tier: nil,
                        matchedTokens: prefixLookup.matchedTokens,
                        prefillTokensSaved: 0,
                        strategy: nil,
                        replayTokens: 0,
                        boundarySplits: 0)

                    guard running, !draining else {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        stream(for: request.id)?.finish(
                            reason: .error("engine is shutting down"),
                            usage: takePrefixUsage(
                                requestID: request.id,
                                promptTokens: request.promptTokens.count,
                                completionTokens: 0))
                        complete(.capacityRejected)
                        return
                    }
                    if let interruption = deadlineAdmissionInterruption(
                        operation, for: request.id)
                    {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        prefixUsageByID.removeValue(forKey: request.id)
                        complete(
                            interruption == .cancellationRequested
                                ? .cancelled : .capacityRejected)
                        return
                    }

                    do {
                        let record = try scheduler.enqueue(request)
                        publishPromptRoom()
                        record.timing.prefixLookupNanos = prefixLookup.lookupNanos
                        record.timing.enqueueBacklogNanos =
                            record.enqueuedNanos &- min(record.enqueuedNanos, enqueueCalledNanos)
                        let residentMatch = canonicalResidentMatch(
                            residentPrefixProbe.flatMap {
                                residentPrefixBackend?.longestResidentPrefix(for: $0)
                            }, partition: record.canonicalPartition)
                        let residentPlan = residentMatch.flatMap {
                            residentReusePlan(for: $0, request: request)
                        }
                        let useResident =
                            residentPlan != nil
                            && (residentMatch?.matchedTokens ?? 0)
                                >= (prefixLookup.adoption?.matched ?? 0)
                        let previewPlan = useResident ? residentPlan : prefixLookup.adoption?.plan
                        let hasPrefixPreview = previewPlan != nil
                        let start = previewPlan?.replayStart ?? 0
                        func project() -> CBv2FirstTokenProjectedWork {
                            // Both forecasts preview the same cursor. Only adoption installs KV.
                            record.numComputedTokens = start
                            record.prefixReusePlan = previewPlan
                            defer {
                                record.numComputedTokens = 0
                                record.prefixReusePlan = nil
                            }
                            let projection = scheduler.firstTokenWorkProjection(
                                for: request.id,
                                inFlightAssignments: inFlight?.assignments ?? [],
                                inFlightAllowsChainedSuccessor:
                                    inFlight?.permitsChainedSuccessor ?? true,
                                unmaterializedPrefixAdoption: hasPrefixPreview,
                                mirrorsSpeculationDepth: admission.mirrorsSpeculationDepth)
                            return firstTokenProjectedWork(
                                projection, request: request, reusedPrefix: start > 0,
                                targetComputedTokens: start, admission: admission,
                                hasInFlightWork: inFlight != nil)
                        }
                        var projectedWork = project()
                        func reachable() -> Bool {
                            scheduler.selectDeadlinePrefill(
                                for: record, start: start, admission: admission,
                                clock: config.clock,
                                work: &projectedWork, reproject: project)
                        }
                        guard reachable() else {
                            releaseAbandonedAdoption(prefixLookup.adoption)
                            discardDeadlineRejectedRequest(request.id)
                            complete(.deadlineUnreachable(projectedWork))
                            return
                        }

                        if let interruption = deadlineAdmissionInterruption(
                            operation, for: request.id)
                        {
                            releaseAbandonedAdoption(prefixLookup.adoption)
                            discardDeadlineRejectedRequest(request.id)
                            complete(
                                interruption == .cancellationRequested
                                    ? .cancelled : .capacityRejected)
                            return
                        }

                        if !useResident,
                            prefixLookup.adoption?.completeCheckpoint?.usesPagedBacking == true,
                            prefixLookup.adoption?.completeCheckpoint?.hasNativeTracking == true
                        {
                            // The projection was accepted, but no target/head
                            // state is installed. Native preparation/fencing is
                            // outside the commit and includes no queue yield.
                            releaseNativeAdmissionCommit()
                            var prefixPreparationFailed = false
                            do {
                                try prepareNativePagedCompletePrefix(
                                    prefixLookup.adoption, request: request)
                            } catch { prefixPreparationFailed = true }
                            guard acquireNativeAdmissionCommit() else { return }
                            if let interruption = deadlineAdmissionInterruption(
                                operation, for: request.id)
                            {
                                releaseAbandonedAdoption(prefixLookup.adoption)
                                discardDeadlineRejectedRequest(request.id)
                                complete(
                                    interruption == .cancellationRequested
                                        ? .cancelled : .capacityRejected)
                                return
                            }
                            if prefixPreparationFailed {
                                releaseAbandonedAdoption(prefixLookup.adoption)
                                discardDeadlineRejectedRequest(request.id)
                                complete(.capacityRejected)
                                return
                            }
                            // Real preparation time consumed the ORIGINAL
                            // absolute deadline; never silently use nil/reset it.
                            guard reachable() else {
                                releaseAbandonedAdoption(prefixLookup.adoption)
                                discardDeadlineRejectedRequest(request.id)
                                complete(.deadlineUnreachable(projectedWork))
                                return
                            }
                        }

                        if let residentPrefixProbe {
                            residentPrefixCursorByID[request.id] = CBv2PagedPrefixCursor(
                                hasher: residentPrefixProbe.hasher,
                                chainHashes: residentPrefixProbe.chainHashes,
                                publishedBlockCount: 0,
                                mediaKey: residentPrefixProbe.mediaKey)
                        }
                        let adopted: Bool
                        if useResident, let residentMatch {
                            releaseAbandonedAdoption(prefixLookup.adoption)
                            switch applyResidentAdoption(residentMatch, requestID: request.id) {
                            case .adopted: adopted = true
                            case .refused: adopted = false
                            }
                        } else if let adoption = prefixLookup.adoption {
                            adopted = applyAdoption(adoption, requestID: request.id)
                        } else {
                            adopted = true
                        }
                        if !adopted {
                            // The deadline verdict was valid for the prefix
                            // metadata, but the backend could not realize it.
                            // Do not silently cold-prefill under a work bound
                            // that no longer describes this request.
                            discardDeadlineRejectedRequest(request.id)
                            stream(for: request.id)?.finish(
                                reason: .error("token_budget_exhausted: prefix adoption failed"),
                                usage: CBv2Usage(
                                    promptTokens: request.promptTokens.count,
                                    completionTokens: 0))
                            complete(.capacityRejected)
                            return
                        }

                        switch commitDeadlineAdmission(
                            operation, for: request.id,
                            preparedMedia: preparedMedia)
                        {
                        case .admitted:
                            let admittedAt = config.clock.now()
                            releaseNativeAdmissionCommit()
                            invokeDeadlineAdmissionCommittedHookForTesting(request.id)
                            guard acquireNativeAdmissionCommit() else {
                                // Commit already won. Transfer the genuine
                                // registered stream/retirement, never pretend a
                                // post-commit fault was cold capacity rejection.
                                waiter.resume(
                                    returning: .admitted(projectedWork, admittedAt: admittedAt))
                                return
                            }
                            armLease(for: request)
                            detokenizers[request.id] =
                                detokenizerFactory.makeDetokenizer(
                                    stopStrings: request.stopStrings,
                                    scope: request.stopStringScope)
                            waiter.resume(
                                returning: .admitted(
                                    projectedWork,
                                    admittedAt: admittedAt))
                            publishGauges()
                            // Its projection assumed an immediate start: never hold it.
                            let shouldStepDirectly =
                                idleWake && kickIdleEngineIfPending(allowPrepHold: false)
                            releaseNativeAdmissionCommit()
                            if shouldStepDirectly {
                                engineQueue.async { [weak self] in self?.engineStep() }
                            }
                        case .cancellationRequested:
                            discardDeadlineRejectedRequest(request.id)
                            complete(.cancelled)
                        case .failedExternally, .notCurrent:
                            discardDeadlineRejectedRequest(request.id)
                            complete(.capacityRejected)
                        }
                    } catch let error as CBv2SchedulerError {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        stream(for: request.id)?.finish(
                            reason: .error("scheduler rejected request: \(error)"),
                            usage: takePrefixUsage(
                                requestID: request.id,
                                promptTokens: request.promptTokens.count,
                                completionTokens: 0))
                        complete(.schedulerRejected(error))
                    } catch {
                        releaseAbandonedAdoption(prefixLookup.adoption)
                        stream(for: request.id)?.finish(
                            reason: .error("token_budget_exhausted: request queue full"),
                            usage: takePrefixUsage(
                                requestID: request.id,
                                promptTokens: request.promptTokens.count,
                                completionTokens: 0))
                        complete(.capacityRejected)
                    }
                }

                if Task.isCancelled {
                    requestCancel(
                        request.id,
                        streamGeneration: submissionGeneration)
                }
            }
        } onCancel: { [weak self] in
            self?.requestCancel(
                request.id,
                streamGeneration: submissionGeneration)
        }
    }

    func registeredStreamGeneration(
        for id: CBv2RequestID
    ) -> UInt64? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return streamGenerations[id]
    }

    /// Undo the limited state installed before a deadline verdict. This path
    /// runs before activation, so no lease, detokenizer, sampler state, or
    /// multimodal payload exists and the row cannot participate in `inFlight`.
    private func discardDeadlineRejectedRequest(_ id: CBv2RequestID) {
        _ = scheduler.finish(id: id, reason: .cancelled)
        capacity?.releaseAll(id: id)
        if let state = kvStates.removeValue(forKey: id) {
            if let early = earlyCheckpointPublications.removeValue(forKey: id) {
                early.attachDeferredState(state)
            } else {
                backend.release(state)
            }
        }
        releaseRecurrentState(recurrentStates.removeValue(forKey: id))
        prefixHitTokens.removeValue(forKey: id)
        prefixUsageByID.removeValue(forKey: id)
        residentPrefixCursorByID.removeValue(forKey: id)
        recurrentCheckpointGeometry.removeValue(forKey: id)
        discardHybridCheckpoints(id)
        mtp?.requestDidFinish(id)
    }

    // MARK: Prefix-cache adoption (engine thread)

    /// Adopt a prepared prefix hit into fresh KV state and fast-forward the
    /// scheduler record. Best-effort: any failure (capacity, backend) falls
    /// back to a full prefill — the request itself never fails here. Always
    /// balances the lookup pin.
    @discardableResult
    private func applyAdoption(
        _ adoption: CBv2PrefixAdoption,
        requestID: CBv2RequestID
    ) -> Bool {
        let adoptionStartedNanos = DispatchTime.now().uptimeNanoseconds
        var adoptedHybridTokens = 0
        defer {
            if let checkpoint = adoption.completeCheckpoint {
                checkpoint.close()
            } else if let pin = adoption.hybridPin {
                hybridPrefixCache?.endAdoption(pin: pin, tokensSaved: adoptedHybridTokens)
            } else {
                prefixCache?.endAdoption(
                    requestID: adoption.requestID, tokens: adoption.tokens,
                    matched: adoption.matched,
                    cacheSalt: adoption.cacheSalt)
            }
        }
        guard let rec = scheduler.record(for: requestID), kvStates[requestID] == nil else {
            markPrefixAdoptionFailed(requestID, outcome: .adoptionFailed)
            return false
        }
        // Once per adoption (not per step): the reserve + backend adoption
        // duration, success or fallback alike. A successful adoption IS the
        // row's KV allocation (`ensureKVState` finds it), stamped from the
        // same read — and raised to the admission instant by
        // `stampAdmission` at first launch, since adoption precedes the
        // first plan and the exported contract requires
        // `admitted <= kvAllocated`.
        defer {
            let adoptionEndedNanos = DispatchTime.now().uptimeNanoseconds
            rec.timing.prefixAdoptionNanos = max(
                1, adoptionEndedNanos &- adoptionStartedNanos)
            if kvStates[requestID] != nil {
                rec.stampKVAllocated(nowNanos: adoptionEndedNanos)
            }
        }
        let transfersDestinationStage = adoption.completeCheckpoint?.usesDestinationTransfer == true
        if !transfersDestinationStage, let capacity {
            do {
                // Frozen replay physically owns full K/V through M from the
                // instant adoption publishes, even though its logical cursor
                // starts at C. Reserving only C would understate residency.
                try capacity.reserve(
                    id: requestID,
                    additionalTokens: adoption.plan.capacityReservationTokens,
                    additionalBytes: adoption.plan.initialAdditionalCapacityBytes)
            } catch {
                markPrefixAdoptionFailed(requestID, outcome: .skippedCapacity)
                return false  // capacity tight — ordinary submit cold-prefills
            }
        }
        do {
            let maxLength = rec.request.promptTokens.count + max(rec.request.maxTokens, 1)
            let state: [CBv2SequenceKV?]
            if let checkpoint = adoption.completeCheckpoint {
                state = try adoptCompleteCheckpoint(checkpoint, requestID: requestID)
            } else {
                state = try backend.makeSequenceState(
                    adopting: adoption.prefix,
                    plan: adoption.plan,
                    layerKinds: layerKinds,
                    maxLength: maxLength)
            }
            if let checkpoint = adoption.recurrentCheckpoint {
                do {
                    try CBv2HybridQwen4State.restore(
                        checkpoint.qwen4, model: model, layerKinds: layerKinds, rows: state)
                    try adoptRecurrentCheckpoint(checkpoint, requestID: requestID)
                } catch {
                    backend.release(state)
                    throw error
                }
            }
            kvStates[requestID] = state
            rec.numComputedTokens = adoption.plan.replayStart
            rec.prefixReusePlan = adoption.plan
            prefixHitTokens[requestID] = adoption.plan.prefillTokensSaved
            prefixUsageByID[requestID]?.outcome = .hit
            prefixUsageByID[requestID]?.tier = adoption.hybridPin == nil ? .snapshot : .resident
            prefixUsageByID[requestID]?.prefillTokensSaved = adoption.plan.prefillTokensSaved
            prefixUsageByID[requestID]?.strategy = adoption.plan.strategy
            prefixUsageByID[requestID]?.replayTokens = adoption.plan.replayTokens
            if let pin = adoption.hybridPin, let checkpoint = adoption.recurrentCheckpoint {
                hybridPrefixCache?.inheritCheckpoint(
                    pin: pin, checkpoint: checkpoint, requestID: requestID)
                adoptedHybridTokens = adoption.plan.prefillTokensSaved
            }
            return true
        } catch {
            if !transfersDestinationStage {
                capacity?.unreserve(
                    id: requestID,
                    tokens: adoption.plan.capacityReservationTokens,
                    bytes: adoption.plan.initialAdditionalCapacityBytes)
            }
            let outcome: CBv2PrefixCacheOutcome
            if let kvError = error as? CBv2KVError, case .capacityExhausted = kvError {
                outcome = .skippedCapacity
            } else {
                outcome = .adoptionFailed
            }
            markPrefixAdoptionFailed(requestID, outcome: outcome)
            return false
        }
    }

    func markPrefixAdoptionFailed(
        _ requestID: CBv2RequestID, outcome: CBv2PrefixCacheOutcome
    ) {
        prefixHitTokens.removeValue(forKey: requestID)
        prefixUsageByID[requestID]?.outcome = outcome
        prefixUsageByID[requestID]?.tier = nil
        prefixUsageByID[requestID]?.prefillTokensSaved = 0
        prefixUsageByID[requestID]?.strategy = nil
        prefixUsageByID[requestID]?.replayTokens = 0
        prefixUsageByID[requestID]?.boundarySplits = 0
    }

    /// Preemption discards adopted KV and forces a full recompute. Preserve
    /// genuine miss/policy outcomes; only an actual hit loses its credit.
    private func invalidateAdoptedPrefix(_ requestID: CBv2RequestID) {
        recurrentCheckpointGeometry.removeValue(forKey: requestID)
        discardHybridCheckpoints(requestID)
        guard prefixUsageByID[requestID]?.outcome == .hit else { return }
        markPrefixAdoptionFailed(requestID, outcome: .adoptionFailed)
    }

    /// Cancellation/preemption copies share the existing bounded drain
    /// barrier with publication. A final drop is queued after that request's
    /// rolling retirements, so shutdown cannot release its slot grant early.
    func discardHybridCheckpoints(_ id: CBv2RequestID) {
        if let capture = completeCheckpointCapture {
            if nativeCompletePrefixContract != nil {
                guard capture.hasCheckpoints(requestID: id) else { return }
                do {
                    let work = try makeNativeCompletePrefixWork(
                        purpose: .discard,
                        requestID: id)
                    pendingDonationReleaseCount += 1
                    let queued = capture.drop(requestID: id, nativeWork: work) { [self] in
                        engineQueue.async { [self] in
                            guard nativeShutdownState?.mayExecute == true else { return }
                            pendingDonationReleaseCount -= 1
                            publishGauges()
                            completeDrainIfReady()
                        }
                    }
                    if !queued {
                        pendingDonationReleaseCount -= 1
                        work.finishAfterDroppingConsumers()
                    }
                } catch { failNativeCompletion(.nativeWorkFailed) }
                return  // Hybrid/resident caches are excluded by this profile.
            }
            pendingDonationReleaseCount += 1
            let queued = capture.drop(requestID: id) { [self] in
                engineQueue.async { [self] in
                    pendingDonationReleaseCount -= 1
                    publishGauges()
                    completeDrainIfReady()
                }
            }
            if !queued { pendingDonationReleaseCount -= 1 }
        }
        dropHybridStagedCheckpoints(id)
    }

    private func dropHybridStagedCheckpoints(_ id: CBv2RequestID) {
        guard let cache = hybridPrefixCache else { return }
        pendingDonationReleaseCount += 1
        let queued = cache.dropStaged(requestID: id) { [self] in
            engineQueue.async { [self] in
                pendingDonationReleaseCount -= 1
                publishGauges()
                completeDrainIfReady()
            }
        }
        if !queued { pendingDonationReleaseCount -= 1 }
    }

    /// Balance a lookup pin for an adoption that never reached
    /// `applyAdoption` (shutdown, queue-full rejection).
    private func releaseAbandonedAdoption(_ adoption: CBv2PrefixAdoption?) {
        guard let adoption else { return }
        if let checkpoint = adoption.completeCheckpoint {
            checkpoint.close()
            return
        }
        if let pin = adoption.hybridPin {
            hybridPrefixCache?.endAdoption(pin: pin)
            return
        }
        prefixCache?.endAdoption(
            requestID: adoption.requestID, tokens: adoption.tokens, matched: adoption.matched,
            cacheSalt: adoption.cacheSalt)
    }

    // MARK: Cancellation & backpressure (any thread)

    /// O(1): marks the request; the row is dropped at the next step boundary.
    /// A pending deadline admission is different: cancellation records an
    /// explicit state transition, but the engine queue retains stream
    /// generation ownership until it acknowledges and cleans that operation.
    func requestCancel(
        _ id: CBv2RequestID,
        streamGeneration expectedGeneration: UInt64? = nil
    ) {
        stateLock.lock()
        guard streams[id] != nil, let currentGeneration = streamGenerations[id] else {
            stateLock.unlock()
            return
        }
        guard expectedGeneration == nil || expectedGeneration == currentGeneration else {
            stateLock.unlock()
            return
        }
        pendingCancels[id] = currentGeneration
        if let operation = deadlineAdmissionOperations[id],
            operation.generation == currentGeneration
        {
            switch operation.phase {
            case .queued, .executing:
                operation.phase = .cancellationRequested
            case .cancellationRequested, .failedExternally, .completed:
                break
            }
        }
        stateLock.unlock()
    }

    func setPaused(_ id: CBv2RequestID, _ paused: Bool) {
        engineQueue.async { [self] in
            if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return } }
            defer { nativeShutdownState?.endCommit() }
            let now = config.clock.now()
            if paused {
                scheduler.pause(id)
                scheduler.record(for: id)?.recordPaused(now: now)
                // A paused row must not keep its last step's whole recurrent
                // batch alive while the other lanes move on.
                recurrentStates[id]?.setPaused(true)
                // Arm the backpressure lease and suspend the progress lease:
                // a request blocked on a slow consumer is not an engine stall.
                if var lease = leasesByID[id] {
                    lease.markPaused(now: now)
                    leasesByID[id] = lease
                }
            } else {
                scheduler.resume(id)
                scheduler.record(for: id)?.recordResumed(now: now)
                recurrentStates[id]?.setPaused(scheduler.record(for: id)?.isPaused ?? false)
                // Clear the backpressure lease and grant a fresh progress
                // window — the paused interval was not the engine's fault.
                if var lease = leasesByID[id] {
                    lease.markResumed(now: now)
                    leasesByID[id] = lease
                }
            }
        }
    }

    // MARK: The step loop

    private func engineStep() {
        if let scope = capturedStepTaskLocalScope {
            scope { self.engineStepBody() }
        } else {
            engineStepBody()
        }
    }

    private func engineStepBody() {
        defer {
            flushDeferredRecurrentCommits()
            releaseHeldRecurrentArrays()
        }
        guard running else { return }
        guard nativeShutdownState?.mayExecute != false else { return }
        nativeShutdownState?.captureStreams()
        if idleAllocatorCacheTrimNanos > 0, draining || inFlight != nil || scheduler.hasWork {
            noteIdleAllocatorCacheTrimBusy(nowNanos: DispatchTime.now().uptimeNanoseconds)
        }
        if let suspendedAt = suspendStepExecutionAtCountForTesting,
            stepCount >= suspendedAt
        {
            scheduleIdleRecheck()
            return
        }
        let profileStepStart = engineProfiler.beginProfile(.engineStep)
        engineProfiler.noteProfileEvent(.tick)
        let stepStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        markStepStarted()
        // The step's host work joins the engine work interval (scheduling only).
        let joined = workInterval?.enterStep() == true
        defer { if joined { workInterval?.exitStep() } }
        // Instruments-only step interval: both ends gated on `isEnabled`, so
        // an unattached process pays one static bool read per step.
        let signposter = Self.signposter
        let signpostState = signposter.isEnabled ? signposter.beginInterval("step") : nil
        defer {
            if let signpostState { signposter.endInterval("step", signpostState) }
            markStepEnded()
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.step.wall", seconds: lmWallTimeNow() - stepStart)
            }
            engineProfiler.endProfile(.engineStep, startedAt: profileStepStart)
        }

        // One monotonic clock read per step, reused for lease expiry, admission
        // stamping, and the finalize-time progress refresh — so lease gaps are
        // exactly one step apart (never widened by extra clock reads).
        let stepNow = config.clock.now()
        boundaryClockNanos = 0  // see `boundaryFinishNanos`
        var nativeCommitHeld = false
        func releaseNativeCommit() {
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
        }
        func acquireNativeCommit() -> Bool {
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return false }
                nativeCommitHeld = true
            }
            return true
        }
        guard acquireNativeCommit() else { return }
        defer {
            flushPendingMTPPostFinalizeOnStepExit(nativeCommitHeld: nativeCommitHeld)
            releaseNativeCommit()
        }
        processCancellations(now: stepNow)
        processLeaseExpiry(now: stepNow)
        for id in scheduler.updateShortAnswersFirst(now: stepNow) {
            // As for a slow reader (`setPaused`): a waiting row must not keep its
            // last step's whole recurrent batch alive.
            recurrentStates[id]?.setPaused(scheduler.record(for: id)?.isPaused ?? false)
        }
        pruneStalePrefillSlices()
        // Process memory pressure reclaims retained free KV segments.
        (backend as? PagedKVBackend)?.pool.releaseRetainedSegmentsIfRequested()
        // A lone row's refused step scratch asked for an issued GLM pool's free
        // segments before its retry (`deferStepAfterScratchRefusal`). While other
        // native work keeps the pool busy the request stands and the row waits.
        if nativeSegmentReleaseRequested {
            releaseNativeCommit()
            if releaseIssuedNativeFreeSegments(requiringIdle: false) {
                nativeSegmentReleaseRequested = false
                nativeSegmentReleaseRanFor.formUnion(nativeSegmentReleaseWaiters.keys)
                nativeSegmentReleaseWaiters.removeAll()
            }
            guard acquireNativeCommit() else { return }
        }

        // Chained decode fast path: build step N+1 on step N's lazy tokens.
        // MTP guards: an MTP round step is never a chain base (its finalize
        // confirms 1+k samples per row — the chained machinery assumes
        // exactly one), and the chain must BREAK whenever the MTP driver
        // wants the next step (seed or round) for any candidate row —
        // chained launches capture hidden only for ordinary-decode history
        // rows (`mtpOrdinaryHistoryRows`), so seeding could otherwise never
        // start.
        if let previous = inFlight, pendingPrefillSlices.isEmpty,
            // A private historical read never becomes a serving write-fence
            // dependency. Finish its exact step before a successor can write.
            previous.permitsChainedSuccessor,
            // A mixed step that ran a layer slice has a partial recurrent
            // generation (merged only at commit); finalize it before any
            // successor binds or reuses its cache state.
            !previous.mixedPrefillSliceRan,
            // Quantized rows retain the confirmed native recent band until
            // this step completes. A successor may not read that generation
            // while finalization replaces it with the compact 128-token band.
            (backend as? PagedKVBackend)?.supportsOrdinaryDecodeChaining != false,
            previous.sampledTokens != nil,
            let ids = scheduler.chainCandidateIDs(),
            ids == previous.sampledRows,
            ids.allSatisfy({ kvStates[$0] != nil }),
            // Thought counts require the preceding token to be confirmed first.
            ids.allSatisfy({ scheduler.record(for: $0)?.request.reasoningBudget == nil }),
            // Constraint state advances from the host-confirmed token. A
            // constrained row chains only when both its constraint and the
            // sampler opt in: N+1 is then masked speculatively and redrawn
            // after N's finalization if N's token changed the mask. Never on
            // a native-tracked engine, whose launches go through the native
            // work protocol that the redraw does not.
            ids.allSatisfy({ id in
                guard let constraint = scheduler.record(for: id)?.request.tokenConstraint
                else { return true }
                return constraint.allowsChainedDecode && sampler.supportsConstrainedChainedDecode
                    && nativeShutdownState == nil
            }),
            !mtpWantsStep(ids: ids),
            capacity?.hasHeadroom(
                additionalTokens: ids.reduce(0) { total, id in
                    guard let rec = scheduler.record(for: id) else { return total + 1 }
                    return total
                        + rec.capacityTokensForChunk(start: rec.numComputedTokens, count: 1)
                }) ?? true
        {
            let profilePlanStart = engineProfiler.beginProfile(.plan)
            beginMTPPlan()
            let plan = planGivingRoom()
            engineProfiler.endProfile(.plan, startedAt: profilePlanStart)
            if isPureDecodePlan(plan, matching: ids) {
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.boundary", seconds: lmWallTimeNow() - stepStart)
                }
                let measurement = mtpMeasurement(for: plan)
                let boundary = (backend as? PagedKVBackend).map {
                    CBv2PagedWriteBoundary(pool: $0.pool)
                }
                let launched: CBv2InFlightStep?
                let nativeMark = nativeShutdownState?.rootMark
                releaseNativeCommit()  // graph submission/readback never holds the outcome lock
                let profileChainStart = engineProfiler.beginProfile(.launchChained)
                engineProfiler.noteProfileEvent(.launchChained)
                do {
                    launched = try withDecodeCommandBuffers(plan) {
                        try launchChainedDecode(plan, feeding: previous.sampledTokens!)
                    }
                    engineProfiler.endProfile(.launchChained, startedAt: profileChainStart)
                } catch is CBv2StepScratchRefusal {
                    engineProfiler.noteProfileEvent(.launchFailed)
                    // Refused before anything was built, beside a valid step
                    // still in flight: fall through to the plan-mismatch
                    // rollback and re-plan after that step's finalization.
                    launched = nil
                } catch {
                    engineProfiler.noteProfileEvent(.launchFailed)
                    handlePagedWriteFailure(
                        error, plan: plan, boundary: boundary, now: stepNow,
                        nativeRootMark: nativeMark)
                    guard acquireNativeCommit() else { return }
                    publishGauges()
                    scheduleNextStep()
                    return
                }
                if let next = launched {
                    if let handle = retainNativeWork([], owners: [next]) {
                        next.nativeRootIDs.append(handle)
                    }
                    guard acquireNativeCommit() else { return }
                    attachMTPMeasurement(measurement, to: next, chained: true)
                    if var previousMeasurement = previous.mtpMeasurement {
                        // The previous step's finalize-to-launch interval now
                        // includes construction of this successor. It is no
                        // longer an isolated depth-zero cost sample either.
                        previousMeasurement.chained = true
                        previous.mtpMeasurement = previousMeasurement
                    }
                    inFlight = next
                    noteProfilePlan(plan)
                    chainedStepCount += 1
                    stepCount += 1
                    releaseNativeCommit()
                    finalize(previous, now: stepNow)
                    if inFlight === next {
                        redrawInvalidatedConstrainedSuccessor(next)
                    }
                    guard acquireNativeCommit() else { return }
                    publishGauges()
                    scheduleNextStep()
                    return
                }
                guard acquireNativeCommit() else { return }
            }
            // Defensive: chainCandidateIDs and plan() disagree (only
            // possible when the capacity oracle's `hasHeadroom` was
            // optimistic and `reserve` preempted mid-plan), or the chained
            // launch's scratch was refused before it built anything. Roll the
            // optimistic advance back and fall through to the general path.
            // Preemptions are NOT rolled back (the scheduler already
            // requeued the victims), so their KV must be released here —
            // fenced behind the still-in-flight step that references it.
            // The victims are NOT added to `discard`: their in-flight
            // sample must be recorded at finalization (preemption keeps
            // generated tokens, and an unconfirmed `pendingSamples` would
            // block their re-admission forever).
            scheduler.rollback(plan)
            // Lease rewind is DEFERRED past the finalize below: the victims'
            // in-flight sample is confirmed there (refreshProgressLeases would
            // see generated > watermark and flip the lease back to .decode,
            // undoing an earlier markPreempted — PR#82 review). The general
            // path already has the correct order because it finalizes before
            // planning; this defers the rollback path to match.
            leasePreemptionsPendingFinalize.append(contentsOf: plan.preemptions)
            for id in plan.preemptions {
                preemptionCount += 1
                engineProfiler.noteProfileEvent(.preemption)
                // A preempted request recomputes from scratch — any adopted
                // prefix credit no longer describes work that was skipped.
                invalidateAdoptedPrefix(id)
                mtp?.invalidateCarry(id)
                guard let state = kvStates.removeValue(forKey: id) else { continue }
                if previous.participants.contains(id) {
                    let detachedEarly = earlyCheckpointPublications.removeValue(forKey: id)
                    previous.deferredReleases.append(
                        (
                            id: id, state: state, rollbackOne: false, donation: nil,
                            recurrent: recurrentStates.removeValue(forKey: id),
                            hybridPublication: nil,
                            earlyRetiredReservation: nil,
                            detachedEarlyPublication: detachedEarly,
                            ownership: nil, terminalDelivery: nil,
                            terminalPrecedesPublication: false
                        ))
                } else {
                    if let early = earlyCheckpointPublications.removeValue(forKey: id) {
                        early.attachDeferredState(state)
                    } else {
                        backend.release(state)
                    }
                    releaseRecurrentState(recurrentStates.removeValue(forKey: id))
                }
            }
        }

        // Chain broken (or nothing chained): finalize before re-planning so
        // the plan sees confirmed tokens and post-stop membership.
        if let previous = inFlight {
            inFlight = nil
            releaseNativeCommit()
            finalize(previous, now: stepNow)
            guard acquireNativeCommit() else { return }
        }
        // Apply the rollback path's deferred lease rewinds now that the
        // victims' in-flight samples are confirmed: markPreempted must be the
        // LAST lease transition of the preemption instant so the fresh
        // prefill window and zeroed watermark survive into the re-prefill.
        if !leasePreemptionsPendingFinalize.isEmpty {
            flushPendingMTPPostFinalize()
            for id in leasePreemptionsPendingFinalize {
                resetResidentPrefixPublication(id)
                if var lease = leasesByID[id] {
                    lease.markPreempted(now: stepNow)
                    leasesByID[id] = lease
                }
            }
            leasePreemptionsPendingFinalize.removeAll(keepingCapacity: true)
        }

        publishPromptRoom()
        guard scheduler.hasWork else {
            CBv2WayCounts.logWhenIdle()
            flushPendingMTPPostFinalize()
            // Idle: no future step will rebind the eager caches, so drop
            // their row bindings now — otherwise the last batch's (retired)
            // rows stay strongly retained by the provider until some future
            // rebind, pinning dead KV on an idle engine (PR#62 review).
            // No-op after the first call while idle.
            (cacheProvider as? CBv2CompositionInvalidating)?.releaseBoundRows()
            // Retained free KV segments return to the allocator once idle.
            let pagedPool = (backend as? PagedKVBackend)?.pool
            let retainedBefore =
                idleAllocatorCacheTrimNanos > 0
                ? (pagedPool?.retainedSegmentBytes ?? 0)
                    + (pagedPool?.retainedCachedPrefixSegmentBytes ?? 0) : 0
            pagedPool?.releaseRetainedSegmentsIfIdle()
            if idleAllocatorCacheTrimNanos > 0 {
                let now = DispatchTime.now().uptimeNanoseconds
                let retainedAfter =
                    (pagedPool?.retainedSegmentBytes ?? 0)
                    + (pagedPool?.retainedCachedPrefixSegmentBytes ?? 0)
                if retainedAfter < retainedBefore {
                    CBv2IdleAllocatorCacheTrimCoordinator.shared.resetIdleSpan(nowNanos: now)
                }
                idleAllocatorCacheTrimIfDue(
                    draining: draining, hasInFlight: inFlight != nil, nowNanos: now)
            }
            if idleHeartbeatNanos > 0 { idleResidencyHeartbeatIfDue() }
            // An issued GLM pool keeps every segment it ever committed; return
            // the free ones once the engine has idled `nativeSegmentReleaseIdleNanos`.
            if !draining, nativeIdleSegmentReleaseDue() {
                releaseNativeCommit()
                _ = releaseIssuedNativeFreeSegments(requiringIdle: true)
                guard acquireNativeCommit() else { return }
            }
            publishGauges()
            if draining {
                releaseNativeCommit()
                completeDrainIfReady()
                if !running { return }
                guard acquireNativeCommit() else { return }
            }
            scheduleIdleRecheck()
            return
        }
        nativeIdleSinceNanos = nil
        nativeNextIdleReleaseNanos = 0

        let profilePlanStart = engineProfiler.beginProfile(.plan)
        let planStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        CBv2StepProfiler.time("v2.plan.mtp") { beginMTPPlan() }
        // Snapshot the waiting set BEFORE plan() so re-admissions (rows this
        // plan moves waiting→running) are distinguishable from continuing
        // running rows in markAdmitted below.
        let waitingBeforePlan =
            scheduler.waiting.isEmpty ? Set<CBv2RequestID>() : Set(scheduler.waiting.map(\.id))
        var plan = planGivingRoom()
        // A prompt's last two pieces in one step, where its model reads them so
        // and the step takes the MTP prompt path.
        if let mtp, mtp.tracksPersistentHistory,
            let pieces = mtp.model as? any CBv2PromptPiecesSteppableModel,
            pieces.readsPromptPiecesTogether, pendingPrefillSlices.isEmpty
        {
            var reach = pieces.promptPiecesReach
            reach.images = reach.images && planReadsImagePrompt(plan)
            if reach.images || mtpRoundNeeded(plan) {
                scheduler.joinLastPromptPiece(&plan, reach: reach)
            }
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record("v2.plan", seconds: lmWallTimeNow() - planStart)
        }
        engineProfiler.endProfile(.plan, startedAt: profilePlanStart)
        if !plan.preemptions.isEmpty { applyPlannedPreemptions(plan.preemptions, now: stepNow) }
        guard
            !plan.assignments.isEmpty
                || pendingPrefillSlices.contains(where: { id, pending in
                    guard let rec = scheduler.record(for: id) else { return false }
                    return pending.owns(rec) && !rec.isPaused && !rec.cancelRequested
                        && scheduler.layerSlicedPrefillPending.contains(id)
                })
        else {
            engineProfiler.noteProfileEvent(.planEmpty)
            flushPendingMTPPostFinalize()
            publishGauges()
            scheduleIdleRecheck()
            return
        }
        // First engine work for any newly-admitted row ends its admission lease
        // permanently and arms the prefill progress lease; a RE-admitted row
        // gets a fresh progress window (its demotion-time window may have
        // expired during the stall-exempt queue wait). Idempotent for
        // continuing rows (a preempted requeue never re-arms admission).
        markAdmitted(plan, now: stepNow, readmittedFrom: waitingBeforePlan)
        // MTP round steps (1+k verify assignments and/or seed decodes)
        // branch BEFORE executeMixed — its rec.tokens slicing and samples
        // predicate are structurally wrong for speculative tokens.
        let measurement = mtpMeasurement(for: plan)
        let boundary = (backend as? PagedKVBackend).map { CBv2PagedWriteBoundary(pool: $0.pool) }
        let nativeMark = nativeShutdownState?.rootMark
        // Each assignment's optimistic frontier, so a deferral undoes only what
        // execution has not already rolled back (MTP demotions).
        let plannedEnds = plan.assignments.map { scheduler.record(for: $0.id)?.numComputedTokens }
        releaseNativeCommit()
        do {
            let speculative =
                mtpRoundNeeded(plan) || plan.firstPromptPieceTokens != nil
                || (mtp?.tracksPersistentHistory == true
                    && pendingPrefillSlices.values.contains { $0.forMTPHistory })
            let profileLaunchStart = engineProfiler.beginProfile(
                speculative ? .launchMTP : .launchGeneral)
            engineProfiler.noteProfileEvent(speculative ? .launchMTP : .launchGeneral)
            let launched = try withDecodeCommandBuffers(plan, speculative: speculative) {
                try withLayerSubmission(promptWork: planCarriesPromptWork(plan)) {
                    try (speculative ? executeMTPRound(plan) : executeMixed(plan))
                }
            }
            engineProfiler.endProfile(
                speculative ? .launchMTP : .launchGeneral, startedAt: profileLaunchStart)
            if let launched, let handle = retainNativeWork([], owners: [launched]) {
                launched.nativeRootIDs.append(handle)
            }
            if !plan.promptFinishUndo.isEmpty, CBv2MTPActivationWindow.enabled, let launched {
                launched.promptSkewReceipt = plan.promptFinishReceipt(
                    plannedEnds: plannedEnds, participants: launched.participants,
                    computedRanges: launched.computedRanges, sampled: !launched.sampledRows.isEmpty)
            }
            guard acquireNativeCommit() else { return }
            if launched == nil, !plan.promptFinishUndo.isEmpty {
                // Allocation cleanup already settled the movers. Refund only the hold.
                scheduler.restorePromptFinishState(plan)
            }
            inFlight = launched
        } catch let refusal as CBv2StepScratchRefusal {
            engineProfiler.noteProfileEvent(.launchFailed)
            flushPendingMTPPostFinalize()
            if !deferStepAfterScratchRefusal(
                refusal, plan: plan, plannedEnds: plannedEnds,
                admittedFrom: waitingBeforePlan, now: stepNow, nativeRootMark: nativeMark)
            {
                handlePagedWriteFailure(
                    refusal.underlying, plan: plan, boundary: boundary, now: stepNow,
                    nativeRootMark: nativeMark)
            }
            guard acquireNativeCommit() else { return }
        } catch {
            engineProfiler.noteProfileEvent(.launchFailed)
            flushPendingMTPPostFinalize()
            handlePagedWriteFailure(
                error, plan: plan, boundary: boundary, now: stepNow, nativeRootMark: nativeMark)
            guard acquireNativeCommit() else { return }
        }
        if inFlight != nil { noteProfilePlan(plan) }
        flushPendingMTPPostFinalize()
        attachMTPMeasurement(measurement, to: inFlight, chained: false)
        stepCount += 1
        publishGauges()
        if nativeSegmentReleaseBackoff {
            // A lone row waits for an issued GLM pool's release: retry shortly.
            nativeSegmentReleaseBackoff = false
            engineQueue.asyncAfter(deadline: .now() + .milliseconds(5)) { [weak self] in
                self?.engineStep()
            }
        } else {
            scheduleNextStep()
        }
    }

    private func scheduleNextStep() {
        engineQueue.async { [weak self] in self?.engineStep() }
    }

    /// Tells other engines whether a prompt here waits for its first token and
    /// whether there are requests at all: after each finalize, when the loop
    /// finds no work, and when a request joins the queue.
    private func publishPromptRoom() {
        if config.promptRoom == .asks {
            CBv2PromptRoom.shared.publish(scheduler.newestPromptArrival, of: ObjectIdentifier(self))
        }
        if config.announcesRequests {
            CBv2PromptRoom.shared.publish(
                hasRequests: scheduler.hasWork, of: ObjectIdentifier(self))
        }
    }

    /// `scheduler.plan()`, without prompt work while another engine's prompt
    /// asks for room. A plan left empty is looked at again by the idle recheck.
    private func planGivingRoom() -> CBv2StepPlan {
        guard case .gives(let nanos) = config.promptRoom, nanos > 0 else { return scheduler.plan() }
        let now = DispatchTime.now().uptimeNanoseconds
        let (plan, began) = scheduler.plan(
            givingRoom: CBv2PromptRoom.shared.asks(
                until: nanos, now: now, besides: ObjectIdentifier(self)),
            limit: 2 &* nanos, now: now)
        if began > 0 { CBv2WayCounts.took(.promptRoom, began) }
        return plan
    }

    private func scheduleIdleRecheck() {
        if idleWake { return scheduleWakeableIdleRecheck() }
        engineQueue.asyncAfter(deadline: .now() + config.idleRecheckInterval) { [weak self] in
            self?.engineStep()
        }
    }

    /// Model protocols remain nonthrowing. A paged cache records a typed fault
    /// and returns shape-preserving placeholders so later model layers unwind
    /// normally; this boundary refuses those graphs before sampling/evaluation.
    func checkedModelForward<Result>(phase: CBv2ForwardPhase = .decode, _ body: () -> Result) throws
        -> Result
    {
        try requireNativeWork()
        nativeShutdownState?.captureStreams()
        if CBv2StepProfiler.enabled && !reportedFirstCheckedForwardStream {
            reportedFirstCheckedForwardStream = true
            let stream = StreamOrDevice.default
            var device = mlx_device_new()
            defer { mlx_device_free(device) }
            var kind = MLX_CPU
            let streamResult = mlx_stream_get_device(&device, stream.ctx)
            let deviceResult = streamResult == 0 ? mlx_device_get_type(&kind, device) : -1
            let deviceName =
                streamResult == 0 && deviceResult == 0
                ? (kind == MLX_GPU ? "gpu" : kind == MLX_CPU ? "cpu" : "other") : "unknown"
            let engineID = nativeShutdownState?.engineID.uuidString ?? "untracked"
            let line =
                "CBV2_STEP_PROFILE first_checked_forward engine=\(engineID)"
                + " phase=\(phase) stream=\(stream) device=\(deviceName)"
                + " stream_status=\(streamResult) device_status=\(deviceResult)\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
        let validation = (backend as? PagedKVBackend)?.pool.writeValidation
        try validation?.check()
        let rangeContext: MiMoV26NAXKeyRangeContext?
        if phase == .prefill, let budget = blockBatchBudget,
            let admission = capacity as? AdmissionV2, let tracking = nativeShutdownState
        {
            rangeContext = .init(budget: budget, admission: admission, tracking: tracking) {
                [self] in
                try makeMiMoKeyRangeWork()
            }
        } else {
            rangeContext = nil
        }
        let denseBudget =
            phase == .mtpVerification
                && nativeShutdownState?.mayExecute == true
                && rectangularDenseBudget?.engineID == nativeShutdownState?.engineID
            ? rectangularDenseBudget : nil
        let value = MiMoV26RectangularDenseAdmission.withBudget(denseBudget) {
            MiMoV26BlockBatchAttention.withBudget(phase == .prefill ? blockBatchBudget : nil) {
                MiMoV26NAXKeyRangeNative.withContext(rangeContext) {
                    withPrefillRowInvariance(phase: phase) {
                        CBv2ForwardShapeObservation.dispatch(
                            step: buildingForwardShapes, phase: phase, body)
                    }
                }
            }
        }
        try rangeContext?.close()
        try validation?.check()
        return value
    }

    /// Called before start(), after the exact ticket was consumed. Its private
    /// lifetime loan prevents ARC disposal from masquerading as pool retirement.
    func configureNativePaged(binding: CBv2NativePagedModelBinding, retaining engine: AnyObject) {
        do {
            guard let tracking = nativeShutdownState, tracking.supported,
                nativePagedBinding == nil,
                (backend as? PagedKVBackend)?.nativeModelBinding === binding
            else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
            try binding.installRuntime(
                tracking, retaining: engine, queue: engineQueue,
                onFailure: { [weak self] in self?.forceFinishStreamsOnShutdownTimeout() },
                onRetirement: { [weak self] in
                    self?.engineQueue.async { [weak self] in
                        self?.acknowledgeNativeRetirements()
                        self?.completeDrainIfReady()
                    }
                },
                onWorkCreated: { [weak self] requests in
                    guard let self else { return }
                    for id in requests { pendingNativePagedByRequest[id, default: 0] += 1 }
                },
                onWorkRetired: { [weak self] requests in
                    guard let self, nativeShutdownState?.mayExecute == true else { return }
                    for id in requests {
                        guard let count = pendingNativePagedByRequest[id], count > 0 else {
                            preconditionFailure("native paged work retirement underflow")
                        }
                        if count == 1 {
                            pendingNativePagedByRequest.removeValue(forKey: id)
                        } else {
                            pendingNativePagedByRequest[id] = count - 1
                        }
                    }
                })
            nativePagedBinding = binding
        } catch { failNativeCompletion(.unsupportedExecutionContract) }
    }

    private func makeMiMoKeyRangeWork() throws -> MiMoV26NAXKeyRangeWork {
        guard let tracking = nativeShutdownState, let budget = blockBatchBudget,
            budget.engineID == tracking.engineID,
            (capacity as? AdmissionV2)?.hasProcessMemoryOwner == true
        else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try tracking.requireWork()
        let work = try MiMoV26NAXKeyRangeWork(
            tracking: tracking, queue: engineQueue,
            didRetire: { [weak self] work in self?.didRetireMiMoKeyRangeWork(work) },
            failure: { [weak self] in self?.forceFinishStreamsOnShutdownTimeout() })
        tracking.captureStreams()
        let id = tracking.retain(owners: [work])
        work.bindRoot(id)
        buildingMiMoKeyRangeWork[id] = work
        mimoKeyRangeWorkCreatedForTesting?(work)
        return work
    }

    private func takeMiMoKeyRangeWork(rootIDs: [UInt64], requests: Set<CBv2RequestID>)
        -> [MiMoV26NAXKeyRangeWork]
    {
        var result: [MiMoV26NAXKeyRangeWork] = []
        for id in rootIDs {
            guard let work = buildingMiMoKeyRangeWork.removeValue(forKey: id) else { continue }
            work.bindRequests(requests)
            for request in requests { pendingMiMoKeyRangeByRequest[request, default: 0] += 1 }
            result.append(work)
        }
        return result
    }

    private func didRetireMiMoKeyRangeWork(_ work: MiMoV26NAXKeyRangeWork) {
        // The actual selected-stream completion, alias detach and explicit
        // scratch release precede this same-engine-queue callback.
        guard nativeShutdownState?.mayExecute == true, work.released else { return }
        for id in work.requestIDs {
            guard let count = pendingMiMoKeyRangeByRequest[id] else { continue }
            if count == 1 {
                pendingMiMoKeyRangeByRequest.removeValue(forKey: id)
            } else {
                pendingMiMoKeyRangeByRequest[id] = count - 1
            }
        }
        acknowledgeNativeRetirements()
        completeDrainIfReady()
    }

    /// The idle step that has waited `nativeSegmentReleaseIdleNanos` since the
    /// engine went idle while the issued GLM pool still holds backing. The idle
    /// loop rechecks every millisecond; attempts are at least a second apart.
    private func nativeIdleSegmentReleaseDue() -> Bool {
        guard nativeSegmentReleaseIdleNanos >= 0, nativePagedBinding?.isGLM5Next == true else {
            return false
        }
        let now = DispatchTime.now().uptimeNanoseconds
        let since = nativeIdleSinceNanos ?? now
        nativeIdleSinceNanos = since
        guard now &- since >= UInt64(nativeSegmentReleaseIdleNanos),
            now >= nativeNextIdleReleaseNanos,
            ((backend as? PagedKVBackend)?.pool.bytesMaterialized ?? 0) > 0
        else { return false }
        nativeNextIdleReleaseNanos = now &+ 1_000_000_000
        return true
    }

    /// Returns an issued GLM pool's free segments between steps (caller has
    /// released the native commit). Skips, changing nothing, while a step, an
    /// import or export, a retirement or any other native work is still live.
    /// Returns whether it ran (true also when nothing was free).
    private func releaseIssuedNativeFreeSegments(requiringIdle: Bool) -> Bool {
        if requiringIdle {
            guard !scheduler.hasWork, !gauges.hasPendingSubmissions else { return false }
        }
        guard inFlight == nil, pendingDonationReleaseCount == 0, nativePrefixRetiredRows.isEmpty,
            nativePrefixReservations.isEmpty, nativePendingRetirements.isEmpty,
            pendingNativePagedByRequest.isEmpty,
            buildingMiMoKeyRangeWork.isEmpty, pendingMiMoKeyRangeByRequest.isEmpty,
            nativeShutdownState?.mayExecute == true,
            let pool = (backend as? PagedKVBackend)?.pool
        else { return false }
        do {
            guard let released = try pool.releaseIssuedNativeFreeSegments() else { return false }
            if released > 0 {
                nativeSegmentReleaseCount += 1
                nativeSegmentReleasedBytes += released
            }
            return true
        } catch {
            // A failed drain already failed the native runtime; nothing here
            // changed pool metadata before it. The waiting rows fail with it.
            return true
        }
    }

    /// A lone row whose step scratch was refused while the issued GLM pool held
    /// free segments: true keeps it, rolled back, for a retry after the
    /// release. It waits while other native work blocks the release, at most
    /// `nativeSegmentReleaseWaitNanos`, and is retried once after a release ran.
    private func keepLoneRowForNativeSegmentRelease(_ id: CBv2RequestID) -> Bool {
        guard nativeSegmentReleaseIdleNanos >= 0, nativePagedBinding?.isGLM5Next == true,
            !nativeSegmentReleaseRanFor.contains(id),
            ((backend as? PagedKVBackend)?.pool.issuedNativeReleasableBytes ?? 0) > 0
        else { return false }
        let now = DispatchTime.now().uptimeNanoseconds
        let since = nativeSegmentReleaseWaiters[id] ?? now
        guard now &- since <= nativeSegmentReleaseWaitNanos else {
            nativeSegmentReleaseWaiters.removeValue(forKey: id)
            return false
        }
        nativeSegmentReleaseWaiters[id] = since
        nativeSegmentReleaseRequested = true
        nativeSegmentReleaseBackoff = true
        return true
    }

    /// A `CBv2StepScratchRefusal` is thrown only before any row cursor, page
    /// table, write fence, carry or graph changes, so unlike
    /// `handlePagedWriteFailure` no row fails. Continuing rows retry from their
    /// pre-plan frontier; rows this plan admitted are requeued like a
    /// first-allocation capacity loser and admission is held until a running
    /// request leaves. Without a newcomer only the youngest row is requeued; a
    /// lone row that cannot fit fails with the retryable capacity prefix.
    /// Returns false, before touching anything, unless the step is provably
    /// untouched (the caller then takes the cohort failure path).
    private func deferStepAfterScratchRefusal(
        _ refusal: CBv2StepScratchRefusal, plan: CBv2StepPlan, plannedEnds: [Int?],
        admittedFrom waitingBeforePlan: Set<CBv2RequestID>, now: ContinuousClock.Instant,
        nativeRootMark: UInt64?
    ) -> Bool {
        let pool = (backend as? PagedKVBackend)?.pool
        guard inFlight == nil, plannedEnds.count == plan.assignments.count,
            pool?.activeAttentionWork == nil, pool?.writeValidation.isFaulted != true
        else { return false }
        if let tracking = nativeShutdownState {
            // A root retained since the mark is submitted work, not a refusal.
            if let nativeRootMark, !tracking.rootIDs(since: nativeRootMark).isEmpty {
                return false
            }
            guard tracking.beginCommit() else { return true }  // shutdown/fault won
        }
        defer { nativeShutdownState?.endCommit() }
        stepScratchDeferralCount += 1

        // Undo only the advance execution has not undone itself
        // (`mtpPrepareRoundWork` already rolled back demoted speculative
        // suffixes). Rows `ensureKVState` requeued or finished are reset.
        var undo = plan
        undo.assignments = []
        var rows: [CBv2ScheduledRequest] = []
        for (index, assignment) in plan.assignments.enumerated() {
            guard let rec = scheduler.record(for: assignment.id), rec.status == .running,
                let end = plannedEnds[index]
            else { continue }
            let remaining = rec.numComputedTokens - (end - assignment.numTokens)
            undo.assignments.append(
                (id: assignment.id, numTokens: max(0, min(assignment.numTokens, remaining))))
            rows.append(rec)
        }
        scheduler.rollback(undo)

        let evictedFirst = SchedulerV2.isPreemptedBefore
        let newcomers = rows.filter { waitingBeforePlan.contains($0.id) }
        let requeue: [CBv2ScheduledRequest]
        if newcomers.isEmpty {
            let candidates = rows.filter { $0.prefillSlice == nil }
            if rows.count > 1, candidates.isEmpty {
                scheduler.suspendedScratchRetry = rows[0].id
                return true
            }
            requeue = rows.count > 1 ? candidates.min(by: evictedFirst).map { [$0] } ?? [] : []
        } else if newcomers.count == rows.count, let oldest = newcomers.max(by: evictedFirst) {
            // Never requeue the whole step: the oldest newcomer retries alone.
            requeue = newcomers.filter { $0 !== oldest }
        } else {
            requeue = newcomers
        }
        let reason = CBv2FinishReason.error(
            CBv2KVError.capacityExhaustedFinishPrefix + "\(refusal.underlying)")
        if rows.count == 1, requeue.isEmpty, let lone = rows.first {
            if !plan.promptFinishUndo.isEmpty,
                scheduler.retryPromptGroupAfterScratchRefusal(plan, mover: lone)
            {
                if CBv2MTPActivationWindow.enabled {
                    let marker = "CBV2_B3_SKEW_SCRATCH_FALLBACK_V1\n"
                    try? FileHandle.standardError.write(contentsOf: Data(marker.utf8))
                }
                return true
            }
            // An issued GLM pool's free segments may hold the bytes: a later
            // step returns them first and retries this row. Its rolled-back step
            // changed nothing, and it keeps its pages and place.
            if keepLoneRowForNativeSegmentRelease(lone.id) { return true }
            // Even alone this step cannot reserve its scratch; nothing this
            // engine runs can free more for it.
            finishRequest(lone.id, reason: reason, now: now)
            return true
        }
        var requeued = false
        // Reverse plan order keeps FCFS among the requeued at the queue front.
        for rec in requeue.reversed() {
            let id = rec.id
            let attempts = stepScratchRequeues[id, default: 0]
            guard attempts < Self.maxCapacityRequeues, scheduler.requeueOnCapacity(id) else {
                finishRequest(id, reason: reason, now: now)
                continue
            }
            requeued = true
            stepScratchRequeues[id] = attempts + 1
            capacityRequeueCount += 1
            rec.timing.capacityRequeues &+= 1
            // No step can reference these rows (the previous one was finalized).
            releaseForRestart(id, now: now)
        }
        if requeued { scheduler.holdAdmissionUntilRunningRequestLeaves() }
        return true
    }

    /// Rare runtime-contract failure. Model/recurrent/MTP graph construction may
    /// already have advanced different layers by different amounts, so retire
    /// the entire planned cohort rather than pretending cursor rewind repairs it.
    private func handlePagedWriteFailure(
        _ error: Error, plan: CBv2StepPlan, boundary: CBv2PagedWriteBoundary?,
        now: ContinuousClock.Instant, nativeRootMark: UInt64? = nil
    ) {
        var nativeCommitHeld = false
        var nativeGroupEntered = false
        var failedRangeWork: [MiMoV26NAXKeyRangeWork] = []
        if let tracking = nativeShutdownState {
            guard tracking.mayExecute else { return }
            do {
                try tracking.fenceCapturedStreams()
                if nativePagedBinding != nil {
                    boundary?.discardFailedGraphAfterSynchronization()
                    attentionMetadata?.discardPendingForward()
                    attentionPacket?.discardPendingForward()
                    (cacheProvider as? CBv2CompositionInvalidating)?.releaseBoundRows()
                    eagerCompositionStale = true
                    (backend as? PagedKVBackend)?.pool.discardUnpublishedAttentionWorkAfterDrain()
                    try tracking.requireWork()
                }
                if let nativeRootMark {
                    failedRangeWork = takeMiMoKeyRangeWork(
                        rootIDs: tracking.rootIDs(since: nativeRootMark),
                        requests: Set(plan.assignments.map(\.id)))
                    // Actual drain, NEVER evaluation of failed graph roots.
                    for work in failedRangeWork { try work.discardAfterDrain() }
                }
            } catch {
                for work in failedRangeWork { work.failCompletion() }
                (backend as? PagedKVBackend)?.pool.failUnpublishedAttentionWorkCompletion()
                failNativeCompletion(.capturedFenceFailed)
                return
            }
            guard tracking.beginCommit() else { return }
            nativeCommitHeld = true
            nativeRetirementGroupDepth += 1
            nativeGroupEntered = true
        }
        defer { if nativeCommitHeld { nativeShutdownState?.endCommit() } }
        defer { if nativeGroupEntered { nativeRetirementGroupDepth -= 1 } }
        // MTP can submit assistant work before target verification, and chained
        // decode has a prior valid step in flight. Synchronize submitted work
        // only; never evaluate the failed forward's placeholders/write fences.
        if nativeShutdownState == nil {
            if let pool = (backend as? PagedKVBackend)?.pool, pool.usesStepOwnedAttention {
                do {
                    try withError { fault in
                        Stream.gpu.synchronize()
                        Stream.cpu.synchronize()
                        try fault.check()
                    }
                } catch {
                    pool.attentionWorkEngineRefusal =
                        "paged attention completion failed; rebuild the engine"
                    pool.failUnpublishedAttentionWorkCompletion()
                }
            } else {
                Stream.gpu.synchronize()
                Stream.cpu.synchronize()
            }
        }
        if nativePagedBinding == nil {
            boundary?.discardFailedGraphAfterSynchronization()
            attentionMetadata?.discardPendingForward()
            attentionPacket?.discardPendingForward()
            (cacheProvider as? CBv2CompositionInvalidating)?.releaseBoundRows()
            eagerCompositionStale = true
            (backend as? PagedKVBackend)?.pool.discardUnpublishedAttentionWorkAfterDrain()
        }
        scheduler.rollback(plan)
        if let previous = inFlight {
            previous.discard.formUnion(plan.assignments.map(\.id))
            inFlight = nil
            if let handle = retainNativeWork([], owners: [previous]) {
                previous.nativeRootIDs.append(handle)
            }
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
            finalize(previous, now: now)
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return }
                nativeCommitHeld = true
            }
            // The chained caller also retains this step. Its transactions
            // retain their input arrays even after rollback; drain those
            // aliases before releasing request state and refunding capacity.
            previous.recurrentEvaluations.removeAll()
        }
        // An empty preemption list can leave the preceding confirmed
        // generation queued. A pre-bind failure must settle it before
        // discarding pending generations owned by this failed step.
        flushDeferredRecurrentCommits()
        for assignment in plan.assignments {
            // Earlier successful forwards/serial target columns in this failed
            // step may have queued recurrent generations. Their GPU work is
            // now fenced and all model-call locals have unwound.
            mtp?.requestDidFinish(assignment.id)
            if let recurrent = recurrentStates.removeValue(forKey: assignment.id) {
                recurrent.discardPendingAfterSynchronization()
                releaseRecurrentState(recurrent)
            }
            if let state = kvStates.removeValue(forKey: assignment.id) {
                if nativeShutdownState != nil {
                    nativeRetiredRowOwners[assignment.id, default: []].append(state)
                } else if let early = earlyCheckpointPublications[assignment.id],
                    !early.isFinished
                {
                    early.attachDeferredState(state)
                } else {
                    backend.release(state)
                }
            }
            // Untracked cleanup has released the payload (or attached it to an
            // in-flight early checkpoint publication). Tracked cleanup keeps
            // these exact rows/backend charges until the failed group's roots
            // are retired below; finishRequest only queues its acknowledgement.
            finishRequest(assignment.id, reason: .error(String(describing: error)), now: now)
        }
        if nativeShutdownState == nil {
            (backend as? PagedKVBackend)?.pool.discardQuantizedStorageStepAfterSynchronization()
        }
        (backend as? PagedKVBackend)?.pool.writeValidation.clearAfterRetirement()
        if nativeShutdownState != nil {
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
            nativeRetirementBoundaryForTesting?("beforeFailedRootRetirement", nil)
            guard nativeShutdownState?.beginCommit() == true else { return }
            nativeCommitHeld = true
        }
        if let tracking = nativeShutdownState, let nativeRootMark {
            tracking.retireCompleted(tracking.rootIDs(since: nativeRootMark))
        }
        for work in failedRangeWork { work.retireCompletedGraph() }
        releaseCompletedNativeRetiredRows()
    }

    // MARK: Step execution

    private func isPureDecodePlan(_ plan: CBv2StepPlan, matching ids: [CBv2RequestID]) -> Bool {
        guard plan.preemptions.isEmpty, plan.assignments.count == ids.count else { return false }
        for (i, assignment) in plan.assignments.enumerated() {
            guard assignment.numTokens == 1, assignment.id == ids[i] else { return false }
        }
        return true
    }

    /// Eager layer caches, with the provider's composition fingerprint
    /// force-invalidated when an MTP round advanced rows behind its back.
    func eagerCaches(rowStates: [[CBv2SequenceKV?]]) -> [CBv2AttendingLayerCache] {
        if eagerCompositionStale {
            (cacheProvider as? CBv2CompositionInvalidating)?.invalidateBoundComposition()
            eagerCompositionStale = false
        }
        let caches = cacheProvider.layerCaches(rowStates: rowStates)
        return caches
    }

    /// Inner-state arrays (lazily-mutated KV buffers + the on-device
    /// `positionOffsets` chain) of the eager layer caches, collected so the
    /// step's `asyncEval` collapses those lazy chains every step instead of
    /// letting `updateAndAttend`'s `+ L` offset advance accumulate O(steps)
    /// of unevaluated graph — the DAR-325 bug class (legacy `BatchKVCache`
    /// had exactly this). Empty for caches that vend no inner state (mocks).
    func eagerCacheInnerState(_ caches: [CBv2AttendingLayerCache]) -> [MLXArray] {
        var result: [MLXArray] = []
        result.reserveCapacity(8)
        var seen = Set<ObjectIdentifier>()
        seen.reserveCapacity(8)
        if let bank = cacheProvider as? CBv2LayerCacheBank,
            let kvs = bank.kvCaches, kvs.count == caches.count,
            zip(kvs, caches).allSatisfy({ $0 as AnyObject === $1 as AnyObject })
        {
            for kv in kvs {
                let inner = kv.innerState()
                for arr in inner where seen.insert(ObjectIdentifier(arr)).inserted {
                    result.append(arr)
                }
            }
            return result
        }
        for cache in caches {
            if let paged = cache as? PagedLayerCache {
                let inner = paged.innerState()
                for arr in inner where seen.insert(ObjectIdentifier(arr)).inserted {
                    result.append(arr)
                }
            } else if let inner = (cache as? KVCache)?.innerState(), !inner.isEmpty {
                for arr in inner where seen.insert(ObjectIdentifier(arr)).inserted {
                    result.append(arr)
                }
            }
        }
        return result
    }

    /// Offers the certified greedy head on a single-row sampling prefill chunk
    /// when nothing reads the full vocabulary logits (`logitDiagnostic`,
    /// `prefillFrontierCapture`, logprobs, constraints, penalties, bias, or
    /// stochastic sampling). Models that do not accept or cannot certify
    /// simply leave the request unfulfilled and return normal logits.
    func prefillCertifiedTokenRequest(
        for rec: CBv2ScheduledRequest
    ) -> CBv2CertifiedTokenRequest? {
        guard CBv2CertifiedTokenRequest.enabled,
            logitDiagnostic == nil, prefillFrontierCapture() == nil,
            rec.request.tokenConstraint == nil,
            rec.request.reasoningBudget == nil,
            rec.request.sampling.topLogprobs == 0,
            rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            !CBv2MTPVerifyPenalties.appliesAny(rec.request.sampling),
            rec.request.sampling.logitBias.isEmpty,
            sampler is CBv2DefaultSampler || sampler is CBv2GreedySampler,
            let certifying = model as? any CBv2CertifiedTokenModel,
            certifying.cbv2SupportsCertifiedTokens,
            certifying.cbv2SupportsPrefillCertifiedTokens
        else { return nil }
        return CBv2CertifiedTokenRequest(
            vocabularySize: certifying.cbv2CertifiedVocabularySize,
            greedy: [true], temperature: nil, noise: nil)
    }

    /// Build one target forward with explicit row-aligned recurrent
    /// transactions when the model requires them. The returned arrays are
    /// appended to the step's eval set so conv/SSM state is materialized at
    /// the same boundary as KV and logits.
    /// `DARKBLOOM_CBV2_PREFILL_NARROWING=0` restores the engine-sliced full
    /// vocabulary projection (byte-old prompt behavior) as the A/B control
    /// and incident escape; any other value (or absence) keeps narrowing on.
    static let prefillNarrowingEnabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PREFILL_NARROWING"] != "0"

    /// `requirement` non-nil marks a PREFILL call: the returned `logits` are
    /// then already narrowed to the requirement (`[B,1]` handle or
    /// `[B, vocab]` frontier row) — by the model itself when it conforms to
    /// `CBv2RecurrentPrefillSteppableModel` (skipping the unused vocabulary
    /// projection), else by the engine's own slice. Decode and MTP callers
    /// pass nil and keep the full-logits contract.
    func targetForwardWithoutQwen4PositionScope(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache], ids: [CBv2RequestID],
        positionIds: MLXArray? = nil,
        inputEmbeddings: MLXArray? = nil,
        requirement: CBv2PrefillRequirement? = nil,
        phase: CBv2ForwardPhase? = nil
    ) throws -> (
        logits: MLXArray, recurrent: [CBv2RequestID: CBv2RecurrentStateEvaluation],
        innerState: [MLXArray]
    ) {
        let forwardPhase = phase ?? (requirement == nil ? .decode : .prefill)
        guard let recurrentModel = model as? any CBv2RecurrentSteppableModel,
            recurrentModel.recurrentStateSpec != nil
        else {
            if let inputEmbeddings {
                if positionIds != nil {
                    guard
                        let positioned = model as? any CBv2PositionedEmbeddingSteppableModel
                    else {
                        preconditionFailure(
                            "CBv2 positioned embedding forward reached an unsupported model")
                    }
                    let logits = try checkedModelForward(phase: forwardPhase) {
                        positioned.forward(
                            tokens: tokens, inputEmbeddings: inputEmbeddings,
                            caches: caches, positionIds: positionIds)
                    }
                    return (
                        requirement.map { narrowPrefillOutput(logits, requirement: $0) }
                            ?? logits,
                        [:], []
                    )
                }
                guard let multimodal = model as? any CBv2MultimodalSteppableModel else {
                    preconditionFailure("CBv2 embedding forward reached an unsupported model")
                }
                let logits = try checkedModelForward(phase: forwardPhase) {
                    multimodal.forward(
                        tokens: tokens, inputEmbeddings: inputEmbeddings, caches: caches)
                }
                return (
                    requirement.map { narrowPrefillOutput(logits, requirement: $0) } ?? logits,
                    [:], []
                )
            }
            if positionIds != nil {
                guard let positioned = model as? CBv2PositionedSteppableModel else {
                    preconditionFailure(
                        "CBv2 positioned attention forward reached an unsupported model")
                }
                let logits = try checkedModelForward(phase: forwardPhase) {
                    positioned.forward(
                        tokens: tokens, caches: caches, positionIds: positionIds)
                }
                return (
                    requirement.map { narrowPrefillOutput(logits, requirement: $0) }
                        ?? logits,
                    [:], []
                )
            }
            let logits = try checkedModelForward(phase: forwardPhase) {
                model.forward(tokens: tokens, caches: caches)
            }
            return (
                requirement.map { narrowPrefillOutput(logits, requirement: $0) } ?? logits,
                [:], []
            )
        }
        flushDeferredRecurrentCommits()
        let evaluations = ids.map { id -> CBv2RecurrentStateEvaluation in
            guard let state = recurrentStates[id] else {
                preconditionFailure("CBv2 recurrent state missing for \(id)")
            }
            do { return try state.bind() } catch {
                preconditionFailure("CBv2 recurrent bind failed for \(id): \(error)")
            }
        }
        let forward = try recurrentTargetForward(
            tokens: tokens, caches: caches, recurrentModel: recurrentModel,
            evaluations: evaluations, positionIds: positionIds,
            inputEmbeddings: inputEmbeddings, requirement: requirement, phase: forwardPhase)
        return (
            forward.logits, Dictionary(uniqueKeysWithValues: zip(ids, evaluations)),
            forward.innerState
        )
    }

    private func recurrentTargetForward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentModel: any CBv2RecurrentSteppableModel,
        evaluations: [CBv2RecurrentStateEvaluation], positionIds: MLXArray? = nil,
        inputEmbeddings: MLXArray? = nil, requirement: CBv2PrefillRequirement? = nil,
        phase: CBv2ForwardPhase? = nil
    ) throws -> (logits: MLXArray, innerState: [MLXArray]) {
        let forwardPhase = phase ?? (requirement == nil ? .decode : .prefill)
        let logits: MLXArray
        if let requirement, Self.prefillNarrowingEnabled,
            let prefillable = model as? any CBv2RecurrentPrefillSteppableModel
        {
            // Prefill seam: state already bound above, staging identical to
            // the full forward; the model returns only what the requirement
            // needs (no vocabulary projection on discarded rows).
            logits = try checkedModelForward(phase: forwardPhase) {
                prefillable.recurrentPrefill(
                    tokens: tokens, inputEmbeddings: inputEmbeddings, caches: caches,
                    recurrentState: evaluations, positionIds: positionIds,
                    requirement: requirement)
            }
        } else if let inputEmbeddings {
            guard let positioned = model as? any CBv2PositionedMultimodalSteppableModel else {
                preconditionFailure(
                    "CBv2 recurrent embedding forward reached an unsupported model")
            }
            let full = try checkedModelForward(phase: forwardPhase) {
                positioned.forward(
                    tokens: tokens,
                    inputEmbeddings: inputEmbeddings,
                    caches: caches,
                    recurrentState: evaluations,
                    positionIds: positionIds)
            }
            logits = requirement.map { narrowPrefillOutput(full, requirement: $0) } ?? full
        } else if positionIds != nil {
            guard let positioned = model as? any CBv2PositionedRecurrentSteppableModel else {
                preconditionFailure("CBv2 positioned forward reached an unsupported model")
            }
            let full = try checkedModelForward(phase: forwardPhase) {
                positioned.forward(
                    tokens: tokens, caches: caches,
                    recurrentState: evaluations, positionIds: positionIds)
            }
            logits = requirement.map { narrowPrefillOutput(full, requirement: $0) } ?? full
        } else {
            let full = try checkedModelForward(phase: forwardPhase) {
                recurrentModel.forward(
                    tokens: tokens, caches: caches, recurrentState: evaluations)
            }
            logits = requirement.map { narrowPrefillOutput(full, requirement: $0) } ?? full
        }
        var arrays: [MLXArray] = []
        for evaluation in evaluations {
            do { arrays.append(contentsOf: try evaluation.evaluate()) } catch {
                preconditionFailure("CBv2 recurrent evaluation failed: \(error)")
            }
        }
        return (logits, arrays)
    }

    /// Last-position logits [B, vocab] for a rectangular [B, 1] decode
    /// batch. The second tuple element is the eager caches' inner state
    /// (offset chain + KV buffers) that must ride the step's `asyncEval`
    /// (DAR-325). `returnsHidden` also keeps the [B, 1, H] pre-norm hidden
    /// for persistent MTP history.
    private func decodeLogits(
        rowStates: [[CBv2SequenceKV?]], tokens: MLXArray, ids: [CBv2RequestID],
        chained: Bool = false, phase: CBv2ForwardPhase = .decode,
        returnsHidden: Bool = false
    ) throws -> (
        logits: MLXArray, cacheInnerState: [MLXArray],
        recurrent: [CBv2RequestID: CBv2RecurrentStateEvaluation], hidden: MLXArray?
    ) {
        let caches = eagerCaches(rowStates: rowStates)
        let metadata = bindAttentionMetadata(caches: caches, ids: ids, chained: chained)
        let packet = bindAttentionPacket(caches: caches, ids: ids, chained: chained)
        var forwardSucceeded = false
        defer {
            finishAttentionMetadata(metadata, caches: caches, succeeded: forwardSucceeded)
            finishAttentionPacket(packet, caches: caches, succeeded: forwardSucceeded)
        }
        // `[axes, B, 1]`, or `[B, 1]` on a Qwen4 target with
        // `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` on: the same values.
        let positionIds = decodeStepPositionIds(
            ids: ids, cacheOffsets: rowStates.map(Self.positionOffset))
        let forward:
            (
                logits: MLXArray, recurrent: [CBv2RequestID: CBv2RecurrentStateEvaluation],
                innerState: [MLXArray]
            )
        var hidden: MLXArray?
        if returnsHidden {
            guard let recurrentModel = mtp?.model as? any CBv2RecurrentMTPSteppableModel else {
                preconditionFailure("CBv2 ordinary MTP history requires the recurrent hidden seam")
            }
            let captured = try mtpRecurrentForwardWithHidden(
                ids: ids, tokens: tokens, caches: caches, positionIds: positionIds,
                phase: phase, model: recurrentModel,
                beforeBind: chained ? nil : pendingBeforeHiddenBindForTesting)
            forward = (
                captured.logits, Dictionary(uniqueKeysWithValues: zip(ids, captured.evaluations)),
                captured.innerState
            )
            hidden = captured.lastHidden
        } else {
            forward = try targetForward(
                tokens: tokens, caches: caches, ids: ids, positionIds: positionIds, phase: phase)
        }
        forwardSucceeded = true
        return (
            forward.logits[0..., -1, 0...],
            eagerCacheInnerState(caches) + forward.innerState,
            forward.recurrent,
            hidden
        )
    }

    /// Prompt-only output seam (see PrefillOutputV2.swift). Capable models
    /// skip the vocabulary projection for discarded prompt positions;
    /// everything else keeps the established full-logits forward and is
    /// sliced HERE, so the optimization is strictly opt-in and byte-neutral
    /// for non-conforming models.
    ///
    /// Returns `[B, 1]` for `.evaluationOnly` (a cheap handle that still
    /// forces the whole chunk's graph, including its KV writes) and
    /// `[B, vocab]` for `.lastPositionLogits`.
    func prefillOutput(
        tokens: MLXArray,
        inputEmbeddings: MLXArray?,
        caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) throws -> MLXArray {
        if let prefillModel = model as? CBv2PrefillSteppableModel {
            return try checkedModelForward(phase: .prefill) {
                prefillModel.prefill(
                    tokens: tokens,
                    inputEmbeddings: inputEmbeddings,
                    caches: caches,
                    requirement: requirement)
            }
        }

        let logits: MLXArray
        if let inputEmbeddings {
            guard let multimodalModel = model as? CBv2MultimodalSteppableModel else {
                preconditionFailure(
                    "CBv2 embedding prefill reached a model without embedding-forward support")
            }
            logits = try checkedModelForward(phase: .prefill) {
                multimodalModel.forward(
                    tokens: tokens, inputEmbeddings: inputEmbeddings, caches: caches)
            }
        } else {
            logits = try checkedModelForward(phase: .prefill) {
                model.forward(tokens: tokens, caches: caches)
            }
        }
        switch requirement {
        case .evaluationOnly:
            return logits[0..., -1, 0 ..< 1]
        case .lastPositionLogits:
            return logits[0..., -1, 0...]
        }
    }

    // MARK: - Teacher-forced top-1 scoring (backend parity measurement)

    /// Drive `continuation` through the engine on a private KV row and
    /// return the ARGMAX at each continuation position.
    ///
    /// Free-running comparison between two engine arms is only valid up to
    /// the FIRST disagreement: past it the arms carry different contexts and
    /// every later position compares two unrelated conversations, so a
    /// harness can report a first-flip index but never an agreement RATE.
    /// Teacher forcing removes that: position `i` is always scored against
    /// `promptTokens + continuation[0..<i]`, identically in both arms,
    /// whatever either arm would have preferred. Agreement becomes a rate.
    ///
    /// The scoring row travels the ENGINE's own path, not a shortcut: the
    /// prompt goes through `prefillOutput` in the same chunks
    /// `SchedulerV2.plan()` would cut (`min(prefillChunkSize,
    /// maxBatchedTokensPerStep)`), and each forced token enters as its own
    /// `[1, 1]` forward through `eagerCaches` — byte-for-byte the decode
    /// seam. Scoring positions outside the engine would measure the MODEL,
    /// and the model is the one thing the two backends share.
    ///
    /// Deterministic by construction: `argMax` over the last-position
    /// logits. No sampler, no temperature, no top-k, no RNG.
    ///
    /// Result length == `continuation.count`. `result[0]` is the argmax
    /// after the prompt alone; `result[i]` the argmax after
    /// `continuation[i - 1]` is forced in. Forcing the model's own greedy
    /// continuation therefore returns that continuation unchanged.
    ///
    /// Runs on the engine queue, but NOT as a step: it never enters the
    /// scheduler, the chain, or the step watchdog. It refuses while OTHER
    /// requests are live — not for safety (the row is bound alone, so batch
    /// composition cannot reach its arithmetic) but for comparability: a
    /// contended pool hands the row different pages, and page order is
    /// precisely the drift a parity harness is trying to measure. A
    /// trailing in-flight step from a request that already finished is not
    /// contention and does not block scoring; its rows are re-derived and
    /// dropped around this call.
    func teacherForcedTop1(promptTokens: [Int], continuation: [Int]) throws -> [Int] {
        guard !promptTokens.isEmpty, !continuation.isEmpty else {
            throw CBv2TeacherForcingError.nothingToScore(
                promptTokens: promptTokens.count, continuation: continuation.count)
        }
        return try engineQueue.sync {
            try scoreTeacherForced(promptTokens: promptTokens, continuation: continuation)
        }
    }

    func teacherForcedScores(_ request: CBv2TeacherForcedScoreRequest) throws
        -> CBv2TeacherForcedScoreSnapshot
    {
        try engineQueue.sync {
            let collector = CBv2TeacherForcedScoreCollector(request)
            _ = try scoreTeacherForced(
                promptTokens: request.promptTokens,
                continuation: request.continuation, diagnostic: collector)
            guard let snapshot = collector.snapshot else {
                throw CBv2TeacherForcedScoreError.incompleteObservation
            }
            return snapshot
        }
    }

    /// Engine-queue body of `teacherForcedTop1`.
    private func scoreTeacherForced(
        promptTokens: [Int], continuation: [Int],
        diagnostic: CBv2TeacherForcedScoreCollector? = nil
    ) throws -> [Int] {
        try requireNativeWork()
        if nativePagedBinding != nil { throw CBv2NativeShutdownError.unsupportedConsumer }
        if nativeShutdownState != nil, diagnostic != nil {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        nativeShutdownState?.captureStreams()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        var nativeCompleted = false
        guard running, !draining else { throw CBv2TeacherForcingError.engineNotRunning }
        guard !scheduler.hasWork else {
            throw CBv2TeacherForcingError.engineBusy(
                scheduledRequests: scheduler.running.count + scheduler.waiting.count)
        }

        // Same allocation the loop makes for a real request of this shape.
        let previousTargetBytes = backend.bytesReserved
        var state = try backend.makeSequenceState(
            layerKinds: layerKinds,
            promptLength: promptTokens.count,
            maxLength: promptTokens.count + continuation.count)
        retainNativeWork([], owners: state.compactMap { $0.map { $0 as AnyObject } })
        let writeBoundary = (backend as? PagedKVBackend).map {
            CBv2PagedWriteBoundary(pool: $0.pool)
        }
        var recurrent: CBv2RecurrentRequestState?
        var recurrentEvaluation: CBv2RecurrentStateEvaluation?
        var recurrentReservation: CBv2CheckpointReservation?
        func cleanupTeacherState() {
            if let recurrent {
                Stream.gpu.synchronize()
                Stream.cpu.synchronize()
                recurrentEvaluation = nil
                recurrent.discardPendingAfterSynchronization()
                releaseRecurrentState(recurrent)
            }
            if let pool = (backend as? PagedKVBackend)?.pool, pool.writeValidation.isFaulted {
                Stream.gpu.synchronize()
                Stream.cpu.synchronize()
                writeBoundary?.discardFailedGraphAfterSynchronization()
            }
            // Drop the caches' strong binding to this retired row BEFORE the
            // backend recycles its pages (PR#62), and force the next real
            // step to rebind its own rows.
            (cacheProvider as? CBv2CompositionInvalidating)?.releaseBoundRows()
            backend.release(state)
            state.removeAll()
            if let pool = quantizedStoragePool {
                StreamOrDevice.default.stream.synchronize()
                pool.discardQuantizedStorageStepAfterSynchronization()
            }
            (backend as? PagedKVBackend)?.pool.writeValidation.clearAfterRetirement()
            recurrentReservation?.release()
        }
        defer {
            if let tracking = nativeShutdownState {
                if !nativeCompleted, tracking.mayExecute {
                    do { try tracking.fenceCapturedStreams() } catch {
                        failNativeCompletion(.capturedFenceFailed)
                    }
                }
                _ = tracking.commitIfHealthy {
                    cleanupTeacherState()
                    tracking.retireCompleted(tracking.rootIDs(since: nativeMark))
                }
            } else {
                cleanupTeacherState()
            }
        }
        if (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil {
            guard let admission = capacity as? AdmissionV2 else {
                throw CBv2KVError.backendIneligible(
                    reason: "recurrent teacher scoring requires peak admission accounting")
            }
            // makeRecurrentRequestState is a one-generation allocation check;
            // ordinary admission owns the larger committed/pending peak. This
            // private call needs that same obligation without a scheduler ID.
            recurrentReservation = try admission.reserveUnscheduledRequest(
                maximumTokens: promptTokens.count + continuation.count,
                minimumTargetBytes: max(0, backend.bytesReserved - previousTargetBytes))
        }
        recurrent = try makeRecurrentRequestState()

        func forward(
            tokens: MLXArray, caches: [CBv2AttendingLayerCache],
            requirement: CBv2PrefillRequirement?
        ) throws -> (logits: MLXArray, innerState: [MLXArray]) {
            guard let recurrent else {
                if let requirement {
                    return (
                        try prefillOutput(
                            tokens: tokens, inputEmbeddings: nil,
                            caches: caches, requirement: requirement), []
                    )
                }
                return (
                    try checkedModelForward { model.forward(tokens: tokens, caches: caches) }, []
                )
            }
            guard let recurrentModel = model as? any CBv2RecurrentSteppableModel else {
                preconditionFailure("teacher recurrent state requires recurrent model")
            }
            flushDeferredRecurrentCommits()
            recurrentEvaluation = try recurrent.bind()
            return try recurrentTargetForward(
                tokens: tokens, caches: caches, recurrentModel: recurrentModel,
                evaluations: [recurrentEvaluation!], requirement: requirement)
        }

        func finishForward(_ arrays: [MLXArray]) throws {
            retainNativeWork(arrays)
            try requireNativeWork()
            let quantizedPool = quantizedStoragePool
            if recurrentEvaluation != nil || quantizedPool != nil {
                try withError { fault in
                    eval(arrays)
                    try fault.check()
                    StreamOrDevice.default.stream.synchronize()
                    try fault.check()
                }
                try recurrentEvaluation?.commit()
                recurrentEvaluation = nil
                try quantizedPool?.finishQuantizedStorageStep()
            } else {
                asyncEval(arrays)
            }
            try nativeWorkSubmitted()
        }

        // One lazy [1] argmax per continuation position; the forwards never
        // read them back (the next input is the FORCED token, already on the
        // host), so the whole run needs exactly one readback at the end.
        var top1: [MLXArray] = []
        top1.reserveCapacity(continuation.count)

        // Prompt: chunked prefill, cut exactly as the scheduler would for a
        // solo row (`min(remaining, prefillChunkSize, budget)`).
        let chunkSize = max(
            1, min(scheduler.config.prefillChunkSize, scheduler.config.maxBatchedTokensPerStep))
        var index = 0
        while index < promptTokens.count {
            let count = min(chunkSize, promptTokens.count - index)
            let isFinalChunk = index + count == promptTokens.count
            let inputs = MLXArray(promptTokens[index ..< index + count].map(Int32.init))
                .reshaped([1, count])
            let caches = eagerCaches(rowStates: [state])
            let forwarded = try forward(
                tokens: inputs, caches: caches,
                requirement: isFinalChunk ? .lastPositionLogits : .evaluationOnly)
            let output = forwarded.logits
            teacherForcedPrefillChunks += 1
            var toEval = eagerCacheInnerState(caches) + forwarded.innerState
            if isFinalChunk {
                let argmax = argMax(output, axis: -1)  // [1]
                top1.append(argmax)
                toEval.append(argmax)
                if let diagnostic {
                    do { toEval += try diagnostic.capture(logits: output, index: 0) } catch {
                        eval(toEval)
                        StreamOrDevice.default.stream.synchronize()
                        throw error
                    }
                }
            } else {
                // `.evaluationOnly` hands back a [1, 1] handle that still
                // forces the chunk's whole graph, KV writes included.
                toEval.append(output)
            }
            try finishForward(toEval)
            index += count
        }

        // Continuation: one [1, 1] decode forward per FORCED token. The last
        // continuation token is never fed — its logits would score a
        // position past the end of the range being measured.
        for forced in continuation.dropLast() {
            let inputs = MLXArray([Int32(forced)]).reshaped([1, 1])
            let caches = eagerCaches(rowStates: [state])
            let forwarded = try forward(tokens: inputs, caches: caches, requirement: nil)
            let logits = forwarded.logits[0..., -1, 0...]
            teacherForcedDecodeForwards += 1
            let argmax = argMax(logits, axis: -1)  // [1]
            top1.append(argmax)
            var toEval = eagerCacheInnerState(caches) + forwarded.innerState
            toEval.append(argmax)
            if let diagnostic {
                do { toEval += try diagnostic.capture(logits: logits, index: top1.count - 1) } catch
                {
                    eval(toEval)
                    StreamOrDevice.default.stream.synchronize()
                    throw error
                }
            }
            try finishForward(toEval)
        }

        let scored = top1.count == 1 ? top1[0] : concatenated(top1, axis: 0)
        retainNativeWork([scored])
        try requireNativeWork()
        var result: [Int] = []
        guard completedNativeReadback({ result = scored.asArray(Int32.self).map(Int.init) }) else {
            throw CBv2NativeShutdownError.operationClosed
        }
        try diagnostic?.finish(top1: result)
        try requireNativeWork()
        nativeCompleted = true
        return result
    }

    /// Pure-decode step fed by the previous step's still-lazy tokens.
    private func launchChainedDecode(
        _ plan: CBv2StepPlan, feeding lazyTokens: MLXArray
    ) throws -> CBv2InFlightStep {
        try requireNativeWork()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        let buildStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        let ids = plan.assignments.map(\.id)
        let rowStates = ids.map { kvStates[$0]! }  // presence pre-checked
        let attentionWork = try (backend as? PagedKVBackend)?.prepareAttentionWork(
            assignments: plan.assignments.map { assignment in
                let end = scheduler.record(for: assignment.id)!.numComputedTokens
                return (assignment.id, (end - assignment.numTokens) ..< end)
            }, states: kvStates)
        defer { (backend as? PagedKVBackend)?.pool.endAttentionConstruction(attentionWork) }
        var params: [CBv2SamplingParams] = []
        params.reserveCapacity(ids.count)
        for id in ids { params.append(scheduler.record(for: id)!.request.sampling) }

        let inputs = lazyTokens.reshaped([ids.count, 1])
        let diagnosticOffsets = logitDiagnostic == nil ? nil : rowStates.map(Self.positionOffset)
        let forwardStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        // Build the successor graph while its input is still on the GPU.
        // Qwen4 registers exact SSD PLE row fills instead of synchronizing
        // inside the model. Resolve every placeholder before graph submission.
        let deferredFills = CBv2DeferredHostFill.open()
        defer {
            // New native forward checks can throw. Fill any registered input
            // even on unwind so a later graph drain never sees uninitialized
            // placeholder bytes; this does not submit the failed forward.
            deferredFills.close()
            deferredFills.run()
        }
        let historyRows = mtpOrdinaryHistoryRows(ids)
        // Chained decode is a pure-decode plan fed by the previous step's sampled tokens.
        let certified = certifiedTokenRequest(
            ids: ids, pendingSampledTokens: lazyTokens, allDecodePhase: true,
            otherLogitReaders: mtpHistoryNeedsFullLogits(historyRows))
        let (last, cacheInnerState, recurrent, hidden) = try CBv2CertifiedTokenRequest.$current
            .withValue(certified) {
                try decodeLogits(
                    rowStates: rowStates, tokens: inputs, ids: ids, chained: true,
                    returnsHidden: !historyRows.isEmpty)  // [B, vocab]
            }
        deferredFills.close()
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.forward.build", seconds: lmWallTimeNow() - forwardStart)
        }
        // `pendingSampledTokens` = the fed lazy tokens: each row has exactly
        // one launched-but-unconfirmed sample here (the chain invariant).
        let samplerStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        // Flag the model's logits before a host sampler can mask them in place.
        let nonFinite: MLXArray
        let sampled: MLXArray
        if let certified, let tokens = certified.tokens, let flags = certified.nonFinite {
            nonFinite = flags
            sampled = (sampler as! CBv2DefaultSampler).certifiedSample(
                certified, tokens: tokens, requestIDs: ids, stepIndex: stepCount)
            noteCertifiedStep(certified)
        } else {
            nonFinite = stepNonFiniteFlags(last)
            sampled = sampler.sample(
                logits: last, params: params, requestIDs: ids, stepIndex: stepCount,
                pendingSampledTokens: lazyTokens,
                rowContext: { [scheduler] in
                    ids.map { Self.samplerRow(scheduler.record(for: $0)!) }
                })
        }
        let sampledReadback = CBv2NonFiniteLogits.readback(tokens: sampled, flags: nonFinite)
        let stepLogprobs = sampler.takeStepLogprobs()
        var logitDiagnostics: [CBv2LogitDiagnosticPacket] = []
        if let diagnosticOffsets {
            for (index, id) in ids.enumerated() {
                let rec = scheduler.record(for: id)!
                // This forward consumes one not-yet-confirmed sample. Its
                // logits select the position AFTER that pending token.
                if let packet = makeLogitDiagnostic(
                    logits: last[index], requestID: id,
                    outputIndex: rec.generatedTokenCount + 1, phase: "chained_decode",
                    batchIndex: index, batchSize: ids.count, seedToken: nil,
                    cacheOffset: diagnosticOffsets[index])
                {
                    logitDiagnostics.append(packet)
                }
            }
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.sampler.build", seconds: lmWallTimeNow() - samplerStart)
        }
        scheduler.markPendingSamples(ids: ids)
        let rawAttention = attentionPacket?.takePendingForward()
        var toEval = [sampled, sampledReadback]
        if let hidden { toEval.append(hidden) }
        if let rawAttention { toEval.append(contentsOf: rawAttention.evaluationTargets) }
        for packet in logitDiagnostics { toEval.append(contentsOf: packet.evaluationTargets) }
        if let stepLogprobs { toEval.append(contentsOf: stepLogprobs.evalTargets) }
        // Collapse the eager caches' lazy offset/KV chains this step (DAR-325).
        if !cacheInnerState.isEmpty {
            toEval.append(contentsOf: cacheInnerState)
            offsetChainEvalSteps += 1
        }
        let fillStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        deferredFills.run()
        if CBv2StepProfiler.enabled, deferredFills.registeredCount > 0 {
            CBv2StepProfiler.record(
                "v2.deferredFill", seconds: lmWallTimeNow() - fillStart)
        }
        let evalStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        if let attentionWork {
            try attentionWork.seal()
            toEval.append(contentsOf: attentionWork.evaluationTargets)
        }
        retainNativeWork(
            toEval, owners: rowStates.flatMap { $0.compactMap { $0.map { $0 as AnyObject } } })
        try requireNativeWork()
        if attentionWork != nil {
            try withError { fault in
                asyncEval(toEval)
                try fault.check()
            }
        } else {
            asyncEval(toEval)
        }
        try nativeWorkSubmitted()
        if CBv2StepProfiler.enabled {
            let now = lmWallTimeNow()
            CBv2StepProfiler.record("v2.asyncEval.submit", seconds: now - evalStart)
            CBv2StepProfiler.record("v2.launch.total", seconds: now - buildStart)
        }
        let step = CBv2InFlightStep(
            assignments: plan.assignments,
            participants: Set(ids), sampledRows: ids, sampledTokens: sampled,
            sampledReadback: sampledReadback, evalTargets: [],
            computedRanges: Dictionary(
                uniqueKeysWithValues: plan.assignments.map { assignment in
                    let end = scheduler.record(for: assignment.id)!.numComputedTokens
                    return (assignment.id, (end - assignment.numTokens) ..< end)
                }),
            wallStartedNanos: wallStartedNanos)
        if let stepLogprobs { step.logprobSegments = [stepLogprobs] }
        step.logitDiagnostics = logitDiagnostics
        step.attentionMetadata = attentionMetadata?.takePendingForward()
        step.attentionPacket = rawAttention
        step.recurrentEvaluations = recurrent
        step.chained = true
        // Only generated checkpoints need the prefill cap on chained decode.
        if completeCheckpointCapture?.terminalGeneratedEnabled == true {
            step.recurrentCheckpointChunkSizes = Dictionary(
                uniqueKeysWithValues: ids.map {
                    ($0, scheduler.record(for: $0)!.plannedPrefillChunkSize)
                })
        }
        if ids.contains(where: { scheduler.record(for: $0)?.request.tokenConstraint != nil }) {
            step.constrainedRedraw = (last, nonFinite)
        }
        if let hidden {
            step.mtpOrdinaryHistory = CBv2MTPOrdinaryDecodeHistory(
                tokens: inputs, hidden: hidden, rows: historyRows)
        }
        attentionWork?.publish()
        step.pagedAttentionWork = attentionWork
        step.forwardShapes = shapes
        step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
        shapes?.attach()
        return step
    }

    /// Constrained chained decode: `successor` was sampled with masks built
    /// before its predecessor's token was confirmed. The predecessor has now
    /// been finalized; if its confirmed token changed any surviving row's
    /// mask, redraw the successor from its retained logits. The forward, its
    /// KV write and its logits never depend on the successor's sample, so
    /// only the draw is replaced: no rollback, no extra host sync, and the
    /// next chained launch feeds the corrected lazy tokens.
    private func redrawInvalidatedConstrainedSuccessor(_ successor: CBv2InFlightStep) {
        let invalidated = sampler.takeInvalidatedChainedRows()
        guard let retained = successor.constrainedRedraw else { return }
        successor.constrainedRedraw = nil
        guard invalidated.contains(where: { !successor.discard.contains($0) }) else { return }
        // A closed native outcome never finalizes (or emits) this successor.
        guard nativeShutdownState?.mayExecute != false else { return }
        guard
            let tokens = sampler.redrawChainedSuccessor(
                logits: retained.logits, requestIDs: successor.sampledRows)
        else {
            preconditionFailure("CBv2 constrained chained successor lost its speculation")
        }
        let readback = CBv2NonFiniteLogits.readback(tokens: tokens, flags: retained.nonFinite)
        let logprobs = sampler.takeStepLogprobs()
        successor.sampledTokens = tokens
        successor.sampledReadback = readback
        successor.logprobSegments = logprobs.map { [$0] } ?? []
        var toEval = [tokens, readback]
        if let logprobs { toEval.append(contentsOf: logprobs.evalTargets) }
        if let handle = retainNativeWork(toEval) { successor.nativeRootIDs.append(handle) }
        asyncEval(toEval)
        constrainedChainRedrawCount += 1
    }

    /// General step: decode batch [B, 1] + per-request [1, chunk] prefills,
    /// interleaved per the plan, ONE `asyncEval` for the whole step.
    /// NEVER extended for MTP speculation — 1+k assignments take
    /// `executeMTPRound` (this function's `rec.tokens` slicing and
    /// `samples` predicate are structurally wrong for speculative tokens).
    func executeMixed(_ plan: CBv2StepPlan) throws -> CBv2InFlightStep? {
        pendingMTPCopyPrefix = nil
        try requireNativeWork()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        launchClockNanos = wallStartedNanos
        defer { launchClockNanos = 0 }
        struct RowWork {
            let rec: CBv2ScheduledRequest
            let start: Int
            let count: Int
            let samples: Bool
            let isDecode: Bool
            let isSliceContinuation: Bool
        }

        var work: [RowWork] = []
        work.reserveCapacity(plan.assignments.count + pendingPrefillSlices.count)
        for (id, n) in plan.assignments {
            guard let rec = scheduler.record(for: id) else { continue }
            rec.stampAdmission(launchNanos: wallStartedNanos)
            guard ensureKVState(rec) != nil else { continue }  // error-finished
            let start = rec.numComputedTokens - n  // pre-optimistic-advance position
            // The step samples iff it computes through the last known token.
            // (`pendingSamples == 0` here: finalize always precedes
            // executeMixed, so every planned token value is host-visible.)
            let samples = rec.numComputedTokens == rec.effectiveTokenCount
            // A length-1 image span on the FINAL prompt token produces an
            // assignment shaped exactly like a decode row (n == 1, samples,
            // last known token) — but its placeholder token must take the
            // embedding-splice prefill path below, not the decode batch's
            // plain token-embedding path (PR#63 review). Genuine decode rows
            // never trip this: their positions are past every span.
            let finalTokenIsImageSpan =
                multimodalByID[id]?.containsSpan(at: rec.tokens.count - 1) ?? false
            let isDecode =
                n == 1 && samples && start == rec.tokens.count - 1 && !finalTokenIsImageSpan
            work.append(
                RowWork(
                    rec: rec, start: start, count: n, samples: samples, isDecode: isDecode,
                    isSliceContinuation: false))
        }
        if layerSlicingModel != nil {
            for (id, pending) in pendingPrefillSlices {
                guard let rec = scheduler.record(for: id), case .running = rec.status,
                    pending.owns(rec), !rec.isPaused, !rec.cancelRequested,
                    scheduler.layerSlicedPrefillPending.contains(id),
                    ensureKVState(rec) != nil
                else {
                    cbv2LayerSliceLog(
                        "mixed pending dropped start=\(pending.start) count=\(pending.count)")
                    continue
                }
                if plan.assignments.contains(where: { $0.id == id }) {
                    cbv2LayerSliceLog(
                        "mixed pending ALSO assigned start=\(pending.start) count=\(pending.count)")
                }
                work.append(
                    RowWork(
                        rec: rec, start: pending.start, count: pending.count,
                        samples: pending.chunkSamples, isDecode: false,
                        isSliceContinuation: true))
            }
        }
        guard !work.isEmpty else { return nil }
        let attentionWork = try (backend as? PagedKVBackend)?.prepareAttentionWork(
            assignments: work.map { ($0.rec.id, $0.start ..< ($0.start + $0.count)) },
            states: kvStates)
        defer { (backend as? PagedKVBackend)?.pool.endAttentionConstruction(attentionWork) }

        // Lazy offset/KV chains of every eager cache touched this step; ride
        // the step's asyncEval so the `+ L` offset advance can't accumulate
        // O(steps) of unevaluated graph (DAR-325).
        var cacheInnerState: [MLXArray] = []
        var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
        var logitDiagnostics: [CBv2LogitDiagnosticPacket] = []

        // Rectangular decode batch, in plan order.
        let decodeRows = work.filter(\.isDecode)
        var decodeSampled: MLXArray?
        var decodeNonFinite: MLXArray?
        var logprobSegments: [CBv2StepLogprobs] = []
        var mtpOrdinaryHistory: CBv2MTPOrdinaryDecodeHistory?
        if !decodeRows.isEmpty {
            // A one-token prompt (or a one-token final prompt chunk) is
            // decode-SHAPED but still computes prompt tokens: count it as
            // the row's prefill chunk so `prefillChunks >= 1` holds for
            // every request. One compare per decode row, no allocation.
            for row in decodeRows where row.start < row.rec.request.promptTokens.count {
                row.rec.stampPrefillChunkLaunch(
                    tokens: 1, packed: false, vision: false, stripe: false,
                    launchNanos: wallStartedNanos)
            }
            let inputs = MLXArray(decodeRows.map { Int32($0.rec.tokens[$0.start]) })
                .reshaped([decodeRows.count, 1])
            let decodeIDs = decodeRows.map(\.rec.id)
            let diagnosticOffsets =
                logitDiagnostic == nil
                ? nil
                : decodeRows.map {
                    Self.positionOffset(kvStates[$0.rec.id]!)
                }
            let historyRows = mtpOrdinaryHistoryRows(decodeIDs)
            let frontierCapture = prefillFrontierCapture()
            // One-token prompts and one-token final prompt chunks are
            // decode-shaped but still prefill phase: never offer certification
            // unless every row of the step feeds a generated (decode) token.
            let allDecodePhase = decodeRows.allSatisfy {
                $0.start >= $0.rec.request.promptTokens.count
            }
            let certified = certifiedTokenRequest(
                ids: decodeIDs, pendingSampledTokens: nil, allDecodePhase: allDecodePhase,
                otherLogitReaders: mtpHistoryNeedsFullLogits(historyRows)
                    || (frontierCapture != nil
                        && decodeRows.contains { $0.start < $0.rec.request.promptTokens.count })
            )
            let (last, decodeInnerState, recurrent, hidden) =
                try CBv2CertifiedTokenRequest
                .$current.withValue(certified) {
                    try decodeLogits(
                        rowStates: decodeRows.map { kvStates[$0.rec.id]! }, tokens: inputs,
                        ids: decodeIDs,
                        phase: decodeRows.allSatisfy {
                            $0.start < $0.rec.request.promptTokens.count
                        }
                            ? .prefill
                            : (decodeRows.allSatisfy {
                                $0.start >= $0.rec.request.promptTokens.count
                            }
                                ? .decode : .mixedFrontier),
                        returnsHidden: !historyRows.isEmpty)
                }
            if let hidden {
                mtpOrdinaryHistory = CBv2MTPOrdinaryDecodeHistory(
                    tokens: inputs, hidden: hidden, rows: historyRows)
            }
            cacheInnerState.append(contentsOf: decodeInnerState)
            recurrentEvaluations.merge(recurrent) { _, _ in
                preconditionFailure("duplicate recurrent evaluation")
            }
            // A one-token final prompt chunk is decode-shaped, but still owns
            // the prompt's pre-sampler frontier. Capture only those rows, never
            // later generated-token decode logits.
            if let capture = frontierCapture, certified?.isFulfilled != true {
                for (index, row) in decodeRows.enumerated()
                where row.start < row.rec.request.promptTokens.count {
                    capture(row.rec.id, last[index])
                }
            }
            if let certified, let tokens = certified.tokens, let flags = certified.nonFinite {
                decodeNonFinite = flags
                decodeSampled = (sampler as! CBv2DefaultSampler).certifiedSample(
                    certified, tokens: tokens, requestIDs: decodeRows.map(\.rec.id),
                    stepIndex: stepCount)
                noteCertifiedStep(certified)
            } else {
                decodeNonFinite = stepNonFiniteFlags(last)
                decodeSampled = sampler.sample(
                    logits: last,
                    params: decodeRows.map(\.rec.request.sampling),
                    requestIDs: decodeRows.map(\.rec.id),
                    stepIndex: stepCount,
                    pendingSampledTokens: nil,  // finalize preceded: all confirmed
                    rowContext: { decodeRows.map { Self.samplerRow($0.rec) } })
            }
            if let stepLogprobs = sampler.takeStepLogprobs() {
                logprobSegments.append(stepLogprobs)
            }
            if let diagnosticOffsets {
                for (index, row) in decodeRows.enumerated() {
                    let isPromptFrontier = row.start < row.rec.request.promptTokens.count
                    if let packet = makeLogitDiagnostic(
                        logits: last[index], requestID: row.rec.id,
                        outputIndex: row.rec.generatedTokenCount,
                        phase: isPromptFrontier ? "prefill" : "decode",
                        batchIndex: index, batchSize: decodeRows.count,
                        seedToken: row.rec.tokens[row.start], cacheOffset: diagnosticOffsets[index])
                    {
                        logitDiagnostics.append(packet)
                    }
                }
            }
        }

        // Prompt chunks. Default shape is per-request [1, chunk]; when the
        // model AND the cache provider both prove rectangular per-row
        // semantics, equal-length chunks are coalesced into one layer-major
        // [B, chunk] forward so each layer's weights are read once for the
        // whole cohort. Span-bearing rows require the stronger model and
        // cache capabilities for row-local embeddings and attention masks.
        var prefillSampled: [CBv2RequestID: MLXArray] = [:]
        var prefillNonFinite: [CBv2RequestID: MLXArray] = [:]
        var evalTargets: [MLXArray] = []
        var packedIDs = Set<CBv2RequestID>()
        var unfinishedSliceIDs = Set<CBv2RequestID>()
        var mixedPrefillSliceRan = false

        if packedPrefillSupported,
            let packedModel = model as? CBv2PackedPrefillSteppableModel
        {
            let canPackMultimodal =
                packedModel.supportsPackedMultimodalPrefill
                && cacheProvider.supportsPackedMultimodalSpans
            let mixesSamples =
                config.packedPrefillMixesSamples
                ?? CBv2PackedPrefillBatching.configuredMixesSamples
            struct PackedGroup {
                let count: Int
                var rows: [RowWork]
            }
            var groups: [PackedGroup] = []
            for row in work where !row.isDecode {
                guard !row.isSliceContinuation else { continue }
                // Packing permanently disarms recurrent capture. Preserve
                // only ranges shortened by the demanded partition; every
                // ordinary cohort retains its existing packing policy.
                guard !plan.demandedShortCheckpointRows.contains(row.rec.id) else { continue }
                guard row.rec.prefixReusePlan?.recurrentChunkSize == nil,
                    row.rec.prefixReusePlan?.excludesPackedPrefill != true
                else { continue }
                // A multimodal request's text-only chunks remain packable.
                // A span-bearing chunk needs explicit rectangular embedding
                // and row-mask capability from both model and cache provider.
                // KNOWN LIMITATION (pre-existing; not changed by the timing
                // series): `chunkContext` is nil for `.causal` multimodal
                // input, so a causal span chunk classifies as text here —
                // packed without embedding splicing — and its launch stamp
                // records the path taken (`vision: false`). The shipped
                // causal model (Qwen) never reaches the packed cohort: the
                // recurrent/position gate below forces its solo path. Span
                // PRESENCE is `hasSpans(start:count:)` if this is revisited.
                let hasSpan =
                    multimodalByID[row.rec.id]?.chunkContext(
                        start: row.start, count: row.count) != nil
                if hasSpan && !canPackMultimodal { continue }
                // Recurrent packing v1 is text-only and position-free: rows
                // carrying explicit position state (vision MRoPE) take the
                // solo path rather than requiring stacked per-row positions.
                if (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil,
                    hasSpan || row.rec.request.positionState != nil
                {
                    continue
                }
                if let index = groups.firstIndex(where: {
                    $0.count == row.count
                        && (mixesSamples || $0.rows[0].samples == row.samples)
                }) {
                    groups[index].rows.append(row)
                } else {
                    groups.append(PackedGroup(count: row.count, rows: [row]))
                }
            }

            for group in groups where group.rows.count > 1 {
                var flatTokens: [Int32] = []
                flatTokens.reserveCapacity(group.rows.count * group.count)
                for row in group.rows {
                    flatTokens.append(
                        contentsOf: row.rec.tokens[row.start ..< row.start + row.count]
                            .map(Int32.init))
                }
                let inputs = MLXArray(flatTokens).reshaped([group.rows.count, group.count])
                let diagnosticOffsets =
                    logitDiagnostic == nil
                    ? nil
                    : group.rows.map {
                        Self.positionOffset(kvStates[$0.rec.id]!)
                    }
                let caches = eagerCaches(rowStates: group.rows.map { kvStates[$0.rec.id]! })
                let groupSamples = group.rows.contains(where: \.samples)
                let requirement: CBv2PrefillRequirement =
                    groupSamples ? .lastPositionLogits : .evaluationOnly
                let spanContexts = group.rows.map {
                    multimodalByID[$0.rec.id]?.chunkContext(
                        start: $0.start, count: $0.count)
                }
                let output: MLXArray
                if spanContexts.contains(where: { $0 != nil }) {
                    output = try packedMultimodalChunksForward(
                        tokens: inputs,
                        starts: group.rows.map(\.start),
                        multimodal: group.rows.map { multimodalByID[$0.rec.id] },
                        spanContexts: spanContexts,
                        caches: caches,
                        requirement: requirement)
                } else if (model as? any CBv2RecurrentSteppableModel)?
                    .recurrentStateSpec != nil
                {
                    // Recurrent packed cohort: `targetForward` binds one
                    // recurrent state per row (row order == ids order), the
                    // prefill seam narrows, and each row's staged state
                    // evaluation is committed exactly as on the solo path.
                    let forward = try targetForward(
                        tokens: inputs, caches: caches,
                        ids: group.rows.map(\.rec.id),
                        requirement: requirement)
                    output = forward.logits
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                    cacheInnerState.append(contentsOf: forward.innerState)
                } else {
                    output = try prefillOutput(
                        tokens: inputs, inputEmbeddings: nil, caches: caches,
                        requirement: requirement)
                }
                cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))

                if groupSamples {
                    if mixesSamples, group.rows.contains(where: { !$0.samples }) {
                        // Mixed sample flags: only rows whose chunk reaches
                        // their prompt frontier sample; the rest ride the same
                        // rectangular trunk and keep its KV writes.
                        let sampleIndices = group.rows.indices.filter { group.rows[$0].samples }
                        let sampleRows = sampleIndices.map { group.rows[$0] }
                        if let diagnosticOffsets {
                            for index in sampleIndices {
                                let row = group.rows[index]
                                if let packet = makeLogitDiagnostic(
                                    logits: output[index], requestID: row.rec.id,
                                    outputIndex: row.rec.generatedTokenCount, phase: "prefill",
                                    batchIndex: index, batchSize: group.rows.count,
                                    seedToken: row.rec.tokens[row.start + row.count - 1],
                                    cacheOffset: diagnosticOffsets[index])
                                {
                                    logitDiagnostics.append(packet)
                                }
                            }
                        }
                        if let capture = prefillFrontierCapture() {
                            for index in sampleIndices {
                                capture(group.rows[index].rec.id, output[index])
                            }
                        }
                        let sampleLogits = take(
                            output, MLXArray(sampleIndices.map { Int32($0) }), axis: 0)
                        let nonFinite = CBv2NonFiniteLogits.flags(sampleLogits)
                        let sampled = sampler.sample(
                            logits: sampleLogits,
                            params: sampleRows.map(\.rec.request.sampling),
                            requestIDs: sampleRows.map(\.rec.id),
                            stepIndex: stepCount,
                            pendingSampledTokens: nil,
                            rowContext: { sampleRows.map { Self.samplerRow($0.rec) } })
                        for (sampleIndex, row) in sampleRows.enumerated() {
                            prefillSampled[row.rec.id] = sampled[sampleIndex ..< sampleIndex + 1]
                            prefillNonFinite[row.rec.id] =
                                nonFinite[sampleIndex ..< sampleIndex + 1]
                        }
                        if let stepLogprobs = sampler.takeStepLogprobs() {
                            logprobSegments.append(stepLogprobs)
                        }
                        // Keep the non-sampling rows' KV writes in this
                        // evaluation root: a small slice of output (the graph
                        // already projects every packed row).
                        evalTargets.append(output[0..., 0 ..< 1])
                    } else {
                        if let diagnosticOffsets {
                            for (index, row) in group.rows.enumerated() {
                                if let packet = makeLogitDiagnostic(
                                    logits: output[index], requestID: row.rec.id,
                                    outputIndex: row.rec.generatedTokenCount, phase: "prefill",
                                    batchIndex: index, batchSize: group.rows.count,
                                    seedToken: row.rec.tokens[row.start + row.count - 1],
                                    cacheOffset: diagnosticOffsets[index])
                                {
                                    logitDiagnostics.append(packet)
                                }
                            }
                        }
                        // Parity seam: the frontier logits, as this backend
                        // computed them, BEFORE the sampler touches them.
                        if let capture = prefillFrontierCapture() {
                            for (index, row) in group.rows.enumerated() {
                                capture(row.rec.id, output[index])
                            }
                        }
                        let nonFinite = CBv2NonFiniteLogits.flags(output)
                        let sampled = sampler.sample(
                            logits: output,
                            params: group.rows.map(\.rec.request.sampling),
                            requestIDs: group.rows.map(\.rec.id),
                            stepIndex: stepCount,
                            pendingSampledTokens: nil,
                            rowContext: { group.rows.map { Self.samplerRow($0.rec) } })
                        for (index, row) in group.rows.enumerated() {
                            prefillSampled[row.rec.id] = sampled[index ..< index + 1]
                            prefillNonFinite[row.rec.id] = nonFinite[index ..< index + 1]
                        }
                        if let stepLogprobs = sampler.takeStepLogprobs() {
                            logprobSegments.append(stepLogprobs)
                        }
                    }
                } else {
                    // One handle commits the whole rectangular trunk and
                    // every participating row's KV writes.
                    evalTargets.append(output)
                }
                packedIDs.formUnion(group.rows.map(\.rec.id))
                for (index, row) in group.rows.enumerated() {
                    // Admission can run while this graph is in flight. The
                    // already-launched packed range cannot yield a later
                    // recurrent checkpoint, even before capture finalizes.
                    row.rec.shortCheckpointCaptureDisarmed = true
                    row.rec.stampPrefillChunkLaunch(
                        tokens: row.count, packed: true, vision: spanContexts[index] != nil,
                        stripe: false, launchNanos: wallStartedNanos)
                }
                // Evidence, recorded where the rectangular forward actually
                // happened — never at the capability gate.
                packedPrefillRowsExecuted += group.rows.count
                packedPrefillGroupsExecuted += 1
            }
        }

        for row in work where !row.isDecode {
            let rec = row.rec
            if packedIDs.contains(rec.id) { continue }
            let slice = rec.tokens[row.start ..< row.start + row.count]
            let inputs = MLXArray(slice.map(Int32.init)).reshaped([1, row.count])
            let diagnosticOffset =
                logitDiagnostic == nil ? 0 : Self.positionOffset(kvStates[rec.id]!)
            let caches = eagerCaches(rowStates: [kvStates[rec.id]!])
            let requirement: CBv2PrefillRequirement =
                row.samples ? .lastPositionLogits : .evaluationOnly
            let output: MLXArray
            // ONE `multimodalByID` lookup per prefill row, reused below; the
            // span test iterates spans without allocating and runs only for
            // rows that carry multimodal input.
            let multimodal = multimodalByID[rec.id]
            let visionChunk = multimodal?.hasSpans(start: row.start, count: row.count) ?? false
            let certified: CBv2CertifiedTokenRequest? =
                row.samples && !visionChunk
                ? prefillCertifiedTokenRequest(for: rec)
                : nil
            let positions = rec.request.positionState?.promptSlice(
                row.start ..< row.start + row.count)
            let sliceContinuation = pendingPrefillSlices[rec.id] != nil
            if !sliceContinuation {
                rec.stampPrefillChunkLaunch(
                    tokens: row.count, packed: false, vision: visionChunk,
                    stripe: !visionChunk && row.count > scheduler.config.prefillChunkSize,
                    launchNanos: wallStartedNanos)
            }
            var sliceFinished = true
            var rowWasSliced = false
            var rowSliceRoots: [MLXArray] = []
            if sliceContinuation
                || layerSliceEligible(
                    rec: rec, hasMultimodal: visionChunk, hasPositions: positions != nil,
                    count: row.count, hasDecodeCompany: !decodeRows.isEmpty)
            {
                cbv2LayerSliceLog(
                    "mixed slice start=\(row.start) count=\(row.count) cont=\(sliceContinuation) decodeRows=\(decodeRows.count) work=\(work.count) samples=\(row.samples)"
                )
                let sliced = try runLayerSliceForward(
                    rec: rec, inputs: inputs, caches: caches, positionIds: positions,
                    requirement: requirement, forMTPHistory: false,
                    start: row.start, count: row.count, chunkSamples: row.samples)
                output = sliced.output
                cacheInnerState.append(contentsOf: sliced.roots)
                rowSliceRoots = sliced.roots
                rowWasSliced = true
                mixedPrefillSliceRan = true
                recurrentEvaluations[rec.id] = sliced.evaluation
                sliceFinished = sliced.finished
                if !sliceFinished { unfinishedSliceIDs.insert(rec.id) }
            } else if visionChunk, let multimodal {
                // Vision chunk (contains image spans): the NEW pinned path —
                // spliced input embeddings + span attention masks. Chunks of
                // the SAME request without spans fall through to the
                // untouched text path (pure function of has-spans).
                let forward = try multimodalChunkForward(
                    tokens: inputs, start: row.start, count: row.count,
                    id: rec.id, multimodal: multimodal, caches: caches,
                    requirement: requirement)
                output = forward.output
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
                cacheInnerState.append(contentsOf: forward.innerState)
            } else {
                if (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
                    || positions != nil
                {
                    let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try targetForward(
                            tokens: inputs, caches: caches, ids: [rec.id],
                            positionIds: positions, requirement: requirement)
                    }
                    output = forward.logits  // already narrowed by targetForward
                    cacheInnerState.append(contentsOf: forward.innerState)
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                } else {
                    output = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try prefillOutput(
                            tokens: inputs, inputEmbeddings: nil, caches: caches,
                            requirement: requirement)
                    }
                }
            }
            let rowInnerState = eagerCacheInnerState(caches)
            cacheInnerState.append(contentsOf: rowInnerState)
            if rowWasSliced {
                evalTargets.append(contentsOf: rowSliceRoots)
                evalTargets.append(contentsOf: rowInnerState)
            }
            if !sliceFinished {
                evalTargets.append(output)
                continue
            }
            if row.samples {
                if let certified, let tokens = certified.tokens, let flags = certified.nonFinite {
                    prefillSampled[rec.id] = tokens
                    prefillNonFinite[rec.id] = flags
                    noteCertifiedStep(certified)
                } else {
                    if logitDiagnostic != nil,
                        let packet = makeLogitDiagnostic(
                            logits: output[0], requestID: rec.id,
                            outputIndex: rec.generatedTokenCount, phase: "prefill",
                            batchIndex: 0, batchSize: 1,
                            seedToken: rec.tokens[row.start + row.count - 1],
                            cacheOffset: diagnosticOffset)
                    {
                        logitDiagnostics.append(packet)
                    }
                    if let capture = prefillFrontierCapture() {
                        capture(rec.id, output[0])
                    }
                    prefillNonFinite[rec.id] = CBv2NonFiniteLogits.flags(output)
                    prefillSampled[rec.id] = sampler.sample(
                        logits: output,
                        params: [rec.request.sampling],
                        requestIDs: [rec.id],
                        stepIndex: stepCount,
                        pendingSampledTokens: nil,
                        rowContext: { [Self.samplerRow(rec)] })
                    if let stepLogprobs = sampler.takeStepLogprobs() {
                        logprobSegments.append(stepLogprobs)
                    }
                }
            } else {
                // Cheap handle that forces this chunk's graph (incl. KV
                // writes) without materializing full logits on the host.
                evalTargets.append(output)
            }
        }

        // Assemble sampled tokens in plan order so a following pure-decode
        // plan (same membership, same order) can chain off this array.
        var pieces: [MLXArray] = []
        var flagPieces: [MLXArray] = []
        var sampledRows: [CBv2RequestID] = []
        var decodeIdx = 0
        for row in work {
            if row.isDecode {
                pieces.append(decodeSampled![decodeIdx ..< decodeIdx + 1])
                flagPieces.append(decodeNonFinite![decodeIdx ..< decodeIdx + 1])
                decodeIdx += 1
                sampledRows.append(row.rec.id)
            } else if let s = prefillSampled[row.rec.id] {
                pieces.append(s)
                flagPieces.append(prefillNonFinite[row.rec.id]!)
                sampledRows.append(row.rec.id)
            }
        }
        let sampledTokens: MLXArray? =
            pieces.isEmpty ? nil : (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0))
        let sampledReadback = sampledTokens.map {
            CBv2NonFiniteLogits.readback(
                tokens: $0,
                flags: flagPieces.count == 1 ? flagPieces[0] : concatenated(flagPieces, axis: 0))
        }

        scheduler.markPendingSamples(ids: sampledRows)
        let rawAttention = attentionPacket?.takePendingForward()
        var toEval = evalTargets
        if let mtpOrdinaryHistory { toEval.append(mtpOrdinaryHistory.hidden) }
        if let rawAttention { toEval.append(contentsOf: rawAttention.evaluationTargets) }
        for packet in logitDiagnostics { toEval.append(contentsOf: packet.evaluationTargets) }
        if let sampledTokens { toEval.append(sampledTokens) }
        if let sampledReadback { toEval.append(sampledReadback) }
        for segment in logprobSegments { toEval.append(contentsOf: segment.evalTargets) }
        if !cacheInnerState.isEmpty {
            toEval.append(contentsOf: cacheInnerState)
            offsetChainEvalSteps += 1
        }
        let step = CBv2InFlightStep(
            assignments: work.map { (id: $0.rec.id, numTokens: $0.count) },
            participants: Set(work.map(\.rec.id)),
            sampledRows: sampledRows,
            sampledTokens: sampledTokens,
            sampledReadback: sampledReadback,
            evalTargets: evalTargets,
            computedRanges: Dictionary(
                uniqueKeysWithValues: work.filter { !unfinishedSliceIDs.contains($0.rec.id) }
                    .map { ($0.rec.id, $0.start ..< ($0.start + $0.count)) }),
            wallStartedNanos: wallStartedNanos)
        step.mixedPrefillSliceRan = mixedPrefillSliceRan
        step.logprobSegments = logprobSegments
        step.logitDiagnostics = logitDiagnostics
        step.attentionMetadata = attentionMetadata?.takePendingForward()
        step.attentionPacket = rawAttention
        step.recurrentEvaluations = recurrentEvaluations
        step.mtpOrdinaryHistory = mtpOrdinaryHistory
        if hybridPrefixCache != nil || completeCheckpointCapture != nil {
            step.packedPrefixRows = packedIDs
            step.recurrentCheckpointChunkSizes = Dictionary(
                uniqueKeysWithValues: work.map { ($0.rec.id, $0.rec.plannedPrefillChunkSize) })
        }
        toEval.append(contentsOf: try prepareHistoricalCheckpoints(step))
        if let attentionWork {
            try attentionWork.seal()
            toEval.append(contentsOf: attentionWork.evaluationTargets)
        }
        retainNativeWork(toEval, owners: [step])
        try requireNativeWork()
        if let attentionWork {
            try withError { fault in
                asyncEval(toEval)
                try fault.check()
            }
            attentionWork.publish()
            step.pagedAttentionWork = attentionWork
        } else if step.historicalCheckpoints.isEmpty {
            asyncEval(toEval)
        } else {
            do { try withError { asyncEval(toEval) } } catch {
                // The step retains each capture permit until every borrowed
                // root on this launch stack has gone. Runtime failure then
                // retires KV through the existing cohort boundary.
                toEval.removeAll()
                throw error
            }
        }
        try nativeWorkSubmitted()
        step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
        step.forwardShapes = shapes
        shapes?.attach()
        return step
    }

    func narrowPrefillOutput(
        _ logits: MLXArray, requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        switch requirement {
        case .evaluationOnly: return logits[0..., -1, 0 ..< 1]
        case .lastPositionLogits: return logits[0..., -1, 0...]
        }
    }

    // MARK: Vision prefill (span-containing chunks only)

    /// Forward one span-containing prefill chunk: splice the request's image
    /// embeddings over the scaled text embeddings, bind the chunk's span
    /// mask context to every layer cache for the duration of the graph
    /// build, and run the model's embedding forward. The context is unbound
    /// before returning, so every other computation (decode, text chunks,
    /// batchmates) sees nil — the mask can only ever apply to this one
    /// request's [1, chunk] rows.
    ///
    /// A 1-TOKEN chunk (`count == 1`) still splices its image embedding, but
    /// is NOT span-mask-bound: a chunk that small can only contain a
    /// length-1 block (blocks never split across chunks), and bidirectional
    /// attention within a single-token block is a no-op — the token attends
    /// only itself, identical under causal. Binding would trip the
    /// attention path's `L > 1` span precondition, so it is skipped
    /// (PR review: reachable via a length-1 span landing in a trailing
    /// 1-token prefill chunk).
    func multimodalChunkForward(
        tokens: MLXArray, start: Int, count: Int,
        id: CBv2RequestID, multimodal: CBv2ResolvedMultimodal,
        caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) throws -> (
        output: MLXArray,
        recurrent: [CBv2RequestID: CBv2RecurrentStateEvaluation],
        innerState: [MLXArray]
    ) {
        guard let mmModel = model as? CBv2MultimodalSteppableModel else {
            // Unreachable: EngineV2.submit gates multimodal requests on this
            // capability before they ever reach the scheduler.
            preconditionFailure(
                "CBv2 multimodal chunk reached a model without embedding-forward support")
        }
        let textEmbeddings = mmModel.embedPromptTokens(tokens)
        let spliced = CBv2MultimodalPlan.spliceEmbeddings(
            textEmbeddings: textEmbeddings,
            chunkStart: start,
            spans: multimodal.spansInChunk(start: start, count: count))
        let spanContext = multimodal.chunkContext(start: start, count: count)
        let bindables =
            spanContext != nil && count > 1
            ? caches.compactMap { $0 as? CBv2SpanMaskBinding } : []
        for bindable in bindables { bindable.bindSpanContext(spanContext) }
        defer { for bindable in bindables { bindable.bindSpanContext(nil) } }
        let positions = scheduler.record(for: id)?.request.positionState?.promptSlice(
            start ..< start + count)
        let deepstack = multimodal.deepstackInChunk(
            start: start, count: count, hidden: spliced.dim(-1), dtype: spliced.dtype)
        if !deepstack.isEmpty {
            precondition(
                (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec == nil,
                "CBv2 DeepStack currently supports attention-only models")
            guard let deepstackModel = model as? CBv2DeepstackMultimodalSteppableModel
            else {
                preconditionFailure(
                    "CBv2 DeepStack embeddings reached an unsupported model")
            }
            let full = try checkedModelForward(phase: .prefill) {
                deepstackModel.forward(
                    tokens: tokens,
                    inputEmbeddings: spliced,
                    deepstackEmbeddings: deepstack,
                    caches: caches,
                    positionIds: positions)
            }
            return (
                narrowPrefillOutput(full, requirement: requirement),
                [:], []
            )
        }
        if (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec == nil,
            positions == nil
        {
            return (
                try prefillOutput(
                    tokens: tokens, inputEmbeddings: spliced, caches: caches,
                    requirement: requirement),
                [:], []
            )
        }
        let forward = try targetForward(
            tokens: tokens, caches: caches, ids: [id],
            positionIds: positions, inputEmbeddings: spliced,
            requirement: requirement)
        return (forward.logits, forward.recurrent, forward.innerState)
    }

    /// The inputs `multimodalChunkForward` (image rows) or `targetForward` (none)
    /// gives the model for this piece of a causal-image prompt.
    func mediaPromptPiece(_ tokens: MLXArray, start: Int, id: CBv2RequestID) -> CBv2PromptPiece {
        let count = tokens.dim(1)
        let positions = scheduler.record(for: id)?.request.positionState?.promptSlice(
            start ..< start + count)
        var embeddings: MLXArray?
        if let multimodal = multimodalByID[id], multimodal.hasSpans(start: start, count: count) {
            guard let mmModel = model as? CBv2MultimodalSteppableModel else {
                preconditionFailure(
                    "CBv2 multimodal chunk reached a model without embedding-forward support")
            }
            embeddings = CBv2MultimodalPlan.spliceEmbeddings(
                textEmbeddings: mmModel.embedPromptTokens(tokens), chunkStart: start,
                spans: multimodal.spansInChunk(start: start, count: count))
        }
        return CBv2PromptPiece(
            tokens: tokens, embeddings: embeddings, positionIds: positions,
            textPositions: qwen4TextPositions(positions))
    }

    /// Rectangular counterpart of `multimodalChunkForward`. Each row keeps
    /// its own token embeddings, image splice coordinates, KV state, and
    /// optional span mask while the model traverses the cohort layer-major.
    func packedMultimodalChunksForward(
        tokens: MLXArray,
        starts: [Int],
        multimodal: [CBv2ResolvedMultimodal?],
        spanContexts: [CBv2SpanChunkContext?],
        caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) throws -> MLXArray {
        guard let mmModel = model as? CBv2MultimodalSteppableModel else {
            preconditionFailure(
                "CBv2 packed multimodal chunk reached a model without embedding-forward support")
        }
        let batch = tokens.dim(0)
        let count = tokens.dim(1)
        precondition(
            starts.count == batch && multimodal.count == batch
                && spanContexts.count == batch,
            "CBv2 packed multimodal metadata must match batch \(batch)")

        let textEmbeddings = mmModel.embedPromptTokens(tokens)
        var embeddingRows: [MLXArray] = []
        embeddingRows.reserveCapacity(batch)
        for index in 0 ..< batch {
            let textRow = textEmbeddings[index ..< index + 1]
            if spanContexts[index] != nil, let rowMultimodal = multimodal[index] {
                embeddingRows.append(
                    CBv2MultimodalPlan.spliceEmbeddings(
                        textEmbeddings: textRow,
                        chunkStart: starts[index],
                        spans: rowMultimodal.spansInChunk(
                            start: starts[index], count: count)))
            } else {
                embeddingRows.append(textRow)
            }
        }
        let spliced = concatenated(embeddingRows, axis: 0)

        let bindables =
            count > 1 ? caches.compactMap { $0 as? CBv2PackedSpanMaskBinding } : []
        precondition(
            count == 1 || bindables.count == caches.count,
            "CBv2 packed multimodal prefill requires per-row span binding on every cache")
        for bindable in bindables { bindable.bindSpanContexts(spanContexts) }
        defer { for bindable in bindables { bindable.bindSpanContexts(nil) } }
        return try prefillOutput(
            tokens: tokens, inputEmbeddings: spliced, caches: caches,
            requirement: requirement)
    }

    // MARK: Finalization (deferred stop detection)

    private func finalize(_ step: CBv2InFlightStep, now: ContinuousClock.Instant) {
        defer { publishPromptRoom() }
        // Registered before the other defers so it runs last, after the native
        // commit lock is released and the retirement group depth unwinds.
        var finishAllocatorGovernor = false
        defer {
            if finishAllocatorGovernor { finishAllocatorGovernorStep(step) }
        }
        let finalizeStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        defer {
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.finalize.total", seconds: lmWallTimeNow() - finalizeStart)
            }
        }
        let profileFinalizeStart = engineProfiler.beginProfile(.finalize)
        engineProfiler.noteProfileEvent(.finalizeEntered)
        defer { engineProfiler.endProfile(.finalize, startedAt: profileFinalizeStart) }
        if nativeShutdownState != nil { nativeRetirementGroupDepth += 1 }
        defer { if nativeShutdownState != nil { nativeRetirementGroupDepth -= 1 } }
        // Associate real range work before any completion/retirement decision.
        // All range arrays/reservations were already native-root/loan retained
        // before encoding; this only binds request acknowledgement lifetimes.
        step.mimoKeyRangeWork.append(
            contentsOf: takeMiMoKeyRangeWork(
                rootIDs: step.nativeRootIDs, requests: step.participants))
        // Keep the in-flight owner before any blocking read. Existing successful
        // array/future readbacks supply baseline completion; extra state has
        // its own required completion below, never an inferred empty counter.
        if let handle = retainNativeWork([], owners: [step]) { step.nativeRootIDs.append(handle) }
        guard nativeShutdownState?.mayExecute != false else { return }
        // THE host sync — overlapped with the successor step's GPU work when
        // chained. All-prefill steps block on their eval targets instead so
        // graph pipelining stays bounded at two steps.
        let profileReadbackStart = engineProfiler.beginProfile(.finalizeReadback)
        let readbackStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        var host: [Int32] = []
        var nonFiniteIndices = Set<Int>()
        func readback() {
            if let readback = step.sampledReadback {
                CBv2ReadbackSpin.spinUntilAvailable([readback])
                (host, nonFiniteIndices) = CBv2NonFiniteLogits.split(
                    readback.asArray(Int32.self), rows: step.sampledRows.count)
                CBv2CoreInstrumentation.recordHostSync()
                if step.mixedPrefillSliceRan, !step.evalTargets.isEmpty {
                    eval(step.evalTargets)
                }
            } else if !step.evalTargets.isEmpty {
                eval(step.evalTargets)
                CBv2CoreInstrumentation.recordHostSync()
            }
        }
        var pagedAttentionFailure: Error?
        if let work = step.pagedAttentionWork {
            do {
                if nativeShutdownState != nil {
                    guard completedNativeReadback(readback) else {
                        work.failCompletion()
                        return
                    }
                } else {
                    try withError { fault in
                        readback()
                        try fault.check()
                    }
                }
                try work.finishEvaluation()
            } catch {
                work.failCompletion()
                if nativeShutdownState != nil {
                    failNativeCompletion(.nativeWorkFailed)
                    return
                }
                pagedAttentionFailure = error
                step.discard.formUnion(step.participants)
                host = Array(repeating: Int32(0), count: step.sampledRows.count)
                nonFiniteIndices.removeAll()
            }
        } else {
            guard completedNativeReadback(readback) else { return }
        }
        do {
            // Outside beginCommit. Required roots include otherwise-unused
            // custom outputs/sentinels, not merely the sampled scalar.
            for work in step.mimoKeyRangeWork { try work.finishEvaluation() }
        } catch {
            for work in step.mimoKeyRangeWork { work.failCompletion() }
            failNativeCompletion(.nativeWorkFailed)
            return
        }
        do { try step.nativePagedMTPWork?.finishEvaluation() } catch {
            step.nativePagedMTPWork?.fail()
            failNativeCompletion(.nativeWorkFailed)
            return
        }
        finishStatefulMTPEvaluation(step)
        var assistantCopyFailure: MLXError?
        do { try captureSettledHistoricalAssistants(step) } catch {
            if nativeShutdownState != nil {
                failNativeCompletion(.nativeWorkFailed)
                return
            }
            switch Self.settledAssistantCopyFailure(
                error, keepsDonorStep: refusedAssistantCopyKeepsDonorStep)
            {
            case .discardCheckpointRows:
                step.discard.formUnion(step.historicalCheckpoints.keys)
            case .failCohort:
                // A device error fails the cohort exactly as a failed
                // checkpoint copy does at commit (`historicalFailure`):
                // discarded, then finished with an error.
                assistantCopyFailure = error as? MLXError
                step.discard.formUnion(step.participants)
            case .dropCheckpoints:
                // Any other refusal loses only the checkpoints. Discarding a
                // live donor's step would roll back its recurrent state while
                // its KV writes and scheduler progress stand.
                for candidate in step.historicalCheckpoints.values.joined() {
                    completeCheckpointCapture?.events.record(
                        .assistantCaptureRefused, position: candidate.position, error: error)
                    completeCheckpointCapture?.discardHistorical(candidate)
                }
                step.historicalCheckpoints.removeAll()
            }
        }
        if nativeCompletePrefixContract != nil {
            guard nativeShutdownState?.mayExecute == true else { return }
            do { try nativeHistoricalMTPCaptureBeforeCommit?(step) } catch {
                failNativeCompletion(.nativeWorkFailed)
                return
            }
            guard finishHistoricalCheckpointCopiesForNative(step) else { return }
        }
        var nativeCommitHeld = false
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { return }
            nativeCommitHeld = true
        }
        defer { if nativeCommitHeld { nativeShutdownState?.endCommit() } }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.readback.wait", seconds: lmWallTimeNow() - readbackStart)
        }
        // THE one unconditional timing read of finalize: the readback-done
        // instant. Every per-row stamp below, the cumulative step wall, and
        // finishes driven by this finalize reuse it (no per-row reads).
        let readbackDoneNanos = DispatchTime.now().uptimeNanoseconds
        step.readbackDoneNanos = readbackDoneNanos
        engineProfiler.endProfile(
            .finalizeReadback, startedAt: profileReadbackStart, endedAt: readbackDoneNanos)
        engineProfiler.noteProfileEvent(.readbackCompleted)
        for observation in step.cancelledPrefillCompletions {
            observation.publish(readbackDoneNanos: readbackDoneNanos)
        }
        step.cancelledPrefillCompletions.removeAll()
        stepWallNanosTotal = Self.saturatingAdd(
            stepWallNanosTotal, readbackDoneNanos &- step.wallStartedNanos)
        finalizeClockNanos = readbackDoneNanos
        defer { finalizeClockNanos = 0 }
        let tokenProducingRows = step.tokenProducingRows
        step.nonFiniteFailures = Set(nonFiniteIndices.map { step.sampledRows[$0] })
        if !step.sampledRows.isEmpty {
            var tokens = host.map(Int.init)
            var ids = step.sampledRows
            if grammarMTPEnabled, !nonFiniteIndices.isEmpty {
                // Opted-in rows can seed or fall back to ordinary decoding.
                // A failed raw-logit sample must not advance their grammar.
                let kept = ids.indices.filter { index in
                    !nonFiniteIndices.contains(index)
                        || scheduler.record(for: ids[index])?.request.tokenConstraint == nil
                }
                tokens = kept.map { tokens[$0] }
                ids = kept.map { ids[$0] }
            }
            sampler.confirmSampledTokens(tokens, requestIDs: ids)
        }

        // Recurrent state follows the same one-step-late transaction as KV.
        // A discarded chained successor never becomes visible: rollback pops
        // exactly its newest generation, restoring the prior conv/SSM arrays.
        for (id, evaluation) in step.recurrentEvaluations {
            do {
                if step.discard.contains(id) {
                    try evaluation.rollback()
                } else {
                    try evaluation.commit()
                }
            } catch {
                preconditionFailure("CBv2 recurrent finalization failed for \(id): \(error)")
            }
        }

        let historicalFailure = commitHistoricalCheckpoints(step) ?? assistantCopyFailure
        captureRecurrentCheckpoints(step)

        // Pre-eviction window views are step-scoped, not paused/retired request
        // state. Sharing layers and historical copies have consumed them now.
        // Exact offsets protect any already-launched chained successor; staged
        // MTP rows keep their own rollback/commit lifetime instead.
        for (id, range) in step.computedRanges {
            let rows = step.deferredReleases.first { $0.id == id }?.state ?? kvStates[id]
            for row in rows ?? [] {
                (row as? CBv2WindowedSequenceKV)?
                    .retireBorrowableChunkViews(afterFencedPosition: range.upperBound)
            }
        }

        // Publish only the exact work THIS finalized step launched. In the
        // chained path scheduler.numComputedTokens already includes N+1 here,
        // so consulting scheduler state would expose in-flight KV. MTP verify
        // rows wait for their accept/reject rollback below; every other row is
        // final after the host sync and recurrent commit above.
        let verifyRows = step.mtpRound?.verify?.rows ?? []
        // Publication and emitted-token accounting must exclude the same verify rows.
        // Keep the single-stream path free of set allocation.
        let singleVerifyID = verifyRows.count == 1 ? verifyRows.first?.id : nil
        let mtpVerifyIDs: Set<CBv2RequestID> =
            verifyRows.count > 1 ? Set(verifyRows.map(\.id)) : []
        func isVerifyRow(_ id: CBv2RequestID) -> Bool {
            if let singleVerifyID { return id == singleVerifyID }
            return mtpVerifyIDs.contains(id)
        }
        if step.computedRanges.count != 1 || singleVerifyID == nil
            || step.computedRanges.first?.key != singleVerifyID
        {
            for (id, range) in step.computedRanges
            where !step.discard.contains(id) && !isVerifyRow(id)
                && !step.nonFiniteFailures.contains(id)
            {
                // A chained-plan preemption may already have detached this row
                // from `kvStates`, but the finalized step still owns the exact
                // state through `deferredReleases`. Publish before that fence
                // releases the pages so the completed prefix remains reusable.
                let detachedState = step.deferredReleases.first { $0.id == id }?.state
                publishFinalizedResidentBlocks(
                    requestID: id, safeComputedEnd: range.upperBound,
                    state: detachedState)
            }
        }

        // Materialize any lazy logprob gathers at this same boundary (they
        // rode the step's asyncEval, so this reads back finished results —
        // no extra GPU work, and only when a row asked for logprobs).
        var logprobsByID: [CBv2RequestID: CBv2TokenLogprob] = [:]
        if !step.logprobSegments.isEmpty {
            var tokenByID: [CBv2RequestID: Int] = [:]
            for (i, id) in step.sampledRows.enumerated() { tokenByID[id] = Int(host[i]) }
            for segment in step.logprobSegments {
                let sampledTokens = segment.rows.map { tokenByID[$0] ?? -1 }
                let assembled = CBv2Logprobs.assemble(
                    segment.gathered, sampledTokens: sampledTokens,
                    topLogprobsPerRow: segment.topLogprobsPerRow)
                for (row, logprob) in zip(segment.rows, assembled) {
                    if let logprob { logprobsByID[row] = logprob }
                }
            }
        }

        var finalizedPlainWork = false
        var finalizedPlainRowCount = 0
        var committedPlainRows: [CBv2RequestID] = []
        var prefillCompletedIDs: [CBv2RequestID] = []
        let mtpSeedIDs = Set(step.mtpRound?.seedRows.map(\.id) ?? [])
        var deferredMTPFinishes: [CBv2RequestID: CBv2FinishReason] = [:]

        func finishPlainRow(_ id: CBv2RequestID, reason: CBv2FinishReason) {
            if mtpSeedIDs.contains(id) {
                deferredMTPFinishes[id] = reason
            } else {
                finishRequest(id, reason: reason)
            }
        }
        for (i, id) in step.sampledRows.enumerated() {
            if step.discard.contains(id) { continue }
            guard let rec = scheduler.record(for: id) else { continue }
            // The token was sampled from invalid logits: emit nothing.
            if nonFiniteIndices.contains(i) {
                nonFiniteSampledFailures += 1
                finishPlainRow(id, reason: CBv2NonFiniteLogits.finishReason)
                continue
            }
            if let failure = sampler.reasoningBudgetFailure(for: id) {
                finishPlainRow(id, reason: .error(failure))
                continue
            }
            finalizedPlainWork = true
            finalizedPlainRowCount += 1
            let token = Int(host[i])
            for packet in step.logitDiagnostics where packet.requestID == id {
                packet.seedToken = rec.tokens.last
                packet.reconcile(accepted: 0, confirmed: 1, drafts: [], targets: [token])
            }
            if let metadata = step.attentionMetadata,
                metadata.state.configuration.requestID == id.raw
            {
                metadata.state.confirm(
                    requestID: id.raw, outputIndex: rec.generatedTokenCount,
                    seed: rec.tokens.last, target: token)
            }
            if let packet = step.attentionPacket,
                packet.state.configuration.requestID == id.raw
            {
                packet.state.metadata.confirm(
                    requestID: id.raw, outputIndex: rec.generatedTokenCount,
                    seed: rec.tokens.last, target: token)
            }
            let firstToken = rec.generatedTokenCount == 0
            scheduler.recordSampled(id: id, token: token)
            if mtp?.emittedAccountingEnabled == true, !isVerifyRow(id) {
                mtp?.recordPlainEmittedToken()
            }
            // Timing stamps on the record already in hand (field writes on
            // an existing object; the instant is the readback read above).
            rec.recordStepParticipation(step: step, batchRows: tokenProducingRows)
            rec.stampTokenConfirmation(readbackDoneNanos: readbackDoneNanos)
            if firstToken {
                rec.stampFirstToken(readbackDoneNanos: readbackDoneNanos)
                stampMTPIneligibility(rec)
                publishPrefillCompletion(rec)
                prefillCompletedIDs.append(id)
            } else {
                rec.timing.decodeSteps &+= 1
                decodeRowsTotal = Self.saturatingAdd(decodeRowsTotal, 1)
            }
            step.forwardShapes?.confirmTokens(
                row: ObjectIdentifier(rec), firstToken: firstToken,
                count: 1, nanos: readbackDoneNanos)
            if let constraintFailure = sampler.tokenConstraintFailure(for: id) {
                finishRequest(id, reason: .error(constraintFailure))
                continue
            }

            // A stop TOKEN's text is never emitted (OpenAI behavior: the
            // stop token terminates the stream and its rendering is
            // excluded from content). It still counts toward
            // usage.completionTokens (recordSampled above) and still rides
            // in the delta's raw `tokens` — see the CBv2Event.delta doc.
            // Skipping the detokenizer push keeps its held-back text
            // intact for the finish-time flush.
            let isStopToken = rec.request.stopTokens.contains(token)
            if !isStopToken { committedPlainRows.append(id) }
            let detokenizer = detokenizers[id]
            let logprobs = logprobsByID[id].map { [$0] }

            // Stop-string detection needs the holdback scan synchronously to
            // gate the deterministic one-step-late `.stop` finish; passthrough
            // requests can't stop on a string, so their decode + emit move
            // OFF the step thread (finding 2 — detokQueue). The buffer slot
            // is charged NOW, on the engine thread (`reserveEmission`), so
            // the backpressure pause still gates this request's scheduling
            // even though the emit itself is deferred — otherwise a slow
            // detokenizer/consumer could not fill the bounded buffer until
            // the queued blocks ran, and generation would run unbounded
            // ahead of it (PR#62 review).
            var matchedStopString = false
            if rec.request.stopStrings.isEmpty {
                let stream = stream(for: id)
                // First token only: arm the detok-delay probe under the
                // reservation's own lock acquisition (measured in `emit`).
                stream?.reserveEmission(
                    firstEmissionArmedNanos: firstToken ? readbackDoneNanos : 0)
                let trackedLoop = nativeShutdownState == nil ? nil : self
                enqueueDetokenization(owner: detokenizer) {
                    let text = isStopToken ? "" : (detokenizer?.push([token]) ?? "")
                    let publish: () -> Void = {
                        stream?.emit(
                            .delta(text: text, tokens: [token], logprobs: logprobs),
                            consumingReservation: true)
                    }
                    if let trackedLoop { _ = trackedLoop.nativeCommit(publish) } else { publish() }
                }
            } else {
                let detokStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
                var hostLoan: UUID?
                if let tracking = nativeShutdownState {
                    guard let loan = try? tracking.beginLoan(owner: detokenizer, duringDrain: true)
                    else { return }
                    hostLoan = loan
                    if nativeCommitHeld {
                        tracking.endCommit()
                        nativeCommitHeld = false
                    }
                }
                let text = isStopToken ? "" : (detokenizer?.push([token]) ?? "")
                if let tracking = nativeShutdownState {
                    // Fault retains the actual host owner/loan.
                    guard tracking.beginCommit() else { return }
                    nativeCommitHeld = true
                    if let hostLoan { tracking.endLoan(hostLoan) }
                }
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.detok.push", seconds: lmWallTimeNow() - detokStart)
                }
                let emitStart = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
                stream(for: id)?.emit(.delta(text: text, tokens: [token], logprobs: logprobs))
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.stream.emit", seconds: lmWallTimeNow() - emitStart)
                }
                matchedStopString = detokenizer?.matchedStopString ?? false
            }

            // Stop detection — one step late by construction. Deadlines are NO
            // LONGER checked here: a request that just produced a token is
            // making progress and must never be killed mid-generation. Lease
            // expiry is evaluated centrally in `processLeaseExpiry` at the top
            // of each step, and this confirmed token refreshes the decode lease
            // in `refreshProgressLeases` below.
            if isStopToken {
                finishPlainRow(id, reason: .stop)
            } else if matchedStopString {
                finishPlainRow(id, reason: .stop)
            } else if rec.generatedTokenCount >= rec.request.maxTokens {
                finishPlainRow(id, reason: .length)
            }
        }

        // Ordinary decode rows feed persistent MTP history from their
        // already-evaluated hidden, after the loop above confirmed tokens.
        finalizeMTPOrdinaryHistory(step)

        // MTP round steps: seed-carry capture + the verify accept-walk run
        // at this same host-sync boundary (their arrays rode the step's
        // asyncEval), AFTER the plain loop above (seed bonus tokens are
        // confirmed there) and BEFORE the fenced frees below.
        let canDeferTail =
            CBv2MTPPostVerifyOverlap.enabled
            && nativeShutdownState == nil
            && !draining
            && historicalFailure == nil
            && step.sampledRows.isEmpty
            && step.deferredReleases.isEmpty
            && step.logitDiagnostics.isEmpty
            && step.attentionMetadata == nil
            && step.attentionPacket == nil
            && step.pagedAttentionWork == nil
            && step.nativePagedMTPWork == nil
            && step.mimoKeyRangeWork.isEmpty
            && step.historicalCheckpoints.isEmpty
            && quantizedStoragePool == nil
            && deferredMTPFinishes.isEmpty
            && scheduler.runningCount == 1
            && scheduler.waitingCount == 0
        var deferredPostFinalize = false
        if step.mtpRound != nil {
            // MTP has its own existing readbacks; never wait under this lock.
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
            if nativeShutdownState != nil {
                nativeRetirementBoundaryForTesting?("beforeMTPFinalization", step)
            }
            deferredPostFinalize = CBv2StepProfiler.time("v2.mtp.finalize") {
                finalizeMTPRound(step, allowDeferPostFinalize: canDeferTail)
            }
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return }
                nativeCommitHeld = true
            }
        }
        if deferredPostFinalize {
            return
        }
        mtp?.recordCommittedDecodeBaseline(
            measurement: step.mtpMeasurement, completedAtNanos: readbackDoneNanos,
            sampledRows: step.sampledRows, finalizedPlainRowCount: finalizedPlainRowCount,
            // Only steady pipeline commits qualify. The final draining step
            // has no successor; stopped/cancelled rows mark it discarded.
            hasChainedSuccessor: inFlight?.chained == true
                && inFlight?.sampledRows == step.sampledRows
                && inFlight?.discard.isEmpty == true)
        if let measurement = step.mtpMeasurement {
            let completedAtNanos = DispatchTime.now().uptimeNanoseconds
            let elapsed = completedAtNanos &- step.wallStartedNanos
            let verifiedRows = step.mtpRound?.finalizedVerifyIDs ?? []
            let actualCommittedRows =
                verifiedRows.isEmpty
                ? committedPlainRows : verifiedRows.sorted { $0.raw < $1.raw }
            let expectedRows = step.mtpRound?.verify?.rows.map(\.id) ?? step.sampledRows
            let committedRows =
                step.discard.isEmpty
                    && Set(actualCommittedRows) == Set(expectedRows)
                ? actualCommittedRows : []
            mtp?.recordStepCost(
                measurement,
                wallTimeNanos: elapsed,
                finalizedPlainWork: finalizedPlainWork,
                finalizedSeedIDs: step.mtpRound?.finalizedSeedIDs ?? [],
                finalizedVerification: !(step.mtpRound?.finalizedVerifyIDs.isEmpty ?? true),
                claimedSeedCostNanos: step.mtpRound?.claimedSeedCostNanos ?? 0,
                completedAtNanos: completedAtNanos,
                committedRows: committedRows,
                committedTokenCount: verifiedRows.isEmpty
                    ? committedPlainRows.count : (step.mtpRound?.committedVerifyTokenCount ?? 0))
        }
        step.forwardShapes?.complete(
            wallNanos: readbackDoneNanos >= step.wallStartedNanos
                ? readbackDoneNanos - step.wallStartedNanos : nil)
        // Preserve the normal adaptive-cost clock above. These compact arrays
        // already rode this step's fence; never launch another evaluation.
        materializeLogitDiagnostics(step)
        materializeAttentionPacket(step)
        if let metadata = step.attentionMetadata {
            metadata.state.retire(
                discarded: step.discard.contains(
                    CBv2RequestID(metadata.state.configuration.requestID)))
            step.attentionMetadata = nil
        }
        for (id, reason) in deferredMTPFinishes {
            if let state = mtp?.takeAssistantState(for: id) {
                step.mtpRound?.deferredAssistantReleases.append(state)
            }
            finishRequest(id, reason: reason)
        }

        // Fenced frees: rows finished/cancelled while this step was in
        // flight. Scrub the wasted-token KV tail, then retire (donate to
        // the prefix cache when eligible, else release).
        for (
            id, state, rollbackOne, donation, recurrent, hybridPublication,
            earlyRetiredReservation, detachedEarlyPublication, ownership, terminalDelivery,
            terminalPrecedesPublication
        ) in step.deferredReleases {
            if rollbackOne {
                for sequence in state { sequence?.rollback(1) }
            }
            let publicationDeferred = retire(
                state: state, donating: donation, hybridPublication: hybridPublication,
                earlyRetiredReservation: earlyRetiredReservation,
                detachedEarlyPublication: detachedEarlyPublication,
                nativeRequestID: id,
                afterPublication: { [self] in
                    finishAfterCompletePrefixPublication(
                        id, ownership: ownership,
                        terminal: terminalPrecedesPublication ? nil : terminalDelivery)
                })
            releaseRecurrentState(recurrent)
            if publicationDeferred, terminalPrecedesPublication {
                terminalDelivery?()
            }
            if !publicationDeferred {
                if nativeShutdownState != nil, let ownership {
                    retireStream(
                        id, matching: ownership, afterRetirement: terminalDelivery,
                        waitsForTerminalConsumer: terminalDelivery != nil)
                } else {
                    if let ownership { retireStream(id, matching: ownership) }
                    terminalDelivery?()
                }
            }
        }
        if let mtp {
            for state in step.mtpRound?.deferredAssistantReleases ?? [] {
                mtp.releaseDetachedAssistantState(state)
            }
        }

        if let historicalFailure {
            // MLX supplies no typed stream-health distinction. Treat every
            // native copy error as a request failure, never as a healthy cache
            // miss. The cohort emitted no samples; private work and ordinary
            // deferred releases have drained before existing request teardown.
            for id in step.participants where scheduler.record(for: id) != nil {
                finishRequest(id, reason: .error(String(describing: historicalFailure)), now: now)
            }
        }

        // Refresh progress leases from CONFIRMED work this step — covers plain
        // decode, chained decode, prefill chunks, and MTP rounds uniformly
        // (MTP rows are `participants` and were confirmed above via
        // `finalizeMTPRound`). This is the single point where confirmed
        // finalized progress refreshes a lease, never optimistic planning.
        //
        // Read the clock FRESH here rather than reusing the caller's `now`:
        // that instant was captured before this function's blocking host
        // readback, so stamping progress with it backdates confirmation by
        // the sync duration — with a stepTimeout configured above a progress
        // lease, a healthy long readback could leave the just-refreshed lease
        // already expired at the next boundary (PR#82 review). Progress is
        // confirmed NOW, after the sync.
        if let line = step.promptSkewReceipt, pagedAttentionFailure == nil,
            step.participants.allSatisfy({ id in
                guard let row = scheduler.record(for: id), let range = step.computedRanges[id]
                else { return false }
                return !row.cancelRequested && row.preemptionCount == 0
                    && row.numComputedTokens >= range.upperBound
            })
        {
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
        }
        refreshProgressLeases(step, now: config.clock.now())
        if step.pagedAttentionWork != nil {
            if let pagedAttentionFailure {
                for id in step.participants where scheduler.record(for: id) != nil {
                    finishRequest(
                        id, reason: .error(String(describing: pagedAttentionFailure)), now: now)
                }
            }
            // Drop only this completed SDK graph's holders after the final
            // diagnostics/readers. Failed required completion remains sticky.
            step.sampledTokens = nil
            step.sampledReadback = nil
            step.evalTargets.removeAll()
            step.logprobSegments.removeAll()
            step.logitDiagnostics.removeAll()
            step.pagedAttentionWork?.closeGraph()
            step.pagedAttentionWork = nil
        }
        let pagedMTPWork = step.nativePagedMTPWork
        step.nativePagedMTPWork = nil
        pagedMTPWork?.closeAfterStep()
        if let pool = quantizedStoragePool {
            // Finalization, including speculative accept/rollback and all
            // readers above, has completed. Quantized steps never launch a
            // chained consumer, so old native generations can now retire.
            if nativeCommitHeld {
                nativeShutdownState?.endCommit()
                nativeCommitHeld = false
            }
            do {
                try completeCheckpointCapture?.finishQuantizedRecentCaptures()
                try pool.finishQuantizedStorageStep()
            } catch {
                if nativeShutdownState != nil {
                    failNativeCompletion(.nativeWorkFailed)
                    return
                }
                // A failed compaction may already have submitted native
                // copies. Drain the issuing stream before retiring rows or
                // releasing the completed attention workspace's charge.
                StreamOrDevice.default.stream.synchronize()
                for id in step.participants where scheduler.record(for: id) != nil {
                    finishRequest(id, reason: .error(String(describing: error)), now: now)
                }
                pool.discardQuantizedStorageStepAfterSynchronization()
            }
            if let tracking = nativeShutdownState {
                guard tracking.beginCommit() else { return }
                nativeCommitHeld = true
            }
        }
        // Early prefill-completion checkpoint publication: now that quantized
        // recent captures and storage step finalization have completed, publish
        // staged prompt checkpoints for still-decoding rows immediately instead
        // of waiting 5–60 s for decode completion.
        if !prefillCompletedIDs.isEmpty {
            for id in prefillCompletedIDs {
                publishCheckpointsAfterPrefillIfEligible(id)
            }
        }
        nativeShutdownState?.retireCompleted(step.nativeRootIDs)
        for work in step.mimoKeyRangeWork { work.retireCompletedGraph() }
        releaseCompletedNativeRetiredRows()
        finishAllocatorGovernor = true
    }

    /// Refresh each live participant's progress lease and its reconciled usage
    /// snapshot from CONFIRMED finalized state. A confirmed sampled/generated
    /// token refreshes the decode lease; a confirmed prefill-chunk advance
    /// refreshes the prefill lease.
    private func refreshProgressLeases(_ step: CBv2InFlightStep, now: ContinuousClock.Instant) {
        for id in step.participants {
            guard let rec = scheduler.record(for: id) else { continue }
            refreshProgressLease(
                id: id,
                promptTokens: rec.request.promptTokens.count,
                computedTokens: rec.numComputedTokens,
                generatedTokens: rec.generatedTokenCount,
                now: now)
        }
    }

    func refreshProgressLease(
        id: CBv2RequestID, promptTokens: Int, computedTokens: Int, generatedTokens: Int,
        now: ContinuousClock.Instant
    ) {
        if var lease = leasesByID[id] {
            lease.recordProgress(
                now: now,
                computedTokens: computedTokens,
                generatedTokens: generatedTokens)
            leasesByID[id] = lease
        }
        // Publish the reconciled usage once tokens start flowing (prompt
        // count with zero completion was already seeded at enqueue, so a
        // still-prefilling row needs no lock traffic here).
        if generatedTokens > 0 {
            setUsageSnapshot(
                id,
                CBv2Usage(
                    promptTokens: promptTokens,
                    completionTokens: generatedTokens))
        }
    }

    // MARK: Request completion

    /// `nowNanos`: the caller's already-taken timing instant (a step
    /// boundary finishing several rows shares ONE read). Absent, the
    /// in-progress finalize / launch read is reused; a fresh read is the
    /// last resort (direct callers outside any step). `now`: the step's
    /// boundary `ContinuousClock` read (`stepNow`), used only to close a
    /// paused row's backpressure interval — absent, one read per paused
    /// finish.
    func finishRequest(
        _ id: CBv2RequestID, reason: CBv2FinishReason, nowNanos: UInt64? = nil,
        now: ContinuousClock.Instant? = nil
    ) {
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return } }
        defer { nativeShutdownState?.endCommit() }
        // Ids are legally reusable after finish: drop the per-id capacity
        // requeue count on EVERY finish path (including the error-finish
        // that exhausted it), or a reused id inherits the previous
        // attempt tally and its first transient KV-capacity trip
        // error-finishes immediately instead of requeueing (PR#62 review).
        capacityRequeues.removeValue(forKey: id)
        stepScratchRequeues.removeValue(forKey: id)
        nativeSegmentReleaseWaiters.removeValue(forKey: id)
        nativeSegmentReleaseRanFor.remove(id)
        if nativeSegmentReleaseWaiters.isEmpty { nativeSegmentReleaseRequested = false }
        residentPrefixCursorByID.removeValue(forKey: id)
        recurrentCheckpointGeometry.removeValue(forKey: id)
        multimodalByID.removeValue(forKey: id)
        pendingPrefillSlices.removeValue(forKey: id)
        scheduler.layerSlicedPrefillPending.remove(id)
        // Ids are reusable after finish: drop the per-id lease and usage
        // snapshot so a reused id starts fresh (a stale lease would otherwise
        // expire the new request early).
        leasesByID.removeValue(forKey: id)
        clearUsageSnapshot(id)
        // MTP: ids are reusable, so every per-id trace (carry, marks) must
        // go on every finish path.
        if pendingMTPCopyPrefix?.requestID == id {
            pendingMTPCopyPrefix = nil
        }
        mtp?.requestDidFinish(id)
        guard let rec = scheduler.finish(id: id, reason: reason) else {
            // A duplicate finish can arrive after the scheduler row was
            // removed but before an in-flight backend reference retires.
            // Preserve that generation fence; taking it here would
            // acknowledge ownership and permit unsafe immediate ID reuse.
            let ownsDeferredBackendState =
                (inFlight?.deferredReleases.contains {
                    $0.id == id && $0.ownership != nil
                } ?? false)
                || earlyCheckpointPublications[id]?.ownsDeferredRetirement == true
            if ownsDeferredBackendState {
                return
            }
            let usage = takePrefixUsage(requestID: id, promptTokens: 0, completionTokens: 0)
            if nativeShutdownState != nil, let stream = stream(for: id) {
                retireStream(
                    id, matching: stream,
                    afterRetirement: { stream.finish(reason: reason, usage: usage) })
                return
            }
            takeStream(id)?.finish(reason: reason, usage: usage)
            return
        }
        var hybridPublication = hybridPublicationIntent(for: rec, reason: reason)
        let hasActiveEarlyPublication = earlyCheckpointPublications[id] != nil
        var earlyRetiredReservation: CBv2CheckpointReservation?
        // L1-only donors also read retired rows asynchronously, even when L2 refused capture.
        if hybridPublication != nil,
            let admission = completeCheckpointCapture?.codec.admission ?? (capacity as? AdmissionV2)
        {
            hybridPublication?.retiredReservation = admission.detachReservation(id: id)
        } else if hasActiveEarlyPublication,
            let admission = completeCheckpointCapture?.codec.admission ?? (capacity as? AdmissionV2)
        {
            // Keep admission capacity reserved until the in-flight early
            // prefill-completion publication finishes reading the donor's KV.
            earlyRetiredReservation = admission.detachReservation(id: id)
        } else if nativeCompletePrefixContract != nil, let capture = completeCheckpointCapture {
            // Even cancellation/no-donation keeps target C until actual row
            // and prefix consumers retire. IDs cannot refund an older owner.
            nativePrefixReservations[id] = capture.codec.admission.detachReservation(id: id)
        } else if rectangularDenseBudget != nil || nativePagedBinding?.supportsNativeMTP == true,
            nativeShutdownState != nil,
            let admission = capacity as? AdmissionV2
        {
            // Target scratch / actual paged MTP head promises must outlive
            // finishRequest's row/step aliases. Keep the exact detached lease.
            nativePrefixReservations[id] = admission.detachReservation(id: id)
        } else {
            capacity?.releaseAll(id: id)
        }
        // Retire the id from the sampler's configured fingerprint: the id is
        // legally reusable after this finish, and a reused id with an
        // identical row set must reconfigure, not inherit stale penalties /
        // RNG progress (PR#62 review).
        sampler.requestDidFinish(id)

        // Keep the stream generation registered until every in-flight
        // backend reference is fenced. This blocks immediate ID reuse and
        // separates consumer terminal delivery from engine ownership.
        let stream = stream(for: id)
        let detokenizer = detokenizers.removeValue(forKey: id)
        prefixUsageByID[id]?.boundarySplits = rec.prefixReplayBoundarySplits
        var usage = takePrefixUsage(
            requestID: id, promptTokens: rec.request.promptTokens.count,
            completionTokens: rec.generatedTokenCount)
        if rec.timing.promptComputedNanos == 0,
            let observe = rec.request.onPrefillCompleted,
            let step = inFlight,
            let range = step.computedRanges[id],
            range.upperBound >= rec.request.promptTokens.count,
            range.lowerBound < rec.request.promptTokens.count
        {
            step.cancelledPrefillCompletions.append(
                CBv2CancelledPrefillCompletion(
                    observe: observe, usage: usage, timing: rec.timing,
                    enqueuedNanos: rec.enqueuedNanos))
        }
        // Fold the per-request timing in ONCE. The instant is, in order:
        // the caller's boundary read (cancel / lease expiry share one per
        // step), the in-progress finalize's readback-done read, the
        // in-progress launch's wall-start read (allocation failure), and
        // only for direct callers outside any step a fresh read.
        // Cost model: the `usage.timing` setter boxes the struct — ONE
        // terminal `CBv2RequestTimingBox` allocation per request, at the
        // single assignment on whichever delivery path runs (synchronous
        // below, or async at delivery once the detok delay is folded in);
        // ordinary decode steps remain unboxed. An optional prompt-completion
        // observer owns one earlier immutable snapshot of the same raw value.
        if rec.pausedSince != nil { rec.recordResumed(now: now ?? config.clock.now()) }
        let exportedTiming = rec.exportTiming(
            finishedNanos: nowNanos
                ?? (finalizeClockNanos != 0
                    ? finalizeClockNanos
                    : launchClockNanos != 0
                        ? launchClockNanos : DispatchTime.now().uptimeNanoseconds))
        let usesAsyncDetokenization = rec.request.stopStrings.isEmpty
        if !usesAsyncDetokenization { usage.timing = exportedTiming }  // the ONE box
        let terminalQueue = detokQueue
        let trackedLoop = nativeShutdownState == nil ? nil : self
        let terminalDelivery: () -> Void = { [usage, exportedTiming] in
            if let trackedLoop {
                // Stop-string flush can call an arbitrary host tokenizer too.
                // Count/retain it, compute outside the outcome lock, then
                // revalidate before terminal publication. No native fence.
                trackedLoop.enqueueDetokenization(owner: detokenizer) {
                    let trailing = detokenizer?.flush() ?? ""
                    trackedLoop.engineQueue.async {
                        _ = trackedLoop.nativeCommit {
                            guard let currentStream = stream,
                                trackedLoop.completeNativeRetirement(id, matching: currentStream)
                            else { return }
                            if !trailing.isEmpty {
                                currentStream.emit(
                                    .delta(text: trailing, tokens: [], logprobs: nil))
                            }
                            var delivered = usage
                            if usesAsyncDetokenization {
                                var timing = exportedTiming
                                timing.detokDelayFirstNanos = currentStream.firstEmissionDelayNanos
                                delivered.timing = timing
                            }
                            currentStream.finish(reason: reason, usage: delivered)
                        }
                    }
                }
                return
            }
            // Passthrough requests emit deltas on the detok queue; the
            // trailing flush + terminal MUST ride the same queue so they land
            // AFTER those deltas (FIFO ordering). Stop-string requests stay
            // synchronous. The first-token detok delay is read from the
            // stream (its own lock) at delivery time — after the deferred
            // first emit by FIFO — never from the scheduler record.
            if usesAsyncDetokenization {
                let deliver: () -> Void = {
                    let trailing = detokenizer?.flush() ?? ""
                    if !trailing.isEmpty {
                        stream?.emit(.delta(text: trailing, tokens: [], logprobs: nil))
                    }
                    var timing = exportedTiming
                    timing.detokDelayFirstNanos = stream?.firstEmissionDelayNanos ?? 0
                    var delivered = usage
                    delivered.timing = timing  // the ONE box
                    stream?.finish(reason: reason, usage: delivered)
                }
                let handoff = CBv2Handoff(value: deliver)
                terminalQueue.async { handoff.value() }
            } else {
                let trailing = detokenizer?.flush() ?? ""
                if !trailing.isEmpty {
                    stream?.emit(.delta(text: trailing, tokens: [], logprobs: nil))
                }
                stream?.finish(reason: reason, usage: usage)
            }
        }

        var ownershipReleaseDeferred = false
        // Only the consumer terminal moves; ownership still waits for publication.
        // A cancelled/error/terminal finish never stalls its consumer behind an
        // already-running prefill-completion publication; KV, reservation,
        // stream generation fence, and shutdown drain remain held until it ends.
        let nonNormalEarlyAbort: Bool
        switch reason {
        case .stop, .length: nonNormalEarlyAbort = false
        case .cancelled, .error, .terminal: nonNormalEarlyAbort = hasActiveEarlyPublication
        }
        let terminalPrecedesPublication =
            (rec.request.terminalPrecedesCheckpointPublication || nonNormalEarlyAbort)
            && nativeShutdownState == nil
        let publishedTerminal: (() -> Void)? = terminalPrecedesPublication ? nil : terminalDelivery
        if hybridPublication == nil { discardHybridCheckpoints(id) }
        if let state = kvStates.removeValue(forKey: id) {
            let donation = donationIntent(for: rec, reason: reason, state: state)
            if let inFlight, inFlight.participants.contains(id) {
                // The in-flight step still references this state — fence the
                // free behind its completion; roll back the wasted token iff
                // that step sampled for this row.
                inFlight.discard.insert(id)
                inFlight.deferredReleases.append(
                    (
                        id: id, state: state,
                        rollbackOne: inFlight.sampledRows.contains(id),
                        donation: donation,
                        recurrent: recurrentStates.removeValue(forKey: id),
                        hybridPublication: hybridPublication,
                        earlyRetiredReservation: earlyRetiredReservation,
                        detachedEarlyPublication: nil,
                        ownership: stream,
                        terminalDelivery: terminalDelivery,
                        terminalPrecedesPublication: terminalPrecedesPublication
                    ))
                ownershipReleaseDeferred = true
            } else {
                ownershipReleaseDeferred = retire(
                    state: state, donating: donation, hybridPublication: hybridPublication,
                    earlyRetiredReservation: earlyRetiredReservation,
                    nativeRequestID: id,
                    afterPublication: { [self] in
                        finishAfterCompletePrefixPublication(
                            id, ownership: stream, terminal: publishedTerminal)
                    })
                releaseRecurrentState(recurrentStates.removeValue(forKey: id))
                if ownershipReleaseDeferred, terminalPrecedesPublication { terminalDelivery() }
            }
        } else {
            releaseRecurrentState(recurrentStates.removeValue(forKey: id))
            if hybridPublication != nil || hasActiveEarlyPublication
                || nativePrefixReservations[id] != nil
            {
                ownershipReleaseDeferred = retire(
                    state: [], donating: nil, hybridPublication: hybridPublication,
                    earlyRetiredReservation: earlyRetiredReservation,
                    nativeRequestID: id,
                    afterPublication: { [self] in
                        finishAfterCompletePrefixPublication(
                            id, ownership: stream, terminal: publishedTerminal)
                    })
                if ownershipReleaseDeferred, terminalPrecedesPublication { terminalDelivery() }
            }
        }

        if !ownershipReleaseDeferred {
            if nativeShutdownState != nil, let stream {
                retireStream(
                    id, matching: stream, afterRetirement: terminalDelivery,
                    waitsForTerminalConsumer: true)
            } else {
                if let stream { retireStream(id, matching: stream) }
                terminalDelivery()
            }
        }
        if nativeRetirementGroupDepth == 0 { releaseCompletedNativeRetiredRows() }
    }

    // MARK: Prefix-cache donation (engine thread → donation queue)

    /// Donation intent for a finished request, or nil when donation does
    /// not apply. Only NATURAL completions donate: their KV is a complete,
    /// confirmed prefix. The last confirmed token was sampled but never fed
    /// through the model, so it is dropped at donation time. The intent
    /// carries the request's cache salt so the entry lands in the donor's
    /// salt scope (TB-007).
    private func donationIntent(
        for rec: CBv2ScheduledRequest, reason: CBv2FinishReason, state: [CBv2SequenceKV?]
    ) -> CBv2DonationIntent? {
        guard prefixCache != nil else { return nil }
        guard rec.request.allowsSharedPrefixCache else { return nil }
        guard cbv2LayerKindsAllowPrefixReuse(layerKinds) else { return nil }
        // Vision requests NEVER donate (v1 policy, enforced in BOTH
        // directions — lookup is skipped in `EngineV2.makePrefixLookup`): the
        // prefix cache keys on token-id chain hashes, and an image span's
        // placeholder ids are identical for every image — a donated vision
        // prefix would be silently served to a request with different image
        // content. Image-digest extra keys in the block hash (vLLM-V1
        // `extra_keys`) are the documented follow-up.
        guard rec.request.multimodal == nil else { return nil }
        switch reason {
        case .stop, .length: break
        // A deadline/watchdog terminal aborts an incomplete request — its KV is
        // not a confirmed, complete prefix, so it never donates.
        case .cancelled, .error, .terminal: return nil
        }
        // Donation requires the full prompt to have been processed (at
        // least one sampled token) — mid-prefill finishes carry partial KV.
        guard rec.generatedTokenCount >= 1, rec.tokens.count > 1 else { return nil }
        return CBv2DonationIntent(
            requestID: rec.request.prefixCacheReceiptID ?? rec.id,
            tokens: Array(rec.tokens.dropLast()),
            cacheSalt: rec.request.cacheSalt)
    }

    /// Safe, idempotent early checkpoint publication on prefill completion.
    /// Runs on `engineQueue` once Token 1 is confirmed for a still-decoding
    /// request (non-native-tracked engines only), immediately publishing staged
    /// L1/L2 prompt checkpoints so Turn-2 and parallel fan-out requests hit warm
    /// checkpoints in <50 ms instead of waiting for decode completion.
    ///
    /// Respects `prefixCacheEnabled`, `checkpointCacheSalt` / ZDR isolation, and
    /// `terminalGeneratedEnabled` (when terminal generated checkpoints are
    /// enabled, complete-checkpoint publication stays at `finishRequest` so the
    /// deepest-first batch order is preserved). Staged checkpoints are removed
    /// synchronously when publication starts, so `finishRequest()`/`retire()`
    /// never double-publishes.
    private func publishCheckpointsAfterPrefillIfEligible(_ id: CBv2RequestID) {
        guard !draining, prefillCompletionCheckpointPublishEnabled, nativeShutdownState == nil
        else { return }
        guard completeCheckpointCapture != nil || hybridPrefixCache != nil else { return }
        guard earlyCheckpointPublications[id] == nil else { return }
        guard let rec = scheduler.record(for: id), !rec.cancelRequested,
            rec.generatedTokenCount > 0, rec.request.allowsSharedPrefixCache
        else { return }
        guard let state = kvStates[id], !state.isEmpty else { return }

        let runComplete: Bool
        if let capture = completeCheckpointCapture, !capture.terminalGeneratedEnabled {
            runComplete = capture.hasCheckpoints(requestID: id)
        } else {
            runComplete = false
        }
        let hasHybridStaged = hybridPrefixCache?.hasStagedCheckpoints(requestID: id) == true
        let allowsHybrid =
            hasHybridStaged
            && rec.request.permitsHybridCheckpoint(
                layerKinds: layerKinds, causalMedia: causalMediaCheckpoints)
        let hybridDonor =
            allowsHybrid
            ? hybridPublicationDonor(state, promptCount: rec.request.promptTokens.count)
            : nil
        let runHybrid = hybridDonor != nil && hybridPrefixCache != nil
        guard runComplete || runHybrid else { return }

        var intent = CBv2DonationIntent(
            requestID: id, tokens: rec.request.promptTokens,
            cacheSalt: rec.request.checkpointCacheSalt,
            receiptID: rec.request.prefixCacheReceiptID)
        intent.allowsCompletePublication = runComplete
        intent.allowsHybridPublication = runHybrid
        if runHybrid, CBv2Request.sharedMediaPrefixDefaultEnabled,
            rec.request.qualifiesForSharedMediaPrefixReuse,
            let first = rec.request.hybridMediaFirstTokenOffset, first > 0
        {
            intent.sharedMediaPrefix = .init(
                cacheSalt: rec.request.cacheSalt, through: first,
                mediaIdentity: rec.request.hybridPrefixIdentity)
        }

        let count = (runComplete ? 1 : 0) + (runHybrid ? 1 : 0)
        pendingDonationReleaseCount += count
        earlyPrefillPublicationCount += 1
        let early = CBv2EarlyCheckpointPublication(
            count: count, receiptID: intent.receiptID,
            completeCapture: runComplete ? completeCheckpointCapture : nil)
        earlyCheckpointPublications[id] = early

        if runComplete, let capture = completeCheckpointCapture {
            capture.publish(intent: intent, state: state) { [self] positions in
                engineQueue.async { [self] in
                    pendingDonationReleaseCount -= 1
                    if early.finish(completePositions: positions, backend: backend),
                        earlyCheckpointPublications[id] === early
                    {
                        earlyCheckpointPublications.removeValue(forKey: id)
                    }
                    publishGauges()
                    completeDrainIfReady()
                }
            }
        }
        if runHybrid, let cache = hybridPrefixCache, let donor = hybridDonor {
            let promptCount = intent.tokens.count
            cache.publish(
                requestID: intent.requestID, tokens: intent.tokens,
                cacheSalt: intent.cacheSalt, receiptID: intent.receiptID,
                backingBytes: donor.bytes,
                requiresGather: donor.rows.contains { $0 is PagedSequenceKV },
                kv: {
                    hybridPublicationKV(
                        donor.rows, requestID: intent.requestID,
                        promptCount: promptCount, bytes: donor.bytes)
                },
                sharedMediaPrefix: intent.sharedMediaPrefix
            ) { [self] in
                engineQueue.async { [self] in
                    pendingDonationReleaseCount -= 1
                    if early.finish(backend: backend),
                        earlyCheckpointPublications[id] === early
                    {
                        earlyCheckpointPublications.removeValue(forKey: id)
                    }
                    publishGauges()
                    completeDrainIfReady()
                }
            }
        }
    }

    /// Retire a finished request's KV state: donate to the prefix cache
    /// (snapshots graph-built HERE on the engine thread, so views over
    /// shared paged slabs are consistent with in-flight writes; hashing +
    /// indexing + optional materialization run on the donation queue), then
    /// release the storage back on the engine queue (the paged pool is
    /// engine-thread-affine).
    @discardableResult
    private func retire(
        state: [CBv2SequenceKV?], donating donation: CBv2DonationIntent?,
        hybridPublication: CBv2DonationIntent? = nil,
        earlyRetiredReservation: CBv2CheckpointReservation? = nil,
        detachedEarlyPublication: CBv2EarlyCheckpointPublication? = nil,
        nativeRequestID: CBv2RequestID? = nil,
        afterPublication: @escaping () -> Void = {}
    ) -> Bool {
        if nativeCompletePrefixContract != nil, let nativeRequestID {
            let retired = CBv2NativeCompletePrefixRetiredRows(
                requestID: nativeRequestID, state: state, intent: hybridPublication,
                reservation: nativePrefixReservations.removeValue(forKey: nativeRequestID),
                completion: afterPublication)
            nativePrefixRetiredRows[retired.id] = retired
            // Publication begins only after the OUTER completed native group.
            // Its callback, not this stack, authorizes stream/shared C retirement.
            return true
        }
        if nativeShutdownState != nil, let nativeRequestID {
            // The tracked profile has no publication consumers. Keep actual
            // row objects AND their backend charge through the whole completed
            // eval group, including mixed-MTP and nested error finalization.
            // A refused constructor may own a detached reservation but no rows.
            // Its operation/stream still retires the charge; an empty sentinel
            // is not a registered native cohort that the backend can release.
            if !state.isEmpty {
                nativeRetiredRowOwners[nativeRequestID, default: []].append(state)
            }
            return false
        }
        let candidateEarly =
            detachedEarlyPublication ?? nativeRequestID.flatMap { earlyCheckpointPublications[$0] }
        let activeEarly = candidateEarly.flatMap { $0.isFinished ? nil : $0 }
        if let intent = hybridPublication {
            let runComplete =
                completeCheckpointCapture?.hasCheckpoints(requestID: intent.requestID) == true
            let hasHybridStaged =
                hybridPrefixCache?.hasStagedCheckpoints(requestID: intent.requestID) == true
            let hybridDonor =
                hasHybridStaged && intent.allowsHybridPublication
                ? hybridPublicationDonor(state, promptCount: intent.tokens.count)
                : nil
            if hasHybridStaged, hybridDonor == nil {
                dropHybridStagedCheckpoints(intent.requestID)
            }
            let runHybrid = hybridDonor != nil && hybridPrefixCache != nil
            if runComplete || runHybrid {
                let extraEarly = activeEarly != nil ? 1 : 0
                let count = (runComplete ? 1 : 0) + (runHybrid ? 1 : 0)
                pendingDonationReleaseCount += count
                let barrier = CBv2HybridRetirementBarrier(
                    count: count + extraEarly, state: state,
                    retiredReservation: intent.retiredReservation ?? earlyRetiredReservation,
                    receiptID: intent.receiptID,
                    completeCapture: runComplete ? completeCheckpointCapture : nil,
                    afterPublication: afterPublication)
                if let activeEarly {
                    activeEarly.attachCompletion { [self] in
                        barrier.finish(backend: backend)
                    }
                }
                if runComplete, let capture = completeCheckpointCapture {
                    capture.publish(intent: intent, state: state) { [self] positions in
                        engineQueue.async { [self] in
                            pendingDonationReleaseCount -= 1
                            barrier.finish(completePositions: positions, backend: backend)
                            publishGauges()
                            completeDrainIfReady()
                        }
                    }
                }
                if runHybrid, let cache = hybridPrefixCache, let donor = hybridDonor {
                    let promptCount = intent.tokens.count
                    // The bank decides from `donor.bytes` first and asks for the
                    // rows only when it keeps KV (accepted or compacted).
                    cache.publish(
                        requestID: intent.requestID, tokens: intent.tokens,
                        cacheSalt: intent.cacheSalt, receiptID: intent.receiptID,
                        backingBytes: donor.bytes,
                        requiresGather: donor.rows.contains { $0 is PagedSequenceKV },
                        kv: {
                            hybridPublicationKV(
                                donor.rows, requestID: intent.requestID,
                                promptCount: promptCount, bytes: donor.bytes)
                        },
                        sharedMediaPrefix: intent.sharedMediaPrefix,
                        completion: { [self] in
                            engineQueue.async { [self] in
                                pendingDonationReleaseCount -= 1
                                barrier.finish(backend: backend)
                                publishGauges()
                                completeDrainIfReady()
                            }
                        })
                }
                return true
            }
            discardHybridCheckpoints(intent.requestID)
        }
        if let activeEarly {
            let donorAction: (() -> Void)?
            if prefixCache != nil, let donation {
                donorAction = { [self] in
                    let queued = enqueueDonation(state: state, intent: donation)
                    if !queued { backend.release(state) }
                }
            } else {
                donorAction = nil
            }
            activeEarly.attachRetirement(
                state: state,
                retiredReservation: hybridPublication?.retiredReservation
                    ?? earlyRetiredReservation,
                donorAction: donorAction,
                afterPublication: afterPublication)
            return true
        }
        guard prefixCache != nil, let donation else {
            backend.release(state)
            earlyRetiredReservation?.release()
            hybridPublication?.retiredReservation?.release()
            return false
        }
        let queued = enqueueDonation(state: state, intent: donation)
        if !queued {
            backend.release(state)
        }
        earlyRetiredReservation?.release()
        hybridPublication?.retiredReservation?.release()
        return false
    }

    /// A retiring donor's rows and the bytes of the bank's copy of them, the
    /// bank's decision input. Nil unless every layer has a row that covers the
    /// prompt and the bytes are known and representable.
    private func hybridPublicationDonor(
        _ state: [CBv2SequenceKV?], promptCount: Int
    ) -> (rows: [CBv2SequenceKV], bytes: Int)? {
        guard state.count == layerKinds.count else { return nil }
        var rows: [CBv2SequenceKV] = []
        var bytes = 0
        for row in state {
            guard let row, row.absoluteOffset >= promptCount,
                let rowBytes = Self.hybridPublicationBytes(row, promptCount: promptCount)
            else { return nil }
            let (sum, overflow) = bytes.addingReportingOverflow(rowBytes)
            guard !overflow else { return nil }
            bytes = sum
            rows.append(row)
        }
        return (rows, bytes)
    }

    /// Bytes of a retiring row's bank copy: a paged row's gather of its prompt
    /// positions, or a contiguous row's own storage.
    private static func hybridPublicationBytes(_ row: CBv2SequenceKV, promptCount: Int) -> Int? {
        guard let paged = row as? PagedSequenceKV else { return row.byteCount }
        return paged.gatheredByteCount(count: promptCount)
    }

    /// The bank's rows for a donor it keeps. Contiguous rows are snapshots of
    /// their storage. Pages return to the pool after publication, so paged rows
    /// are gathered into new buffers, scheduled here on the sole evaluator of
    /// the live graph. A failed or mis-sized gather refuses the publication
    /// (nil) and its write-fence edges are dropped.
    private func hybridPublicationKV(
        _ rows: [CBv2SequenceKV], requestID: CBv2RequestID, promptCount: Int, bytes: Int
    ) -> [(keys: MLXArray, values: MLXArray, offset: Int)?]? {
        let boundary = (backend as? PagedKVBackend).map { CBv2PagedWriteBoundary(pool: $0.pool) }
        var kv: [(keys: MLXArray, values: MLXArray, offset: Int)?] = []
        do {
            // Building a gather allocates its transfer records, so the graph is
            // built inside the same error scope that schedules it.
            try withError {
                var gathered: [MLXArray] = []
                var copied = 0
                for row in rows {
                    if let paged = row as? PagedSequenceKV {
                        let copy = paged.gatherRange(start: 0, count: promptCount)
                        kv.append((copy.keys, copy.values, promptCount))
                        gathered += [copy.keys, copy.values]
                        copied = Self.saturatingAdd(
                            copied, Self.saturatingAdd(copy.keys.nbytes, copy.values.nbytes))
                    } else {
                        kv.append(row.snapshot())
                        copied = Self.saturatingAdd(copied, row.byteCount)
                    }
                }
                guard !gathered.isEmpty else { return }
                try hybridPublicationGatherForTesting?(requestID, copied)
                // The bank reserved `bytes` from row geometry before this gather existed.
                guard copied == bytes else {
                    throw CBv2KVError.backendIneligible(
                        reason: "bank copy differs from its reservation")
                }
                asyncEval(gathered)
            }
            return kv
        } catch {
            // Drain anything submitted, then no later write waits on this copy.
            Stream.gpu.synchronize()
            Stream.cpu.synchronize()
            boundary?.discardFailedGraphAfterSynchronization()
            return nil
        }
    }

    /// Build immutable-by-contract snapshot handles on the engine queue and
    /// hand all expensive work to the serial donation queue.
    private func enqueueDonation(
        state: [CBv2SequenceKV?], intent: CBv2DonationIntent
    ) -> Bool {
        guard let prefixCache else { return false }
        let tokenCount = intent.tokens.count
        guard stateCoversDonation(state, tokenCount: tokenCount) else { return false }
        // Opt-in sliding-row donation (`CBv2SlidingWindowDonating`). Asked
        // BEFORE anything is built: a sliding snapshot is `windowCount ×
        // window` positions of K/V — 200 MiB on gemma-4 — so a cache that
        // does not persist windows must not pay for the graph at all.
        let windowDonor = prefixCache as? any CBv2SlidingWindowDonating
        let donatesWindows = windowDonor?.wantsSlidingWindowDonation ?? false
        var built: [(keys: MLXArray, values: MLXArray, offset: Int)?] = []
        var sliding: [(keys: MLXArray, values: MLXArray, offset: Int)?] = []
        built.reserveCapacity(layerKinds.count)
        if donatesWindows { sliding.reserveCapacity(layerKinds.count) }
        for (i, kind) in layerKinds.enumerated() {
            var cacheable = kind.sharesKVWithLayer == nil
            var isSliding = false
            if case .slidingWindow = kind.attention {
                cacheable = false
                isSliding = true
            }
            if donatesWindows {
                // Storage-owning sliding rows only, and NEVER truncated to
                // `tokenCount`: the ring already holds exactly the last
                // `window` positions ending at the row's absolute offset,
                // which is the span the sidecar persists. A KV-shared row
                // borrows its source's storage, so donating it would
                // double-write the same bytes.
                sliding.append(
                    isSliding && kind.sharesKVWithLayer == nil
                        ? state[i]?.snapshot()
                        : nil)
            }
            guard cacheable, let seq = state[i] else {
                built.append(nil)
                continue
            }
            let snap = seq.snapshot()
            if snap.offset == tokenCount {
                built.append(snap)
            } else {
                built.append(
                    (
                        keys: snap.keys[.ellipsis, 0 ..< tokenCount, 0...],
                        values: snap.values[.ellipsis, 0 ..< tokenCount, 0...],
                        offset: tokenCount
                    ))
            }
        }
        let layerKinds = self.layerKinds
        let handoff = CBv2Handoff(
            value: (state: state, snapshots: built, sliding: sliding, intent: intent))
        pendingDonationReleaseCount += 1
        // Strong self on purpose: the deferred release is a pending
        // obligation of this loop — it must survive until the donation
        // lands, or the retired state leaks its pages (the paged pool is
        // engine-thread-affine, so the free hops back to the engine queue).
        // No cycle: the block releases its captures once it runs.
        donationQueue.async {
            if let windowDonor, donatesWindows {
                windowDonor.donate(
                    requestID: handoff.value.intent.requestID,
                    tokens: handoff.value.intent.tokens,
                    snapshots: handoff.value.snapshots,
                    slidingSnapshots: handoff.value.sliding,
                    layerKinds: layerKinds,
                    cacheSalt: handoff.value.intent.cacheSalt)
            } else {
                prefixCache.donate(
                    requestID: handoff.value.intent.requestID,
                    tokens: handoff.value.intent.tokens,
                    snapshots: handoff.value.snapshots, layerKinds: layerKinds,
                    cacheSalt: handoff.value.intent.cacheSalt)
            }
            self.releaseDonationStateOnEngineQueue(handoff.value.state)
        }
        return true
    }

    private func stateCoversDonation(
        _ state: [CBv2SequenceKV?], tokenCount: Int
    ) -> Bool {
        guard tokenCount > 1 else { return false }
        var cacheableLayers = 0
        for (i, kind) in layerKinds.enumerated() {
            var cacheable = kind.sharesKVWithLayer == nil
            if case .slidingWindow = kind.attention { cacheable = false }
            guard cacheable else { continue }
            guard let sequence = state[i], sequence.absoluteOffset >= tokenCount else {
                return false
            }
            cacheableLayers += 1
        }
        return cacheableLayers > 0
    }

    /// Observe without consuming terminal prefix attribution. One call on the
    /// first-token transition, before detokenization or terminal delivery.
    private func publishPrefillCompletion(_ rec: CBv2ScheduledRequest) {
        guard let observe = rec.request.onPrefillCompleted else { return }
        var usage = prefixUsage(
            requestID: rec.id, promptTokens: rec.request.promptTokens.count,
            completionTokens: 0)
        usage.prefixCacheBoundarySplits = rec.prefixReplayBoundarySplits
        usage.timing = rec.timing
        observe(usage)
    }

    private func takePrefixUsage(
        requestID: CBv2RequestID, promptTokens: Int, completionTokens: Int
    ) -> CBv2Usage {
        let usage = prefixUsage(
            requestID: requestID, promptTokens: promptTokens,
            completionTokens: completionTokens)
        prefixUsageByID.removeValue(forKey: requestID)
        prefixHitTokens.removeValue(forKey: requestID)
        return usage
    }

    private func prefixUsage(
        requestID: CBv2RequestID, promptTokens: Int, completionTokens: Int
    ) -> CBv2Usage {
        let prefix = prefixUsageByID[requestID] ?? .disabled
        let saved = prefixHitTokens[requestID] ?? prefix.prefillTokensSaved
        return CBv2Usage(
            promptTokens: promptTokens, completionTokens: completionTokens,
            prefixCacheHitTokens: saved,
            prefixCacheOutcome: prefix.outcome,
            prefixCacheTier: prefix.tier,
            prefixCacheMatchedTokens: prefix.matchedTokens,
            prefixCachePrefillTokensSaved: saved,
            prefixCacheStrategy: prefix.strategy,
            prefixCacheReplayTokens: prefix.replayTokens,
            prefixCacheBoundarySplits: prefix.boundarySplits)
    }

    private func releaseDonationStateOnEngineQueue(_ state: [CBv2SequenceKV?]) {
        let handoff = CBv2Handoff(value: state)
        engineQueue.async { [self] in
            backend.release(handoff.value)
            assert(pendingDonationReleaseCount > 0, "unbalanced donation release completion")
            pendingDonationReleaseCount = max(0, pendingDonationReleaseCount - 1)
            publishGauges()
            completeDrainIfReady()
        }
    }

    // MARK: Sampler row context

    /// Full per-row sampler context (confirmed history only; in-flight
    /// chained samples travel separately as `pendingSampledTokens`).
    static func samplerRow(_ rec: CBv2ScheduledRequest) -> CBv2SamplerRow {
        CBv2SamplerRow(
            id: rec.id,
            params: rec.request.sampling,
            promptTokens: rec.request.promptTokens,
            outputTokens: Array(rec.tokens.dropFirst(rec.request.promptTokens.count)),
            tokenConstraint: rec.request.tokenConstraint,
            maxTokens: rec.request.maxTokens,
            reasoningBudget: rec.request.reasoningBudget)
    }

    // MARK: Boundary housekeeping

    private func processCancellations(now: ContinuousClock.Instant) {
        guard nativeShutdownState?.mayExecute != false else { return }
        stateLock.lock()
        let cancels = pendingCancels
        stateLock.unlock()

        // Which cancels are fully resolved this boundary (drop from the set).
        // A cancel with no scheduler record AND a still-registered stream is
        // an EARLY cancel racing `enqueue` — keep it so the enqueue block
        // refuses to start the request (PR#62 review). A cancel with neither
        // is stale (request already finished) — drop it.
        var resolved: [CBv2RequestID: UInt64] = [:]
        for (id, cancelledGeneration) in cancels {
            stateLock.lock()
            let currentGeneration = streamGenerations[id]
            stateLock.unlock()
            guard currentGeneration == cancelledGeneration else {
                resolved[id] = cancelledGeneration
                continue
            }
            if scheduler.record(for: id) != nil {
                finishRequest(
                    id, reason: .cancelled, nowNanos: boundaryFinishNanos(), now: now)
                resolved[id] = cancelledGeneration
            }
        }
        guard !resolved.isEmpty else { return }
        stateLock.lock()
        for (id, generation) in resolved where pendingCancels[id] == generation {
            pendingCancels.removeValue(forKey: id)
        }
        stateLock.unlock()
    }

    /// Consume a remembered early cancel for `id` at enqueue time. Returns
    /// true when the request was cancelled before it started (the caller
    /// must finish its stream and never enqueue it).
    private func consumeEarlyCancel(_ id: CBv2RequestID) -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard let generation = pendingCancels[id],
            streams[id] != nil,
            generation == streamGenerations[id]
        else {
            pendingCancels.removeValue(forKey: id)
            return false
        }
        pendingCancels.removeValue(forKey: id)
        return true
    }

    // MARK: Deadline leases

    /// Arm the monotonic lease set for a freshly enqueued request and seed its
    /// reconciled-usage snapshot (prompt tokens known, zero completion). Under
    /// the kill-switch this is the legacy single total-lifetime wall.
    private func armLease(for request: CBv2Request) {
        let now = config.clock.now()
        let lease: CBv2RequestLeaseState
        if config.useLegacyRequestTimeout {
            lease = .legacy(now: now, wall: config.requestTimeout)
        } else {
            lease = CBv2RequestLeaseState(
                now: now,
                admissionLease: config.admissionLease,
                prefillLease: config.prefillProgressLease,
                decodeLease: config.decodeProgressLease,
                backpressureLease: config.backpressureLease,
                safety: CBv2SafetyCeiling.duration(
                    promptTokens: request.promptTokens.count,
                    maxTokens: request.maxTokens,
                    admissionLease: config.admissionLease,
                    decodeFloorTPS: config.safetyCeilingDecodeFloorTPS),
                computedTokens: 0,
                generatedTokens: 0)
        }
        leasesByID[request.id] = lease
        setUsageSnapshot(
            request.id,
            CBv2Usage(promptTokens: request.promptTokens.count, completionTokens: 0))
    }

    /// End the admission lease for every row that began engine work this step,
    /// and grant a fresh progress window to RE-admitted rows (already-admitted
    /// rows crossing waiting→running again after preemption / capacity
    /// requeue): their demotion-time window kept ticking through the
    /// stall-exempt queue wait and may be pre-expired (PR#82 review).
    /// `waitingBefore` is the waiting set snapshotted BEFORE plan() — only
    /// rows that crossed out of it this step qualify; continuing running rows
    /// must NOT refresh here or genuine decode stalls would be masked
    /// (plan.assignments lists every scheduled row each step, not just
    /// admissions). Idempotent; a preempted requeue never re-arms admission.
    private func markAdmitted(
        _ plan: CBv2StepPlan, now: ContinuousClock.Instant,
        readmittedFrom waitingBefore: Set<CBv2RequestID>
    ) {
        for (id, _) in plan.assignments {
            guard var lease = leasesByID[id] else { continue }
            if !lease.isAdmitted {
                lease.markAdmitted(now: now)
                leasesByID[id] = lease
            } else if waitingBefore.contains(id) {
                lease.markReadmitted(now: now)
                leasesByID[id] = lease
                // Timing: a waiting→running crossing AFTER the first launch
                // stamp is a re-admission (preemption / capacity requeue).
                // The first admission itself is stamped at launch from
                // `wallStartedNanos`. Cost model: this `record(for:)` runs
                // only on a waiting→running crossing (an event), never per
                // row per steady-state step.
                if let rec = scheduler.record(for: id), rec.timing.admittedNanos != 0 {
                    rec.timing.readmissions &+= 1
                }
            }
        }
    }

    /// Central lease-expiry scan at the top of each step. Each expired request
    /// finishes with its TYPED cause (or, under the kill-switch, the legacy
    /// error string). Progress leases apply only to actively-RUNNING rows; a
    /// preempted row awaiting re-admission is bounded only by the absolute
    /// safety ceiling, never faulted as a stall.
    private func processLeaseExpiry(now: ContinuousClock.Instant) {
        guard nativeShutdownState?.mayExecute != false else { return }
        var expired: [(CBv2RequestID, CBv2TerminalCause)] = []
        for rec in scheduler.running {
            if let cause = leasesByID[rec.id]?.expiredCause(
                now: now, isRunning: true, isPaused: rec.isBackpressured)
            {
                expired.append((rec.id, cause))
            }
        }
        for rec in scheduler.waiting {
            if let cause = leasesByID[rec.id]?.expiredCause(
                now: now, isRunning: false, isPaused: rec.isBackpressured)
            {
                expired.append((rec.id, cause))
            }
        }
        for (id, cause) in expired {
            finishRequest(
                id, reason: leaseFinishReason(for: cause), nowNanos: boundaryFinishNanos(),
                now: now)
        }
    }

    /// The wire finish reason for a lease cause. The legacy kill-switch keeps
    /// the exact original `.error` string for a behavior-compatible rollback
    /// (same single total-lifetime wall and wire terminal; timing now runs on
    /// the monotonic clock rather than `Date`, and expiry is observed at the
    /// central lease scan rather than the old inline checks — not literally
    /// bit-identical timing); every new-lease cause surfaces as a typed
    /// `.terminal`.
    private func leaseFinishReason(for cause: CBv2TerminalCause) -> CBv2FinishReason {
        switch cause {
        case .legacyRequestTimeout:
            return .error("request exceeded \(Int(config.requestTimeout))s deadline")
        default:
            return .terminal(cause: cause, message: cause.diagnostic)
        }
    }

    func applyPlannedPreemptions(_ ids: [CBv2RequestID], now: ContinuousClock.Instant) {
        flushPendingMTPPostFinalize()
        handlePreemptions(ids, now: now)
    }

    private func handlePreemptions(_ ids: [CBv2RequestID], now: ContinuousClock.Instant) {
        // Every general step comes here, nearly always without a victim. A
        // flush then would run the deferred commits before the next round's
        // drafts are submitted, which is what deferring them avoids.
        if !ids.isEmpty { flushDeferredRecurrentCommits() }
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return } }
        defer { nativeShutdownState?.endCommit() }
        // Preemption only happens on the non-chained path, where the
        // previous step was finalized first — no in-flight step can
        // reference these states, so the release is immediate. The
        // scheduler already released the capacity reservations and requeued
        // the victims (generated tokens kept).
        assert(inFlight == nil, "preemption with a step in flight")
        // `now` is the step's boundary read (`stepNow`): no second clock
        // read for the preemption instant.
        for id in ids {
            preemptionCount += 1
            engineProfiler.noteProfileEvent(.preemption)
            releaseForRestart(id, now: now)
        }
    }

    /// Engine-side state of a row the scheduler just rewound to a full
    /// restart (preemption, step-scratch requeue). Caller holds the native
    /// commit and guarantees no in-flight step references the row.
    private func releaseForRestart(_ id: CBv2RequestID, now: ContinuousClock.Instant) {
        // A restarted request recomputes from scratch — any adopted prefix
        // credit no longer describes work that was skipped, so
        // usage.prefixCacheHitTokens must not over-credit at finish.
        invalidateAdoptedPrefix(id)
        resetResidentPrefixPublication(id)
        // Its drafter carry no longer describes its KV (the structural
        // fingerprint would catch it; drop eagerly).
        mtp?.invalidateCarry(id)
        // The scheduler rewound numComputedTokens to zero; reset the lease's
        // computed watermark and grant a fresh prefill window so the
        // re-prefill's confirmed chunks refresh the progress lease (otherwise
        // a long re-prefill is falsely killed as a stall).
        if var lease = leasesByID[id] {
            lease.markPreempted(now: now)
            leasesByID[id] = lease
        }
        if let state = kvStates.removeValue(forKey: id) {
            if let early = earlyCheckpointPublications.removeValue(forKey: id) {
                early.attachDeferredState(state)
            } else {
                backend.release(state)
            }
        }
        releaseRecurrentState(recurrentStates.removeValue(forKey: id))
    }

    /// Create per-layer KV state on first execution. On `capacityExhausted`
    /// (several same-step admissions racing for the last bytes/pages — the
    /// backend's charge is atomic, so losers surface here) the request is
    /// requeued to waiting instead of error-finished: accepted requests wait
    /// for room. Bounded by `maxCapacityRequeues` (then error-finish) and by
    /// the request deadline. Other failures error-finish as before.
    func ensureKVState(_ rec: CBv2ScheduledRequest) -> [CBv2SequenceKV?]? {
        if nativePagedBinding != nil { return ensureIssuedNativePagedKVState(rec) }
        // The authorized contiguous backend creates lazy empty row objects
        // here, not an evaluated graph. Keep admission/refund metadata atomic.
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return nil } }
        defer { nativeShutdownState?.endCommit() }
        if let state = kvStates[rec.id] { return state }
        do {
            let maxLength = rec.request.promptTokens.count + max(rec.request.maxTokens, 1)
            let state = try backend.makeSequenceState(
                layerKinds: layerKinds, promptLength: rec.tokens.count, maxLength: maxLength)
            do {
                if let recurrent = try makeRecurrentRequestState() {
                    recurrentStates[rec.id] = recurrent
                }
            } catch {
                backend.release(state)
                if let kvError = error as? CBv2KVError { throw kvError }
                throw CBv2KVError.backendIneligible(
                    reason: "recurrent state allocation failed: \(error)")
            }
            kvStates[rec.id] = state
            capacityRequeues.removeValue(forKey: rec.id)
            // Inside a launch the step's `wallStartedNanos` is reused; the
            // fallback read covers direct (test) callers only.
            rec.stampKVAllocated(
                nowNanos: launchClockNanos != 0
                    ? launchClockNanos : DispatchTime.now().uptimeNanoseconds)
            return state
        } catch let kvError as CBv2KVError {
            if case .capacityExhausted = kvError {
                let attempts = capacityRequeues[rec.id, default: 0]
                if attempts < Self.maxCapacityRequeues, scheduler.requeueOnCapacity(rec.id) {
                    capacityRequeues[rec.id] = attempts + 1
                    capacityRequeueCount += 1
                    rec.timing.capacityRequeues &+= 1
                    mtp?.invalidateCarry(rec.id)  // preempted-style restart
                    // Preempted-style lease reset too: requeueOnCapacity
                    // rewound numComputedTokens to zero, so rewind the
                    // progress watermark and grant a fresh prefill window
                    // (admission stays permanently cleared). Without this a
                    // capacity wait longer than the prefill lease leaves the
                    // stale progress deadline expired and the newly
                    // re-admitted row is killed as .prefillStall before its
                    // first healthy chunk finalizes (PR#82 review). No
                    // pending finalize can include this row's sample here —
                    // it was being admitted this step, not running — so the
                    // rollback-path deferral does not apply.
                    if var lease = leasesByID[rec.id] {
                        lease.markPreempted(now: config.clock.now())
                        leasesByID[rec.id] = lease
                    }
                    return nil
                }
                // Terminal capacity exhaustion is retryable (the backend is
                // full, not broken): finish with the canonical prefix so
                // bridges surface a capacity error, never a server error.
                finishRequest(
                    rec.id,
                    reason: .error(
                        CBv2KVError.capacityExhaustedFinishPrefix + "\(kvError)"))
                return nil
            }
            finishRequest(rec.id, reason: .error("KV allocation failed: \(kvError)"))
            return nil
        } catch {
            finishRequest(rec.id, reason: .error("KV allocation failed: \(error)"))
            return nil
        }
    }

    /// Page growth evaluates real native storage; unlike contiguous lazy-row
    /// creation it must run OUTSIDE beginCommit and retain partial results.
    private func ensureIssuedNativePagedKVState(_ rec: CBv2ScheduledRequest) -> [CBv2SequenceKV?]? {
        guard let binding = nativePagedBinding, let tracking = nativeShutdownState,
            let paged = backend as? PagedKVBackend
        else {
            return nil
        }
        if let state = kvStates[rec.id] { return state }
        var operation: CBv2NativePagedOperation?
        var unpublishedRows: [CBv2SequenceKV?]?
        var unpublishedRecurrent: CBv2RecurrentRequestState?
        do {
            let held = try binding.beginWork(requests: [rec.id])
            operation = held
            let maxLength = rec.request.promptTokens.count + max(rec.request.maxTokens, 1)
            let state = try held.withConstruction {
                try backend.makeSequenceState(
                    layerKinds: layerKinds,
                    promptLength: rec.tokens.count, maxLength: maxLength)
            }
            // The backend retains even partial rows before its throwing ledger
            // edge. Keep a complete cohort here solely for unpublished cleanup.
            unpublishedRows = state
            unpublishedRecurrent = try makeRecurrentRequestState()
            if let recurrent = unpublishedRecurrent { held.retain(owner: recurrent) }
            // No row or KDA owner becomes visible before the same required fence.
            // A late shutdown winner leaves both retained by the operation loan.
            try held.requiredDrain()
            guard tracking.beginCommit() else { return nil }
            defer { tracking.endCommit() }
            if let recurrent = unpublishedRecurrent { recurrentStates[rec.id] = recurrent }
            kvStates[rec.id] = state
            unpublishedRows = nil
            unpublishedRecurrent = nil
            capacityRequeues.removeValue(forKey: rec.id)
            rec.stampKVAllocated(
                nowNanos: launchClockNanos != 0
                    ? launchClockNanos : DispatchTime.now().uptimeNanoseconds)
            held.enqueueRetirement { held.finish() }
            return state
        } catch {
            guard tracking.mayExecute else { return nil }
            // A constructor can fail after page backing, rows or the recurrent
            // owner exist. Drain actual submitted work; never evaluate a failed
            // graph or label a resource-holding operation as unstarted.
            if let operation, operation.hasRetainedResources, !operation.completed {
                do { try operation.requiredDrain() } catch { return nil }
            }
            guard tracking.beginCommit() else { return nil }
            defer { tracking.endCommit() }
            do {
                if let rows = unpublishedRows {
                    try paged.releaseNativeValidated(rows)
                    unpublishedRows = nil
                }
                try unpublishedRecurrent?.release()
                unpublishedRecurrent = nil
            } catch {
                failNativeCompletion(.nativeWorkFailed)
                return nil
            }
            if let operation {
                operation.enqueueRetirement {
                    operation.finish(unstarted: !operation.hasRetainedResources)
                }
            }
            guard let kvError = error as? CBv2KVError else {
                finishRequest(rec.id, reason: .error("KV allocation failed: \(error)"))
                return nil
            }
            if case .capacityExhausted = kvError {
                let attempts = capacityRequeues[rec.id, default: 0]
                if attempts < Self.maxCapacityRequeues, scheduler.requeueOnCapacity(rec.id) {
                    capacityRequeues[rec.id] = attempts + 1
                    capacityRequeueCount += 1
                    rec.timing.capacityRequeues &+= 1
                    mtp?.invalidateCarry(rec.id)  // preempted-style restart
                    // Preempted-style lease reset too: requeueOnCapacity
                    // rewound numComputedTokens to zero, so rewind the
                    // progress watermark and grant a fresh prefill window
                    // (admission stays permanently cleared). Without this a
                    // capacity wait longer than the prefill lease leaves the
                    // stale progress deadline expired and the newly
                    // re-admitted row is killed as .prefillStall before its
                    // first healthy chunk finalizes (PR#82 review). No
                    // pending finalize can include this row's sample here —
                    // it was being admitted this step, not running — so the
                    // rollback-path deferral does not apply.
                    if var lease = leasesByID[rec.id] {
                        lease.markPreempted(now: config.clock.now())
                        leasesByID[rec.id] = lease
                    }
                    return nil
                }
                // Terminal capacity exhaustion is retryable (the backend is
                // full, not broken): finish with the canonical prefix so
                // bridges surface a capacity error, never a server error.
                finishRequest(
                    rec.id,
                    reason: .error(
                        CBv2KVError.capacityExhaustedFinishPrefix + "\(kvError)"))
                return nil
            }
            finishRequest(rec.id, reason: .error("KV allocation failed: \(kvError)"))
            return nil
        }
    }

    private func makeRecurrentRequestState() throws -> CBv2RecurrentRequestState? {
        guard let spec = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec else {
            return nil
        }
        let recurrent = try CBv2RecurrentRequestState(spec: spec)
        let existingRecurrentBytes = recurrentStates.values.reduce(0) { total, live in
            Self.saturatingAdd(total, live.byteCount)
        }
        let combined = Self.saturatingAdd(
            backend.bytesReserved,
            Self.saturatingAdd(existingRecurrentBytes, recurrent.byteCount))
        guard combined <= backend.bytesCapacity else {
            throw CBv2KVError.capacityExhausted(
                needed: recurrent.byteCount,
                available: max(
                    0, backend.bytesCapacity - backend.bytesReserved - existingRecurrentBytes))
        }
        return recurrent
    }

    private func releaseRecurrentState(_ state: CBv2RecurrentRequestState?) {
        guard let state else { return }
        flushDeferredRecurrentCommits()
        do { try state.release() } catch {
            preconditionFailure("CBv2 recurrent release failed: \(error)")
        }
    }

    // MARK: Streams

    func stream(for id: CBv2RequestID) -> CBv2OutputStream? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return streams[id]
    }

    private func takeStream(_ id: CBv2RequestID) -> CBv2OutputStream? {
        stateLock.lock()
        streamGenerations.removeValue(forKey: id)
        let stream = streams.removeValue(forKey: id)
        stateLock.unlock()
        stream?.releaseEngineOwnership()
        return stream
    }

    /// Remove and acknowledge exactly the stream generation whose backend
    /// ownership has retired. Identity matching prevents stale deferred work
    /// from removing a later generation if invariants are violated elsewhere.
    private func retireStream(
        _ id: CBv2RequestID,
        matching expected: CBv2OutputStream,
        afterRetirement terminal: (() -> Void)? = nil,
        waitsForTerminalConsumer: Bool = false
    ) {
        if nativeShutdownState != nil {
            if let index = nativePendingRetirements.firstIndex(where: {
                $0.id == id && $0.stream === expected
            }) {
                if nativePendingRetirements[index].terminal == nil {
                    nativePendingRetirements[index].terminal = terminal
                    nativePendingRetirements[index].terminalIsConsumer = waitsForTerminalConsumer
                }
            } else {
                nativePendingRetirements.append(
                    (id, expected, terminal, waitsForTerminalConsumer, false))
            }
            guard !nativeRetirementAcknowledgementQueued else { return }
            nativeRetirementAcknowledgementQueued = true
            // The callback runs only after the current launch/finalize/error
            // stack (including its temporary step/row aliases) has unwound.
            engineQueue.async { [weak self] in self?.acknowledgeNativeRetirements() }
            return
        }
        retireStreamImmediately(id, matching: expected)
        terminal?()
    }

    private func acknowledgeNativeRetirements() {
        nativeRetirementAcknowledgementQueued = false
        guard let tracking = nativeShutdownState, tracking.mayExecute else { return }
        nativeRetirementBoundaryForTesting?("beforeAcknowledgement", nil)
        guard
            tracking.commitIfHealthy({
                let ready = nativePendingRetirements.filter { pending in
                    scheduler.record(for: pending.id) == nil && kvStates[pending.id] == nil
                        && inFlight?.participants.contains(pending.id) != true
                        && nativeRetiredRowOwners[pending.id] == nil
                        && nativePrefixPendingByRequest[pending.id] == nil
                        && pendingMiMoKeyRangeByRequest[pending.id] == nil
                        && pendingNativePagedByRequest[pending.id] == nil
                        && !nativePrefixRetiredRows.values.contains(where: {
                            $0.requestID == pending.id
                        })
                        && !pending.terminalStarted
                }
                guard !ready.isEmpty else { return }
                // The previous eager binding can retain retired rows after backend
                // accounting is zero. This is metadata-only unbinding, not a fence
                // or model operation. Already-submitted live-row graphs retain
                // their own evaluation targets; the next eager use rebinds normally.
                (cacheProvider as? CBv2CompositionInvalidating)?.releaseBoundRows()
                for entry in ready {
                    if entry.terminalIsConsumer {
                        if let index = nativePendingRetirements.firstIndex(where: {
                            $0.id == entry.id && $0.stream === entry.stream
                        }) {
                            nativePendingRetirements[index].terminalStarted = true
                        }
                        // Scheduling/loan registration only. The actual host flush
                        // occurs on detokQueue, then atomically acknowledges and
                        // publishes while healthy. Keep this stream reachable by
                        // the watchdog until that consumer completes.
                    } else {
                        _ = completeNativeRetirement(entry.id, matching: entry.stream)
                    }
                    entry.terminal?()
                }
            })
        else { return }
        // May fence at a true shutdown boundary; never under the commit lock.
        completeDrainIfReady()
    }

    /// Caller is on the engine queue and holds the healthy first-winner commit.
    /// The host terminal consumer dispatches publication back here after flush;
    /// its counted loan is not released until the following queued callback.
    private func completeNativeRetirement(_ id: CBv2RequestID, matching expected: CBv2OutputStream)
        -> Bool
    {
        guard nativePendingRetirements.contains(where: { $0.id == id && $0.stream === expected })
        else { return false }
        nativePendingRetirements.removeAll { $0.id == id && $0.stream === expected }
        if rectangularDenseBudget != nil || nativePagedBinding?.supportsNativeMTP == true,
            nativeCompletePrefixContract == nil
        {
            // Same queued boundary already proved no in-flight step, retired
            // row roots or bound-cache aliases for this exact stream generation.
            // A failed required completion cannot enter this healthy commit.
            nativePrefixReservations.removeValue(forKey: id)?.release()
        }
        retireStreamImmediately(id, matching: expected)
        return true
    }

    /// Called only after the outer completed group's root retirement (or a
    /// no-in-flight request cleanup). Never release an outer error group's
    /// owners from its nested previous-step finalizer. All callers hold the
    /// healthy commit; no new native wait or model operation occurs here.
    private func releaseCompletedNativeRetiredRows() {
        guard nativeShutdownState?.mayExecute == true, nativeRetirementGroupDepth <= 1 else {
            return
        }
        let retired = nativeRetiredRowOwners
        nativeRetiredRowOwners = [:]
        for states in retired.values {
            for state in states { backend.release(state) }
        }
        // This local dictionary/its row aliases die before the separate
        // queue acknowledgement can release the host's shared C wait.
        for entry in nativePrefixRetiredRows.values where !entry.started {
            entry.started = true
            beginNativeCompletePrefixRetirement(entry)
        }
    }

    private func retireStreamImmediately(_ id: CBv2RequestID, matching expected: CBv2OutputStream) {
        stateLock.lock()
        let retired: CBv2OutputStream?
        if streams[id] === expected {
            streamGenerations.removeValue(forKey: id)
            retired = streams.removeValue(forKey: id)
        } else {
            retired = nil
        }
        stateLock.unlock()
        if let retired,
            let token = nativePreparedMedia.values.first(where: { $0.stream === retired })
        {
            // Called from a short first-winner commit. Defer host accounting
            // and alias destruction until that frame/lock has unwound.
            engineQueue.async { [self, token, retired] in
                finishPreparedMedia(token, acknowledging: retired)
            }
        } else {
            retired?.releaseEngineOwnership()
        }
    }

    // MARK: Reconciled-usage snapshots (watchdog-readable)

    /// Publish the reconciled usage for `id` under `stateLock` so the watchdog
    /// thread can read it while the engine thread is wedged.
    private func setUsageSnapshot(_ id: CBv2RequestID, _ usage: CBv2Usage) {
        stateLock.lock()
        usageSnapshots[id] = usage
        stateLock.unlock()
    }

    private func clearUsageSnapshot(_ id: CBv2RequestID) {
        stateLock.lock()
        usageSnapshots.removeValue(forKey: id)
        stateLock.unlock()
    }

    // MARK: Test/telemetry introspection

    /// Engine-queue-synchronized snapshot of paused (backpressured) rows.
    /// Blocks until the current step boundary; test/telemetry use only.
    func pausedIDsSnapshot() -> Set<CBv2RequestID> {
        engineQueue.sync { Set(scheduler.running.filter(\.isBackpressured).map(\.id)) }
    }

    // MARK: Gauges

    func publishGauges() {
        // kvBytesCapacity carries the ADMISSION ceiling so a runtime
        // re-slice reads back consistently between the resize point-update
        // and per-step publishes (on the paged backend the two ledgers
        // diverge — the pool is construction-fixed). An INSTALLED ledger is
        // authoritative even at 0 (a legitimate zero re-slice must not be
        // overwritten with pool truth and re-advertise capacity that
        // admission rejects); backend truth is the fallback only for
        // ledger-less (bare-loop test) constructions. The installed admission
        // ledger includes target KV, recurrent fixed residency, assistant KV,
        // and external carve-outs. The backend can hold a larger target-only
        // promise (for example contiguous prompt + initial growth slack), so
        // reconcile that target promise with the ledger's non-backend portion
        // and take the larger complete obligation.
        let recurrentBytes = recurrentStates.values.reduce(0) { total, state in
            let (sum, overflow) = total.addingReportingOverflow(state.materializedByteCount)
            return overflow ? Int.max : sum
        }
        let detachedAssistantStates =
            (inFlight?.mtpRound?.verify?.rows.compactMap(\.assistantState) ?? [])
            + (inFlight?.mtpRound?.committedObservationRows.map(\.assistantState) ?? [])
            + (inFlight?.mtpRound?.deferredAssistantReleases ?? [])
        let assistantBytes =
            mtp?.materializedAssistantBytes(
                detachedStates: detachedAssistantStates) ?? 0
        let reservedBytes: Int
        if let admission = capacity as? AdmissionV2 {
            if (backend as? PagedKVBackend)?.pool.physicalLease != nil {
                // Segmented rows prepay their full logical promise. The ledger
                // already reconciles it atomically with physical slack, and
                // retains detached owners through asynchronous retirement.
                reservedBytes = Self.saturatingAdd(
                    admission.bytesReserved, admission.bytesExternallyReserved)
            } else {
                let target = admission.targetBytesReserved(
                    partitionedBy: Set(kvStates.keys))
                let materializedTarget = max(backend.bytesReserved, target.materialized)
                reservedBytes = Self.saturatingAdd(
                    Self.saturatingAdd(materializedTarget, target.unmaterialized),
                    admission.nonBackendBytesReserved)
            }
        } else {
            reservedBytes = Self.saturatingAdd(backend.bytesReserved, recurrentBytes)
        }
        gauges.update(
            CBv2CapacitySnapshot(
                activeRequests: scheduler.runningCount,
                waitingRequests: scheduler.waitingCount,
                kvBytesInUse: Self.saturatingAdd(
                    Self.saturatingAdd(backend.bytesInUse, recurrentBytes), assistantBytes),
                kvBytesCapacity: capacity?.bytesCapacity ?? backend.bytesCapacity,
                kvBytesBackendCapacity: backend.bytesCapacity,
                kvBytesReserved: reservedBytes,
                activeTokens: scheduler.activeTokens,
                stepsExecuted: stepCount,
                stepWallNanosTotal: stepWallNanosTotal,
                decodeRowsTotal: decodeRowsTotal,
                pagedStorage: (backend as? PagedKVBackend)?.pool.segmentStorageSnapshot,
                hasUnmeasuredAssistantResidency: mtp?.hasUnmeasuredAssistantResidency(
                    detachedStates: detachedAssistantStates) ?? false))
    }

    static func saturatingAdd(_ lhs: Int, _ rhs: Int) -> Int {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int.max : value
    }

    /// Cumulative counters (`stepWallNanosTotal`, `decodeRowsTotal`) must
    /// never decrease: pin at `.max` instead of wrapping.
    static func saturatingAdd(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? UInt64.max : value
    }

    static func positionOffset(_ state: [CBv2SequenceKV?]) -> Int {
        for slot in state {
            if let row = slot {
                return row.absoluteOffset
            }
        }
        preconditionFailure("CBv2 position state has no owning attention row")
    }

    // MARK: Watchdog (engine health signal)

    private var watchdogTimer: DispatchSourceTimer?

    private func markStepStarted() {
        stateLock.lock()
        stepStartedNanos = DispatchTime.now().uptimeNanoseconds
        stateLock.unlock()
    }

    private func markStepEnded() {
        let nativeIncomplete = nativeShutdownState?.isIncomplete == true
        stateLock.lock()
        stepStartedNanos = 0
        wedgeReported = false
        _healthy = !nativeIncomplete
        stateLock.unlock()
    }

    deinit {
        CBv2PromptRoom.shared.remove(ObjectIdentifier(self))
        watchdogTimer?.cancel()
        unregisterIdleAllocatorCacheTrim()
    }

    private func startWatchdog() {
        let timer = DispatchSource.makeTimerSource(queue: watchdogQueue)
        timer.schedule(
            deadline: .now() + config.watchdogInterval, repeating: config.watchdogInterval)
        timer.setEventHandler { [weak self] in self?.watchdogTick() }
        timer.resume()
        watchdogTimer = timer
    }

    private func stopWatchdog() {
        watchdogTimer?.cancel()
        watchdogTimer = nil
    }

    /// Runs on the watchdog queue. The engine thread may be blocked inside a
    /// wedged eval, so this touches ONLY lock-protected state and the
    /// (thread-safe) streams: consumers get a timely error, every live
    /// request is marked for cancellation (cleaned up if the loop ever
    /// resumes), and the health signal flips for provider heartbeats.
    private func watchdogTick() {
        stateLock.lock()
        let started = stepStartedNanos
        guard started != 0 else {
            stateLock.unlock()
            return
        }
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds &- started) / 1_000_000_000
        guard elapsed > config.stepTimeout, !wedgeReported else {
            stateLock.unlock()
            return
        }
        wedgeReported = true
        _healthy = false
        let liveStreams = streams
        let deadlineOperations = Array(deadlineAdmissionOperations.values)
        for operation in deadlineOperations where operation.phase != .completed {
            operation.phase = .failedExternally
        }
        // Snapshot the reconciled usage observed before the wedge under the
        // SAME lock, so each terminal carries the tokens generated so far
        // instead of raw zero usage (the engine thread is wedged and cannot
        // reconcile now).
        let usageByID = usageSnapshots
        for id in liveStreams.keys {
            if let generation = streamGenerations[id] {
                pendingCancels[id] = generation
            }
        }
        stateLock.unlock()

        // Signal BEFORE erroring the streams: a consumer woken by the
        // terminal event must be able to observe the wedge side effects
        // (health metric, telemetry) immediately.
        _ = nativeShutdownState?.fail(.stepWatchdog)
        onStepWedge?(elapsed)
        let message = "engine step exceeded \(Int(config.stepTimeout))s watchdog"
        for (id, stream) in liveStreams {
            stream.finish(
                reason: .terminal(cause: .watchdog, message: message),
                usage: usageByID[id]
                    ?? CBv2Usage(promptTokens: 0, completionTokens: 0))
        }
        for operation in deadlineOperations {
            operation.waiter.resume(returning: .capacityRejected)
        }
    }
}

// MARK: - Idle residency heartbeat (`EngineV2.setIdleResidencyHeartbeat`)

extension EngineLoopV2 {
    /// Sets the idle residency heartbeat (nil or zero: off; otherwise at least
    /// 100 ms). Off unless a caller sets it: today only the provider's Qwen4
    /// wired residency, while its ticket is held. The driver drops a process's
    /// Metal residency sets once its GPU queue has idled ~1.8-2.5 s (BATCH mi3);
    /// one tiny command buffer per interval of continuous idle keeps them
    /// resident, so the first request after a long idle does not re-wire the
    /// model. Keep the interval well under 1.8 s.
    func setIdleResidencyHeartbeat(interval: Duration?) {
        let nanos: UInt64
        if let interval, interval > .zero {
            let components = interval.components
            let whole = UInt64(clamping: components.seconds).multipliedReportingOverflow(
                by: 1_000_000_000)
            let total =
                whole.overflow
                ? UInt64.max : whole.partialValue &+ UInt64(components.attoseconds / 1_000_000_000)
            nanos = max(total, 100_000_000)
        } else {
            nanos = 0
        }
        engineQueue.async { [weak self] in
            guard let self else { return }
            self.idleHeartbeatNanos = nanos
            self.idleHeartbeatStepMark = -1
        }
    }

    /// The idle branch's check (engine queue). A step since the last check
    /// restarts the clock; after `idleHeartbeatNanos` of continuous idle, one tiny
    /// evaluation on the engine's stream, then the clock restarts. Never while
    /// draining, stopped, or on a natively tracked engine.
    func idleResidencyHeartbeatIfDue() {
        guard running, !draining, nativeShutdownState == nil else { return }
        let now = DispatchTime.now().uptimeNanoseconds
        if stepCount != idleHeartbeatStepMark {
            idleHeartbeatStepMark = stepCount
            idleHeartbeatLastNanos = now
            return
        }
        guard now &- idleHeartbeatLastNanos >= idleHeartbeatNanos else { return }
        let scratch = idleHeartbeatScratch ?? MLXArray.zeros([16], dtype: .float32)
        idleHeartbeatScratch = scratch
        eval(scratch + 1)
        idleHeartbeatCount += 1
        idleHeartbeatLastNanos = DispatchTime.now().uptimeNanoseconds
    }

    /// Tests: heartbeats sent so far. Read on the engine queue.
    var idleHeartbeatCountForTesting: Int { onEngineQueueSync { idleHeartbeatCount } }
}

// MARK: - Idle wake (`CBv2IdleWakeModel`): enqueue kick + idle recheck backoff

extension EngineLoopV2 {
    static func parseIdleWakeEnvOverride(_ key: String, environment: [String: String]) -> Bool? {
        guard
            let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(), !raw.isEmpty
        else { return nil }
        if ["0", "false", "no", "off"].contains(raw) { return false }
        if ["1", "true", "yes", "on"].contains(raw) { return true }
        return nil
    }

    static let envIdleWakeOverride = parseIdleWakeEnvOverride(
        "DARKBLOOM_CBV2_IDLE_WAKE", environment: ProcessInfo.processInfo.environment)
    static let envIdleWakeLongBackoffOverride = parseIdleWakeEnvOverride(
        "DARKBLOOM_CBV2_IDLE_WAKE_LONG_BACKOFF", environment: ProcessInfo.processInfo.environment)
    static let envIdleWakeCoalesceOverride = parseIdleWakeEnvOverride(
        "DARKBLOOM_CBV2_IDLE_WAKE_COALESCE", environment: ProcessInfo.processInfo.environment)

    /// Continuous true idle (no work, not draining) after which the recheck
    /// backs off, and the backed-off period: 25 ms from 100 ms of idle, 200 ms
    /// from 1 s (`idleWakeLongBackoff`). A backed-off recheck never sleeps past the residency
    /// heartbeat's due time, so the heartbeat (<= 1.2 s) stays on time; retained
    /// segments release after 30 s.
    static let idleWakeBackoffAfterNanos: UInt64 = 100_000_000
    static let idleWakeBackoffSeconds: TimeInterval = 0.025
    static let idleWakeLongBackoffAfterNanos: UInt64 = 1_000_000_000
    static let idleWakeLongBackoffSeconds: TimeInterval = 0.2

    /// The delay before the next idle recheck for `idleForNanos` of true idle:
    /// the configured interval before 100 ms, 25 ms from 100 ms, and 200 ms
    /// from 1 s when `longBackoff` is on, never past a due residency heartbeat.
    /// With work waiting (nothing fits) or while draining it keeps
    /// `idleRecheckInterval`.
    static func idleRecheckDelay(
        idleForNanos: UInt64, hasWork: Bool, draining: Bool, longBackoff: Bool,
        heartbeatDueNanos: UInt64?, nowNanos: UInt64, idleRecheckInterval: TimeInterval
    ) -> TimeInterval {
        let backOff =
            !draining && !hasWork && idleForNanos >= Self.idleWakeBackoffAfterNanos
        var stage =
            longBackoff && idleForNanos >= Self.idleWakeLongBackoffAfterNanos
            ? Self.idleWakeLongBackoffSeconds : Self.idleWakeBackoffSeconds
        // Wake for the residency heartbeat when it is due (it fires from the
        // idle branch); a due time already past (it cannot fire) bounds nothing.
        if backOff, let due = heartbeatDueNanos, due > nowNanos {
            stage = min(stage, TimeInterval(due - nowNanos) / 1e9)
        }
        return backOff ? max(idleRecheckInterval, stage) : idleRecheckInterval
    }

    /// `scheduleIdleRecheck` under `idleWake`: the same recheck, marked live by a
    /// generation so an enqueue kick can supersede it, and backed off while the
    /// loop has been truly idle for 100 ms. With work waiting (nothing fits) or
    /// while draining it keeps `config.idleRecheckInterval`.
    func scheduleWakeableIdleRecheck() {
        let now = DispatchTime.now().uptimeNanoseconds
        if stepCount != idleWakeStepMark {
            idleWakeStepMark = stepCount
            idleWakeSinceNanos = now
        }
        let idleFor = now &- idleWakeSinceNanos
        let heartbeatDue =
            idleHeartbeatNanos > 0
            ? idleHeartbeatLastNanos &+ idleHeartbeatNanos : nil
        let delay = Self.idleRecheckDelay(
            idleForNanos: idleFor, hasWork: scheduler.hasWork, draining: draining,
            longBackoff: idleWakeLongBackoff, heartbeatDueNanos: heartbeatDue,
            nowNanos: now, idleRecheckInterval: config.idleRecheckInterval)
        idleRecheckGeneration &+= 1
        let generation = idleRecheckGeneration
        idleRecheckPending = true
        engineQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, generation == self.idleRecheckGeneration else { return }
            self.idleRecheckPending = false
            self.idleRecheckFireCount += 1
            self.engineStep()
        }
    }

    /// Runs at the tail of an accepted enqueue's engine-queue frame. With an
    /// idle recheck pending (the loop is idle), supersede it and return `true`
    /// so the caller invokes `engineStep()` directly (zero extra dispatch hop)
    /// once its frame's locks and gauge updates have finished. With coalescing
    /// enabled, arm the coalesce window timer and return `false`. With no idle
    /// recheck pending, a step chain is already in flight and picks the request
    /// up (`false`). Either way exactly one chain continues.
    ///
    /// Preparation hold: when the only request is the one just queued and
    /// other requests are still being prepared (`beginPromptPreparation`), the
    /// window stays open until they are queued, at most `prepHoldNanos`, then
    /// closes after the quiet gap. `allowPrepHold` false (a deadline admission)
    /// neither opens nor keeps one.
    @discardableResult
    func kickIdleEngineIfPending(allowPrepHold: Bool = true) -> Bool {
        // `idleWakeCoalesce`: an enqueue while the window a kick opened is still
        // open (no step has run since) joins it and pushes its step out.
        if idleKickWindowOpen {
            if stepCount == idleKickWindowStepMark {
                idleKickJoinCount += 1
                if !allowPrepHold { prepHoldOpen = false }
                scheduleIdleKickWindowStep()
                return false
            }
            idleKickWindowOpen = false
            prepHoldOpen = false
        }
        guard idleRecheckPending else { return false }
        idleRecheckGeneration &+= 1
        idleRecheckPending = false
        enqueueKickCount += 1
        var holds =
            allowPrepHold && prepHoldNanos > 0 && scheduler.runningCount == 0
            && scheduler.waitingCount == 1 && promptPreparationsPending > 0
        // Tail alignment already brings a one-cell head start into step when the
        // final cells, taken as long as this request's own, fit one cell.
        if holds, prepHoldDefersToTailAlign, let row = scheduler.waiting.first,
            scheduler.prefillTailAlignAbsorbsOneCellLead(
                of: row, peers: promptPreparationsPending)
        {
            holds = false
            prepHoldDeferredCount += 1
        }
        // Under arrival order a long prompt is read alone, so its peers' arrival
        // changes nothing for it.
        if holds, let row = scheduler.waiting.first, scheduler.arrivalOrderReadsAlone(row) {
            holds = false
        }
        if holds || idleWakeCoalesce {
            if holds { prepHoldCount += 1 }
            prepHoldOpen = holds
            idleKickWindowOpen = true
            idleKickWindowStartNanos = DispatchTime.now().uptimeNanoseconds
            idleKickWindowStepMark = stepCount
            scheduleIdleKickWindowStep()
            return false
        }
        return true
    }

    /// `DARKBLOOM_CBV2_PREP_HOLD_MAX_MS`: trimmed decimal milliseconds,
    /// 0...10,000; 0 disables the preparation hold. Unset or malformed: 500.
    static let envPrepHoldNanos = prepHoldNanos(environment: ProcessInfo.processInfo.environment)

    /// `DARKBLOOM_CBV2_PREP_HOLD_DEFER_TO_TAIL_ALIGN`: on unless `0`, `false`,
    /// `no` or `off` (trimmed, any case); off holds whenever preparations remain.
    static let envPrepHoldDefersToTailAlign = prepHoldDefersToTailAlign(
        environment: ProcessInfo.processInfo.environment)

    static func prepHoldDefersToTailAlign(environment: [String: String]) -> Bool {
        guard
            let raw = environment["DARKBLOOM_CBV2_PREP_HOLD_DEFER_TO_TAIL_ALIGN"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "no", "off"].contains(raw)
    }

    static func prepHoldNanos(environment: [String: String]) -> UInt64 {
        guard
            let raw = environment["DARKBLOOM_CBV2_PREP_HOLD_MAX_MS"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let ms = Int(raw), (0 ... 10_000).contains(ms)
        else { return 500_000_000 }
        return UInt64(ms) * 1_000_000
    }

    /// See `EngineV2.beginPromptPreparation()`. Any thread.
    func beginPromptPreparation() -> CBv2PromptPreparation {
        promptPreparationLock.withLock { promptPreparationCount += 1 }
        return CBv2PromptPreparation(loop: self)
    }

    /// Any thread. Never below zero. `recheck` lets an open hold close once
    /// nothing prepares; an enqueue frame rechecks through its own kick.
    func promptPreparationEnded(recheck: Bool) {
        promptPreparationLock.withLock {
            promptPreparationCount = max(0, promptPreparationCount - 1)
        }
        guard recheck else { return }
        engineQueue.async { [weak self] in
            guard let self, self.prepHoldOpen, self.idleKickWindowOpen,
                self.stepCount == self.idleKickWindowStepMark
            else { return }
            self.scheduleIdleKickWindowStep()
        }
    }

    var promptPreparationsPending: Int { promptPreparationLock.withLock { promptPreparationCount } }

    /// The quiet gap after the latest enqueue and the cap after the kick.
    static let idleKickQuietNanos: UInt64 = 400_000
    static let idleKickCapNanos: UInt64 = 1_500_000

    /// (Re)arms the window's step: `idleKickQuietNanos` after now, never past
    /// the cap, on a strict timer with no leeway (`asyncAfter`'s GCD leeway,
    /// max(10 % of the delay, 1 ms), would hold a lone request ~1 ms longer).
    /// Re-arming moves the one timer's deadline. The step runs only while the
    /// window is open and no step ran since it opened (another chain then
    /// serves the queued requests): exactly one chain continues.
    func scheduleIdleKickWindowStep() {
        let now = DispatchTime.now().uptimeNanoseconds
        let window = idleKickWindowForTesting
        let quiet = window?.quietNanos ?? Self.idleKickQuietNanos
        let due: UInt64
        if prepHoldOpen {
            // Hold until every announced request is queued, then the quiet gap.
            let cap = idleKickWindowStartNanos &+ prepHoldNanos
            due = promptPreparationsPending > 0 ? cap : min(now &+ quiet, cap)
        } else {
            let cap = idleKickWindowStartNanos &+ (window?.capNanos ?? Self.idleKickCapNanos)
            due = min(now &+ quiet, cap)
        }
        idleKickWindowGeneration &+= 1
        let timer: DispatchSourceTimer
        if let existing = idleKickWindowTimer {
            timer = existing
        } else {
            timer = DispatchSource.makeTimerSource(flags: .strict, queue: engineQueue)
            timer.setEventHandler { [weak self] in self?.idleKickWindowFired() }
            timer.schedule(deadline: .distantFuture, repeating: .never, leeway: .nanoseconds(0))
            timer.resume()
            idleKickWindowTimer = timer
        }
        timer.schedule(
            deadline: DispatchTime(uptimeNanoseconds: max(due, now)), repeating: .never,
            leeway: .nanoseconds(0))
    }

    /// The window's timer fired (engine queue).
    func idleKickWindowFired() {
        guard idleKickWindowOpen else { return }
        idleKickWindowOpen = false
        if prepHoldOpen, promptPreparationsPending > 0 { prepHoldCapReleaseCount += 1 }
        prepHoldOpen = false
        guard stepCount == idleKickWindowStepMark else { return }
        engineStep()
    }

    /// Tests: enqueue kicks fired, live idle rechecks fired, whether the loop
    /// opted in. Read on the engine queue.
    var enqueueKickCountForTesting: Int { onEngineQueueSync { enqueueKickCount } }
    var idleKickJoinCountForTesting: Int { onEngineQueueSync { idleKickJoinCount } }
    /// For deterministic tests only (internal, never env): enables coalescing
    /// (when `idleWake` is active) and sets this loop's coalescing window, on
    /// the engine queue.
    func setIdleKickWindowForTesting(quietNanos: UInt64, capNanos: UInt64) {
        onEngineQueueSync {
            idleWakeCoalesce = idleWake
            idleKickWindowForTesting = (quietNanos: quietNanos, capNanos: capNanos)
        }
    }
    var idleRecheckFireCountForTesting: Int { onEngineQueueSync { idleRecheckFireCount } }
    var idleWakeForTesting: Bool { onEngineQueueSync { idleWake } }
    var idleWakeLongBackoffForTesting: Bool { onEngineQueueSync { idleWakeLongBackoff } }
    var idleWakeCoalesceForTesting: Bool { onEngineQueueSync { idleWakeCoalesce } }
    var prepHoldCountForTesting: Int { onEngineQueueSync { prepHoldCount } }
    var prepHoldCapReleaseCountForTesting: Int { onEngineQueueSync { prepHoldCapReleaseCount } }
    func setPrepHoldForTesting(nanos: UInt64) { onEngineQueueSync { prepHoldNanos = nanos } }
    var prepHoldDeferredCountForTesting: Int { onEngineQueueSync { prepHoldDeferredCount } }
    func setPrepHoldDefersToTailAlignForTesting(_ defers: Bool) {
        onEngineQueueSync { prepHoldDefersToTailAlign = defers }
    }
    /// Puts the scheduler on the company-invariant grid `grid`, as EngineV2
    /// does for a model whose partition ignores company.
    func setCompanyInvariantGridForTesting(_ grid: Int) {
        onEngineQueueSync {
            scheduler.fixedPrefillChunkGrid = grid
            scheduler.disarmsSoloStripe = true
        }
    }
}

/// A request being rendered and tokenized for one engine
/// (`EngineV2.beginPromptPreparation()`). `end()` is idempotent, and
/// releasing the last reference ends it too.
public final class CBv2PromptPreparation: @unchecked Sendable {
    private let lock = NSLock()
    private var open = true
    private weak var loop: EngineLoopV2?

    init(loop: EngineLoopV2) { self.loop = loop }

    /// A preparation dropped without `end()` (an error, a cancellation, a
    /// request served elsewhere) must not hold later requests.
    deinit { end() }

    /// Ends a preparation whose request will not be queued (refused, failed
    /// or cancelled). A submit inside `EngineV2.$promptPreparation` ends it
    /// as its request is queued, so a later call does nothing.
    public func end() {
        if take() { loop?.promptPreparationEnded(recheck: true) }
    }

    /// Marks it ended for `loop`'s own enqueue; false when already ended or
    /// begun on another engine.
    func take(for loop: EngineLoopV2? = nil) -> Bool {
        if let loop, loop !== self.loop { return false }
        return lock.withLock {
            defer { open = false }
            return open
        }
    }
}
