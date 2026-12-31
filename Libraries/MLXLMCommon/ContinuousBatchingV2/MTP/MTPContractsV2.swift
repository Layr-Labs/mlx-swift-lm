// MTPContractsV2.swift
//
// ContinuousBatchingV2 — Gemma-4-style MTP (multi-token prediction /
// speculative decoding) integration contracts.
//
// Design (mirrors the KV-less frozen-KV drafter that vLLM and SGLang
// independently converged on for Gemma 4, and our own v1 engine shipped):
//
//   - The DRAFTER writes no KV. Each round it attends a snapshot of the
//     target's KV at exactly TWO layers (the last non-shared full-attention
//     layer and the last non-shared sliding-attention layer), with a
//     CONSTANT query RoPE position per round (the anchor = the absolute
//     position of the row's newest confirmed-but-unfed token).
//   - Per round, for each speculating row: chain k drafter forwards
//     (greedy argmax, seed = newest confirmed token + the target's pre-norm
//     hidden at the position before it), then verify [seed, d_1..d_k] in ONE
//     rectangular [B, 1+k] target forward. The accept-walk
//     (`Gemma4SpeculativeWalk` semantics: accept while target argmax ==
//     draft, always emit target argmax at the first divergence / bonus
//     position) emits a+1 tokens; the k−a rejected tokens are rolled back
//     per row (exact — see `CBv2SequenceKV.supportsSpeculativeWrites`).
//   - GREEDY-ONLY losslessness is the parity invariant: MTP-on output is
//     token-exact vs MTP-off for temperature-0 requests. Non-greedy rows
//     never speculate.
//
// Layering: everything here is model-family-agnostic. The Gemma-4 drafter
// module, its masks, and the accept-walk live in MLXLLM; they reach the
// engine through `CBv2MTPDrafter` / `CBv2MTPForwardable` (same pattern as
// `CBv2EmbeddingForwardable` for multimodal).

import Foundation
import MLX

// MARK: - Model seam (verify forward + capture geometry)

/// Additive target capability for extracting exact top-two policy evidence
/// from logits without forcing device evaluation.
public protocol CBv2MTPPolicyTopTwoProviding: AnyObject {
    func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray)
}

/// Additive target capability for fusing reserved-token masking, non-finite
/// detection, and exact top-two extraction into one vocabulary scan during
/// rectangular MTP verification when raw logits are not otherwise consumed.
/// Credit: benbuschmann, submission 547322bc.
public protocol CBv2MTPPolicyTopTwoNonFiniteProviding: CBv2MTPPolicyTopTwoProviding {
    var cbv2MTPTopTwoNonFiniteAvailable: Bool { get }
    func cbv2WithDeferredLogitsMask<R>(_ body: () throws -> R) rethrows -> R
    func cbv2MTPTopTwoAndNonFinite(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray, nonFinite: MLXArray)
}

/// Runtime availability for type-erased model adapters whose static wrapper
/// type cannot express whether the wrapped target implements top-two.
public protocol CBv2MTPPolicyTopTwoCapabilityProviding: AnyObject {
    var cbv2MTPPolicyTopTwoAvailable: Bool { get }
}

/// Which layer indices the engine snapshots for the drafter's frozen KV.
/// Indices are MODEL layer indices (== positions in the engine's per-layer
/// caches array). Both referenced layers must OWN storage (non-KV-shared).
public struct CBv2MTPCaptureLayers: Sendable, Equatable {
    /// Last non-shared full-attention layer.
    public var full: Int
    /// Last non-shared sliding-attention layer.
    public var sliding: Int
    public init(full: Int, sliding: Int) {
        self.full = full
        self.sliding = sliding
    }
}

/// Model-level surface for `LanguageModel` conformers reached through
/// `CBv2SteppableLanguageModelAdapter` (Gemma4TextModel conforms): the
/// KVCache-shaped twin of the `CBv2MTPSteppableModel` requirements.
public protocol CBv2MTPForwardable: AnyObject {
    /// nil when this model cannot drive MTP (no capture layers).
    var cbv2MTPCaptureLayers: CBv2MTPCaptureLayers? { get }
    /// Forward returning (softcapped) logits [B, L, vocab] AND the pre-norm
    /// last-decoder-layer hidden [B, L, hidden] — the tensor the Gemma-4
    /// drafter was trained against. Must be numerically identical to the
    /// plain forward on the logits side.
    func cbv2ForwardWithHidden(_ tokens: MLXArray, caches: [KVCache])
        -> (logits: MLXArray, lastHidden: MLXArray)
}

extension CBv2MTPForwardable {
    /// Identity may normalize an outer language-model wrapper to the inner
    /// text target that actually owns embeddings, logits, hidden, and KV.
    public var cbv2MTPTargetIdentity: ObjectIdentifier { ObjectIdentifier(self) }
}

/// Recurrent target counterpart to `CBv2MTPForwardable`. Hybrid targets must
/// receive the same request-owned transaction objects used by ordinary CBv2
/// decode; the assistant never owns or aliases these states.
public protocol CBv2RecurrentMTPForwardable:
    AnyObject, CBv2RecurrentLanguageModelForwardable
{
    var cbv2MTPTargetIdentity: ObjectIdentifier { get }
    func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

extension CBv2RecurrentMTPForwardable {
    public var cbv2MTPTargetIdentity: ObjectIdentifier { ObjectIdentifier(self) }
}

/// Capture-verify refinement of `CBv2RecurrentMTPForwardable` (MTPLX GDN
/// capture-commit pattern): ONE forward over the whole `[B, 1+k]` verify
/// window during which every recurrent layer stages per-position captured
/// conv/SSM stacks via `CBv2RecurrentStateEvaluation.stageCaptured`. Commit
/// selects the captured state at the accepted position on device; rollback
/// keeps the pre-verify committed state. Attention KV rolls back by trim as
/// usual, so no repair forward is ever needed.
public protocol CBv2RecurrentCaptureMTPForwardable: CBv2RecurrentMTPForwardable {
    /// Same contract as `cbv2ForwardWithHidden`, but each recurrent
    /// transaction receives captured `[L, ...]` per-position stacks
    /// (`L == tokens.dim(1)`) instead of a single final state.
    func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

/// Steppable models that can drive MTP rounds. Additive refinement of
/// `CBv2SteppableModel`; the engine speculates only when the bound model
/// conforms AND `mtpCaptureLayers` is non-nil AND a drafter is configured.
public protocol CBv2RecurrentPrefillHiddenForwardable: CBv2RecurrentMTPForwardable {
    /// Preserve every trusted hidden row needed by the assistant, while
    /// projecting vocabulary logits only at the positions the caller needs.
    /// Retain one position axis: logits are [B, 1, 1] for evaluation-only and
    /// [B, 1, vocab] for last-position logits. The recurrent MTP consumer
    /// performs the final narrowing; hidden rows remain [B, L, hidden].
    func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

public protocol CBv2MTPSteppableModel: CBv2SteppableModel {
    /// nil when the underlying model cannot drive MTP (adapters over
    /// arbitrary models answer at runtime).
    var mtpCaptureLayers: CBv2MTPCaptureLayers? { get }
    /// True only when this exact target implements the hidden/history contract
    /// required by its request-stateful assistant. Attention-only targets may
    /// opt in; recurrent targets still require their separate transaction seam.
    var supportsRequestStatefulMTP: Bool { get }
    /// Identity of the exact target instance that owns verification logits,
    /// hidden states, and KV. nil means compatibility cannot be proven and
    /// must fail safe to plain decode.
    var mtpTargetIdentity: ObjectIdentifier? { get }
    /// Forward returning logits [B, L, vocab] and target hidden [B, L, hidden]
    /// at the trained boundary agreed with this exact drafter (for example,
    /// MiMo next-N consumes post-final-norm features). Existing families retain
    /// their original boundary. Same cache/attention semantics as `forward`.
    func forwardWithHidden(tokens: MLXArray, caches: [CBv2AttendingLayerCache])
        -> (logits: MLXArray, lastHidden: MLXArray)
}

extension CBv2MTPSteppableModel {
    public var mtpTargetIdentity: ObjectIdentifier? { nil }
    public var supportsRequestStatefulMTP: Bool { false }
}

/// Optional attention-only prefill refinement. Preserve every hidden row needed
/// by the assistant while projecting only the vocabulary rows requested by the
/// engine. Nonconforming targets keep their existing full-logit fallback.
/// The logits result is already narrowed: `[B, 1]` for evaluation-only and
/// `[B, vocab]` for last-position logits. Hidden rows remain `[B, L, hidden]`.
/// Consumers must not apply the full `[B, L, vocab]` fallback slicing again.
public protocol CBv2MTPPrefillSteppableModel: CBv2MTPSteppableModel {
    func forwardWithHiddenForPrefill(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

/// Engine-facing recurrent hidden-capture refinement. A recurrent MTP target
/// is only activated when this seam and request-owned recurrent state are both
/// present, so no call can silently fall through to the stateless forward.
public protocol CBv2RecurrentMTPSteppableModel:
    CBv2MTPSteppableModel, CBv2RecurrentSteppableModel
{
    func forwardWithHiddenForPrefill(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray)
    func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray)
    /// True only when `forwardWithHiddenCaptured` stages per-position
    /// captured recurrent stacks (MTP capture-verify). Without it,
    /// rectangular verification over a recurrent target is impossible and
    /// the driver falls back to the serial oracle.
    var supportsCapturedVerifyWindow: Bool { get }
    /// Capture-verify forward over the whole verify window. Only called when
    /// `supportsCapturedVerifyWindow == true`.
    func forwardWithHiddenCaptured(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray)
}

extension CBv2RecurrentMTPSteppableModel {
    public func forwardWithHiddenForPrefill(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        forwardWithHidden(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }

    /// Fail-safe defaults for first-generation recurrent targets: no
    /// captured-window support (the serial oracle remains the verify path).
    public var supportsCapturedVerifyWindow: Bool { false }

    public func forwardWithHiddenCaptured(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        preconditionFailure(
            "CBv2 capture-verify forward called on a model without captured-window support")
    }
}

// MARK: - Drafter seam

/// One speculating row's frozen-KV capture for a round: snapshot views of
/// the target's retained KV at the two capture layers, plus the row's
/// anchor geometry. Views are per-row (no padding — the drafter pads and
/// masks internally, so mixed retained lengths across rows are fine).
public struct CBv2MTPRowCapture {
    /// Full-attention capture layer: [1, kvHeads, Tfull, headDim], temporal
    /// order, post-RoPE (captured from storage the target attended).
    public var fullKeys: MLXArray
    public var fullValues: MLXArray
    /// Sliding-attention capture layer: [1, kvHeads, Tslide, headDim],
    /// temporal order. Window-limited by storage eviction.
    public var slidingKeys: MLXArray
    public var slidingValues: MLXArray
    /// Absolute position of the FIRST retained sliding entry (the sliding
    /// KV covers positions [slidingStart, anchor)). The full capture always
    /// starts at 0.
    public var slidingStart: Int
    /// The round's frozen query position: absolute position of the row's
    /// newest confirmed-but-unfed token (== the row's absoluteOffset).
    public var anchor: Int

    public init(
        fullKeys: MLXArray, fullValues: MLXArray,
        slidingKeys: MLXArray, slidingValues: MLXArray,
        slidingStart: Int, anchor: Int
    ) {
        self.fullKeys = fullKeys
        self.fullValues = fullValues
        self.slidingKeys = slidingKeys
        self.slidingValues = slidingValues
        self.slidingStart = slidingStart
        self.anchor = anchor
    }
}

/// Opaque round-scoped state a drafter builds once per round from the
/// per-row captures (padded/stacked batch KV, per-row masks, positions).
public protocol CBv2MTPPreparedCapture: AnyObject {}

/// What the measured time of a draft round is multiplied by, for a request at temperature 0
/// and for one that draws its tokens: drawing takes a different share of a round.
public struct CBv2MTPRoundCostFactor: Equatable, Sendable {
    public let greedy: Double
    public let drawn: Double

    public init(greedy: Double, drawn: Double) {
        self.greedy = greedy
        self.drawn = drawn
    }

    public init(_ both: Double) { self.init(greedy: both, drawn: both) }
}

/// The engine's view of a drafter. Implemented in MLXLLM by an adapter over
/// `Gemma4AssistantDraftModel` bound to the engine's target model (the
/// adapter owns target-embedding lookup, mask construction, and greedy
/// argmax). All methods are called on the engine thread while building the
/// step graph; they MUST NOT force evaluation (no host syncs).
public protocol CBv2MTPDrafter: AnyObject {
    /// Identity of the exact target instance whose embeddings and geometry
    /// this drafter consumes. nil means compatibility cannot be proven and
    /// must fail safe to plain decode.
    var mtpTargetIdentity: ObjectIdentifier? { get }
    /// A drafter may narrow target verification, depth, or batch policy for
    /// correctness. nil preserves the Gemma/default engine configuration.
    var requiredVerificationMode: CBv2MTPVerificationMode? { get }
    var maximumDraftTokens: Int? { get }
    var maximumSpeculativeBatch: Int? { get }
    /// True when this drafter's rounds may accept via target-prefix
    /// pre-sampling; see the extension default for the full contract.
    var supportsTargetPrefixAcceptance: Bool { get }
    /// The first stateless draft token may be submitted while target graph
    /// construction continues. Its graph must only read immutable weights
    /// and the engine's fenced captures, with no mutable assistant state.
    var supportsEarlyDraftSubmission: Bool { get }
    /// True when this model's paged full-attention layers may represent an
    /// exact rectangular window as independent native decode rows.
    var prefersBatchedRectangularAttention: Bool { get }
    /// True when the target's paged layers may attend a rectangular round's
    /// (row, column) pairs as rows of one decode dispatch
    /// (`mtpBatchesRectangularColumnsAsRows`). Default false.
    var batchesVerifyColumnsAsDecodeRows: Bool { get }
    /// The same for a window of so many decode rows. Default: the answer above.
    func batchesVerifyColumnsAsDecodeRows(rows: Int) -> Bool
    /// True when this drafter may run only under `.exact` acceptance; the
    /// engine then does not activate MTP with any other rule. Default false.
    var requiresExactAcceptance: Bool { get }
    /// True only when the bound target's arithmetic for one verify row never
    /// depends on the other rows or on the next step's batch shape (row-exact
    /// products). Each row then commits its own accepted prefix. False keeps
    /// one common committed width for every row of the rectangular step.
    var commitsAcceptedPrefixPerRow: Bool { get }
    /// Expert assignments from which a routed-expert target sorts rows by
    /// expert while it builds this drafter's verify windows
    /// (`SwitchGLUSortScope`). nil keeps the target's own threshold.
    var verifySortMinimumAssignments: Int? { get }
    /// True when the target computes a verify window under
    /// `CBv2MTPPlainStepWindow` with the bits of plain steps. The engine sets it
    /// for a grammar-verified row that decodes alone, whose columns then attend as
    /// decode rows (`mtpBatchesRectangularColumnsAsRows`). Default false.
    var verifiesLoneGrammarRowAsPlainSteps: Bool { get }
    /// True when the marginal depth policy keeps its measured round costs
    /// fresh (`CBv2MTPRawCostEstimator.refreshesColdEstimates`): the first
    /// isolated plain (depth-zero) step cost is a warm-up, like the first
    /// sample at each positive depth, and the plain step is probed again
    /// before it is used; a sample under half a depth's estimate replaces it;
    /// and a measured depth the policy has not run for
    /// `CBv2MTPRawCostEstimator.staleProbeInterval` isolated steps is run once.
    /// Without it, one cold sample (a fresh engine's first decode, a window
    /// width's first kernel compiles) holds the depth choice for the engine's
    /// life: the deepest depth or none. Tokens are unaffected. Default false.
    var refreshesColdCostEstimates: Bool { get }
    /// True when `DARKBLOOM_INKLING2_ADAPTIVE_DEPTH` may pick this drafter's
    /// depth below its fixed one. The switch is process-wide and other
    /// request-stateful drafters run at a fixed depth too, so only Inkling 2's
    /// answers true. Tokens are unaffected. Default false.
    var followsInklingAdaptiveDepth: Bool { get }
    /// Request-probe mode: what a round of a row that decodes alone costs, by
    /// depth in plain steps (entry 0: one draft), instead of the engine's
    /// measured times (`CBv2MTPDepthController.loneRoundCosts`). Default nil.
    var loneRoundCosts: [Double]? { get }
    /// Request-probe mode: factors on the measured cost of a round of a row that
    /// decodes alone, by depth (`CBv2MTPDepthController.loneRoundCostFactors`).
    /// Default nil.
    var loneRoundCostFactors: [CBv2MTPRoundCostFactor]? { get }
    /// Draft positions (0-based) up to which a fully accepted round lends the
    /// next position bounded optimism in the marginal policy's per-request
    /// acceptance estimate (`CBv2MTPRequestAcceptanceState.observe`): a round
    /// that accepted all `d` drafts raises position `d`'s estimate only while
    /// `d < limit`. nil (default) keeps the optimism at every position. A
    /// drafter whose deeper positions accept far below the chain's early ones
    /// caps it so those positions learn only from their own outcomes. Tokens
    /// are unaffected.
    var fullAcceptanceOptimismLimit: Int? { get }
    /// Variable request-owned residency outside target KV. Admission charges
    /// this conservatively for every reserved token when the drafter is active.
    var requestStateBytesPerToken: Int { get }
    /// Physical allocation granularity of the request-owned state, in tokens.
    /// A value greater than one makes admission charge whole allocation blocks.
    var requestStateTokenGranularity: Int { get }
    /// Maximum physical high-water tokens retained beyond committed logical state.
    var requestStateTokenAllocationPadding: Int { get }
    /// Physical buffer families for allocator-aware request admission. A nil
    /// declaration uses the conservative fragmented-byte fallback.
    var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? { get }
    /// Build round-scoped batch state from per-row captures. `rows` order
    /// == the round's speculating-row order.
    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture
    /// One draft-chain step over all speculating rows.
    ///  - tokens: [B, 1] int32 (lazy) — seed tokens (round start: each
    ///    row's newest confirmed token; later steps: previous draft).
    ///  - hidden: [B, 1, H] — round start: the target's pre-norm hidden at
    ///    the position BEFORE the seed token; later steps: the drafter's
    ///    own previous output hidden.
    ///  - Returns greedy next-token ids [B] int32 (lazy) and the drafter's
    ///    output hidden [B, 1, H] for chaining.
    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray)
}

extension CBv2MTPDrafter {
    public var mtpTargetIdentity: ObjectIdentifier? { nil }
    public var requiredVerificationMode: CBv2MTPVerificationMode? { nil }
    public var maximumDraftTokens: Int? { nil }
    public var maximumSpeculativeBatch: Int? { nil }
    public var requestStateBytesPerToken: Int { 0 }
    public var requestStateTokenGranularity: Int { 1 }
    public var requestStateTokenAllocationPadding: Int { 0 }
    public var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? { nil }
    /// True when this drafter's rounds may accept via target-prefix
    /// pre-sampling (accept draft iff it equals a token pre-sampled from the
    /// target's real per-request sampler distribution; the committed token is
    /// always that target sample — exact for the output distribution at ANY
    /// temperature/top-p/top-k). Lifts the engine's `temperature == 0`
    /// eligibility gate when the installed sampler also supports MTP verify
    /// sampling. Default false: greedy argmax acceptance only.
    public var supportsTargetPrefixAcceptance: Bool { false }
    public var supportsEarlyDraftSubmission: Bool { false }
    public var prefersBatchedRectangularAttention: Bool { false }
    public var batchesVerifyColumnsAsDecodeRows: Bool { false }
    public func batchesVerifyColumnsAsDecodeRows(rows: Int) -> Bool {
        batchesVerifyColumnsAsDecodeRows
    }
    public var requiresExactAcceptance: Bool { false }
    public var commitsAcceptedPrefixPerRow: Bool { false }
    public var verifySortMinimumAssignments: Int? { nil }
    public var verifiesLoneGrammarRowAsPlainSteps: Bool { false }
    public var refreshesColdCostEstimates: Bool { false }
    public var followsInklingAdaptiveDepth: Bool { false }
    public var loneRoundCosts: [Double]? { nil }
    public var loneRoundCostFactors: [CBv2MTPRoundCostFactor]? { nil }
    public var fullAcceptanceOptimismLimit: Int? { nil }
}

/// Opaque, request-owned assistant state. It is deliberately distinct from
/// target recurrent state and target attention KV.
public protocol CBv2MTPRequestState: AnyObject {
    var committedInputCount: Int { get }
    var stagedInputCount: Int { get }
    /// Actual materialized device-array residency currently owned by this state.
    /// A state refining CBv2MTPRequestResidencyReporting may expose a measured
    /// retained subset during lazy transitions, but MUST set its unknown flag.
    /// This telemetry is not process-ledger materialization credit.
    var materializedBytes: Int { get }
    /// Before drafting: true when queued history requires preparation beyond
    /// a normal steady decode round. Accounting only; never suppresses work.
    var hasPendingPrefillForCostAccounting: Bool { get }
}

extension CBv2MTPRequestState {
    public var materializedBytes: Int { 0 }
    public var hasPendingPrefillForCostAccounting: Bool { false }
}

/// Explicit precision for assistants that retain measured old backing while a
/// new lazy generation is in flight. Never present a partial measurement as the
/// full current residency or use it to reduce conservative admission reserves.
public protocol CBv2MTPRequestResidencyReporting: CBv2MTPRequestState {
    var hasUnmeasuredResidency: Bool { get }
}

/// Trusted target inputs and corresponding hidden rows at the target/drafter's
/// declared trained boundary. No cross-family normalization is performed here.
/// Both arrays remain lazy and device-resident until the engine's existing
/// finalize fence. After their step finishes, the engine drops that step's
/// completion event from the arrays they view (`CBv2MTPHistoryEvents`), so a
/// drafter may keep lazy views of them across any number of steps.
public struct CBv2MTPCommittedTargetObservation {
    public let tokens: MLXArray
    public let hidden: MLXArray

    public init(tokens: MLXArray, hidden: MLXArray) {
        self.tokens = tokens
        self.hidden = hidden
    }
}

/// Alternate drafter seam for autoregressive assistants such as Qwen3.5/3.6.
/// Calls are row-local so histories and assistant-cache offsets may differ;
/// the target verifier may still batch the resulting columns as `[B,1]`.
public protocol CBv2MTPRequestStatefulDrafter: CBv2MTPDrafter {
    /// Opt in only when observation builds lazy assistant-state mutations that
    /// must join the current target-step fence. Default false preserves existing
    /// drafters' scheduling. The engine retains evaluation roots after EACH
    /// observation, including a preceding carry, before another mutation occurs.
    var requiresCommittedObservationFence: Bool { get }
    /// Opt in when observation only queues lazy views of target rows and every
    /// committed position (prompt or decode) hands over the same hidden
    /// boundary as a seed. Rows that cannot speculate may then run ordinary,
    /// chainable decode whose finalize feeds this history, and the final
    /// prompt row may seed the first carry. Default false; ignored when
    /// `requiresCommittedObservationFence` is true.
    var supportsOrdinaryDecodeHistory: Bool { get }
    /// Opt in, with `supportsOrdinaryDecodeHistory`, to run a plan whose final
    /// depth is zero as ordinary chained decode instead of a seed step
    /// (`CBv2MTPRoundDriver.depthZeroChaining`). Opt in only after measuring
    /// it for the family. Default false.
    var supportsDepthZeroChaining: Bool { get }
    /// Opt in, with `supportsDepthZeroChaining`, to price a cohort's plain
    /// step (two or more decode rows) for the marginal depth policy at the
    /// measured commit cadence of its chained depth-zero decode instead of
    /// the isolated seed probe (`CBv2MTPRawCostEstimator.observeChainedBaseline`):
    /// a round displaces chained steps, which pipeline graph construction.
    /// Default false.
    var pricesCohortPlainStepsAsChained: Bool { get }
    /// A static cohort cap: a plan with at least this many decode rows runs
    /// at depth zero (plain decode, exploration included), whatever the
    /// controller offers. Policy only: tokens are the target's at any depth.
    /// Nil (the default) never caps.
    var cohortMaximumDraftRows: Int? { get }
    /// A static depth cap by plan width: a plan of `decodeRows` decode rows
    /// drafts at most this many tokens per row. The depth controller never
    /// offers, explores or probes deeper for that width, a fixed depth is
    /// held to it, and the scheduler's speculation ceiling takes it too
    /// (`CBv2MTPRoundDriver.maximumDepthByDecodeRows`). Read once, when the
    /// round driver is built. Policy only: tokens are the target's at any
    /// depth. Nil (the default) never caps.
    func cohortMaximumDraftDepth(decodeRows: Int) -> Int?
    /// Opt in to recording a width-gate-narrowed round at the depth it actually
    /// verified: the engine rewrites the step measurement's decision to the
    /// executed depth and the controller samples that depth's cost instead of
    /// rejecting the sample, marking planned depths the gate could not execute
    /// so exploration does not repeat them. Policy only: tokens are unchanged.
    /// Default false keeps the controller's existing sampling.
    var recordsExecutedDraftDepth: Bool { get }
    /// Optional qualification override forcing a fixed step-global draft depth
    /// for this stateful drafter's rows. The round driver applies it after the
    /// drafter's width and depth caps; policy only: tokens are the target's at
    /// any depth. Nil (the default) keeps the configured depth policy.
    var fixedDraftTokensOverride: Int? { get }
    /// Opt in to draft a grammar-verified row (a token constraint outside an
    /// opted-in free span, under `CBv2MTPConfig.constrainedSpeculation`) only
    /// while it is the plan's one decode row: a plan of two or more decode
    /// rows that holds one cannot speculate, as when constrained speculation
    /// is off and that row is ineligible (the depth controller sees the same
    /// ineligible plan). Policy only: tokens are the target's at any depth.
    /// Default false.
    var constrainedRowsDraftOnlyAlone: Bool { get }
    /// With `constrainedRowsDraftOnlyAlone`: the most decode rows a plan may
    /// hold and still let a grammar-verified row draft (1: alone only, 2:
    /// beside one neighbour too); a larger plan holding one cannot
    /// speculate. Policy only. Default 1.
    var constrainedRowsMaximumDraftRows: Int { get }
    func makeRequestState() -> any CBv2MTPRequestState
    /// Bind the admitted request's complete logical bound before the state
    /// allocates request-owned storage. Stateful assistants whose allocator
    /// needs an up-front promise (notably native paged KV) use this instead
    /// of guessing a process-wide maximum. The call is idempotent.
    func configureRequestState(
        _ requestState: any CBv2MTPRequestState, maximumSequenceLength: Int) throws
    /// Queue trusted target inputs/hidden rows without evaluating them.
    func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState)

    /// Draft-head shortlist opt-in. Non-nil K asks target verification to
    /// additionally surface each verify position's top-K token ids and
    /// their probability mass; finalize threads the accepted position's ids
    /// into the next round's carry when the mass clears the engine coverage
    /// threshold. nil keeps full-head draft scoring and adds zero verify
    /// work. Default nil.
    var draftShortlistSize: Int? { get }
    /// One request-local draft proposal.
    /// - shortlist: [K] int32 target top-K token ids captured at the carry
    ///   position, non-nil only when `draftShortlistSize` is set AND the
    ///   captured mass cleared the coverage threshold. When present the
    ///   drafter MUST propose a token from these ids (it may score only the
    ///   matching head rows instead of the full vocabulary).
    func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray)
    /// One draft step for several requests' rounds at once (a cohort): the
    /// same history upkeep as `draftStep` on each row in turn, built as shared
    /// launches (for example one output-head product for every row). A row's
    /// proposal may differ in bits from its own `draftStep` (shared products);
    /// that changes only how many target tokens a round accepts. `tokens[b]` is `[1, 1]`, `hiddens[b]` `[1, 1, H]`, `shortlists[b]`
    /// as for `draftStep`. Returns each row's `[1]` int32 proposal and
    /// `[1, 1, H]` hidden, or nil when this drafter does not batch these rows
    /// (the engine then calls `draftStep` per row). Drafts only decide how many
    /// target tokens a round accepts; committed tokens stay target tokens.
    func draftRowsStep(
        tokens: [MLXArray], hiddens: [MLXArray], shortlists: [MLXArray?],
        requestStates: [any CBv2MTPRequestState]
    ) -> (tokens: [MLXArray], hiddens: [MLXArray])?
    /// Device arrays that make assistant-cache mutation part of the round's
    /// evaluation fence.
    func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray]
    /// Opt in to submit every draft step's graph as soon as it is built,
    /// not only the first, so the GPU drafts while the engine still builds
    /// the target verification graph. Each step's graph is the same either
    /// way, so outputs are unchanged. Default false.
    var submitsEveryDraftStepEarly: Bool { get }
    /// True when the round's newest draft step ran no device work (e.g. a
    /// context-copy step on a full-depth copy round), so an intermediate
    /// early `asyncEval` ahead of the target window is redundant. Default false.
    func draftStepHasNoDeviceWork(_ state: any CBv2MTPRequestState, planned: Int) -> Bool
    /// Opt in to poll a round's acceptance packet until its work finishes
    /// (non-blocking checks, at most 50 ms, then the ordinary read) instead
    /// of parking the engine thread in the event wait, so finalize starts as
    /// soon as the verification ends. Values are unchanged. Default false.
    var pollsAcceptanceReadback: Bool { get }
    /// Host values of trusted target tokens the request just committed, at
    /// absolute positions `start...`: prompt and decode inputs, each round's
    /// seed and each round's kept tokens (a position may repeat with the same
    /// token). Host integers the engine already holds, never device work, so
    /// a drafter may adapt its proposals to the request's text. Drafts only
    /// decide how many target tokens a round accepts. Default no-op.
    func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState)
    /// Drafts the drafter will propose by copying from the request's own
    /// context this round, at most `limit` (0: none, the depth policy
    /// decides). Must be a pure function of the request state the drafter
    /// will see when the round's first draft step runs. A positive count
    /// sets the round's depth (bounded by every ordinary limit), and the
    /// round's outcome does not train the policy's acceptance estimates.
    /// Default 0.
    func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int
    /// Whether the drafter asks for steps of one request's own with many copied
    /// drafts (`planCopyStep`). Default false.
    var plansCopySteps: Bool { get }
    /// Whether only a request that writes alone takes such steps. Default false.
    var copyStepsOnlyAlone: Bool { get }
    /// Copied drafts, at most `limit`, for a step this request takes alone (0: none). The
    /// round then drafts exactly those, unless `dropCopyStep` takes the offer back.
    func planCopyStep(requestState: any CBv2MTPRequestState, limit: Int) -> Int
    func dropCopyStep(requestState: any CBv2MTPRequestState)
    /// True between a round's first draft step and its finalize/discard when
    /// the round's drafts were copied from the context. Default false.
    func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool
    /// Opt-in observation-fenced assistants receive this after all current
    /// evaluationTargets have completed, before finalization/retirement. A
    /// model may drain its retained construction stream and reconcile measured
    /// owners here, never in telemetry getters. Errors terminate that request
    /// recoverably after the native work drains. Default is a no-op.
    func requestStateDidFinishEvaluation(_ requestState: any CBv2MTPRequestState) throws
    /// Complete one staged round. The drafter stages the seed plus every
    /// proposal it consumes while chaining; `confirmedInputTokens` is the
    /// exact prefix of those inputs that became canonical target history.
    func finalizeRound(
        requestState: any CBv2MTPRequestState,
        confirmedInputTokens: Int,
        committedDraftTokens: MLXArray,
        committedTargetHidden: MLXArray)
    /// Reject/discard all assistant writes made by the current round.
    func discardRound(requestState: any CBv2MTPRequestState)
    /// Opt-in, one-request rounds only: after the round's graph has been
    /// submitted, fold the whole verify window's target rows into the head
    /// (`targetHidden` `[1, W, H]` pre-mixer rows, `targetTokens` `[1, W]` the
    /// target's token after each row, `draftTokens` `[1, W - 1]` the round's
    /// proposals) and build the next round's first proposal at the accepted
    /// row, selected on the device, so that work runs on the GPU while the
    /// engine reads the acceptance back and finalizes. `finalizeRound` then
    /// keeps only the confirmed rows. Returns the arrays to submit (the engine
    /// submits them after the round's own evaluation, outside its readback),
    /// or nil when this round is not folded ahead. Drafts only: committed
    /// tokens stay the target's. Default nil.
    func prefoldVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]?
    /// Cohort counterpart of `prefoldVerifyWindow` for multi-row rounds
    /// (`targetHidden` `[B, W, H]`, `targetTokens` `[B, W]`, `draftTokens`
    /// `[B, W - 1]`, `requestStates` of count `B`). Runs one batched head fold
    /// and selects each row's next round's first proposal on device behind
    /// verification readback. Default nil.
    func prefoldVerifyWindows(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState]
    ) -> [MLXArray]?
    /// Explicitly sever device-array ownership on finish/cancel/preemption.
    func releaseRequestState(_ requestState: any CBv2MTPRequestState)
    /// One-request rounds: called after each of the round's draft steps
    /// (`drafted` steps so far, `planned` the round's depth). A depth at or
    /// below `drafted` ends the round's drafting there; the drafter has
    /// already dropped any later proposal from its own state. nil continues.
    /// Every depth verifies exactly. Default nil.
    func narrowedDraftDepth(
        requestState: any CBv2MTPRequestState, drafted: Int, planned: Int
    ) -> Int?
    /// The same for a round of several requests: one depth for all. Default nil.
    func narrowedCohortDepth(
        requestStates: [any CBv2MTPRequestState], drafted: Int, planned: Int
    ) -> Int?
    /// Called after ordinary-decode history observed a row, when every array
    /// the state holds comes from finished steps. A drafter may rewrite its
    /// queued history here (the same rows in the same order) and returns the
    /// new arrays, which the engine submits without waiting; nothing else
    /// observes them before they are evaluated. Default: nothing.
    func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray]
    /// Whether the engine also calls `historyMaintenanceTargets` for the rows
    /// an MTP step observed outside a round (seeds and non-drafting decode
    /// neighbours, and prompt chunks), at that step's finalize: their queued
    /// rows are views of the step's shared decode buffer, like ordinary-decode
    /// history's. Default false.
    var compactsStepObservedHistory: Bool { get }
    /// Whether a decode row inside an MTP step feeds history only when its KV
    /// takes speculative writes (`EngineLoopV2.mtpStorageEligible`), as
    /// ordinary-decode history requires. Default false.
    var stepHistoryRequiresSpeculativeStorage: Bool { get }
    /// Opt in when this history may start at any committed position: a draft
    /// round needs no row of the prompt. A request with images then speculates
    /// from its first answer token. Its prompt runs exactly as it does without
    /// the opt-in and is never observed (embedding-spliced forwards return no
    /// hidden rows). Used only with exact acceptance, where a history changes
    /// which tokens are proposed, never which are emitted. Default false.
    var mediaHistoryStartsAtAnswer: Bool { get }
    /// With `mediaHistoryStartsAtAnswer`: opt in to draft a request with images
    /// only while no other request runs. Beside another one, both plan as they
    /// do without `mediaHistoryStartsAtAnswer`; the history starts again when
    /// the request is alone again. Policy only. Default false.
    var mediaRowsDraftOnlyAlone: Bool { get }
    /// Called by the MTP-step prompt path right after the final prompt chunk
    /// was observed (the row that samples the first token). A drafter may fold
    /// the queued prompt history into its own state there and return the
    /// arrays to evaluate; they join that step's evaluation, so the work runs
    /// with the prompt, before the first token is read back, instead of in the
    /// first draft round. Drafter state only: target values are unchanged.
    /// Default: nothing.
    func primeObservedPromptHistory(requestState: any CBv2MTPRequestState) -> [MLXArray]
}

extension CBv2MTPRequestStatefulDrafter {
    public func primeObservedPromptHistory(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        []
    }
    public func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        []
    }
    public var compactsStepObservedHistory: Bool { false }
    public var stepHistoryRequiresSpeculativeStorage: Bool { false }
    public var mediaHistoryStartsAtAnswer: Bool { false }
    public var mediaRowsDraftOnlyAlone: Bool { false }
    public var requiresCommittedObservationFence: Bool { false }
    public var supportsOrdinaryDecodeHistory: Bool { false }
    public var supportsDepthZeroChaining: Bool { false }
    public var pricesCohortPlainStepsAsChained: Bool { false }
    public var cohortMaximumDraftRows: Int? { nil }
    public func cohortMaximumDraftDepth(decodeRows: Int) -> Int? { nil }
    public var recordsExecutedDraftDepth: Bool { false }
    public var fixedDraftTokensOverride: Int? { nil }
    public var constrainedRowsDraftOnlyAlone: Bool { false }
    public var constrainedRowsMaximumDraftRows: Int { 1 }
    public var submitsEveryDraftStepEarly: Bool { false }
    public func draftStepHasNoDeviceWork(_ state: any CBv2MTPRequestState, planned: Int) -> Bool {
        false
    }
    public var pollsAcceptanceReadback: Bool { false }
    public func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState
    ) {}
    public func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int { 0 }
    public var plansCopySteps: Bool { false }
    public var copyStepsOnlyAlone: Bool { false }
    public func planCopyStep(requestState: any CBv2MTPRequestState, limit: Int) -> Int { 0 }
    public func dropCopyStep(requestState: any CBv2MTPRequestState) {}
    public func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool { false }
    public func prefoldVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]? { nil }
    public func prefoldVerifyWindows(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState]
    ) -> [MLXArray]? { nil }
    public var draftShortlistSize: Int? { nil }
    public func narrowedDraftDepth(
        requestState: any CBv2MTPRequestState, drafted: Int, planned: Int
    ) -> Int? { nil }
    public func narrowedCohortDepth(
        requestStates: [any CBv2MTPRequestState], drafted: Int, planned: Int
    ) -> Int? { nil }
    public func draftRowsStep(
        tokens: [MLXArray], hiddens: [MLXArray], shortlists: [MLXArray?],
        requestStates: [any CBv2MTPRequestState]
    ) -> (tokens: [MLXArray], hiddens: [MLXArray])? { nil }
    public func requestStateDidFinishEvaluation(_ requestState: any CBv2MTPRequestState) throws {}
    public func configureRequestState(
        _ requestState: any CBv2MTPRequestState, maximumSequenceLength: Int
    ) throws {}
}

/// Optional refinement for block drafters (Inkling 2 DSpark): one call drafts
/// every speculating row's whole chain, so the rows share one drafter forward
/// and one read of its weights instead of one per row and step.
public protocol CBv2MTPBatchedBlockDrafter: CBv2MTPRequestStatefulDrafter {
    /// - tokens: each row's `[1, 1]` seed token (the round anchor).
    /// - hidden: each row's `[1, 1, H]` seed hidden (the carry).
    /// - Returns: `[rows, depth]` int32 greedy drafts, lazy. Each state stages
    ///   `depth` inputs, exactly as `depth` calls of `draftStep` would.
    func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int
    ) -> MLXArray
}

/// Optional post-verify device-outcome speculation for request-stateful drafters.
/// Right after a round's verify graph is submitted, the drafter can enqueue the
/// next round's draft directly behind the verify on the GPU using device-computed
/// acceptance (`accepted = prefix_match(draftTokens, targetTokens)`), eliminating
/// host round-trip bubbles and hiding drafter latency behind verify completion.
public protocol CBv2MTPDeviceOutcomeSpeculating: CBv2MTPRequestStatefulDrafter {
    /// Builds lazy next-round draft outputs directly from the in-flight verify's
    /// `[1, k+1]` target tokens, `[1, k+1, hidden]` target hidden, and `[1, k]`
    /// draft tokens. Returns arrays to submit immediately via `asyncEval`.
    func speculateNextRound(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray, depth: Int,
        draftDepth: Int, requestState: any CBv2MTPRequestState
    ) -> [MLXArray]

    /// Confirms the speculated draft once host finalization validates exact acceptance.
    func confirmSpeculation(
        acceptedDrafts: Int, carryTokenIsTarget: Bool, requestState: any CBv2MTPRequestState)

    /// Drops any pending speculation so the next round drafts normally.
    func dropSpeculation(requestState: any CBv2MTPRequestState)

    /// True when a confirmed zero-copy speculation already covers `depth` and was
    /// already submitted via `asyncEval`, so `draftBlock` introduces no new lazy ops.
    func hasConfirmedSpeculation(requestState: any CBv2MTPRequestState, depth: Int) -> Bool
}

/// A read-only projection of the target features can share the verification
/// graph. It is never adopted on its own. The device acceptance packet still
/// orders all selection and writes to drafter state.
public protocol CBv2MTPEarlyProjecting: CBv2MTPDeviceOutcomeSpeculating {
    func projectVerifyFeatures(
        _ hidden: MLXArray, depth: Int, requestState: any CBv2MTPRequestState
    ) -> MLXArray?

    func speculateNextRound(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray, depth: Int,
        draftDepth: Int, requestState: any CBv2MTPRequestState, earlyContext: MLXArray?
    ) -> [MLXArray]
}

extension CBv2MTPEarlyProjecting {
    public func speculateNextRound(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray, depth: Int,
        draftDepth: Int, requestState: any CBv2MTPRequestState
    ) -> [MLXArray] {
        speculateNextRound(
            targetTokens: targetTokens, targetHidden: targetHidden, draftTokens: draftTokens,
            depth: depth, draftDepth: draftDepth, requestState: requestState, earlyContext: nil)
    }
}

extension CBv2MTPDeviceOutcomeSpeculating {
    public func hasConfirmedSpeculation(
        requestState: any CBv2MTPRequestState, depth: Int
    ) -> Bool { false }
}

/// Set by the engine (`DARKBLOOM_INKLING2_PL_SPEC=2`) around `speculateNextRound`
/// behind a prompt-lookup verify: the drafter speculates only where it can
/// reproduce the plain next-round draft exactly, and a following lookup round
/// does not adopt that speculation's context K/V.
public enum CBv2MTPLookupSpeculation {
    @TaskLocal public static var exactAfterLookup = false
}

/// Per-round sibling verification state propagated from `EngineLoopV2` to
/// block drafters so drafting (`draftBlock` / `finishDraft`) and post-verify
/// speculation (`speculateNextRound`) stay synchronized with the engine's
/// actual per-round execution gate (including `paged8Active` and storage
/// `supportsSiblingVerification`).
public enum CBv2MTPSiblingVerifySpeculation {
    /// Whether the upcoming round is eligible for dynamic sibling verification
    /// (false disables RowSkip sibling forks so slot `k - 1` is not wasted on
    /// an unverified tree branch).
    @TaskLocal public static var roundAllowsSiblingDraft = true
    /// Whether the in-flight verification step behind `speculateNextRound`
    /// actually bound a sibling verification flag (`verify.hasSiblingFlag`).
    @TaskLocal public static var verifyUsedSiblingFlag = false
}

/// Optional bypass for request-stateful drafters when an external proposal
/// (e.g. prompt lookup) supplies the round's draft tokens: records the seed
/// feature row and staged depth without launching drafter GPU work, keeping
/// persistent target-feature history exact for subsequent drafter rounds.
public protocol CBv2MTPExternalDraftBypassing: CBv2MTPRequestStatefulDrafter {
    func stageExternalDraftRound(
        seedHidden: MLXArray, depth: Int, requestState: any CBv2MTPRequestState
    ) -> Bool
}

/// Coupled proposals for one draft round (`CBv2MTPConfig.coupledProposals`):
/// given draft index `step`'s draft logits `[rows, vocab]` for the round's
/// rows in order, each sampled row's proposal is the keyed race the target's
/// verify draw runs at that row's output index (`generatedTokenCount + step`),
/// over the draft's row (`CBv2StepSampler.mtpCoupledDraftProposal`). Greedy
/// and ineligible rows get the row's argmax. The engine builds it; a drafter
/// only applies it.
public struct CBv2MTPBlockProposalSelection {
    private let race: (MLXArray, Int) -> MLXArray?

    public init(_ race: @escaping (_ logits: MLXArray, _ step: Int) -> MLXArray?) {
        self.race = race
    }

    /// Lazy `[rows]` int32 proposals, or nil when the sampler has no coupled
    /// race (the drafter then keeps its own rule).
    public func propose(_ logits: MLXArray, step: Int) -> MLXArray? {
        race(logits, step)
    }
}

/// A block drafter that can propose with its rows' verify noise.
///
/// Exact acceptance keeps a draft only when it equals the target's own draw,
/// and that draw is what is emitted, so which proposal is made never changes
/// the output; a proposal raced with the same noise as the draw only agrees
/// with it more often. The engine calls this instead of `draftBlock` only for
/// a round with a selection; every other round is unchanged.
public protocol CBv2MTPCoupledBlockDrafter: CBv2MTPBatchedBlockDrafter {
    /// `draftBlock`, with each step's proposals taken from `selection`: the
    /// next Markov step consumes the selected token. Stages exactly what
    /// `draftBlock` stages.
    func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, selection: CBv2MTPBlockProposalSelection
    ) -> MLXArray
}

/// A stateless step drafter that can propose with its rows' verify noise, as
/// `CBv2MTPCoupledBlockDrafter` does for block drafters. The engine calls this
/// instead of `draftStep` only for a round with a selection.
public protocol CBv2MTPCoupledStepDrafter: CBv2MTPDrafter {
    /// `draftStep` for draft index `step`, with the proposals taken from
    /// `selection` over the step's draft logits. The hidden is unchanged.
    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture, step: Int,
        selection: CBv2MTPBlockProposalSelection
    ) -> (tokens: MLXArray, hidden: MLXArray)
}

// MARK: - Config

/// How the target scores one MTP draft chain.
///
/// `serialTarget` is the correctness baseline: every column uses the same
/// `[B, 1]` eager target forward as ordinary decode. It works independently
/// of chip-specific multi-position kernel numerics. `rectangular` is an
/// explicit optimization that scores all `1+k` columns in one `[B, 1+k]`
/// forward and therefore requires separate numerical certification.
public enum CBv2MTPVerificationMode: String, Sendable, Equatable {
    case serialTarget = "serial_target"
    case rectangular
    /// One captured rectangular target transaction whose shape-sensitive
    /// arithmetic is explicitly M1-equivalent at the model boundary.
    case rectangularExact = "rectangular_exact"
    case automatic
}

/// How the finalize walk decides whether to keep one draft token at one
/// verify position.
public enum CBv2MTPAcceptance: Sendable, Equatable {
    /// Keep a draft only when it equals the target's own token at that
    /// position: the argmax for greedy rows, the pre-sampled target token for
    /// stochastic rows (target-prefix acceptance). Exact for the output
    /// distribution at any temperature.
    case exact
    /// Keep a draft when the sampler-filtered target row gives it probability
    /// strictly above `min(1, delta * exp(-H))`, `H` the row's Shannon entropy
    /// in nats. Deterministic and consumes no RNG. The token committed at the
    /// first rejection and at the bonus position stays the pre-sampled target
    /// token, so no new draw is needed. The emitted stream is NOT
    /// distribution-exact. Greedy rows keep the exact comparison. Port of
    /// mlx-serve PR #427 (`--mtp-typical`).
    case typical(delta: Float)

    /// The mlx-serve default threshold.
    public static let defaultTypicalDelta: Float = 0.2

    /// Stable wire spelling for config and telemetry.
    public var name: String {
        switch self {
        case .exact: return "exact"
        case .typical: return "typical"
        }
    }
}

/// Engine-level MTP configuration (parallel to `CBv2CompiledDecodeConfig`).
public struct CBv2MTPConfig: Sendable {
    /// The largest draft depth covered by the production rectangular-shape
    /// validation matrix (`verify width = 1 + k`, widths 1...8).
    public static let testedMaxDraftTokens = 7
    /// CBv2's production rectangular batch ceiling: the default limit on
    /// speculating rows, and the limit for every family that does not raise it.
    public static let testedMaxSpeculativeBatch = 8
    /// The highest speculating-row limit a configuration may request.
    public static let supportedMaxSpeculativeBatch = 64

    /// Master switch. The engine also requires a drafter instance and a
    /// conforming model; `enabled == true` without both is inert.
    public var enabled: Bool
    /// Max draft tokens per round (k). Rounds verify 1+k and emit 1...k+1.
    /// Clamped to the production-tested `0...7` range.
    public var maxDraftTokens: Int
    /// Optional deterministic override. nil selects the adaptive controller;
    /// a value selects a fixed step-global depth, clamped to
    /// `0...maxDraftTokens`. Fixed zero is an explicit target-only mode that
    /// keeps MTP construction and metrics active for bring-up.
    public var fixedDraftTokens: Int?
    /// Optional width-dependent fixed depth: with `fixedDraftTokens`, a plan
    /// of N decode rows uses `min(fixedDraftTokens, table[min(N, count) - 1])`
    /// (the last entry covers every larger width). nil, or no fixed depth,
    /// keeps one depth for every width. Every depth verifies exactly; only
    /// the work per round changes.
    public var fixedDraftTokensByDecodeRows: [Int]?
    /// Hard operational gate on decode rows in one plan, clamped to
    /// 1...`speculativeBatchLimit` (default 8, at most 64). With the k<=7 bound
    /// the default caps staged window-KV to 64 token rows per storage-owning
    /// layer and one in-flight step. The adaptive
    /// controller is separately keyed by a planned-decode-row bucket.
    public var maxSpeculativeBatch: Int
    /// Target scoring strategy. Automatic verification is the safe default:
    /// it uses rectangular scoring only within the configured work envelope
    /// and otherwise clamps depth before draft work. Serial target scoring
    /// remains an explicit correctness fallback.
    public var verificationMode: CBv2MTPVerificationMode
    /// Maximum `batch * (1+k)` target rows eligible for automatic
    /// rectangular verification. The planner clamps larger work to a safe
    /// depth, including ordinary target-only decode when no positive depth
    /// fits. Defaults to ZERO: a positive envelope is the integrator's
    /// explicit claim that rectangular target evaluation is argmax-exact for
    /// the deployed chip/OS/MLX/model tuple at every shape inside it. With
    /// no envelope, automatic mode performs no speculative work. Ignored by
    /// explicit serial/rectangular modes.
    public var maxAutomaticRectangularTokens: Int
    /// Draft acceptance rule for stochastic rows. `.exact` (default) keeps
    /// target-prefix acceptance. `.typical` engages only for rows that reach
    /// target-prefix pre-sampling (drafter and sampler opt-in, temperature
    /// above the greedy epsilon); every other row is unchanged.
    public var acceptance: CBv2MTPAcceptance
    /// Whether the adaptive controller may launch serial-target rounds.
    /// Serial scoring spends one ordinary `[B, 1]` target forward per draft
    /// column, so an adaptive serial round can never commit tokens faster
    /// than target-only decode. `false` keeps adaptive plans at depth zero
    /// under serial scoring while request-stateful history stays live; an
    /// explicit `fixedDraftTokens` and batched strategies are unaffected.
    public var allowsAdaptiveSerialRounds: Bool
    /// For drafters with `supportsOrdinaryDecodeHistory`: while no row can
    /// speculate (decode rows above `maxSpeculativeBatch`), steps run as
    /// ordinary chainable decode with no policy top-two, and finalize feeds
    /// the persistent history. False keeps hidden-returning seed steps.
    public var ordinaryDecodeHistory: Bool
    /// For the same drafters: the final prompt chunk's last hidden row seeds
    /// the first carry, so a round can follow the first token without a
    /// seed step. False keeps the seed step.
    public var prefillCarry: Bool
    /// Opt-in grammar-aware target-prefix verification. Unset/off preserves
    /// target-only constrained rows. Enabled by `DARKBLOOM_CBV2_MTP_GRAMMAR=1`.
    public var constrainedSpeculation: Bool
    /// With `constrainedSpeculation`: only rows whose constraint has a pure preview
    /// (`CBv2TokenConstraint.allowsSpeculativeGrammarPreview`) take part, so that their masks
    /// can be drawn in the step; any other constrained row stays target-only. Default false.
    public var constrainedSpeculationNeedsPreview = false
    /// With `constrainedSpeculation`: a constrained row that decodes alone stays target-only
    /// and drafts from two decode rows on. A target whose lone plain step and verify step
    /// round differently then writes a lone constrained answer as before. Default false.
    public var constrainedRowsDraftOnlyInCompany = false
    public static var envConstrainedSpeculation: Bool {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_GRAMMAR"]
        return value.map { ["1", "true", "yes", "on"].contains($0.lowercased()) } ?? false
    }

    /// Opt-in batched grammar-aware MTP verification. Grammar-verified rows
    /// whose constraints allow a pure speculative preview draw all
    /// verification columns before one host readback through the same
    /// per-column sampler transforms (one native work submission on a
    /// native-tracked engine); any other row or constraint keeps the serial
    /// per-column walk. Default off; enabled by
    /// `DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH=1`.
    public var batchedGrammarVerification: Bool
    public static func batchedGrammarVerificationSwitch(
        environment: [String: String]
    ) -> Bool {
        guard let value = environment["DARKBLOOM_CBV2_MTP_GRAMMAR_BATCH"] else { return false }
        return ["1", "true", "yes", "on"].contains(
            value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }
    public static var envBatchedGrammarVerification: Bool {
        batchedGrammarVerificationSwitch(environment: ProcessInfo.processInfo.environment)
    }

    /// Draft only through opted-in grammar spans. Off preserves request-wide exclusion.
    public var freeSpanSpeculation: Bool
    /// Opt-in: admit rows with presence/frequency penalties to target-prefix
    /// MTP when the sampler re-derives the penalties at every verify position
    /// (`CBv2StepSampler.supportsMTPPenaltyVerification`). Such rows always
    /// use exact acceptance. Off by default; the process kill switch
    /// `DARKBLOOM_MTP_PENALTY_ROWS=0` overrides an opt-in
    /// (`effectivePenaltySpeculation`).
    public var penaltySpeculation: Bool
    /// False for `DARKBLOOM_MTP_PENALTY_ROWS=0/false/no/off`; read once.
    public static let envPenaltySpeculation = envSwitch("DARKBLOOM_MTP_PENALTY_ROWS")
    /// The opt-in AND the process kill switch.
    public var effectivePenaltySpeculation: Bool {
        penaltySpeculation && Self.envPenaltySpeculation
    }
    /// Opt-in: admit rows with a repetition penalty to target-prefix MTP when
    /// the sampler re-derives the penalty at every verify position
    /// (`CBv2StepSampler.supportsMTPRepetitionPenaltyVerification`): the
    /// position's window is the last `repetitionContextSize` tokens of prompt,
    /// confirmed output and the drafts before it, as in ordinary decode. Such
    /// rows always use exact acceptance. Off by default; the process kill
    /// switch `DARKBLOOM_MTP_REPETITION_PENALTY_ROWS=0` overrides an opt-in
    /// (`effectiveRepetitionPenaltySpeculation`).
    public var repetitionPenaltySpeculation: Bool
    /// False for `DARKBLOOM_MTP_REPETITION_PENALTY_ROWS=0/false/no/off`; read once.
    public static let envRepetitionPenaltySpeculation = envSwitch(
        "DARKBLOOM_MTP_REPETITION_PENALTY_ROWS")
    /// The opt-in AND the process kill switch.
    public var effectiveRepetitionPenaltySpeculation: Bool {
        repetitionPenaltySpeculation && Self.envRepetitionPenaltySpeculation
    }
    /// Opt-in: admit rows with a `logit_bias` to target-prefix MTP when the
    /// sampler adds the bias at every verify position before its other
    /// transforms, as ordinary decode does
    /// (`CBv2StepSampler.supportsMTPLogitBiasVerification`). Such rows always
    /// use exact acceptance. Off by default; the process kill switch
    /// `DARKBLOOM_MTP_LOGIT_BIAS_ROWS=0` overrides an opt-in
    /// (`effectiveLogitBiasSpeculation`).
    public var logitBiasSpeculation: Bool
    /// False for `DARKBLOOM_MTP_LOGIT_BIAS_ROWS=0/false/no/off`; read once.
    public static let envLogitBiasSpeculation = envSwitch("DARKBLOOM_MTP_LOGIT_BIAS_ROWS")
    /// The opt-in AND the process kill switch.
    public var effectiveLogitBiasSpeculation: Bool {
        logitBiasSpeculation && Self.envLogitBiasSpeculation
    }
    /// Opt-in: rows with stop strings may draft. The round's finalize
    /// confirms committed tokens one at a time through the row's
    /// detokenizer and ends the row at the first stop-string match, the
    /// ordinary decode semantics (tokens past the match are rolled back).
    /// Off by default; `DARKBLOOM_MTP_STOP_STRING_ROWS=0` overrides an opt-in.
    public var stopStringSpeculation: Bool
    /// The marginal depth policy picks each row's depth from the measured
    /// per-depth round costs (`CBv2MTPMarginalDepthPolicy.selectDepthByCost`)
    /// instead of one linear head-step cost ratio. A family opts in after
    /// measuring it; `DARKBLOOM_CBV2_MTP_COST_CURVE=0` turns it off. No value
    /// turns it on for a family that has not opted in. Tokens are unaffected.
    public var costCurveDepthSelection: Bool
    /// Coupled drafting for drafters that adopt `CBv2MTPCoupledBlockDrafter`
    /// or `CBv2MTPCoupledStepDrafter`:
    /// a sampled row under exact target-prefix acceptance proposes the keyed
    /// race its verify draw runs at each output index, instead of the draft's
    /// argmax. Output is unchanged (exact acceptance commits only the
    /// target's draws); only acceptance can move. Rows that are greedy, in a
    /// grammar, or under typical acceptance keep their own rule. Off by
    /// default; a family opts in after measuring it.
    public var coupledProposals: Bool
    /// Optional prompt-length gate, applied per plan: a plan whose eligible
    /// decode rows all have prompts of more than this many tokens runs at
    /// depth zero (`prompt_limit`), as ordinary decode. A plan with at least
    /// one row at or under the limit keeps the depth it would otherwise get,
    /// for every row in it. So a long row decoding alone never drafts, and in
    /// company follows the same depth table as before. nil (the default) or a
    /// value below one lets every prompt length draft.
    public var maxDraftPromptTokens: Int?
    /// Whether a prompt of `promptTokens` tokens is over `maxDraftPromptTokens`
    /// (never when the limit is nil or below one).
    public func promptExceedsDraftLimit(_ promptTokens: Int) -> Bool {
        guard let limit = maxDraftPromptTokens, limit > 0 else { return false }
        return promptTokens > limit
    }
    /// Whether a plan whose eligible rows have these prompt lengths runs at
    /// depth zero for the prompt limit: there is at least one row, and every
    /// one is over `maxDraftPromptTokens`.
    public func cohortExceedsDraftLimit(promptTokenCounts: [Int]) -> Bool {
        !promptTokenCounts.isEmpty && promptTokenCounts.allSatisfy { promptExceedsDraftLimit($0) }
    }
    /// False for `DARKBLOOM_MTP_STOP_STRING_ROWS=0/false/no/off`; read once.
    public static let envStopStringSpeculation = envSwitch("DARKBLOOM_MTP_STOP_STRING_ROWS")
    /// The opt-in AND the process kill switch.
    public var effectiveStopStringSpeculation: Bool {
        stopStringSpeculation && Self.envStopStringSpeculation
    }
    /// Opt-in: rows that request logprobs may draft. Each committed token's
    /// logprob and top logprobs are gathered from the verify window's raw
    /// logits exactly as ordinary decode gathers them from its step's logits.
    /// That equals drafter-off bit for bit only when every window position's
    /// logits equal a one-token decode step's, so the opt-in takes effect only
    /// for `.rectangularExact` verification with `.exact` acceptance
    /// (`effectiveLogprobSpeculation`). Off by default;
    /// `DARKBLOOM_MTP_LOGPROB_ROWS=0` overrides an opt-in.
    public var logprobSpeculation: Bool
    /// False for `DARKBLOOM_MTP_LOGPROB_ROWS=0/false/no/off`; read once.
    public static let envLogprobSpeculation = envSwitch("DARKBLOOM_MTP_LOGPROB_ROWS")
    /// The opt-in AND the process kill switch AND a verify path whose logits
    /// equal one-token decode's (`.rectangularExact`, `.exact` acceptance).
    public var effectiveLogprobSpeculation: Bool {
        logprobSpeculation && Self.envLogprobSpeculation
            && verificationMode == .rectangularExact && acceptance == .exact
    }
    /// Explicit opt-in shared with the provider; unset and unknown values are off.
    public static let envFreeSpanSpeculation = ["1", "true", "yes", "on"].contains(
        ProcessInfo.processInfo.environment["DARKBLOOM_CONSTRAINT_SPANS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "")
    /// Adaptive stateless verification only (`fixedDraftTokens == nil`): open
    /// each request with one probe window at this depth, then decode at the
    /// depth with the highest expected goodput from the request's own
    /// acceptance and this engine's measured round cost by depth (kept across
    /// requests), or ordinary decode, re-probing on a backed-off interval
    /// (`CBv2MTPDepthController`). nil keeps the incremental controller.
    public var requestProbeDepth: Int?
    /// Request-probe mode only: the deepest draft depth by planned decode rows
    /// (`table[min(N, count) - 1]`, the last entry covers every larger width).
    /// A lone row probes and chooses within the first entry; two or more rows
    /// draft at theirs, a fixed depth, or decode ordinarily where it is zero.
    /// nil: every width probes within the automatic envelope.
    public var probedDraftTokensByDecodeRows: [Int]?
    /// This engine's plain-token accounting (`CBv2MTPMetrics.plainEmittedTokens`).
    /// nil follows the process switch `DARKBLOOM_CBV2_MTP_ACCOUNTING`.
    public var countsPlainEmissions: Bool?
    /// Whether this engine queues captured recurrent commits until just before
    /// the next verify. nil follows the process switch
    /// `DARKBLOOM_MTP_DEFER_RECURRENT_COMMIT`. Tokens are unaffected.
    public var defersRecurrentCommits: Bool?
    public static let envRequestProbeDepth: Int? =
        envSwitch("DARKBLOOM_CBV2_MTP_REQUEST_PROBE") ? 2 : nil
    /// Process-level kill switch: `DARKBLOOM_CBV2_MTP=0/false/no/off`
    /// disables MTP even when the provider enables it (same convention as
    /// `DARKBLOOM_CBV2_COMPILED`). Unset or any other value: no override.
    public static let envEnabled: Bool = envSwitch("DARKBLOOM_CBV2_MTP")
    /// `DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0/false/no/off` defaults
    /// `ordinaryDecodeHistory` off.
    public static let envOrdinaryDecodeHistory = envSwitch("DARKBLOOM_TTFT_QWEN_MTP_CHAINED")
    /// `DARKBLOOM_TTFT_QWEN_MTP_CARRY=0/false/no/off` defaults `prefillCarry` off.
    public static let envPrefillCarry = envSwitch("DARKBLOOM_TTFT_QWEN_MTP_CARRY")
    /// False for `DARKBLOOM_CONSTRAINT_SPAN_BUDGET=0/false/no/off`: accepted
    /// drafts may then run past the point where the output budget changes a
    /// free span's mask. Read once.
    static let envFreeSpanBudget = envSwitch("DARKBLOOM_CONSTRAINT_SPAN_BUDGET")

    /// False only for `0`, `false`, `no` or `off` in any letter case.
    private static func envSwitch(_ key: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[key] else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }

    public init(
        enabled: Bool = false,
        maxDraftTokens: Int = Self.testedMaxDraftTokens,
        maxSpeculativeBatch: Int = 8,
        fixedDraftTokens: Int? = nil,
        fixedDraftTokensByDecodeRows: [Int]? = nil,
        verificationMode: CBv2MTPVerificationMode = .automatic,
        maxAutomaticRectangularTokens: Int = 0,
        allowsAdaptiveSerialRounds: Bool = true,
        acceptance: CBv2MTPAcceptance = .exact,
        ordinaryDecodeHistory: Bool = Self.envOrdinaryDecodeHistory,
        prefillCarry: Bool = Self.envPrefillCarry,
        constrainedSpeculation: Bool = Self.envConstrainedSpeculation,
        batchedGrammarVerification: Bool = Self.envBatchedGrammarVerification,
        freeSpanSpeculation: Bool = Self.envFreeSpanSpeculation,
        penaltySpeculation: Bool = false,
        repetitionPenaltySpeculation: Bool = false,
        stopStringSpeculation: Bool = false,
        logprobSpeculation: Bool = false,
        costCurveDepthSelection: Bool = false,
        speculativeBatchLimit: Int = Self.testedMaxSpeculativeBatch,
        maxDraftPromptTokens: Int? = nil,
        coupledProposals: Bool = false,
        logitBiasSpeculation: Bool = false,
        requestProbeDepth: Int? = Self.envRequestProbeDepth,
        probedDraftTokensByDecodeRows: [Int]? = nil,
        countsPlainEmissions: Bool? = nil,
        defersRecurrentCommits: Bool? = nil
    ) {
        self.enabled = enabled
        self.countsPlainEmissions = countsPlainEmissions
        self.defersRecurrentCommits = defersRecurrentCommits
        self.logitBiasSpeculation = logitBiasSpeculation
        self.coupledProposals = coupledProposals
        self.allowsAdaptiveSerialRounds = allowsAdaptiveSerialRounds
        self.acceptance = acceptance
        self.ordinaryDecodeHistory = ordinaryDecodeHistory
        self.prefillCarry = prefillCarry
        self.constrainedSpeculation = constrainedSpeculation
        self.batchedGrammarVerification = batchedGrammarVerification
        self.freeSpanSpeculation = freeSpanSpeculation
        self.penaltySpeculation = penaltySpeculation
        self.repetitionPenaltySpeculation = repetitionPenaltySpeculation
        self.stopStringSpeculation = stopStringSpeculation
        self.logprobSpeculation = logprobSpeculation
        self.costCurveDepthSelection = costCurveDepthSelection
        self.maxDraftPromptTokens = maxDraftPromptTokens.flatMap { $0 > 0 ? $0 : nil }
        let resolvedMax = min(max(maxDraftTokens, 0), Self.testedMaxDraftTokens)
        self.maxDraftTokens = resolvedMax
        // A family raises its limit only after measuring that wider rounds pay.
        let limit = min(max(speculativeBatchLimit, 1), Self.supportedMaxSpeculativeBatch)
        self.maxSpeculativeBatch = min(max(maxSpeculativeBatch, 1), limit)
        self.fixedDraftTokens = fixedDraftTokens.map {
            min(max($0, 0), resolvedMax)
        }
        self.fixedDraftTokensByDecodeRows = fixedDraftTokensByDecodeRows.flatMap { table in
            table.isEmpty ? nil : table.map { min(max($0, 0), resolvedMax) }
        }
        self.verificationMode = verificationMode
        self.maxAutomaticRectangularTokens = max(0, maxAutomaticRectangularTokens)
        self.requestProbeDepth = requestProbeDepth.flatMap {
            resolvedMax > 0 && fixedDraftTokens == nil ? min(max($0, 1), resolvedMax) : nil
        }
        self.probedDraftTokensByDecodeRows =
            self.requestProbeDepth == nil
            ? nil
            : probedDraftTokensByDecodeRows.flatMap { table in
                table.isEmpty ? nil : table.map { min(max($0, 0), resolvedMax) }
            }
    }

    /// The effective on/off state (config AND env kill switch).
    public var effectiveEnabled: Bool { enabled && Self.envEnabled }

    /// This configuration as the round driver runs it beside a drafter whose
    /// `requiredVerificationMode` is `required`: a required mode replaces the
    /// configured one (and only `.rectangular` keeps the automatic token
    /// bound). Callers can read gates that depend on the mode, such as
    /// `effectiveLogprobSpeculation`, as the engine will apply them.
    public func requiring(_ required: CBv2MTPVerificationMode?) -> CBv2MTPConfig {
        guard let required else { return self }
        var config = self
        config.verificationMode = required
        if required != .rectangular { config.maxAutomaticRectangularTokens = 0 }
        return config
    }
}

// MARK: - Metrics

/// One controller wall-cost input exposed in a lock-safe metrics snapshot.
/// Cost is measured at the existing finalize boundary; collecting it adds no
/// MLX evaluation or tensor readback.
public struct CBv2MTPCostInput: Sendable, Equatable {
    public var decodeRowBucket: Int
    public var depth: Int
    public var samples: Int
    /// Whole-window elapsed time for adaptive stateless MTP; per-step time
    /// for ordinary and legacy policies. Use normalized cadence to compare.
    public var ewmaWallTimeNanos: UInt64
    public var totalWallTimeNanos: UInt64
    /// Per-row committed-token cadence used by adaptive stateless MTP.
    public var ewmaNanosPerCommittedToken: UInt64?

    public init(
        decodeRowBucket: Int, depth: Int, samples: Int,
        ewmaWallTimeNanos: UInt64, totalWallTimeNanos: UInt64,
        ewmaNanosPerCommittedToken: UInt64? = nil
    ) {
        self.decodeRowBucket = decodeRowBucket
        self.depth = depth
        self.samples = samples
        self.ewmaWallTimeNanos = ewmaWallTimeNanos
        self.totalWallTimeNanos = totalWallTimeNanos
        self.ewmaNanosPerCommittedToken = ewmaNanosPerCommittedToken
    }
}

/// Cumulative MTP counters (engine-thread mutated, snapshot under the
/// engine's stats lock). Per-position acceptance is the tuning signal for
/// `maxDraftTokens`.
public struct CBv2MTPMetrics: Sendable {
    /// True for every non-nil `EngineV2.mtpMetricsSnapshot()`. Kept explicit
    /// so provider telemetry can serialize one stable shape.
    public var active: Bool = true
    /// Target scoring strategy used by every round in this engine.
    public var verificationMode: CBv2MTPVerificationMode = .automatic
    /// Draft acceptance rule installed on every round in this engine.
    public var acceptance: CBv2MTPAcceptance = .exact
    /// Configured automatic rectangular work cap, exposed so benchmark
    /// validators can distinguish intentional target-only fallback from a
    /// failure to run the requested fixed depth.
    public var maxAutomaticRectangularTokens: Int = 0
    /// Actual target-verification rounds by strategy. Automatic mode can use
    /// both across batch/depth regimes.
    public var rectangularVerificationRounds: Int = 0
    public var serialVerificationRounds: Int = 0
    /// Most recently selected step-global depth (zero means target-only).
    public var selectedDepth: Int = 0
    /// Planned decode-row bucket used for the most recent selection.
    public var decodeRowBucket: Int = 0
    /// Rounds that drafted (k ≥ 1) and verified.
    public var rounds: Int = 0
    /// Seed steps (eligible rows that decoded eagerly with hidden capture
    /// to establish the drafter carry — no drafts yet).
    public var seedSteps: Int = 0
    /// Per-round seed counter (matches `roundAudits` granularity).
    public var seedRounds: Int = 0
    /// Nonblocking assistant graph submissions before target verification.
    public var earlyDraftSubmissions: Int = 0
    /// Cohort draft steps built as shared launches (`draftRowsStep`).
    public var batchedDraftSteps: Int = 0
    /// Multi-row verify steps whose rows committed different widths
    /// (`commitsAcceptedPrefixPerRow`).
    public var rowWidthSplitSteps: Int = 0
    /// Positive-depth plans kept mixed under
    /// `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS`: carry-ready rows verified while
    /// carry-missing rows seeded beside them.
    public var mixedCarryCohortPlans: Int = 0
    /// Total draft tokens proposed across all rounds.
    public var draftedTokens: Int = 0
    /// Total draft tokens accepted across all rounds.
    public var acceptedTokens: Int = 0
    /// Total tokens emitted by MTP rounds (accepted + bonus/correction).
    public var emittedTokens: Int = 0
    /// Total tokens emitted by the ordinary plain finalize loop (prefill
    /// first tokens, seed steps and adaptive depth-zero ordinary-decode
    /// steps) while this driver is attached. Counted only when the opt-in
    /// `DARKBLOOM_CBV2_MTP_ACCOUNTING=1` is set; zero otherwise.
    public var plainEmittedTokens: Int = 0
    /// Whether this engine counts `plainEmittedTokens` at all.
    public var countsPlainEmissions = false
    /// perPositionAccepted[i] = rounds in which draft position i (0-based)
    /// was accepted. Monotonically non-increasing over i within a run.
    public var perPositionAccepted: [Int] = []
    /// Rows that were round-eligible but clamped to plain decode, keyed by
    /// reason ("batch_gate", "kv_headroom", "carry_invalid", ...).
    public var skippedRows: [String: Int] = [:]
    /// Step selections by depth, including depth zero. A later clamp in the
    /// same plan moves its count, so this can decrease between snapshots.
    public var depthSelections: [Int: Int] = [:]
    /// Planned decode steps by final depth (after every clamp), including
    /// depth zero. Monotonic: each plan is counted once, when the next plan
    /// begins, so the newest plan is not yet included.
    public var plannedDepthSteps: [Int: Int] = [:]
    /// Request-probe mode: completed probe windows by outcome (`won`, `lost`,
    /// `measuring`; `CBv2MTPDepthController.probeOutcomes`). Empty otherwise.
    public var probeOutcomes: [String: Int] = [:]
    /// Stable controller/fallback reasons (warmup, exploration, hysteresis,
    /// unprofitable depth zero, batch gate, token/KV headroom, and so on).
    public var controllerFallbacks: [String: Int] = [:]
    /// Verify windows folded into the drafter's head (one per verify step,
    /// regardless of cohort size) behind their
    /// verification (`CBv2MTPRequestStatefulDrafter.prefoldVerifyWindow`), so
    /// the next round starts from a proposal already on the GPU: the fast
    /// path, not a fallback (it counted as the controller reason `prefold`
    /// before).
    public var prefoldWindows: Int = 0
    /// Conditional acceptance rate at each draft position: P(position i is
    /// accepted | every earlier draft position was accepted).
    public var conditionalAcceptance: [Double] = []
    /// Outlier-clamped wall-cost EWMAs and raw cumulative inputs, sorted by
    /// decode-row bucket then depth in snapshots.
    public var costInputs: [CBv2MTPCostInput] = []
    /// Sum of measured wall time for cost-eligible speculative rounds.
    public var totalRoundWallTimeNanos: UInt64 = 0
    /// Bounded ring buffer of per-round audit records.
    public var roundAudits = CBv2MTPRoundAuditLog()

    public init() {}

    /// Preferred proposal-count spelling. `draftedTokens` remains stored for
    /// compatibility with the first engine/provider seam.
    public var proposedTokens: Int { draftedTokens }

    /// Total completion tokens accounted while MTP was attached: verify-round
    /// emissions plus plain-loop emissions (first tokens, seeds, adaptive
    /// depth-zero ordinary decode). Equal to the cell's completion tokens when
    /// `DARKBLOOM_CBV2_MTP_ACCOUNTING` is opted in.
    public var totalEmittedTokens: Int { emittedTokens + plainEmittedTokens }

    /// Mean accepted drafts per round (nil before any round).
    public var meanAcceptedPerRound: Double? {
        rounds > 0 ? Double(acceptedTokens) / Double(rounds) : nil
    }
}
/// A drafter can opt in to rows already selected by the exact target.
/// Keep this refinement inside the package and the public callback unchanged.
package protocol CBv2MTPSelectedPrefolding: CBv2MTPRequestStatefulDrafter {
    func prefoldSelectedVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState, selection: CBv2MTPPrefoldSelection?
    ) -> [MLXArray]?
}

// MARK: - Speculative Copy-Window Leading-Layer Prefix (Pure DeltaNet)

/// Opaque handle holding pre-computed leading pure-DeltaNet layers (e.g.
/// layers 0..1) of a predicted next long-match copy verify window.

extension CBv2MTPSpeculativeVerifyPrefix {
    package var isAdjacent: Bool { false }
    package var isFiller: Bool { false }
    package var opensPair: Bool { false }
    package var carriesPairLead: Bool { false }
    package var awaitsLateLayers: Bool { false }
    package var pairLead: (any CBv2MTPSpeculativeVerifyPrefix)? {
        get { nil }
        set {}
    }
}

package protocol CBv2MTPSpeculativeVerifyPrefix: AnyObject {
    var isAdjacent: Bool { get }
    /// Only the first layers of a window that is about to pair.
    var isFiller: Bool { get }
    /// A short prefix (`pairFillLayers`): the round that adopts it may pair.
    var opensPair: Bool { get }
    /// The first layers of a copied window two rounds ahead, together with the
    /// same layers of the window after it (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD`).
    var carriesPairLead: Bool { get }
    /// A pair lead whose last layers are still to be built
    /// (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE`): not adoptable as it is.
    var awaitsLateLayers: Bool { get }
    /// On a paired window: the pair lead that follows it. Handed on only when
    /// this window is adopted, so it is dropped together with it.
    var pairLead: (any CBv2MTPSpeculativeVerifyPrefix)? { get set }
    var requestID: CBv2RequestID { get }
    var expectedTokens: [Int] { get }
    var expectedPosition: Int { get }
    var evaluationRoots: [MLXArray] { get }
}

/// Target model seam for speculatively pre-running leading recurrent layers
/// (including any resident PLE layer before the first KV-writing attention
/// layer) of a predicted next copy verify window immediately after verify N.
package protocol CBv2MTPCopyPrefixTargetProviding: AnyObject {
    var cbv2MTPCopyPrefixEnabled: Bool { get }
    var cbv2MTPCopyPrefixStateIndices: [Int] { get }
    /// The prefix reaches attention layers and needs the bound layer caches.
    var cbv2MTPCopyPrefixAttends: Bool { get }
    func cbv2BuildMTPCopyVerifyPrefix(
        requestID: CBv2RequestID,
        tokens: [Int],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray?,
        caches: [any CBv2AttendingLayerCache]
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)?
    /// Layers of the pair lead (0: none).
    var cbv2MTPPairLeadLayers: Int { get }
    /// The first `cbv2MTPPairLeadLayers` recurrent layers of the two copied
    /// windows after `source` (a paired window computed ahead), submitted here
    /// layer by layer and started when `after` is ready. Nil where it does not
    /// apply.
    func cbv2BuildMTPPairLead(
        requestID: CBv2RequestID,
        first: [Int],
        second: [Int],
        source: any CBv2MTPSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)?
    /// The late layers of a lead that `awaitsLateLayers`, started when `after` is
    /// ready: the whole lead, or nil where it has to be dropped.
    func cbv2FinishMTPPairLead(
        _ lead: any CBv2MTPSpeculativeVerifyPrefix, after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)?
}

extension CBv2MTPCopyPrefixTargetProviding {
    package var cbv2MTPCopyPrefixStateIndices: [Int] { [0, 1] }
    package var cbv2MTPCopyPrefixAttends: Bool { false }
    package var cbv2MTPPairLeadLayers: Int { 0 }
    package func cbv2BuildMTPPairLead(
        requestID: CBv2RequestID,
        first: [Int],
        second: [Int],
        source: any CBv2MTPSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? { nil }
    package func cbv2FinishMTPPairLead(
        _ lead: any CBv2MTPSpeculativeVerifyPrefix, after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? { nil }
}

/// Drafter seam for predicting the next long-match copy verify window on host
/// and reporting the current round's exact host copied draft tokens without
/// GPU readback.
package protocol CBv2MTPCopyPrefixPredicting: AnyObject {
    func predictNextCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]?

    /// The copied verify window `ahead` rounds after the one in flight
    /// (1: `predictNextCopyVerifyWindow`).
    func predictCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int,
        ahead: Int
    ) -> [Int]?

    func roundCopiedHostDrafts(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]?

    func recordCopyPrefixOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    )

    /// Whether a paired (lockstep) next window may start this round.
    func copyPairingArmed(requestState: any CBv2MTPRequestState) -> Bool

    /// Whether pairing is armed next round if this round is accepted in full.
    func copyPairingArmsNext(requestState: any CBv2MTPRequestState) -> Bool

    /// Lets the next copied round start a window although the last one was dropped.
    func releaseCopyPrefixHold(requestState: any CBv2MTPRequestState)

    /// Outcome of a staged paired next window (adopted or discarded).
    func recordCopyPairOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    )
}

extension CBv2MTPCopyPrefixPredicting {
    package func predictCopyVerifyWindow(
        requestState: any CBv2MTPRequestState, depth: Int, ahead: Int
    ) -> [Int]? {
        ahead == 1 ? predictNextCopyVerifyWindow(requestState: requestState, depth: depth) : nil
    }
    package func copyPairingArmed(requestState: any CBv2MTPRequestState) -> Bool { true }
    package func copyPairingArmsNext(requestState: any CBv2MTPRequestState) -> Bool { false }
    package func releaseCopyPrefixHold(requestState: any CBv2MTPRequestState) {}
    package func recordCopyPairOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    ) {}
}

/// Task-local handoff carrying a candidate pre-computed copy verify prefix into
/// the target's captured verify forward for strict bit-exact adoption checks.
package enum CBv2MTPCopyPrefixScope {
    /// Layers (2 or 3, all recurrent) of the next window that are started in a
    /// round after which a paired round is expected, mostly the short round that
    /// only finishes a paired window. They fill the time in which the host reads
    /// that round back. The next round adopts them, lets the window after it
    /// catch up alone, and pairs from there on.
    /// Opt-in only: `DARKBLOOM_QWEN4_MTP_PAIR_FILL=2` or `3`; unset, `0`
    /// or any other value starts no such prefix.
    package static let pairFillLayers: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PAIR_FILL"]
        else { return 0 }
        guard let count = Int(raw), (2 ... 3).contains(count) else { return 0 }
        return count
    }()

    /// Opt-in only: `DARKBLOOM_QWEN4_MTP_PAIR_FILL_AFTER=1` starts behind the
    /// pass in flight; unset or `0` starts beside it.
    package static let pairFillAfterVerify: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PAIR_FILL_AFTER"] == "1"

    /// Set while such a short prefix is built.
    @TaskLocal package static var fillLayers: Int?

    /// Lives only during one synchronous graph build. Publish the detached
    /// prefix to the engine only once the graph has been submitted successfully.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE=1`: the pair lead's early layers
    /// are built inside the paired round's own forward, one command buffer
    /// between two of the round's, instead of all after it. The engine then
    /// hands the lead's two windows to the forward (`Adjacent.leadWindows`).
    package static let pairLeadWeave: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    package final class Adjacent: @unchecked Sendable {
        package var prediction: (id: CBv2RequestID, tokens: [Int], position: Int)?
        /// The two copied windows after the paired one (the pair lead's), when
        /// the lead may be woven into this round (`pairLeadWeave`).
        package var leadWindows: (first: [Int], second: [Int])?
        package var started = false
        package var prefix: (any CBv2MTPSpeculativeVerifyPrefix)?
        package var views: [PagedLayerCache] = []
        package var extraRoots: [MLXArray] = []
        /// The pair lead behind the paired window this round adopted.
        package var adoptedLead: (any CBv2MTPSpeculativeVerifyPrefix)?
        /// The paired window's last layer, when it is left for the time in which
        /// the host reads this round back. Called once, after the round was
        /// submitted, with an output the layer has to wait for. Returns the
        /// finished window and the roots still to evaluate.
        package var tail:
            ((MLXArray) -> (prefix: any CBv2MTPSpeculativeVerifyPrefix, roots: [MLXArray])?)?
    }

    @TaskLocal package static var adjacent: Adjacent?

    package final class Adoption: @unchecked Sendable {
        package let prefix: any CBv2MTPSpeculativeVerifyPrefix
        package let actualTokens: [Int]
        package let actualPosition: Int
        package var adopted = false

        package init(
            prefix: any CBv2MTPSpeculativeVerifyPrefix,
            actualTokens: [Int],
            actualPosition: Int
        ) {
            self.prefix = prefix
            self.actualTokens = actualTokens
            self.actualPosition = actualPosition
        }
    }

    @TaskLocal package static var current: Adoption?
}

public struct CBv2MTPRoundAuditRecord: Sendable, Equatable {
    public static let retainedRecordCap = 8192
    public var requestID: UInt64
    public var drafted: Int
    public var accepted: Int
    public var committed: Int
    public init(requestID: UInt64, drafted: Int, accepted: Int, committed: Int) {
        self.requestID = requestID
        self.drafted = drafted
        self.accepted = accepted
        self.committed = committed
    }
}

public struct CBv2MTPRoundAuditLog: Sendable {
    private var storage: [CBv2MTPRoundAuditRecord] = []
    private var head = 0
    public private(set) var dropped: UInt64 = 0

    public var capacity: Int { CBv2MTPRoundAuditRecord.retainedRecordCap }
    public var count: Int { storage.count }

    public init() {}

    public mutating func append(_ record: CBv2MTPRoundAuditRecord) {
        if storage.count < capacity {
            storage.append(record)
            return
        }
        storage[head] = record
        head = (head + 1) % capacity
        dropped &+= 1
    }

    public var records: [CBv2MTPRoundAuditRecord] {
        guard head > 0 else { return storage }
        return Array(storage[head...]) + Array(storage[..<head])
    }
}
