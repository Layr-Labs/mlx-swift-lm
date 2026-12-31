// CBv2MTPRoundDriver.swift
//
// ContinuousBatchingV2 — MTP (speculative decoding) round state.
//
// The driver is a passive state holder owned by `EngineLoopV2`: the drafter
// binding, per-row drafter carries, plan-scoped speculation marks, and the
// cumulative metrics. All round LOGIC (eligibility, execution, finalize)
// lives in `EngineLoopV2+MTP.swift` — it needs the loop's row state
// (`kvStates`, `multimodalByID`) and step-building helpers.
//
// Threading: everything except `metricsSnapshot()` is engine-thread
// confined. Metrics are mutated on the engine thread and snapshotted under
// a lock so the provider can poll them from any thread
// (`EngineV2.mtpMetricsSnapshot()`).

import Foundation
import MLX

/// Explicit attention-only opt-in: while native request-stateful text MTP is
/// installed, media rows can use this SAME target's ordinary causal path. This
/// does not qualify media drafting or change other models' cohort policy.
public protocol CBv2MTPRequestScopedMediaFallback:
    CBv2MultimodalSteppableModel, CBv2MTPSteppableModel
{}

/// Recurrent counterpart of `CBv2MTPRequestScopedMediaFallback` for a target
/// served through `CBv2SteppableLanguageModelAdapter`. Media requests run this
/// same target's ordinary recurrent token and embedding forwards for their
/// whole lifetime: they never draft, verify, carry or own assistant state,
/// while text requests keep speculating. A decode step with both kinds of rows
/// splits them into two groups; the result is exact only because the target's
/// decode is row-exact (no row depends on the other rows of its forward), so
/// adopt this only on such a target. It does not qualify media drafting.
public protocol CBv2RecurrentMTPRequestScopedMediaFallback:
    CBv2RecurrentMTPForwardable, CBv2PositionedRecurrentEmbeddingForwardable
{}

/// Steppable view of `CBv2RecurrentMTPRequestScopedMediaFallback`, answered
/// at runtime by adapters over arbitrary language models.
protocol CBv2RecurrentMTPRequestScopedMediaFallbackProviding: CBv2RecurrentMTPSteppableModel {
    var supportsRecurrentRequestScopedMediaFallback: Bool { get }
}

// MARK: - Drafter carry

/// One row's drafter carry: the newest confirmed-but-unfed token (the round
/// seed) plus the target's pre-norm hidden at the position BEFORE it — the
/// pair the Gemma-4 drafter chains from. `tokensCount`/`kvOffset` fingerprint
/// the row state the carry was captured against; any mismatch at plan time
/// (a plain step appended a token, preemption reset progress, an id was
/// reused) invalidates the carry, costing exactly one seed step (prefer
/// simple and correct over carry salvage).
struct CBv2MTPCarry {
    let token: Int
    /// [1, 1, H], lazy slice of an already-evaluated step output.
    let hidden: MLXArray
    /// [K] int32 target top-K token ids at the carry position, lazy slice of
    /// an already-evaluated verify shortlist. Non-nil only when the drafter
    /// opted in AND the captured top-K probability mass cleared the coverage
    /// threshold at finalize; nil ⇒ the next draft scores the full head.
    let shortlist: MLXArray?
    /// Target-logit top-two margin selected at the carry position. It is
    /// finalized at the round's existing host readback and used only by the
    /// next adaptive depth decision.
    let previousTopTwoMargin: Double?
    /// True only for a verify-produced carry whose terminal transition was
    /// intentionally left outside committed assistant history.
    let needsHistoryTransition: Bool

    /// `rec.tokens.count` at capture — the carry token must still be
    /// `tokens.last` with the same count.
    let tokensCount: Int
    /// `rec.numComputedTokens` at capture (== the row's KV absoluteOffset,
    /// the round anchor).
    let kvOffset: Int
}

/// Next round's `draftBlock` launched at the top of `finalizeMTPRound`.
struct CBv2MTPPrelaunchedDraft {
    private static let enabledFromEnvironment: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_CBV2_MTP_PRELAUNCH", default: false)
    @TaskLocal static var enabledOverride: Bool? = nil
    static var enabled: Bool { enabledOverride ?? enabledFromEnvironment }

    let rowIDs: [CBv2RequestID]
    let seedTokens: [Int32]
    let k: Int
    let draftIDs: MLXArray
    let draftColumns: [MLXArray]
    let evalTargets: [MLXArray]
}

/// Scalar-only observation of an actual stored carry. No arrays, state owners
/// or replacement values escape through this test seam.
struct CBv2MTPCarryObservationForTesting {
    let id: CBv2RequestID
    let token: Int
    let previousTopTwoMargin: Double?
    let tokensCount: Int
    let kvOffset: Int
    let hiddenShape: [Int]
}

// MARK: - Local verification diagnostics

package protocol CBv2Qwen4MTPActivationSource: AnyObject {
    var hasExactMultirowTarget: Bool { get }
}

/// Shared only by copies of this one verify packet, its synchronous
/// target mask and its assistant fold. Preserve duplicate events so a
/// malformed trace still fails the offline validator. Never retain arrays.
package final class CBv2MTPGraphEvents: @unchecked Sendable {
    private let lock = NSLock()
    private var lines = ""

    package func markPlane() {
        append("QWEN4_B3_PLANE_GRAPH_V1 rows=3 width=2")
    }

    package func markEarly() {
        append("QWEN4_B3_EARLY_GRAPH_V1 rows=3 width=2 kept=3")
    }

    private func append(_ label: String) {
        lock.withLock {
            let micros = Int64(Date().timeIntervalSince1970 * 1_000_000)
            lines += "\(label) at_unix_us=\(micros)\n"
        }
    }

    fileprivate func prefix() -> String {
        lock.withLock { lines }
    }
}

/// Scalar evidence for one real target window. No request identity leaves the engine.
struct CBv2MTPActivationWindow {
    static let enabled: Bool = {
        guard let flag = getenv("DARKBLOOM_CBV2_MTP_B3_TRACE") else { return false }
        return strcmp(flag, "1") == 0
    }()

    let width: Int
    private let startUS = Int64(Date().timeIntervalSince1970 * 1_000_000)
    let graphEvents = CBv2MTPGraphEvents()
    private var activeDrafts = 0
    private var proposed = 0
    private var accepted = 0

    init(width: Int) {
        self.width = width
    }

    mutating func record(drafted: Int, accepted: Int) {
        guard drafted > 0, drafted + 1 == width, (0 ... drafted).contains(accepted) else { return }
        activeDrafts += 1
        proposed += drafted
        self.accepted += accepted
    }

    func committedLine(distinctRows: Int) -> String? {
        guard distinctRows == 3, activeDrafts == 3 else { return nil }
        let endUS = Int64(Date().timeIntervalSince1970 * 1_000_000)
        guard endUS > startUS else { return nil }
        return graphEvents.prefix() + "CBV2_MTP_B3_COMMIT_V1 native=qwen4 exact=1 rectangular=1"
            + " width=\(width) active_drafts=\(activeDrafts) depth=\(width - 1)"
            + " proposed=\(proposed) accepted=\(accepted)"
            + " start_unix_us=\(startUS) end_unix_us=\(endUS)\n"
    }
}

// MARK: - In-flight round payload

/// MTP payload riding a `CBv2InFlightStep`. Its presence marks the step as
/// an MTP round step: the chained-decode fast path must never build on top
/// of it (the chained finalize/deferred-release machinery assumes exactly
/// one sample per row), and `finalize` runs the accept-walk for the verify
/// rows at the step's one host-sync boundary.
final class CBv2MTPRoundInFlight {

    struct VerifyRow {
        let id: CBv2RequestID
        /// Storage-owning sequence states at launch, for finalize-time
        /// `rollback` + `commitSpeculativeWrite` (identical objects to
        /// `kvStates[id]` unless the row finished mid-flight, in which case
        /// the whole state is released via the deferred-release fence and
        /// this list is not touched).
        let storageRows: [CBv2SequenceKV]
        /// Request-owned autoregressive assistant state moved out of the
        /// driver for the duration of this in-flight round. This fences its
        /// release behind target/assistant evaluation on cancellation.
        let assistantState: (any CBv2MTPRequestState)?
        var freeSpan: CBv2MTPFreeSpan? = nil
    }

    struct CommittedObservationRow {
        let id: CBv2RequestID
        /// Request-owned state detached until the target graph is fenced.
        let assistantState: any CBv2MTPRequestState
    }

    struct Verify {
        /// Draft tokens per row this round (uniform across the batch).
        let k: Int
        /// Verify-batch rows, in batch row order.
        let rows: [VerifyRow]
        /// Lazy flattened int32 packet: all [B, k] draft ids followed by all
        /// [B, 1+k] target argmaxes (`CBv2NonFiniteLogits.invalidTarget`
        /// where that position's target logits were non-finite), then — iff
        /// `shortlistIDs` is non-nil — all [B, 1+k] shortlist probability
        /// masses in parts-per-million, then — iff `hasAcceptMask` — all
        /// [B, k] typical-acceptance decisions (1 = keep the draft). One
        /// `asArray` at finalize reads everything, preserving the single
        /// host-sync boundary.
        let acceptancePacket: MLXArray
        /// Lazy [B,k] draft ids retained for exact accepted-prefix slicing
        /// into stateful assistant finalization.
        let draftIDs: MLXArray
        /// Lazy [B, 1+k, H] pre-norm hidden — the next carry is gathered
        /// from it at the finalize sync (index = accepted position).
        let lastHidden: MLXArray
        /// `[B, 1 + k]` int32: the target's token after each verify column.
        var targetTokens: MLXArray
        /// Optional device-only preparation, consumed by the drafter after submission.
        var prefoldSelection: CBv2MTPPrefoldSelection? = nil
        /// Raw target window retained only when a row has a grammar. Its
        /// committed prefix is sampled with the ordinary sampler at finalize.
        var constraintLogits: MLXArray? = nil
        /// Set when a row has a grammar and the target's own tokens stand in
        /// for its constrained draws (`mtpNaturalGrammarSource`); there are no
        /// `constraintLogits` then.
        var naturalGrammar: (any CBv2MTPNaturalGrammarSource)? = nil
        /// Set when the constrained rows were drawn inside the step
        /// (`mtpMaskStepGrammar`): what each position's mask raised, by row.
        var stepGrammarFailures: [CBv2RequestID: [String?]]? = nil
        /// Whether finalize settles a row's tokens under its grammar.
        var settlesGrammar: Bool { constraintLogits != nil || grammarFollowsTargets }
        /// Whether a constrained row's committed tokens are its target tokens
        /// (a refused natural token drops its row's fold at finalize).
        var grammarFollowsTargets: Bool { naturalGrammar != nil || stepGrammarFailures != nil }
        /// Lazy [B, 1+k, K] int32 target top-K ids per verify position, for
        /// shortlisted drafting next round. nil when the drafter did not opt
        /// in or verification ran on the serial oracle.
        let shortlistIDs: MLXArray?
        /// Serial recurrent target generations in target-column order. Empty
        /// for attention-only targets.
        let recurrentEvaluations: [CBv2RequestID: [CBv2RecurrentStateEvaluation]]
        /// Lazy exact Qwen policy top-two values [B, 1+k, 2], float32.
        /// IDs feed greedy scoring on device; values are read only after the
        /// existing acceptance-packet fence.
        let policyTopTwoValues: MLXArray?
        /// True when the packet ends with the [B, k] typical-acceptance mask
        /// (`CBv2MTPAcceptance.typical` on a target-prefix batch). Finalize
        /// then walks the mask instead of comparing drafts to targets.
        let hasAcceptMask: Bool
        var diagnostics: [CBv2LogitDiagnosticPacket] = []
        var includesAssistantPrefill = false
        /// The actual verifier strategy after cache and recurrent fallbacks.
        var usedRectangularTarget = false
        var activationWindow: CBv2MTPActivationWindow? = nil
        /// Lazy logprob gather over every `[B, 1+k]` window position, row
        /// major (`EngineLoopV2.mtpWindowLogprobs`); nil when no verify row
        /// requested logprobs. Finalize slices each row's committed prefix.
        var logprobs: CBv2Logprobs.Gathered? = nil
        /// True when prompt lookup bypassed the drafter forward for this round.
        var skippedDrafter = false
        /// True when the acceptance packet ends with 1 trailing int32 sibling-root-fork flag.
        var hasSiblingFlag = false

    }

    /// nil when this round only seeded (no row had a valid carry yet).
    let verify: Verify?
    /// Seed rows: (request, row index into seedHidden/seedPolicyTopTwoValues).
    /// The opt-in media fallback compacts these to REAL hidden-producing text
    /// rows; ordinary legacy cohorts retain their original decode indices. Their
    /// bonus token rides the step's normal `sampledTokens`; the carry hidden
    /// is sliced from `seedHidden` at finalize.
    let seedRows: [(id: CBv2RequestID, decodeIndex: Int)]
    /// Lazy [B_hidden, 1, H] native target hidden (MiMo: post-final-norm).
    /// (non-nil iff `seedRows` is non-empty).
    let seedHidden: MLXArray?
    /// Lazy float32 [B_hidden, 1, 2] policy values for adaptive seed and
    /// temporary depth-zero carries.
    let seedPolicyTopTwoValues: MLXArray?
    /// Plain prompt/decode target observations whose request-owned assistant
    /// states stay detached until this step's target graph is fenced.
    let committedObservationRows: [CommittedObservationRow]
    /// Those observations' token and hidden arrays (and carries), all
    /// evaluated with this step.
    let committedObservationArrays: [MLXArray]
    /// Final prompt chunks whose last pre-norm hidden row [1, 1, H] becomes
    /// the request's first carry once its first token is confirmed.
    let prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)]
    /// Lazy float32 [N, 1, 2] policy values for `prefillCarries`, in order;
    /// nil when no prefill carry is expected to speculate next.
    let prefillCarryTopTwoValues: MLXArray?

    /// Finalization outcomes used by host-only controller attribution. These
    /// are populated at the existing host-sync boundary.
    var finalizedSeedIDs: Set<CBv2RequestID> = []
    var finalizedVerifyIDs: Set<CBv2RequestID> = []
    var claimedSeedCostNanos: UInt64 = 0
    /// Outputs actually kept after common-width, EOS, stop and budget handling.
    var committedVerifyTokenCount = 0
    /// Cancellation-owned assistant states released only after the target KV
    /// and recurrent deferred-release fence has retired.
    var deferredAssistantReleases: [any CBv2MTPRequestState] = []

    init(
        verify: Verify?,
        seedRows: [(id: CBv2RequestID, decodeIndex: Int)],
        seedHidden: MLXArray?,
        seedPolicyTopTwoValues: MLXArray?,
        committedObservationRows: [CommittedObservationRow],
        committedObservationArrays: [MLXArray],
        prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)],
        prefillCarryTopTwoValues: MLXArray?
    ) {
        self.verify = verify
        self.seedRows = seedRows
        self.seedHidden = seedHidden
        self.seedPolicyTopTwoValues = seedPolicyTopTwoValues
        self.committedObservationRows = committedObservationRows
        self.committedObservationArrays = committedObservationArrays
        self.prefillCarries = prefillCarries
        self.prefillCarryTopTwoValues = prefillCarryTopTwoValues
    }
}

/// A seed step belongs to the row cohort it prepared, not to the depth that
/// happened to be selected on that plan. A later verification may run at a
/// different depth; exact-cohort matching prevents cancelled or invalidated
/// seed work from leaking into an unrelated probe.
struct CBv2MTPSeedCostLedger {
    private struct Pending {
        var nanos: UInt64
        let requestIDs: Set<CBv2RequestID>
    }

    private var byBucket: [Int: Pending] = [:]

    mutating func record(
        decodeRowBucket: Int, requestIDs: Set<CBv2RequestID>, nanos: UInt64
    ) {
        guard decodeRowBucket > 0, !requestIDs.isEmpty, nanos > 0 else { return }
        if var pending = byBucket[decodeRowBucket], pending.requestIDs == requestIDs {
            pending.nanos &+= nanos
            byBucket[decodeRowBucket] = pending
        } else {
            byBucket[decodeRowBucket] = Pending(nanos: nanos, requestIDs: requestIDs)
        }
    }

    /// Claim seed cost before verify-row completion can retire request ids.
    /// An overlapping but non-identical cohort is discarded rather than
    /// partially charging work whose rectangular batch shape changed.
    mutating func take(
        decodeRowBucket: Int, requestIDs: Set<CBv2RequestID>
    ) -> UInt64 {
        guard let pending = byBucket[decodeRowBucket], !requestIDs.isEmpty else { return 0 }
        if pending.requestIDs == requestIDs {
            byBucket.removeValue(forKey: decodeRowBucket)
            return pending.nanos
        }
        if !pending.requestIDs.isDisjoint(with: requestIDs) {
            byBucket.removeValue(forKey: decodeRowBucket)
        }
        return 0
    }

    mutating func invalidate(_ id: CBv2RequestID) {
        let matching = byBucket.compactMap { bucket, pending in
            pending.requestIDs.contains(id) ? bucket : nil
        }
        for bucket in matching {
            byBucket.removeValue(forKey: bucket)
        }
    }

    mutating func removeAll() {
        byBucket.removeAll(keepingCapacity: false)
    }

    var count: Int { byBucket.count }
}

// MARK: - Driver

/// Engine-side MTP state: drafter binding, carries, plan marks, metrics.
final class CBv2MTPRoundDriver {

    let config: CBv2MTPConfig
    let drafter: any CBv2MTPDrafter
    /// The engine's model, downcast once at build (verify forwards go
    /// through `forwardWithHidden`).
    let model: any CBv2MTPSteppableModel
    let captureLayers: CBv2MTPCaptureLayers?
    /// Media requests run target-only beside speculating text. Fixed by the
    /// drafter and model at build; see ``requestScopedMediaFallback(model:drafter:)``.
    let supportsRequestScopedMediaFallback: Bool
    /// Any MTP-ineligible row (stop strings or penalties without their
    /// opt-ins, logit bias, logprobs)
    /// decodes one ordinary target token per step beside speculating rows
    /// instead of keeping every row target-only. Only the recurrent fallback
    /// qualifies: its decode is row-exact, so the mixed step changes no row.
    let ineligibleRowsDecodeBesideSpeculation: Bool
    /// Requests with images speculate from their first answer token
    /// (`CBv2MTPRequestStatefulDrafter.mediaHistoryStartsAtAnswer`). Exact
    /// acceptance only. Fixed at build.
    let mediaHistoryStartsAtAnswer: Bool
    /// They do so only while no other request runs
    /// (`CBv2MTPRequestStatefulDrafter.mediaRowsDraftOnlyAlone`). Fixed at build.
    let mediaRowsDraftOnlyAlone: Bool
    /// True when acceptance may use target-prefix pre-sampling (drafter
    /// opt-in). The planner additionally requires the installed sampler's
    /// `supportsMTPTargetPrefix` before lifting the greedy gate.
    let targetPrefixAcceptance: Bool
    /// The stateful drafter opted into recording a narrowed round's executed
    /// depth (`CBv2MTPRequestStatefulDrafter.recordsExecutedDraftDepth`).
    let recordsExecutedDraftDepth: Bool
    /// The stateful drafter opted into ordinary-decode history without the
    /// committed-observation fence, and the target exposes the recurrent
    /// hidden-returning decode seam. Fixed at build.
    private let supportsOrdinaryDecodeHistory: Bool
    private let depthController: CBv2MTPDepthController
    private var committedDecodeClock = CBv2MTPCommittedDecodeClock()
    private var committedGoodputClock = CBv2MTPCommittedGoodputClock()
    private var goodputPlanRows: [CBv2RequestID] = []
    /// Numeric request IDs can be reused. Stamp launch measurements with the
    /// current lifetime so late chained finalization cannot train a new one.
    private(set) var workloadGeneration: UInt64 = 0
    private var workloadInvalidated = false

    // Engine-thread confined.
    private var carries: [CBv2RequestID: CBv2MTPCarry] = [:]
    private var assistantStates: [CBv2RequestID: any CBv2MTPRequestState] = [:]
    private var prelaunchedDraft: CBv2MTPPrelaunchedDraft?
    /// Drafts running behind the last round (`CBv2MTPDraftsAhead`).
    var draftsAhead: CBv2MTPDraftsAhead?
    var lastVerifyDepth: Int?
    /// Engine-instance-scoped prompt-lookup suffix index store (strictly isolated
    /// per request ID and evicted on invalidateCarry / requestDidFinish / drain).
    let promptSuffixStore = CBv2PromptSuffixStore()
    var admittedMTPBindingIssuer: CBv2MTPAdmissionIssuer?
    /// Immutable request-lifetime exclusion, not the lifetime of evaluated
    /// feature arrays. Kept through preemption; cleared at actual finish.
    private var targetOnlyMediaRequests: Set<CBv2RequestID> = []
    /// Qwen acceptance is request-owned; raw nonchained wall cost is shared
    /// only within a compatible decode-row bucket.
    private var requestAcceptance: [CBv2RequestID: CBv2MTPRequestAcceptanceState] = [:]
    /// Per-request zero-sync fast-adapting Beta-EWMA state (`usesFastAdaptiveDepth`).
    private var fastAdaptiveStates: [CBv2RequestID: CBv2MTPFastAdaptiveRequestState] = [:]
    private var rawCostEstimators: [Int: CBv2MTPRawCostEstimator] = [:]

    /// Opt-in only: `DARKBLOOM_CBV2_MTP_COLD_REFRESH=1` turns the cold-outlier
    /// refresh on (`CBv2MTPRawCostEstimator.refreshesColdOutliers`); unset or
    /// `0/false/no/off` keeps the parent estimate unchanged. On a cold Metal
    /// pipeline cache a window width's first rounds compile kernels
    /// (Qwen 3.6 35B on an M5 Ultra: depth-1 rounds at 35-90 ms against a warm
    /// 11.6 ms), the policy parked at depth zero, and its chained plain steps
    /// never measured a round again (7 drafts in 512 tokens). Read once;
    /// tokens are unaffected.
    static let envColdRefresh: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_COLD_REFRESH"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }()
    /// Tests may set it before the driver measures its first step.
    var coldRefreshEnabled = CBv2MTPRoundDriver.envColdRefresh
    /// `DARKBLOOM_CBV2_MTP_VERIFY_WIDTH_PLANNER=1/true/yes/on` turns the
    /// verify-width depth planner on. Off by default; any other value keeps
    /// the parent marginal policy path byte for byte. Read once.
    static let envVerifyWidthPlanner: Bool = verifyWidthPlannerSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_VERIFY_WIDTH_PLANNER"])
    static func verifyWidthPlannerSwitch(_ raw: String?) -> Bool {
        guard let raw else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }
    private var requestsVerifyWidthPlanner = CBv2MTPRoundDriver.envVerifyWidthPlanner
    var verifyWidthPlannerEnabled: Bool { requestsVerifyWidthPlanner && usesMarginalPolicy }
    private var verifyWidthController: CBv2MTPVerifyWidthController?

    /// Test hook: resets the planner ledger when the switch changes.
    var verifyWidthPlannerForTesting: Bool {
        get { verifyWidthPlannerEnabled }
        set {
            requestsVerifyWidthPlanner = newValue
            verifyWidthController = nil
        }
    }
    var verifyWidthControllerForTesting: CBv2MTPVerifyWidthController? {
        verifyWidthController
    }
    func verifyWidthSamplesForTesting(verifyWidth: Int) -> Int {
        verifyWidthController?.sampleCount(verifyWidth: verifyWidth) ?? 0
    }

    private func activeVerifyWidthController() -> CBv2MTPVerifyWidthController? {
        guard verifyWidthPlannerEnabled else { return nil }
        if let existing = verifyWidthController { return existing }
        let controller = CBv2MTPVerifyWidthController()
        verifyWidthController = controller
        return controller
    }

    /// True only for `1`, `true`, `yes` or `on` after trimming and
    /// lowercasing; unset or any other value is off. Shared by the two
    /// default-off switches below.
    static func envFlag(_ key: String, environment: [String: String]) -> Bool {
        guard
            let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }

    /// `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1/true/yes/on`: submit every draft
    /// step of a stateless drafter as soon as its graph is built, not only
    /// step zero, so the GPU drafts step k while the host builds step k + 1
    /// and the target verification window. Only stateless drafters that
    /// already opt into `supportsEarlyDraftSubmission` are eligible; stateful
    /// drafters keep their own `submitsEveryDraftStepEarly`. The draft graphs
    /// and emitted tokens are unchanged; only submission timing changes. Off
    /// by default; read once.
    static let envEarlyDraftSteps = envFlag(
        "DARKBLOOM_CBV2_MTP_EARLY_DRAFTS", environment: ProcessInfo.processInfo.environment)
    /// Tests may set it before executing MTP rounds.
    var earlyDraftStepsEnabled = CBv2MTPRoundDriver.envEarlyDraftSteps

    /// Whether a stateless drafter's draft step at `draftIndex` is submitted
    /// early. Step zero follows the drafter's opt-in (the parent path);
    /// deeper steps only with `earlyDraftStepsEnabled`.
    func submitsStatelessDraftStepEarly(
        _ draftIndex: Int, supportsEarlyDraftSubmission: Bool
    ) -> Bool {
        supportsEarlyDraftSubmission && (draftIndex == 0 || earlyDraftStepsEnabled)
    }

    /// `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1/true/yes/on`: key depth
    /// controller costs, conditional acceptance, committed baselines and
    /// marginal raw cost estimates by the exact planned decode rows instead
    /// of the power-of-two bucket. Adaptive/marginal plans count every
    /// planned decode row, including non-drafting neighbor rows; fixed-depth
    /// plans bypass learned state and widths above a fixed depth table still
    /// take its last entry. Three- and four-row plans share a bucket by
    /// default; the opt-in keeps each verify width's cost curve separate.
    /// Every depth still verifies target-authoritatively, so emitted tokens
    /// are unchanged; off keeps bucket keying. Read once.
    static let envExactWidthLearning = envFlag(
        "DARKBLOOM_CBV2_MTP_WIDTH_LEARNING", environment: ProcessInfo.processInfo.environment)

    /// Opt-in only: `DARKBLOOM_CBV2_MTP_ACCOUNTING=1/true/yes/on` counts
    /// non-MTP plain-loop emissions (prefill first tokens, seed steps and
    /// adaptive depth-zero ordinary-decode steps) into
    /// `CBv2MTPMetrics.plainEmittedTokens` so provider `/metrics` can certify
    /// `emittedTokens + plainEmittedTokens == completion_tokens`. Unset or
    /// `0/false/no/off`: no extra counting (previous behavior). Read once.
    static let envEmittedAccounting: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_ACCOUNTING"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }()
    /// The engine's own setting, else the process switch.
    let emittedAccountingEnabled: Bool

    /// `DARKBLOOM_CBV2_MTP_COST_TRACE=1/true/yes/on` writes one stderr line per
    /// isolated raw cost sample (diagnostics). Read once.
    static let envCostTrace: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_COST_TRACE"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()

    private static func traceCost(
        bucket: Int, depth: Int, reason: String, sampleNanos: Double, steady: Bool,
        outlier: Bool, before: Double?, after: Double?
    ) {
        func ms(_ nanos: Double?) -> String {
            guard let nanos else { return "-" }
            return String(format: "%.2f", nanos / 1e6)
        }
        var line = "CBV2_MTP_COST bucket=\(bucket) depth=\(depth) reason=\(reason)"
        line += " sample_ms=\(ms(sampleNanos)) steady=\(steady) outlier=\(outlier)"
        line += " estimate_ms=\(ms(before))->\(ms(after))\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    private func newRawCostEstimator() -> CBv2MTPRawCostEstimator {
        CBv2MTPRawCostEstimator(
            refreshesColdEstimates: drafter.refreshesColdCostEstimates,
            refreshesColdOutliers: coldRefreshEnabled)
    }

    /// Plan-scoped: rows the planner offered a 1+k round this plan.
    private(set) var roundMarks: [CBv2RequestID: Int] = [:]
    /// Plan-scoped cached prompt-lookup proposal chosen at planning time (when `EXTEND_K` is active).
    private var plannedLookup:
        (id: CBv2RequestID, tokensCount: Int, carryToken: Int, minK: Int, proposal: [Int]?)?
    /// Plan-scoped: eligible rows without a valid carry — their decode step
    /// this plan is a SEED step (eager forwardWithHidden, hidden captured).
    private(set) var seedMarks: Set<CBv2RequestID> = []
    /// Step-global seed fallback without destroying persistent request
    /// history. Used when one rectangular row lacks a carry.
    private(set) var forceSeedPlan = false

    /// One selection for the whole scheduler plan. Every speculating row in
    /// that plan uses this depth, so target verification stays rectangular.
    private(set) var controllerDecision = CBv2MTPDepthDecision(
        depth: 0, decodeRowBucket: 0, reason: "inactive", isExploration: false)
    private(set) var planDecision = CBv2MTPDepthDecision(
        depth: 0, decodeRowBucket: 0, reason: "inactive", isExploration: false)
    /// The last plan's depth, counted into `metrics.plannedDepthSteps` when
    /// the next plan begins: only then can no clamp change it.
    private var uncommittedPlanDepth: Int?
    private(set) var controllerMeasurementEligible = false

    private let metricsLock = NSLock()
    private var metrics = CBv2MTPMetrics()

    private var pendingSeedCosts = CBv2MTPSeedCostLedger()
    /// Install on the engine queue before submitting requests. Called only
    /// after the real carry assignment; never performs an evaluation itself.
    var carryStoredObserverForTesting: ((CBv2MTPCarryObservationForTesting) -> Void)?
    /// Numeric-test-only, never lifecycle/residency/timing evidence. A test may
    /// retain at most one genuine seed carry view and compare it AFTER engine
    /// drain. The callback must not eval/read back/copy arrays or mutate state.
    /// Nil in ordinary tests and production; no parameter/eligibility override.
    var carryHiddenObserverForTesting: ((CBv2RequestID, MLXArray) -> Void)?

    /// `DARKBLOOM_CBV2_MTP_DEPTH0_CHAINED=0/false/no/off` turns depth-zero
    /// chaining off (seed steps, as before) for every drafter. Read once.
    static let envDepthZeroChaining: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_DEPTH0_CHAINED"]
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }()
    /// A plan whose final depth is zero (not an exploration probe) runs as
    /// ordinary chainable decode when the drafter takes ordinary-decode
    /// history (`planRunsAsOrdinaryDecode`); off, such a plan seeds every
    /// row. Either way target logits and tokens are the same; only which
    /// path computes the decode step changes. On only for a drafter that opts
    /// in (`CBv2MTPRequestStatefulDrafter.supportsDepthZeroChaining`) and
    /// while the process switch allows it. Tests may set it on the engine
    /// queue before submitting requests.
    var depthZeroChaining: Bool
    /// Test-only plan depth cap from each decode row's committed-or-in-flight
    /// token count (`generatedTokenCount + pendingSamples`, equal on the
    /// chained and general paths), applied after every other clamp. Nil in
    /// production.
    var planDepthLimitForTesting: ((_ committedTokens: [Int]) -> Int?)?
    /// Test-only replacement for the drafter's cohort cap
    /// (`.some(nil)`: no cap). Nil in production.
    var cohortMaximumDraftRowsForTesting: Int??
    /// Test-only replacement for the drafter's
    /// `constrainedRowsDraftOnlyAlone`. Nil in production.
    var constrainedRowsDraftOnlyAloneForTesting: Bool?
    /// Test-only: overrides
    /// `CBv2MTPNaturalGrammarSource.verifiesGrammarNaturally`. Nil in production.
    var naturalGrammarForTesting: Bool?
    /// Test-only: overrides `CBv2MTPStepGrammarSource.masksGrammarInStep`.
    /// Nil in production.
    var stepGrammarForTesting: Bool?
    /// Test-only replacement for the drafter's
    /// `constrainedRowsMaximumDraftRows`. Nil in production.
    var constrainedRowsMaximumDraftRowsForTesting: Int?

    private init(
        config: CBv2MTPConfig, drafter: any CBv2MTPDrafter,
        model: any CBv2MTPSteppableModel, captureLayers: CBv2MTPCaptureLayers?,
        supportsOrdinaryDecodeChaining: Bool, exactWidthDepthLearning: Bool
    ) {
        var config = config.requiring(drafter.requiredVerificationMode)
        if let maximum = drafter.maximumDraftTokens {
            config.maxDraftTokens = min(config.maxDraftTokens, max(0, maximum))
            config.fixedDraftTokens = config.fixedDraftTokens.map {
                min($0, config.maxDraftTokens)
            }
        }
        if let maximum = drafter.maximumSpeculativeBatch {
            config.maxSpeculativeBatch = min(config.maxSpeculativeBatch, max(1, maximum))
        }
        let requestStatefulRecurrent =
            drafter is any CBv2MTPRequestStatefulDrafter
            && (model as? any CBv2RecurrentMTPSteppableModel)?.recurrentStateSpec != nil
        if requestStatefulRecurrent {
            config.maxDraftTokens = min(
                config.maxDraftTokens, CBv2MTPMarginalDepthPolicy.maximumDepth)
            config.fixedDraftTokens = config.fixedDraftTokens.map {
                min($0, config.maxDraftTokens)
            }
        }
        if requestStatefulRecurrent {
            // Production recurrent verification requires the captured-window
            // seam. If it is absent, clamp to target-only before any assistant
            // state or draft graph exists; never turn a planned positive-depth
            // Qwen round into multiple serial target forwards.
            let capturedWindow =
                (model as? any CBv2RecurrentMTPSteppableModel)?
                .supportsCapturedVerifyWindow ?? false
            if config.verificationMode != .serialTarget && !capturedWindow {
                config.maxDraftTokens = 0
                config.fixedDraftTokens = config.fixedDraftTokens.map { _ in 0 }
                config.maxAutomaticRectangularTokens = 0
            }
            if config.verificationMode == .serialTarget {
                // The serial column loop is additionally the proven B=1
                // shape: one request-local assistant proposal and one
                // recurrent target transaction per column.
                config.maxSpeculativeBatch = 1
            }
        }
        if let fixed = (drafter as? any CBv2MTPRequestStatefulDrafter)?
            .fixedDraftTokensOverride
        {
            config.fixedDraftTokens = min(max(fixed, 0), config.maxDraftTokens)
        }
        self.targetPrefixAcceptance = drafter.supportsTargetPrefixAcceptance
        // Ordinary steps have no committed-observation fence (only MTP steps
        // run `finishStatefulMTPEvaluation`); drafters needing one keep MTP steps.
        let stateful = drafter as? any CBv2MTPRequestStatefulDrafter
        self.supportsOrdinaryDecodeHistory =
            requestStatefulRecurrent && stateful?.supportsOrdinaryDecodeHistory == true
            && stateful?.requiresCommittedObservationFence == false
        self.mediaHistoryStartsAtAnswer =
            requestStatefulRecurrent && stateful?.mediaHistoryStartsAtAnswer == true
            && config.acceptance == .exact
        self.mediaRowsDraftOnlyAlone =
            mediaHistoryStartsAtAnswer && stateful?.mediaRowsDraftOnlyAlone == true
        self.recordsExecutedDraftDepth = stateful?.recordsExecutedDraftDepth == true
        self.depthZeroChaining =
            Self.envDepthZeroChaining && stateful?.supportsDepthZeroChaining == true
        self.config = config
        self.emittedAccountingEnabled = config.countsPlainEmissions ?? Self.envEmittedAccounting
        self.drafter = drafter
        self.model = model
        self.captureLayers = captureLayers
        let requestScopedFallback = Self.requestScopedMediaFallback(model: model, drafter: drafter)
        self.supportsRequestScopedMediaFallback = requestScopedFallback
        self.ineligibleRowsDecodeBesideSpeculation =
            requestScopedFallback
            && (model as? any CBv2RecurrentMTPSteppableModel)?.recurrentStateSpec != nil
        self.depthController = CBv2MTPDepthController(
            maxDepth: self.config.maxDraftTokens, fixedDepth: self.config.fixedDraftTokens,
            fixedDepthByDecodeRows: self.config.fixedDraftTokensByDecodeRows,
            maxDepthByDecodeRows: Self.maximumDepthByDecodeRows(
                drafter: drafter, rows: self.config.maxSpeculativeBatch),
            useCommittedDecodeBaseline: supportsOrdinaryDecodeChaining
                && drafter.supportsTargetPrefixAcceptance
                && !(drafter is any CBv2MTPRequestStatefulDrafter),
            exactWidthKeys: exactWidthDepthLearning
                && !(Self.envVerifyWidthPlanner && stateful != nil
                    && config.maxDraftTokens > 0 && config.fixedDraftTokens == nil),
            recordsExecutedDraftDepth: self.recordsExecutedDraftDepth,
            requestProbeDepth: self.config.requestProbeDepth,
            probesLoneRowOnly: self.config.probedDraftTokensByDecodeRows != nil,
            loneRoundCosts: drafter.loneRoundCosts,
            loneRoundCostFactors: drafter.loneRoundCostFactors)
        self.metrics.verificationMode = self.config.verificationMode
        self.metrics.acceptance = self.config.acceptance
        self.metrics.countsPlainEmissions = emittedAccountingEnabled
        self.metrics.maxAutomaticRectangularTokens = self.config.maxAutomaticRectangularTokens
    }

    /// Build the driver, or nil when MTP cannot activate: config off (or the
    /// `DARKBLOOM_CBV2_MTP` kill switch), no drafter, or a model that cannot
    /// drive rounds. nil ⇒ the engine is byte-identical to MTP-less builds.
    static func build(
        model: CBv2SteppableModel, drafter: (any CBv2MTPDrafter)?,
        config: CBv2MTPConfig,
        supportsRectangularCacheBank: Bool = true,
        supportsOrdinaryDecodeChaining: Bool = true,
        exactWidthDepthLearning: Bool? = nil
    ) -> CBv2MTPRoundDriver? {
        guard config.effectiveEnabled, let drafter else { return nil }
        guard !drafter.requiresExactAcceptance || config.acceptance == .exact else { return nil }
        guard let mtpModel = model as? (any CBv2MTPSteppableModel) else { return nil }
        let stateful = drafter is any CBv2MTPRequestStatefulDrafter
        let recurrentTarget = model as? any CBv2RecurrentMTPSteppableModel
        let recurrent = recurrentTarget?.recurrentStateSpec != nil
        let captureLayers = mtpModel.mtpCaptureLayers
        guard
            (stateful && mtpModel.supportsRequestStatefulMTP
                && (recurrentTarget == nil || recurrent))
                || (!stateful && !recurrent && captureLayers != nil)
        else { return nil }
        guard let modelTarget = mtpModel.mtpTargetIdentity,
            let drafterTarget = drafter.mtpTargetIdentity,
            modelTarget == drafterTarget
        else { return nil }
        var config = config
        let effectiveVerification =
            drafter.requiredVerificationMode
            ?? config.verificationMode
        if stateful, effectiveVerification != .serialTarget,
            !supportsRectangularCacheBank
        {
            config.maxDraftTokens = 0
            config.fixedDraftTokens = config.fixedDraftTokens.map { _ in 0 }
            config.maxAutomaticRectangularTokens = 0
        }
        let driver = CBv2MTPRoundDriver(
            config: config, drafter: drafter, model: mtpModel, captureLayers: captureLayers,
            supportsOrdinaryDecodeChaining: supportsOrdinaryDecodeChaining,
            exactWidthDepthLearning: exactWidthDepthLearning ?? Self.envExactWidthLearning)
        if driver.usesMarginalPolicy {
            guard mtpModel is any CBv2MTPPolicyTopTwoProviding else { return nil }
            if let availability =
                mtpModel as? any CBv2MTPPolicyTopTwoCapabilityProviding,
                !availability.cbv2MTPPolicyTopTwoAvailable
            {
                return nil
            }
        }
        return driver
    }

    // MARK: Plan-scoped marks

    /// Reset speculation marks. Called immediately before every
    /// `scheduler.plan()` so marks can never leak across plans (a rolled-
    /// back plan's marks must not classify the next plan's rows).
    func beginPlan(
        plannedDecodeRows: Int, canSpeculate: Bool,
        rowIDs: [CBv2RequestID]? = nil, plainStepRounds: Bool = false, draws: Bool = false
    ) {
        if let rowIDs { depthController.beginFixedGateRows(rowIDs) }
        commitPlannedDepth()
        if let rowIDs, depthController.usesCommittedDecodeBaseline {
            let changedCohort =
                Set(rowIDs) != Set(goodputPlanRows)
                || (!rowIDs.isEmpty && plainStepRounds != depthController.learnsPlainStepRounds)
            if changedCohort {
                workloadGeneration &+= 1
                committedDecodeClock = CBv2MTPCommittedDecodeClock()
                pendingSeedCosts.removeAll()
            }
            if !canSpeculate || changedCohort {
                committedGoodputClock.reset()
                depthController.cancelCommittedWindow(
                    decodeRowBucket: depthController.rowKey(goodputPlanRows.count))
            }
            goodputPlanRows = rowIDs
            workloadInvalidated = false
            depthController.beginWorkload(
                rowIDs: rowIDs, plainStepRounds: plainStepRounds, draws: draws)
        }
        if !roundMarks.isEmpty { roundMarks = [:] }
        if !seedMarks.isEmpty { seedMarks = [] }
        plannedLookup = nil
        forceSeedPlan = false
        controllerMeasurementEligible = canSpeculate
        controllerDecision =
            widthOffer(rows: plannedDecodeRows, eligible: canSpeculate)
            ?? depthController.select(
                plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate,
                depthCeiling: maximumAutomaticDepth(plannedDecodeRows: plannedDecodeRows))
        planDecision = offeredPlanDecision(
            controllerDecision, plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate)
        if let draft = prelaunchedDraft,
            !canSpeculate || planDecision.depth == 0 || planDecision.depth < draft.k
                || (rowIDs != nil && draft.rowIDs != rowIDs)
        {
            discardPrelaunchedDraft()
        }
        guard plannedDecodeRows > 0 else { return }
        uncommittedPlanDepth = planDecision.depth
        metricsLock.lock()
        metrics.selectedDepth = planDecision.depth
        metrics.decodeRowBucket = planDecision.decodeRowBucket
        metrics.depthSelections[planDecision.depth, default: 0] += 1
        metrics.controllerFallbacks[planDecision.reason, default: 0] += 1
        refreshControllerMetricsLocked()
        metricsLock.unlock()
    }

    /// #673 owns exploration and pricing. Use only the immutable row caps
    /// from the ordinary controller, including for chained previews.
    private func widthOffer(rows: Int, eligible: Bool) -> CBv2MTPDepthDecision? {
        guard verifyWidthPlannerEnabled else { return nil }
        // The cost ledger needs one isolated plain sample before it can
        // price the first draft. A chained B1 step cannot supply that sample.
        if eligible, rows > 0, verifyWidthController?.measuredWidths.isEmpty != false {
            return .init(
                depth: 0, decodeRowBucket: depthController.rowKey(rows),
                reason: "verify_width_baseline", isExploration: true)
        }
        // Keep the owner-wide round bound that reservations assume.
        let cap = min(
            depthController.depthCap(plannedDecodeRows: rows) ?? config.maxDraftTokens,
            maximumAutomaticDepth(plannedDecodeRows: rows))
        return .init(
            depth: eligible && rows > 0 ? min(config.maxDraftTokens, cap) : 0,
            decodeRowBucket: depthController.rowKey(rows), reason: "verify_width",
            isExploration: false)
    }

    /// A round the acceptance gate narrowed goes back to the fixed depth when
    /// its drafts will be copied from the request's own tokens: those are
    /// accepted far more often than the head's drafts the gate learned from,
    /// and cost no draft step. Drafts only; changes nothing but the depth.
    private func keepingCopyDepth(_ decision: CBv2MTPDepthDecision) -> CBv2MTPDepthDecision {
        guard decision.reason == "fixed_acceptance_gate", let fixed = config.fixedDraftTokens,
            assistantStates.count == 1, let (id, state) = assistantStates.first,
            let carry = carries[id],
            let stateful = drafter as? any CBv2MTPRequestStatefulDrafter
        else { return decision }
        // A copy may undo the one-row acceptance gate only up to the original caps.
        let limit = min(
            fixed, depthController.fixedDepthByDecodeRows?.first ?? fixed,
            depthController.depthCap(plannedDecodeRows: 1) ?? fixed)
        stateful.observeCommittedHostTokens(
            [carry.token][...], startingAt: carry.kvOffset, requestState: state)
        guard stateful.copiedDraftCount(requestState: state, limit: limit) > 0 else {
            return decision
        }
        return CBv2MTPDepthDecision(
            depth: limit, decodeRowBucket: decision.decodeRowBucket,
            reason: "fixed_context_copy", isExploration: false)
    }

    /// The plan decision before the engine's per-row clamps: the marginal
    /// policy's offer (or the controller's own choice) under the automatic
    /// rectangular cap and serial/suppression limits.
    private func offeredPlanDecision(
        _ controller: CBv2MTPDepthDecision, plannedDecodeRows: Int, canSpeculate: Bool
    ) -> CBv2MTPDepthDecision {
        if verifyWidthPlannerEnabled {
            return adaptiveSerialLimitedDecision(
                verificationLimitedDecision(controller, plannedDecodeRows: plannedDecodeRows))
        }
        let controller = keepingCopyDepth(controller)
        let widthCap =
            recordsExecutedDraftDepth
            ? depthController.depthCap(plannedDecodeRows: plannedDecodeRows) : nil
        let offered =
            usesMarginalPolicy && canSpeculate && !controller.isExploration
            ? CBv2MTPDepthDecision(
                depth: min(config.maxDraftTokens, widthCap ?? config.maxDraftTokens),
                decodeRowBucket: controller.decodeRowBucket,
                reason: "marginal_offer",
                isExploration: false)
            : controller
        return adaptiveSerialLimitedDecision(
            verificationLimitedDecision(offered, plannedDecodeRows: plannedDecodeRows))
    }

    /// The decision `beginPlan` would store for the same inputs, without
    /// advancing the controller (stateful drafters only: the committed-decode
    /// workload reset `beginPlan` may apply first is stateless-only).
    func previewPlanDecision(
        plannedDecodeRows: Int, canSpeculate: Bool
    ) -> CBv2MTPDepthDecision {
        offeredPlanDecision(
            widthOffer(rows: plannedDecodeRows, eligible: canSpeculate)
                ?? depthController.preview(
                    plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate),
            plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate)
    }

    /// This plan runs as ordinary decode feeding persistent history: its
    /// final depth is zero and it is not a depth-zero exploration probe
    /// (the controller's isolated warm-up baseline keeps its seed step).
    var planRunsAsOrdinaryDecode: Bool {
        depthZeroChaining && feedsHistoryFromOrdinaryDecode && planDecision.depth == 0
            && !planDecision.isExploration && !forceSeedPlan
    }

    func previewDecision(
        plannedDecodeRows: Int, canSpeculate: Bool
    ) -> CBv2MTPDepthDecision {
        adaptiveSerialLimitedDecision(
            verificationLimitedDecision(
                widthOffer(rows: plannedDecodeRows, eligible: canSpeculate)
                    ?? depthController.preview(
                        plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate,
                        depthCeiling: maximumAutomaticDepth(plannedDecodeRows: plannedDecodeRows)),
                plannedDecodeRows: plannedDecodeRows))
    }

    /// See `CBv2MTPConfig.allowsAdaptiveSerialRounds`.
    var suppressesAdaptiveSerialRounds: Bool {
        !config.allowsAdaptiveSerialRounds && config.verificationMode == .serialTarget
            && config.fixedDraftTokens == nil
    }

    /// Set once by the engine before any request when the configured strategy
    /// cannot run exactly (for example, native MiMo rectangular verification
    /// without its admitted scalar-dense scratch). Every plan, fixed or
    /// adaptive, then stays target-only; persistent history stays live.
    private(set) var speculativeRoundsSuppression: String?

    func suppressSpeculativeRounds(reason: String) {
        speculativeRoundsSuppression = reason
    }

    private func adaptiveSerialLimitedDecision(
        _ decision: CBv2MTPDepthDecision
    ) -> CBv2MTPDepthDecision {
        guard decision.depth > 0 else { return decision }
        if let reason = speculativeRoundsSuppression {
            return CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: decision.decodeRowBucket,
                reason: reason, isExploration: false)
        }
        guard suppressesAdaptiveSerialRounds else { return decision }
        return CBv2MTPDepthDecision(
            depth: 0, decodeRowBucket: decision.decodeRowBucket,
            reason: "adaptive_serial_suppressed", isExploration: false)
    }

    func maximumAutomaticDepth(plannedDecodeRows: Int) -> Int {
        guard plannedDecodeRows > 0 else { return config.maxDraftTokens }
        let most =
            config.probedDraftTokensByDecodeRows.map { table in
                min(config.maxDraftTokens, table[min(plannedDecodeRows, table.count) - 1])
            } ?? config.maxDraftTokens
        guard config.verificationMode == .automatic else { return most }
        let maxWidth = config.maxAutomaticRectangularTokens / plannedDecodeRows
        return min(most, max(0, maxWidth - 1))
    }

    /// The draft tokens the first-token deadline projection charges per
    /// decoding row (before `speculationDepthCeiling`). Request-probe mode
    /// charges one, as the adaptive depth-1 controller does: its depth follows
    /// measured goodput, and admission prices a projected step at the measured
    /// mean step, which already includes the deep rounds that ran. Charging
    /// the cap would price each row at up to `1 + cap` over that mean.
    var projectionDraftTokenUpperBound: Int {
        let configured = max(0, config.fixedDraftTokens ?? config.maxDraftTokens)
        return depthController.requestProbeDepth != nil ? min(1, configured) : configured
    }

    /// Pure ceiling on any plan depth with `decodeRows` decode-ready rows:
    /// zero beyond the batch gate, otherwise the automatic envelope. Deadline
    /// projection mirrors it without touching controller state.
    func speculationDepthCeiling(decodeRows: Int) -> Int {
        guard decodeRows <= config.maxSpeculativeBatch else { return 0 }
        let automatic = maximumAutomaticDepth(plannedDecodeRows: decodeRows)
        guard let cap = depthController.depthCap(plannedDecodeRows: decodeRows) else {
            return automatic
        }
        return min(automatic, cap)
    }

    /// The drafter's width caps for plans of 1 ... `rows` decode rows
    /// (`CBv2MTPRequestStatefulDrafter.cohortMaximumDraftDepth(decodeRows:)`;
    /// an uncapped width takes the tested maximum); nil when no width is
    /// capped, as for every drafter that keeps the default.
    static func maximumDepthByDecodeRows(drafter: any CBv2MTPDrafter, rows: Int) -> [Int]? {
        guard let stateful = drafter as? any CBv2MTPRequestStatefulDrafter, rows > 0 else {
            return nil
        }
        let caps = (1 ... rows).map { stateful.cohortMaximumDraftDepth(decodeRows: $0) }
        guard caps.contains(where: { $0 != nil }) else { return nil }
        return caps.map { $0 ?? CBv2MTPConfig.testedMaxDraftTokens }
    }

    /// Test-only replacement for the drafter's width caps (see
    /// `maximumDepthByDecodeRows`; nil: no cap). Production reads the
    /// drafter once, when the driver is built.
    var maximumDepthByDecodeRowsForTesting: [Int]? {
        get { depthController.maxDepthByDecodeRows }
        set { depthController.setMaxDepthByDecodeRows(newValue) }
    }

    private func verificationLimitedDecision(
        _ decision: CBv2MTPDepthDecision, plannedDecodeRows: Int
    ) -> CBv2MTPDepthDecision {
        let limit = maximumAutomaticDepth(plannedDecodeRows: plannedDecodeRows)
        guard decision.depth > limit else { return decision }
        return CBv2MTPDepthDecision(
            depth: limit, decodeRowBucket: decision.decodeRowBucket,
            reason: "automatic_rectangular_limit", isExploration: false)
    }

    func requiresNonChainedDepthZeroProbe(_ decision: CBv2MTPDepthDecision) -> Bool {
        if verifyWidthPlannerEnabled { return decision.reason == "verify_width_baseline" }
        return depthController.requiresNonChainedDepthZeroProbe(decision)
    }

    var planDepth: Int { planDecision.depth }
    var planDecodeRowBucket: Int { planDecision.decodeRowBucket }

    /// A plan boundary can discover that one otherwise eligible row cannot
    /// complete the selected full round (typically a max-token tail). Mixing
    /// that row's L=1 target decode with neighbors' L=1+k verify changes the
    /// target batch shape. Clamp the whole plan to depth zero so target-only
    /// and MTP execute the same rectangular tail batch.
    func clampPlanDepth(to requestedDepth: Int, reason: String) {
        let newDepth = min(max(requestedDepth, 0), planDecision.depth)
        guard newDepth != planDecision.depth else { return }
        let oldDepth = planDecision.depth
        depthController.cancelCommittedWindow(decodeRowBucket: planDecision.decodeRowBucket)
        planDecision = CBv2MTPDepthDecision(
            depth: newDepth, decodeRowBucket: planDecision.decodeRowBucket,
            reason: reason, isExploration: false)
        if let draft = prelaunchedDraft, newDepth == 0 || newDepth < draft.k {
            discardPrelaunchedDraft()
        }
        if uncommittedPlanDepth != nil { uncommittedPlanDepth = newDepth }
        metricsLock.lock()
        metrics.selectedDepth = newDepth
        if let count = metrics.depthSelections[oldDepth], count > 0 {
            if count == 1 {
                metrics.depthSelections.removeValue(forKey: oldDepth)
            } else {
                metrics.depthSelections[oldDepth] = count - 1
            }
        }
        metrics.depthSelections[newDepth, default: 0] += 1
        metrics.controllerFallbacks[reason, default: 0] += 1
        metricsLock.unlock()
    }

    /// The plan is a step of one request's own with `depth` copied drafts: the
    /// controller's caps hold for drafts of the head. Its choice is left as it is.
    func takeCopyStep(depth: Int) {
        depthController.cancelCommittedWindow(decodeRowBucket: planDecision.decodeRowBucket)
        planDecision = CBv2MTPDepthDecision(
            depth: depth, decodeRowBucket: planDecision.decodeRowBucket,
            reason: "copy_step", isExploration: false)
        if uncommittedPlanDepth != nil { uncommittedPlanDepth = depth }
        controllerMeasurementEligible = false
        recordControllerFallback("copy_step")
    }

    /// Whether the last plan was a step of one request's own.
    var lastPlanWasCopyStep = false

    /// The copied drafts `id` would take in a step of its own, its carry token recorded first
    /// (`copiedDraftDepth`).
    func copyStepDepth(for id: CBv2RequestID, limit: Int) -> Int {
        guard limit > 0, let stateful = drafter as? any CBv2MTPRequestStatefulDrafter,
            let state = assistantStates[id], let carry = carries[id]
        else { return 0 }
        stateful.observeCommittedHostTokens(
            [carry.token][...], startingAt: carry.kvOffset, requestState: state)
        return stateful.planCopyStep(requestState: state, limit: limit)
    }

    func dropCopyStep(for id: CBv2RequestID) {
        guard let stateful = drafter as? any CBv2MTPRequestStatefulDrafter,
            let state = assistantStates[id]
        else { return }
        stateful.dropCopyStep(requestState: state)
    }

    /// Under executed-depth recording, a round whose width gate narrowed it
    /// from the planned depth to `actualDepth` samples the depth it executed:
    /// rewrite its decision (preserving reason and exploration), move the
    /// selection metric, and mark the planned depth unexecutable for this
    /// bucket's exploration. Without the opt-in the planned decision is
    /// returned unchanged.
    func decisionRecordingExecutedDepth(
        planned: CBv2MTPDepthDecision, actualDepth: Int, seedOnly: Bool
    ) -> CBv2MTPDepthDecision {
        guard recordsExecutedDraftDepth, !seedOnly, planned.decodeRowBucket > 0,
            actualDepth >= 0, actualDepth < planned.depth
        else { return planned }
        if !verifyWidthPlannerEnabled {
            depthController.noteNarrowedExecution(
                decodeRowBucket: planned.decodeRowBucket,
                plannedDepth: planned.depth, actualDepth: actualDepth)
        }
        metricsLock.lock()
        if let count = metrics.depthSelections[planned.depth], count > 0 {
            if count == 1 {
                metrics.depthSelections.removeValue(forKey: planned.depth)
            } else {
                metrics.depthSelections[planned.depth] = count - 1
            }
        }
        metrics.depthSelections[actualDepth, default: 0] += 1
        metrics.selectedDepth = actualDepth
        metricsLock.unlock()
        return CBv2MTPDepthDecision(
            depth: actualDepth, decodeRowBucket: planned.decodeRowBucket,
            reason: planned.reason, isExploration: planned.isExploration)
    }

    func markRound(_ id: CBv2RequestID, k: Int) {
        guard !targetOnlyMediaRequests.contains(id) else { return }
        roundMarks[id] = k
    }
    func storePlannedLookup(
        id: CBv2RequestID, tokensCount: Int, carryToken: Int, minK: Int, proposal: [Int]?
    ) {
        plannedLookup = (id, tokensCount, carryToken, minK, proposal)
    }
    func takePlannedLookup(
        id: CBv2RequestID, tokensCount: Int, carryToken: Int, k: Int
    ) -> [Int]?? {
        guard let cached = plannedLookup,
            cached.id == id, cached.tokensCount == tokensCount,
            cached.carryToken == carryToken
        else { return nil }
        if let proposal = cached.proposal {
            guard proposal.count == k else { return nil }
            plannedLookup = nil
            return .some(proposal)
        }
        guard k >= cached.minK else { return nil }
        plannedLookup = nil
        return .some(nil)
    }
    func markSeed(_ id: CBv2RequestID) {
        guard !targetOnlyMediaRequests.contains(id) else { return }
        seedMarks.insert(id)
    }
    func roundMark(for id: CBv2RequestID) -> Int? { roundMarks[id] }
    func isSeedMarked(_ id: CBv2RequestID) -> Bool { seedMarks.contains(id) }

    func forceSynchronizedSeed() {
        if prelaunchedDraft != nil { discardPrelaunchedDraft() }
        forceSeedPlan = true
    }
    /// True when this plan produced any MTP work (round or seed).
    var planHasMTPWork: Bool { !roundMarks.isEmpty || !seedMarks.isEmpty }

    // MARK: Carries

    enum CarryStatus {
        case valid(CBv2MTPCarry)
        /// A carry existed but no longer matches the row (plain step,
        /// preemption, id reuse) — dropped by `validatedCarry`.
        case stale
        case none
    }

    /// Pure check (no mutation) — the chained-path pre-check uses it.
    func hasValidCarry(for rec: CBv2ScheduledRequest) -> Bool {
        guard !targetOnlyMediaRequests.contains(rec.id) else { return false }
        guard let carry = carries[rec.id] else { return false }
        return carryMatches(carry, rec: rec)
    }

    /// Validate and return the row's carry; a stale carry is removed here
    /// (invalidate-on-mismatch — one seed step re-establishes it).
    func validatedCarry(for rec: CBv2ScheduledRequest) -> CarryStatus {
        guard !targetOnlyMediaRequests.contains(rec.id) else { return .none }
        guard let carry = carries[rec.id] else { return .none }
        guard carryMatches(carry, rec: rec) else {
            if prelaunchedDraft?.rowIDs.contains(rec.id) == true { discardPrelaunchedDraft() }
            carries.removeValue(forKey: rec.id)
            return .stale
        }
        return .valid(carry)
    }

    private func carryMatches(_ carry: CBv2MTPCarry, rec: CBv2ScheduledRequest) -> Bool {
        rec.pendingSamples == 0
            && carry.tokensCount == rec.tokens.count
            && carry.token == rec.tokens.last
            && carry.kvOffset == rec.numComputedTokens
    }

    /// Take the row's carry for a launching round (a fresh one is stored at
    /// the round's finalize, or the row seeds again).
    func consumeCarry(for id: CBv2RequestID) -> CBv2MTPCarry? {
        guard !targetOnlyMediaRequests.contains(id) else { return nil }
        return carries.removeValue(forKey: id)
    }

    /// Return a carry taken by `consumeCarry` for a round refused before any
    /// graph was built (`CBv2StepScratchRefusal`). The row's KV, tokens and
    /// assistant history are unchanged, so the carry still describes it; the
    /// next plan's `validatedCarry` drops it if that ever stops holding.
    func restoreConsumedCarry(_ carry: CBv2MTPCarry, for id: CBv2RequestID) {
        guard !targetOnlyMediaRequests.contains(id), carries[id] == nil else { return }
        carries[id] = carry
    }

    func storeCarry(
        id: CBv2RequestID, token: Int, hidden: MLXArray,
        shortlist: MLXArray? = nil, previousTopTwoMargin: Double? = nil,
        needsHistoryTransition: Bool = false,
        tokensCount: Int, kvOffset: Int
    ) {
        guard !targetOnlyMediaRequests.contains(id) else { return }
        if tracksPersistentHistory,
            let stateful = drafter as? any CBv2MTPRequestStatefulDrafter,
            assistantStates[id] == nil
        {
            assistantStates[id] = stateful.makeRequestState()
        }
        carries[id] = CBv2MTPCarry(
            token: token, hidden: hidden, shortlist: shortlist,
            previousTopTwoMargin: previousTopTwoMargin,
            needsHistoryTransition: needsHistoryTransition,
            tokensCount: tokensCount, kvOffset: kvOffset)
        if let observer = carryStoredObserverForTesting {
            observer(
                .init(
                    id: id, token: token, previousTopTwoMargin: previousTopTwoMargin,
                    tokensCount: tokensCount, kvOffset: kvOffset, hiddenShape: hidden.shape))
        }
        carryHiddenObserverForTesting?(id, hidden)
    }

    var tracksPersistentHistory: Bool {
        config.maxDraftTokens > 0
            && usesRequestStatefulDrafter && config.fixedDraftTokens != 0
    }

    /// The drafter declared its request state advisory
    /// (`CBv2MTPAdvisoryHistoryDrafter`) and acceptance is exact, so no
    /// emitted token depends on that state.
    var historyIsAdvisory: Bool {
        config.acceptance == .exact
            && (drafter as? any CBv2MTPAdvisoryHistoryDrafter)?.requestStateIsAdvisory == true
    }

    /// Persistent assistant history that a prefix checkpoint must carry for
    /// the request that adopts it. Advisory history never has to.
    var checkpointsRequireAssistantHistory: Bool {
        tracksPersistentHistory && !historyIsAdvisory
    }

    /// Rows that cannot speculate may run ordinary chainable decode; the
    /// engine feeds their trusted hidden rows to history at finalize.
    var feedsHistoryFromOrdinaryDecode: Bool {
        config.ordinaryDecodeHistory && tracksPersistentHistory && supportsOrdinaryDecodeHistory
    }

    /// The final prompt row seeds the first carry (no seed step).
    var seedsCarryFromPrefill: Bool {
        config.prefillCarry && tracksPersistentHistory && supportsOrdinaryDecodeHistory
    }

    /// Whether the current plan's decode rows passed the batch and
    /// eligibility gates (controller depth may still be zero).
    var planCanSpeculate: Bool { controllerMeasurementEligible }

    /// Drop a carry made stale by an in-flight successor, or whose history
    /// transition was just observed, without touching assistant history.
    func dropCarry(_ id: CBv2RequestID) {
        carries.removeValue(forKey: id)
    }

    /// A request-stateful drafter over an attention target that adopts
    /// `CBv2MTPRequestScopedMediaFallback`, or over a recurrent target whose
    /// adapter reports `CBv2RecurrentMTPRequestScopedMediaFallback`. A recurrent
    /// target never qualifies through the attention-only protocol.
    static func requestScopedMediaFallback(
        model: any CBv2MTPSteppableModel, drafter: any CBv2MTPDrafter
    ) -> Bool {
        guard drafter is any CBv2MTPRequestStatefulDrafter else { return false }
        guard (model as? any CBv2RecurrentMTPSteppableModel)?.recurrentStateSpec != nil else {
            return model is any CBv2MTPRequestScopedMediaFallback
        }
        return (model as? any CBv2RecurrentMTPRequestScopedMediaFallbackProviding)?
            .supportsRecurrentRequestScopedMediaFallback == true
    }
    func requiresTargetOnlyMedia(_ request: CBv2Request) -> Bool {
        supportsRequestScopedMediaFallback && request.multimodal?.spans.isEmpty == false
    }
    func registerTargetOnlyMedia(_ request: CBv2Request) {
        guard requiresTargetOnlyMedia(request) else { return }
        if targetOnlyMediaRequests.insert(request.id).inserted {
            precondition(
                assistantStates[request.id] == nil && carries[request.id] == nil,
                "immutable media request acquired unobserved assistant history")
        }
    }
    func isTargetOnlyMediaForTesting(_ id: CBv2RequestID) -> Bool {
        targetOnlyMediaRequests.contains(id)
    }

    func takeOrMakeAssistantState(
        for id: CBv2RequestID, maximumSequenceLength: Int,
        historicalPrefixPromptTokens: [Int]? = nil
    ) throws -> (any CBv2MTPRequestState)? {
        guard !targetOnlyMediaRequests.contains(id), tracksPersistentHistory,
            let stateful = drafter as? any CBv2MTPRequestStatefulDrafter
        else { return nil }
        let existing = assistantStates.removeValue(forKey: id)
        let state = existing ?? stateful.makeRequestState()
        do {
            try configureAssistantState(state, id: id, maximumSequenceLength: maximumSequenceLength)
            if existing == nil, let historicalPrefixPromptTokens {
                guard let historical = drafter as? any CBv2HistoricalMTPPrefixCheckpointCoding
                else {
                    throw CBv2CompleteCheckpointError.incompatibleCheckpoint
                }
                try historical.installPrefixCaptureContext(
                    requestState: state, promptTokens: historicalPrefixPromptTokens)
            }
        } catch {
            // Configuration detached an existing owner from the map. Put it
            // back before propagating so the fenced cohort retirement path
            // remains the single authority that releases request state.
            assistantStates[id] = state
            throw error
        }
        return state
    }

    func configureAssistantState(
        _ state: any CBv2MTPRequestState, id: CBv2RequestID,
        maximumSequenceLength: Int
    ) throws {
        guard let stateful = drafter as? any CBv2MTPRequestStatefulDrafter else { return }
        if let admitted = stateful as? any CBv2AdmittedMTPRequestStatefulDrafter {
            guard let issuer = admittedMTPBindingIssuer else {
                throw CBv2MTPBindingError.missingAdmission
            }
            try admitted.configureRequestState(
                state,
                admission: issuer.context(id: id, maximumInputs: maximumSequenceLength))
        } else {
            try stateful.configureRequestState(state, maximumSequenceLength: maximumSequenceLength)
        }
    }

    var usesMarginalPolicy: Bool {
        config.maxDraftTokens > 0
            && usesRequestStatefulDrafter && config.fixedDraftTokens == nil
    }

    /// Single-row DSpark burst depth streak (`DARKBLOOM_INKLING2_BURST_STREAK`,
    /// default `-1` = OFF for SDK safety). Setting `0` holds learned proposals
    /// at 2; a positive threshold `N` (e.g. `3`) promotes depth 2 -> 3 after
    /// `N` consecutive accepted rounds.
    private static let burstThreshold: Int =
        CBv2MTPEnv.int("DARKBLOOM_INKLING2_BURST_STREAK") ?? -1

    var usesBurstDepth: Bool {
        Self.burstThreshold >= 0 && CBv2MTPFastAdaptiveConfig.envAdaptiveDepth == nil
            && config.fixedDraftTokens == 3 && config.maxDraftTokens == 3
            && config.maxSpeculativeBatch == 1 && config.acceptance == .exact
            && config.verificationMode == .rectangularExact
            && usesRequestStatefulDrafter && drafter is any CBv2MTPExternalDraftBypassing
            && EngineLoopV2.mtpLookupExtendK <= 3
    }

    private static func burstDepth(_ run: Int) -> Int {
        burstThreshold > 0 && run >= burstThreshold ? 3 : 2
    }

    func nextBurstDepth(for id: CBv2RequestID) -> Int {
        Self.burstDepth(fastAdaptiveStates[id]?.burstRun ?? 0)
    }

    var usesFastAdaptiveDepth: Bool {
        if usesBurstDepth { return true }
        return usesRequestStatefulDrafter && !usesMarginalPolicy
            && CBv2MTPFastAdaptiveConfig.effectiveEnabled(
                maxDraftTokens: config.maxDraftTokens, drafter: drafter)
    }

    func fastAdaptiveDepth(
        singleRowID id: CBv2RequestID,
        remainingTokens: Int,
        offeredDepth: Int,
        verificationLimit: Int
    ) -> Int {
        guard usesFastAdaptiveDepth else {
            return min(max(offeredDepth, 0), config.maxDraftTokens)
        }
        if usesBurstDepth {
            let cap = fastAdaptiveStates[id]?.burstPlan ?? 2
            return max(0, min(cap, offeredDepth, verificationLimit, remainingTokens - 1))
        }
        let state = fastAdaptiveStates[id] ?? CBv2MTPFastAdaptiveRequestState()
        return state.selectDepthSingleRow(
            offeredDepth: min(offeredDepth, config.maxDraftTokens),
            remainingTokens: remainingTokens,
            verificationLimit: verificationLimit)
    }

    func fastAdaptiveDepth(
        rows: [(id: CBv2RequestID, remainingTokens: Int)],
        offeredDepth: Int,
        verificationLimit: Int
    ) -> Int {
        guard usesFastAdaptiveDepth else {
            return min(max(offeredDepth, 0), config.maxDraftTokens)
        }
        let cap = min(offeredDepth, config.maxDraftTokens)
        if rows.count == 1 {
            return fastAdaptiveDepth(
                singleRowID: rows[0].id,
                remainingTokens: rows[0].remainingTokens,
                offeredDepth: cap,
                verificationLimit: verificationLimit)
        }
        return CBv2MTPFastAdaptiveRequestState.selectDepth(
            states: rows.map { fastAdaptiveStates[$0.id] ?? CBv2MTPFastAdaptiveRequestState() },
            offeredDepth: cap,
            remainingTokens: rows.map(\.remainingTokens),
            verificationLimit: verificationLimit)
    }

    func observeFastAdaptiveAcceptance(
        id: CBv2RequestID,
        draftedDepth: Int,
        acceptedDepth: Int,
        endedByTruncation: Bool
    ) {
        guard usesFastAdaptiveDepth else { return }
        var state = fastAdaptiveStates[id] ?? CBv2MTPFastAdaptiveRequestState()
        if usesBurstDepth {
            let full = !endedByTruncation && draftedDepth >= 2 && acceptedDepth == draftedDepth
            state.burstPlan = full ? Self.burstDepth(state.burstRun) : 2
            state.burstRun = full ? state.burstRun + 1 : 0
            fastAdaptiveStates[id] = state
            return
        }
        state.observe(
            drafted: draftedDepth,
            accepted: acceptedDepth,
            endedByTruncation: endedByTruncation)
        fastAdaptiveStates[id] = state
    }

    var shouldApplyMarginalPolicyToPlan: Bool {
        usesMarginalPolicy && !planDecision.isExploration
    }
    /// `position` is the absolute target position of the observation's first
    /// hidden row. Only an advisory drafter receives it.
    func observeCommittedTarget(
        id: CBv2RequestID,
        observation: CBv2MTPCommittedTargetObservation,
        startingAt position: Int? = nil,
        detachedState: any CBv2MTPRequestState
    ) {
        precondition(
            !targetOnlyMediaRequests.contains(id),
            "media must never observe trained assistant state")
        guard let stateful = drafter as? any CBv2MTPRequestStatefulDrafter else {
            preconditionFailure("CBv2 MTP committed observation reached a stateless drafter")
        }
        if let position, historyIsAdvisory,
            let advisory = stateful as? any CBv2MTPAdvisoryHistoryDrafter
        {
            advisory.observeCommittedTarget(
                observation, startingAt: position, requestState: detachedState)
        } else {
            stateful.observeCommittedTarget(observation, requestState: detachedState)
        }
    }

    func marginalDepth(
        for id: CBv2RequestID,
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int,
        decodeRowBucket: Int
    ) -> Int {
        guard usesRequestStatefulDrafter, config.fixedDraftTokens == nil else {
            return min(max(offeredDepth, 0), config.maxDraftTokens)
        }
        let acceptance = requestAcceptance[id] ?? CBv2MTPRequestAcceptanceState()
        let cost =
            rawCostEstimators[decodeRowBucket]
            ?? newRawCostEstimator()
        let cappedOffer = min(
            offeredDepth, CBv2MTPMarginalDepthPolicy.maximumDepth)
        if let copied = copiedDraftDepth(
            for: id, limit: min(cappedOffer, min(remainingTokens - 1, verificationLimit)))
        {
            return copied
        }
        if cost.needsSteadyStateProbe(depth: 1) {
            return CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                offeredDepth: cappedOffer,
                remainingTokens: remainingTokens,
                verificationLimit: verificationLimit)
        }
        let selected: Int
        if Self.costCurveDepthSelection(
            configured: config.costCurveDepthSelection, environment: Self.costCurveEnvironment)
        {
            selected = CBv2MTPMarginalDepthPolicy.selectDepthByCost(
                offeredDepth: cappedOffer,
                remainingTokens: remainingTokens,
                verificationLimit: verificationLimit,
                acceptanceProbabilities: acceptance.probabilities,
                previousTargetTopTwoMargin: carries[id]?.previousTopTwoMargin,
                costRatios: cost.costRatios(upTo: cappedOffer))
        } else {
            selected = CBv2MTPMarginalDepthPolicy.selectDepth(
                offeredDepth: cappedOffer,
                remainingTokens: remainingTokens,
                verificationLimit: verificationLimit,
                acceptanceProbabilities: acceptance.probabilities,
                previousTargetTopTwoMargin: carries[id]?.previousTopTwoMargin,
                headStepCostRatio: cost.headStepCostRatio)
        }
        return Self.refreshingStaleCost(
            selected, cost: cost,
            cap: min(cappedOffer, min(remainingTokens - 1, verificationLimit)))
    }

    /// The drafter's context-copy proposal for this row's next round
    /// (`CBv2MTPRequestStatefulDrafter.copiedDraftCount`), with the row's
    /// carry token recorded first so the proposal sees the round's newest
    /// committed token. nil when there is none. Counted as the controller
    /// reason `context_copy`.
    func copiedDraftDepth(for id: CBv2RequestID, limit: Int) -> Int? {
        guard limit > 0, let stateful = drafter as? any CBv2MTPRequestStatefulDrafter,
            let state = assistantStates[id], let carry = carries[id]
        else { return nil }
        stateful.observeCommittedHostTokens(
            [carry.token][...], startingAt: carry.kvOffset, requestState: state)
        let copied = stateful.copiedDraftCount(requestState: state, limit: limit)
        guard copied > 0 else { return nil }
        recordControllerFallback("context_copy")
        return min(copied, limit)
    }

    /// A refreshing estimator's due re-measurement
    /// (`CBv2MTPRawCostEstimator.staleProbeDepth`, else `coldProbeDepth`)
    /// when it is deeper than the policy's choice; otherwise the choice.
    /// Tokens are unaffected.
    static func refreshingStaleCost(
        _ selected: Int, cost: CBv2MTPRawCostEstimator, cap: Int
    ) -> Int {
        if let probe = cost.staleProbeDepth(upTo: cap), probe > selected {
            return probe
        }
        if let probe = cost.coldProbeDepth(upTo: cap), probe > selected {
            return probe
        }
        return selected
    }

    /// `DARKBLOOM_CBV2_MTP_BATCH_DEPTH=0/false/no/off` keeps the minimum of
    /// the rows' own depths for every plan, and keeps a row's acceptance
    /// estimate fixed between its rounds. Read once.
    static let envBatchDepth: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_BATCH_DEPTH"]
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }()
    /// Tests may set it on the engine queue before submitting requests.
    var batchDepthEnabled = CBv2MTPRoundDriver.envBatchDepth

    /// Plans of several drafting rows take one depth for the whole rectangle
    /// from the rows' combined tokens per round cost
    /// (`CBv2MTPMarginalDepthPolicy.selectBatchDepthByCost`). Only for a
    /// drafter whose rows commit their own accepted prefix; a common committed
    /// width keeps the minimum of the rows' own depths. Tokens are unaffected:
    /// every depth verifies exactly.
    var usesBatchDepth: Bool {
        Self.batchDepthApplies(
            enabled: batchDepthEnabled, marginalPolicy: usesMarginalPolicy,
            perRowCommit: drafter.commitsAcceptedPrefixPerRow)
    }

    /// Batch depth and its target-only relaxation need the marginal policy
    /// and a drafter whose rows commit their own accepted prefix.
    static func batchDepthApplies(enabled: Bool, marginalPolicy: Bool, perRowCommit: Bool) -> Bool {
        enabled && marginalPolicy && perRowCommit
    }

    /// The marginal policy's depth for a plan of several drafting `rows`
    /// beside `fixedTokenRows` decode rows that cannot draft.
    func batchMarginalDepth(
        rows: [(id: CBv2RequestID, remainingTokens: Int)],
        fixedTokenRows: Int,
        offeredDepth: Int,
        verificationLimit: Int,
        decodeRowBucket: Int,
        advancesProbe: Bool = true
    ) -> Int {
        guard usesRequestStatefulDrafter, config.fixedDraftTokens == nil else {
            return min(max(offeredDepth, 0), config.maxDraftTokens)
        }
        let cost =
            rawCostEstimators[decodeRowBucket]
            ?? newRawCostEstimator()
        if chainedProbe(decodeRowBucket: decodeRowBucket, cost: cost, advances: advancesProbe) {
            return 0
        }
        let cappedOffer = min(offeredDepth, CBv2MTPMarginalDepthPolicy.maximumDepth)
        if cost.needsSteadyStateProbe(depth: 1) {
            return rows.map {
                CBv2MTPMarginalDepthPolicy.boundedProbeDepth(
                    offeredDepth: cappedOffer, remainingTokens: $0.remainingTokens,
                    verificationLimit: verificationLimit)
            }.min() ?? 0
        }
        let costRatios =
            Self.costCurveDepthSelection(
                configured: config.costCurveDepthSelection, environment: Self.costCurveEnvironment)
            ? cost.costRatios(upTo: cappedOffer)
            : (0 ... max(0, cappedOffer)).map { 1 + Double($0) * cost.headStepCostRatio }
        let shortest = rows.map(\.remainingTokens).min() ?? 0
        let selected = CBv2MTPMarginalDepthPolicy.selectBatchDepthByCost(
            offeredDepth: cappedOffer,
            verificationLimit: verificationLimit,
            rows: rows.map { row in
                CBv2MTPMarginalDepthPolicy.BatchRow(
                    remainingTokens: row.remainingTokens,
                    acceptanceProbabilities: (requestAcceptance[row.id]
                        ?? CBv2MTPRequestAcceptanceState())
                        .probabilities,
                    previousTargetTopTwoMargin: carries[row.id]?.previousTopTwoMargin)
            },
            fixedTokenRows: fixedTokenRows,
            costRatios: costRatios)
        return Self.refreshingStaleCost(
            selected, cost: cost,
            cap: min(cappedOffer, min(shortest - 1, verificationLimit)))
    }

    /// Finalize commits per row for any drafter that commits its own accepted
    /// prefix, regardless of `DARKBLOOM_CBV2_MTP_BATCH_DEPTH`.
    var verifyWidthPlanCommitsPerRow: Bool {
        drafter.commitsAcceptedPrefixPerRow
    }

    /// Plan-level verify-width depth selection for the enabled planner. Only
    /// called from planning when `verifyWidthPlannerEnabled` is true; the
    /// switch-off path in `marginalDepth`/`batchMarginalDepth` is untouched.
    func verifyWidthMarginalDepth(
        rows: [(id: CBv2RequestID, remainingTokens: Int)],
        fixedTokenRows: Int,
        offeredDepth: Int,
        verificationLimit: Int,
        commitsPerRow: Bool? = nil
    ) -> Int {
        guard verifyWidthPlannerEnabled, usesRequestStatefulDrafter,
            config.fixedDraftTokens == nil,
            let controller = activeVerifyWidthController()
        else { return 0 }
        let cappedOffer = min(offeredDepth, CBv2MTPMarginalDepthPolicy.maximumDepth)
        let resolvedCommitsPerRow = commitsPerRow ?? verifyWidthPlanCommitsPerRow
        if rows.count == 1, let row = rows.first,
            let copied = copiedDraftDepth(
                for: row.id,
                limit: min(cappedOffer, min(row.remainingTokens - 1, verificationLimit)))
        {
            return copied
        }
        var multiRowCopiedDepth: Int?
        if rows.count > 1, !resolvedCommitsPerRow {
            for row in rows {
                guard
                    let copied = copiedDraftDepth(
                        for: row.id,
                        limit: min(
                            cappedOffer, min(row.remainingTokens - 1, verificationLimit)))
                else { continue }
                multiRowCopiedDepth = min(multiRowCopiedDepth ?? copied, copied)
            }
        }
        let acceptanceRows = rows.map { row in
            CBv2MTPMarginalDepthPolicy.BatchRow(
                remainingTokens: row.remainingTokens,
                acceptanceProbabilities: (requestAcceptance[row.id]
                    ?? CBv2MTPRequestAcceptanceState()).probabilities,
                previousTargetTopTwoMargin: carries[row.id]?.previousTopTwoMargin)
        }
        let selected = controller.selectDepth(
            offeredDepth: cappedOffer,
            verificationLimit: verificationLimit,
            rows: acceptanceRows,
            fixedTokenRows: fixedTokenRows,
            commitsPerRow: resolvedCommitsPerRow)
        return multiRowCopiedDepth.map { min(selected, $0) } ?? selected
    }

    /// One target-only decode step finalized for a row that can draft: its
    /// acceptance estimate relaxes toward the prior
    /// (`CBv2MTPRequestAcceptanceState.relaxTowardPrior`), so a row whose early
    /// drafts were rejected is offered drafts again later. Same scope as
    /// `usesBatchDepth`.
    func noteTargetOnlyDecodeStep(id: CBv2RequestID) {
        guard usesBatchDepth, var state = requestAcceptance[id] else {
            return
        }
        state.relaxTowardPrior()
        requestAcceptance[id] = state
    }

    func requestAcceptanceForTesting(_ id: CBv2RequestID) -> CBv2MTPRequestAcceptanceState? {
        requestAcceptance[id]
    }

    /// `DARKBLOOM_CBV2_MTP_COST_CURVE`, read once.
    static let costCurveEnvironment =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_COST_CURVE"]

    /// The cost-curve depth choice is on only for a family whose configuration
    /// opts in (`CBv2MTPConfig.costCurveDepthSelection`), unless
    /// `DARKBLOOM_CBV2_MTP_COST_CURVE` is exactly `0`. No value turns it on
    /// for a family that has not opted in.
    static func costCurveDepthSelection(configured: Bool, environment: String?) -> Bool {
        configured && environment != "0"
    }

    func observeRequestAcceptance(
        id: CBv2RequestID,
        draftedDepth: Int,
        acceptedDepth: Int,
        rejectionObserved: Bool,
        endedByTruncation: Bool
    ) {
        guard usesRequestStatefulDrafter, config.fixedDraftTokens == nil else { return }
        var state = requestAcceptance[id] ?? CBv2MTPRequestAcceptanceState()
        state.observe(
            draftedDepth: draftedDepth,
            acceptedDepth: acceptedDepth,
            rejectionObserved: rejectionObserved,
            endedByTruncation: endedByTruncation,
            optimismLimit: drafter.fullAcceptanceOptimismLimit)
        requestAcceptance[id] = state
    }

    func pendingHistoryCarry(for id: CBv2RequestID) -> CBv2MTPCarry? {
        guard !targetOnlyMediaRequests.contains(id) else { return nil }
        guard let carry = carries[id], carry.needsHistoryTransition else { return nil }
        return carry
    }

    func storePrelaunchedDraft(_ draft: CBv2MTPPrelaunchedDraft) {
        if prelaunchedDraft != nil { discardPrelaunchedDraft() }
        prelaunchedDraft = draft
    }

    func takePrelaunchedDraft(
        rowIDs: [CBv2RequestID], seedTokens: [Int32], k: Int,
        detachedStates: [(CBv2RequestID, any CBv2MTPRequestState)] = []
    ) -> CBv2MTPPrelaunchedDraft? {
        guard let draft = prelaunchedDraft else { return nil }
        if draft.k == k && draft.rowIDs == rowIDs && draft.seedTokens == seedTokens {
            prelaunchedDraft = nil
            return draft
        }
        discardPrelaunchedDraft(detachedStates: detachedStates)
        return nil
    }

    func discardPrelaunchedDraft(
        detachedStates: [(CBv2RequestID, any CBv2MTPRequestState)] = []
    ) {
        guard let draft = prelaunchedDraft else { return }
        prelaunchedDraft = nil
        // Drain any async-submitted prelaunch GPU work before rolling back
        // mutable assistant request state so in-flight kernels never race with
        // state mutation or reuse.
        if !draft.evalTargets.isEmpty { eval(draft.evalTargets) }
        guard let stateful = drafter as? any CBv2MTPRequestStatefulDrafter else { return }
        let detachedByID: [CBv2RequestID: any CBv2MTPRequestState] =
            detachedStates.isEmpty ? [:] : Dictionary(uniqueKeysWithValues: detachedStates)
        for id in draft.rowIDs {
            if let state = assistantStates[id] ?? detachedByID[id] {
                (drafter as? any CBv2MTPDeviceOutcomeSpeculating)?.dropSpeculation(
                    requestState: state)
                stateful.discardRound(requestState: state)
            }
        }
    }

    func takeAssistantState(for id: CBv2RequestID) -> (any CBv2MTPRequestState)? {
        assistantStates.removeValue(forKey: id)
    }

    func restoreAssistantState(
        _ state: any CBv2MTPRequestState, for id: CBv2RequestID
    ) {
        precondition(
            !targetOnlyMediaRequests.contains(id), "media must never restore assistant state")
        precondition(assistantStates[id] == nil, "duplicate CBv2 MTP assistant state")
        assistantStates[id] = state
    }

    func canInstallHistoricalAssistant(for id: CBv2RequestID) -> Bool {
        tracksPersistentHistory && !targetOnlyMediaRequests.contains(id)
            && assistantStates[id] == nil && carries[id] == nil
    }

    func releaseDetachedAssistantState(_ state: any CBv2MTPRequestState) {
        (drafter as? any CBv2MTPDeviceOutcomeSpeculating)?.dropSpeculation(requestState: state)
        (drafter as? any CBv2MTPRequestStatefulDrafter)?.releaseRequestState(state)
    }

    func assistantStateCountsForTesting(
        _ id: CBv2RequestID
    ) -> (committed: Int, staged: Int)? {
        assistantStates[id].map { ($0.committedInputCount, $0.stagedInputCount) }
    }

    func materializedAssistantBytes(
        detachedStates: [any CBv2MTPRequestState] = []
    ) -> Int {
        var seen = Set<ObjectIdentifier>()
        var total = 0
        for state in Array(assistantStates.values) + detachedStates {
            guard seen.insert(ObjectIdentifier(state)).inserted else { continue }
            let (next, overflow) = total.addingReportingOverflow(state.materializedBytes)
            total = overflow ? Int.max : next
        }
        return total
    }

    var usesRequestStatefulDrafter: Bool {
        drafter is any CBv2MTPRequestStatefulDrafter
    }

    func hasUnmeasuredAssistantResidency(
        detachedStates: [any CBv2MTPRequestState] = []
    ) -> Bool {
        (Array(assistantStates.values) + detachedStates).contains {
            ($0 as? any CBv2MTPRequestResidencyReporting)?.hasUnmeasuredResidency == true
        }
    }

    private func releaseAssistantState(_ id: CBv2RequestID) {
        guard let state = assistantStates.removeValue(forKey: id),
            let stateful = drafter as? any CBv2MTPRequestStatefulDrafter
        else { return }
        (drafter as? any CBv2MTPDeviceOutcomeSpeculating)?.dropSpeculation(requestState: state)
        stateful.releaseRequestState(state)
    }

    /// Preemption / membership hygiene: the structural fingerprint would
    /// catch these lazily, but dropping eagerly keeps no stale device
    /// arrays alive.
    func invalidateCarry(_ id: CBv2RequestID) {
        draftsAhead = nil
        if prelaunchedDraft?.rowIDs.contains(id) == true { discardPrelaunchedDraft() }
        carries.removeValue(forKey: id)
        releaseAssistantState(id)
        pendingSeedCosts.invalidate(id)
        requestAcceptance.removeValue(forKey: id)
        fastAdaptiveStates.removeValue(forKey: id)
        promptSuffixStore.remove(requestID: id)
    }

    /// The request left the engine for good — ids are legally reusable, so
    /// every per-id trace must go (a reused id must never inherit a carry).
    func requestDidFinish(_ id: CBv2RequestID) {
        draftsAhead = nil
        if prelaunchedDraft?.rowIDs.contains(id) == true { discardPrelaunchedDraft() }
        targetOnlyMediaRequests.remove(id)
        if goodputPlanRows.contains(id) { invalidateWorkload() }
        carries.removeValue(forKey: id)
        releaseAssistantState(id)
        roundMarks.removeValue(forKey: id)
        seedMarks.remove(id)
        pendingSeedCosts.invalidate(id)
        requestAcceptance.removeValue(forKey: id)
        fastAdaptiveStates.removeValue(forKey: id)
        promptSuffixStore.remove(requestID: id)
    }

    /// Invalidate only adaptive stateless learning. Other live rows retain
    /// their carries; the next plan calibrates its new request cohort.
    private func invalidateWorkload() {
        guard depthController.usesCommittedDecodeBaseline else { return }
        workloadGeneration &+= 1
        workloadInvalidated = true
        goodputPlanRows.removeAll(keepingCapacity: true)
        committedDecodeClock = CBv2MTPCommittedDecodeClock()
        committedGoodputClock.reset()
        pendingSeedCosts.removeAll()
        depthController.invalidateWorkload()
        metricsLock.lock()
        refreshControllerMetricsLocked()
        metricsLock.unlock()
    }

    private func acceptsWorkloadMeasurement(_ measurement: CBv2MTPStepMeasurement?) -> Bool {
        guard depthController.usesCommittedDecodeBaseline else { return true }
        guard !workloadInvalidated else { return false }
        // Older host-only tests construct unstamped measurements. Production
        // always stamps at plan capture and preserves the stamp at attachment.
        return measurement?.workloadGeneration.map { $0 == workloadGeneration } ?? true
    }

    /// The depth policy's measured step costs back to a fresh engine's: the
    /// raw per-depth estimates and the controller's learning. Request state
    /// and cumulative metrics are untouched. Idle engine only (engine queue).
    func resetCostLearning() {
        rawCostEstimators.removeAll(keepingCapacity: false)
        verifyWidthController?.reset()
        depthController.resetLearning()
    }

    /// Drain/shutdown drops every request trace and adaptive workload while
    /// retaining cumulative metrics for a final poll.
    func removeAllRequestState() {
        draftsAhead = nil
        discardPrelaunchedDraft()
        invalidateWorkload()
        carries.removeAll(keepingCapacity: false)
        rawCostEstimators.removeAll(keepingCapacity: false)
        verifyWidthController?.reset()
        for id in Array(assistantStates.keys) { releaseAssistantState(id) }
        roundMarks.removeAll(keepingCapacity: false)
        seedMarks.removeAll(keepingCapacity: false)
        plannedLookup = nil
        pendingSeedCosts.removeAll()
        requestAcceptance.removeAll(keepingCapacity: false)
        fastAdaptiveStates.removeAll(keepingCapacity: false)
        promptSuffixStore.removeAll()
    }

    var requestStateCountForTesting: Int {
        carries.count + assistantStates.count + requestAcceptance.count
            + fastAdaptiveStates.count + promptSuffixStore.count
            + roundMarks.count + seedMarks.count + pendingSeedCosts.count
            + (prelaunchedDraft != nil ? 1 : 0)
    }

    // MARK: Metrics (lock-protected; polled cross-thread)

    func recordSkip(_ reason: String) {
        metricsLock.lock()
        metrics.skippedRows[reason, default: 0] += 1
        metrics.controllerFallbacks[reason, default: 0] += 1
        metricsLock.unlock()
    }

    func recordControllerFallback(_ reason: String) {
        metricsLock.lock()
        metrics.controllerFallbacks[reason, default: 0] += 1
        metricsLock.unlock()
    }

    /// One verify window folded ahead (`CBv2MTPMetrics.prefoldWindows`).
    func recordPrefoldWindow() {
        metricsLock.lock()
        metrics.prefoldWindows += 1
        metricsLock.unlock()
    }

    func recordSeedSteps(_ count: Int) {
        guard count > 0 else { return }
        metricsLock.lock()
        metrics.seedSteps += count
        metrics.seedRounds += 1
        metricsLock.unlock()
    }

    /// One multi-row verify step whose rows committed different widths.
    func recordRowWidthSplitStep() {
        metricsLock.lock()
        metrics.rowWidthSplitSteps += 1
        metricsLock.unlock()
    }

    /// One cohort draft step built by the drafter's `draftRowsStep`.
    func recordBatchedDraftStep() {
        metricsLock.lock()
        metrics.batchedDraftSteps += 1
        metricsLock.unlock()
    }

    func recordEarlyDraftSubmission() {
        metricsLock.lock()
        metrics.earlyDraftSubmissions += 1
        metricsLock.unlock()
    }

    /// One positive-depth plan kept mixed under
    /// `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS`: carry-ready rows verified
    /// while carry-missing rows seeded beside them.
    func recordMixedCarryCohortPlan() {
        metricsLock.lock()
        metrics.mixedCarryCohortPlans += 1
        metricsLock.unlock()
    }

    func recordRound(
        drafted: Int, accepted: Int, emitted: Int,
        audit: CBv2MTPRoundAuditRecord? = nil
    ) {
        metricsLock.lock()
        metrics.rounds += 1
        metrics.draftedTokens += drafted
        metrics.acceptedTokens += accepted
        metrics.emittedTokens += emitted
        if let audit {
            metrics.roundAudits.append(audit)
        }
        if metrics.perPositionAccepted.count < drafted {
            metrics.perPositionAccepted.append(
                contentsOf: Array(
                    repeating: 0, count: drafted - metrics.perPositionAccepted.count))
        }
        for position in 0 ..< accepted {
            metrics.perPositionAccepted[position] += 1
        }
        refreshControllerMetricsLocked()
        metricsLock.unlock()
    }

    /// One token confirmed by the ordinary plain finalize loop (prefill first
    /// token, seed step, or adaptive depth-zero ordinary decode) while this
    /// driver is attached. Only counted with the opt-in accounting; the
    /// default-OFF path returns before touching the lock or metrics.
    func recordPlainEmittedToken() {
        guard emittedAccountingEnabled else { return }
        metricsLock.lock()
        Self.plainTokenIncrement(
            enabled: true, plainEmittedTokens: &metrics.plainEmittedTokens)
        metricsLock.unlock()
    }

    /// Pure opt-in gate for the plain-loop counter: off leaves it untouched
    /// and calls no update hook, on adds one token. Kept static so a guard
    /// test needs no driver fixture.
    static func plainTokenIncrement(
        enabled: Bool, plainEmittedTokens: inout Int, beforeUpdate: () -> Void = {}
    ) {
        guard enabled else { return }
        beforeUpdate()
        plainEmittedTokens += 1
    }

    /// The controller optimizes the synchronized rectangular step, so it
    /// learns the minimum accepted prefix that every participating verify
    /// row can commit together, once per step (not once per row), unless the
    /// drafter commits each row's own prefix: then once per row.
    func recordStepAcceptance(
        drafted: Int, accepted: Int, observedDrafts: Int,
        decodeRowBucket: Int,
        measurement: CBv2MTPStepMeasurement? = nil
    ) {
        guard acceptsWorkloadMeasurement(measurement) else { return }
        guard !verifyWidthPlannerEnabled else { return }
        depthController.observeAcceptance(
            decodeRowBucket: decodeRowBucket,
            drafted: observedDrafts,
            accepted: accepted)
        metricsLock.lock()
        refreshControllerMetricsLocked()
        metricsLock.unlock()
    }

    func claimPendingSeedCost(
        decodeRowBucket: Int, finalizedVerifyIDs: Set<CBv2RequestID>,
        measurement: CBv2MTPStepMeasurement? = nil
    ) -> UInt64 {
        guard acceptsWorkloadMeasurement(measurement) else { return 0 }
        return pendingSeedCosts.take(
            decodeRowBucket: decodeRowBucket, requestIDs: finalizedVerifyIDs)
    }

    /// The ordinary alternative to stateless MTP can pipeline target decode.
    /// Measure its actual commit cadence, with no extra clock or GPU readback.
    /// Reset on every nonqualifying finalize to exclude idle/cohort transitions.
    func recordCommittedDecodeBaseline(
        measurement: CBv2MTPStepMeasurement?, completedAtNanos: UInt64,
        sampledRows: [CBv2RequestID], finalizedPlainRowCount: Int,
        hasChainedSuccessor: Bool
    ) {
        if !depthController.usesCommittedDecodeBaseline, pricesCohortPlainStepsAsChained {
            recordChainedCohortBaseline(
                measurement: measurement, completedAtNanos: completedAtNanos,
                sampledRows: sampledRows, finalizedPlainRowCount: finalizedPlainRowCount,
                hasChainedSuccessor: hasChainedSuccessor)
            return
        }
        guard depthController.usesCommittedDecodeBaseline,
            acceptsWorkloadMeasurement(measurement)
        else { return }
        let eligible =
            measurement.map {
                $0.costEligible && $0.chained && !$0.seedOnly
                    && $0.actualDepth == 0 && $0.decision.depth == 0
                    && $0.decision.decodeRowBucket
                        == depthController.rowKey(sampledRows.count)
            } == true && hasChainedSuccessor && sampledRows.count == finalizedPlainRowCount
        guard
            let elapsed = committedDecodeClock.observe(
                completedAtNanos: completedAtNanos, rowIDs: sampledRows, eligible: eligible),
            let measurement
        else { return }
        depthController.observeCommittedDecodeInterval(
            decodeRowBucket: measurement.decision.decodeRowBucket, wallTimeNanos: elapsed)
    }

    /// Plans with at least this many decode rows run at depth zero
    /// (`CBv2MTPRequestStatefulDrafter.cohortMaximumDraftRows`); nil: no cap.
    var cohortMaximumDraftRows: Int? {
        cohortMaximumDraftRowsForTesting
            ?? (drafter as? any CBv2MTPRequestStatefulDrafter)?.cohortMaximumDraftRows
    }

    /// A grammar-verified row drafts only as the plan's one decode row
    /// (`CBv2MTPRequestStatefulDrafter.constrainedRowsDraftOnlyAlone`).
    var constrainedRowsDraftOnlyAlone: Bool {
        constrainedRowsDraftOnlyAloneForTesting
            ?? (drafter as? any CBv2MTPRequestStatefulDrafter)?.constrainedRowsDraftOnlyAlone
            ?? false
    }

    /// The most decode rows a plan may hold and still let a grammar-verified
    /// row draft (`CBv2MTPRequestStatefulDrafter.constrainedRowsMaximumDraftRows`).
    var constrainedRowsMaximumDraftRows: Int {
        max(
            1,
            constrainedRowsMaximumDraftRowsForTesting
                ?? (drafter as? any CBv2MTPRequestStatefulDrafter)?.constrainedRowsMaximumDraftRows
                ?? 1)
    }

    /// The marginal policy prices a cohort's plain step at its chained
    /// commit cadence (`CBv2MTPRequestStatefulDrafter.pricesCohortPlainStepsAsChained`):
    /// only for a drafter whose depth-zero plans chain, and only for two or
    /// more decode rows (one row keeps the isolated probe).
    var pricesCohortPlainStepsAsChained: Bool {
        usesMarginalPolicy && depthZeroChaining && feedsHistoryFromOrdinaryDecode
            && (drafter as? any CBv2MTPRequestStatefulDrafter)?.pricesCohortPlainStepsAsChained
                == true
    }

    /// Steady chained depth-zero commits of one unchanged cohort: the same
    /// qualification as the committed-decode baseline, with the interval
    /// going to the bucket's raw cost estimator.
    private func recordChainedCohortBaseline(
        measurement: CBv2MTPStepMeasurement?, completedAtNanos: UInt64,
        sampledRows: [CBv2RequestID], finalizedPlainRowCount: Int,
        hasChainedSuccessor: Bool
    ) {
        let eligible =
            sampledRows.count > 1
            && measurement.map {
                $0.costEligible && $0.chained && !$0.seedOnly
                    && $0.actualDepth == 0 && $0.decision.depth == 0
                    && $0.decision.decodeRowBucket
                        == depthController.rowKey(sampledRows.count)
            } == true && hasChainedSuccessor && sampledRows.count == finalizedPlainRowCount
        guard
            let elapsed = committedDecodeClock.observe(
                completedAtNanos: completedAtNanos, rowIDs: sampledRows, eligible: eligible),
            let measurement
        else { return }
        if verifyWidthPlannerEnabled, let planner = activeVerifyWidthController() {
            let width =
                measurement.plannedVerifyWidth > 0
                ? measurement.plannedVerifyWidth : sampledRows.count
            planner.observeChainedPlain(verifyWidth: width, wallTimeNanos: elapsed)
            return
        }
        let bucket = measurement.decision.decodeRowBucket
        var estimator =
            rawCostEstimators[bucket]
            ?? newRawCostEstimator()
        estimator.observeChainedBaseline(nanos: Double(elapsed))
        rawCostEstimators[bucket] = estimator
        plansSinceChainedSample[bucket] = 0

    }

    /// `DARKBLOOM_CBV2_MTP_CHAINED_PROBE=0/false/no/off` turns the cohort
    /// chained-plain probes off. Read once.
    static let envChainedProbe: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_CHAINED_PROBE"]
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }()
    /// Plans a cohort bucket goes without a chained-plain sample before it
    /// probes again: sooner while the estimate is not yet established.
    static let chainedProbeInterval = 64
    static let chainedProbeColdInterval = 16
    /// Depth-zero plans per probe: the first chained step only anchors the
    /// commit clock, the following ones each give an interval.
    static let chainedProbeSteps = 5
    private var chainedProbeRemaining: [Int: Int] = [:]
    private var plansSinceChainedSample: [Int: Int] = [:]

    /// Whether this cohort plan runs at depth zero to measure the chained
    /// plain step (`pricesCohortPlainStepsAsChained`): its cadence is only
    /// seen during depth-zero stretches, so a bucket whose estimate is missing
    /// or stale runs a short stretch (`chainedProbeSteps`) every
    /// `chainedProbeColdInterval` / `chainedProbeInterval` plans. Tokens are
    /// the target's at any depth. `advances` is false for a preview of the
    /// same plan (no state changes, the same answer).
    private func chainedProbe(
        decodeRowBucket bucket: Int, cost: CBv2MTPRawCostEstimator, advances: Bool
    ) -> Bool {
        guard pricesCohortPlainStepsAsChained, Self.envChainedProbe, bucket > 1 else {
            return false
        }
        if let remaining = chainedProbeRemaining[bucket], remaining > 0 {
            if advances { chainedProbeRemaining[bucket] = remaining - 1 }
            return true
        }
        let age = (plansSinceChainedSample[bucket] ?? 0) + 1
        let interval =
            cost.chainedBaselineSamples < CBv2MTPRawCostEstimator.chainedBaselineMinimumSamples
            ? Self.chainedProbeColdInterval : Self.chainedProbeInterval
        let starts = age >= interval
        if advances {
            plansSinceChainedSample[bucket] = starts ? 0 : age
            if starts { chainedProbeRemaining[bucket] = Self.chainedProbeSteps - 1 }
            if starts { chainedProbes &+= 1 }
        }
        return starts
    }

    /// Cohort chained-plain probes started (tests and diagnostics).
    private(set) var chainedProbes = 0

    func chainedBaselineSamplesForTesting(decodeRowBucket: Int) -> Int {
        rawCostEstimators[decodeRowBucket]?.chainedBaselineSamples ?? 0
    }

    func recordStepCost(
        _ measurement: CBv2MTPStepMeasurement,
        wallTimeNanos: UInt64,
        finalizedPlainWork: Bool,
        finalizedSeedIDs: Set<CBv2RequestID>,
        finalizedVerification: Bool,
        claimedSeedCostNanos: UInt64,
        completedAtNanos: UInt64 = 0,
        committedRows: [CBv2RequestID] = [],
        committedTokenCount: Int = 0
    ) {
        guard wallTimeNanos > 0 else { return }
        let decision = measurement.decision
        if !verifyWidthPlannerEnabled, usesMarginalPolicy, coldRefreshEnabled,
            decision.decodeRowBucket > 0
        {
            var estimator = rawCostEstimators[decision.decodeRowBucket] ?? newRawCostEstimator()
            estimator.notePlan()
            rawCostEstimators[decision.decodeRowBucket] = estimator
        }
        if depthController.usesCommittedDecodeBaseline {
            guard acceptsWorkloadMeasurement(measurement) else {
                // Finishing may precede this step's measurement callback.
                // Preserve executed-work telemetry without reviving learning.
                if measurement.actualDepth > 0, !measurement.seedOnly, finalizedVerification {
                    metricsLock.lock()
                    metrics.totalRoundWallTimeNanos &+= wallTimeNanos &+ claimedSeedCostNanos
                    metricsLock.unlock()
                }
                return
            }
            let sample = committedGoodputClock.observe(
                measurement: measurement, completedAtNanos: completedAtNanos,
                isolatedWallTimeNanos: wallTimeNanos, rowIDs: committedRows,
                rowKey: depthController.rowKey(committedRows.count),
                committedTokens: committedTokenCount)
            if measurement.actualDepth > 0, !measurement.seedOnly,
                finalizedVerification
            {
                if let sample {
                    depthController.recordCommittedVerification(
                        decision: decision, wallTimeNanos: sample.wallTimeNanos,
                        committedTokens: sample.committedTokens, rowCount: committedRows.count,
                        seedNanos: sample.seedNanos)
                } else {
                    depthController.cancelCommittedWindow(decodeRowBucket: decision.decodeRowBucket)
                }
                metricsLock.lock()
                // Warmup is real work even when excluded from steady EWMA.
                metrics.totalRoundWallTimeNanos &+=
                    sample?.wallTimeNanos
                    ?? (wallTimeNanos &+ claimedSeedCostNanos)
                refreshControllerMetricsLocked()
                metricsLock.unlock()
                return
            }
        }
        if measurement.seedOnly, decision.depth > 0 {
            guard measurement.costEligible, !finalizedSeedIDs.isEmpty else {
                depthController.cancelCommittedWindow(decodeRowBucket: decision.decodeRowBucket)
                return
            }
            pendingSeedCosts.record(
                decodeRowBucket: decision.decodeRowBucket,
                requestIDs: finalizedSeedIDs,
                nanos: wallTimeNanos)
            return
        }
        if measurement.actualDepth == 0 {
            depthController.cancelCommittedWindow(decodeRowBucket: decision.decodeRowBucket)
        }
        let rawCostEligible =
            usesMarginalPolicy
            && measurement.costEligible && !measurement.chained
            && measurement.actualDepth >= 0
            && (measurement.actualDepth == 0
                ? finalizedPlainWork : finalizedVerification)
        if verifyWidthPlannerEnabled {
            if rawCostEligible, measurement.plannedVerifyWidth > 0 {
                activeVerifyWidthController()?.observeStepCost(
                    verifyWidth: measurement.plannedVerifyWidth,
                    depth: measurement.actualDepth, wallTimeNanos: wallTimeNanos)
            }
            if finalizedVerification, measurement.actualDepth > 0 {
                metricsLock.lock()
                metrics.totalRoundWallTimeNanos &+= wallTimeNanos &+ claimedSeedCostNanos
                metricsLock.unlock()
            }
            return
        }
        var steadyRawCostRecorded = true
        if rawCostEligible {
            var estimator =
                rawCostEstimators[decision.decodeRowBucket]
                ?? newRawCostEstimator()
            let outlier =
                estimator.refreshesColdOutliers
                && estimator.isColdOutlier(depth: measurement.actualDepth)
            let before = estimator.estimateNanos(depth: measurement.actualDepth)
            steadyRawCostRecorded = estimator.observe(
                depth: measurement.actualDepth,
                rawWallTimeNanos: Double(wallTimeNanos),
                chained: false)
            rawCostEstimators[decision.decodeRowBucket] = estimator
            if outlier, steadyRawCostRecorded { recordControllerFallback("cold_refresh") }
            if Self.envCostTrace {
                Self.traceCost(
                    bucket: decision.decodeRowBucket, depth: measurement.actualDepth,
                    reason: decision.reason, sampleNanos: Double(wallTimeNanos),
                    steady: steadyRawCostRecorded, outlier: outlier, before: before,
                    after: estimator.estimateNanos(depth: measurement.actualDepth))
            }
        }
        if rawCostEligible, measurement.actualDepth > 0 || drafter.refreshesColdCostEstimates,
            !steadyRawCostRecorded
        {
            // Keep the controller depth unsampled too: its next selection is
            // an immediate bounded retry that obtains steady-state C1 (for an
            // opted-in drafter's depth zero, another `warmup_baseline` probe).
            return
        }
        let attributed = wallTimeNanos &+ claimedSeedCostNanos
        let recorded = depthController.recordFinalizedStep(
            decision: decision,
            actualDepth: measurement.actualDepth,
            wallTimeNanos: attributed,
            costEligible: measurement.costEligible,
            chained: measurement.chained,
            finalizedPlainWork: finalizedPlainWork,
            finalizedVerification: finalizedVerification)
        guard recorded else { return }
        metricsLock.lock()
        if measurement.actualDepth > 0 {
            metrics.totalRoundWallTimeNanos &+= attributed
        }
        refreshControllerMetricsLocked()
        metricsLock.unlock()
    }

    var pendingSeedCostCountForTesting: Int { pendingSeedCosts.count }

    func activeDepthForTesting(decodeRowBucket: Int) -> Int {
        depthController.activeDepthForTesting(decodeRowBucket: decodeRowBucket)
    }

    func probeIntervalForTesting(decodeRowBucket: Int) -> Int {
        depthController.probeIntervalForTesting(decodeRowBucket: decodeRowBucket)
    }

    /// Counts the previous plan's final depth once (`plannedDepthSteps`).
    private func commitPlannedDepth() {
        guard let depth = uncommittedPlanDepth else { return }
        uncommittedPlanDepth = nil
        metricsLock.lock()
        metrics.plannedDepthSteps[depth, default: 0] += 1
        metricsLock.unlock()
    }

    func metricsSnapshot() -> CBv2MTPMetrics {
        metricsLock.lock()
        defer { metricsLock.unlock() }
        return metrics
    }

    func recordVerificationStrategy(rectangular: Bool) {
        metricsLock.lock()
        if rectangular {
            metrics.rectangularVerificationRounds += 1
        } else {
            metrics.serialVerificationRounds += 1
        }
        metricsLock.unlock()
    }

    private func refreshControllerMetricsLocked() {
        let snapshot = depthController.snapshot()
        metrics.conditionalAcceptance = snapshot.conditionalAcceptance
        metrics.costInputs = snapshot.costInputs
        metrics.probeOutcomes = depthController.probeOutcomes
    }
}

/// Official Gemma candidate generation carries the target hidden state that
/// predicted the newest accepted/unfed token. In a verify tensor whose input
/// columns are `[seed, d1, ...]`, that is exactly column `acceptedDrafts`.
/// Kept as a pure seam so indexing is deterministic and fixture-independent.
enum CBv2MTPHiddenIndex {
    static func carryColumn(targetOutputIndex: Int, draftDepth: Int) -> Int {
        precondition(targetOutputIndex >= 0 && targetOutputIndex <= draftDepth)
        return targetOutputIndex
    }
}
