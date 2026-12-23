// Copyright © 2026 Eigen Labs.
//
// ContinuousBatchingV2 — WS-B: the public engine (`CBv2Engine`).
//
// Thin wiring layer: scheduler + admission + loop + sampler + model adapter.
// Tokenization happens on the caller's task (requests already carry token
// ids per the contract); the engine thread only ever does graph-build +
// asyncEval. Cancellation drops the row at the next step boundary, O(1).

import Foundation
import MLX

#if canImport(CryptoKit)
    import CryptoKit
#else
    import Crypto
#endif
#if canImport(os)
    import os
    private let log = Logger(subsystem: "darkbloom", category: "CBv2Engine")
#else
    private let log = LinuxLogger(subsystem: "darkbloom", category: "CBv2Engine")
#endif

/// Breaks the stream-initializer cycle while preserving the exact stream
/// generation in its abandonment callback. The identifier is installed
/// before the stream escapes `registerSubmission`.
private final class CBv2StreamGenerationBox: @unchecked Sendable {
    var generation: UInt64?
}

// MARK: - Shared gauges (submit-side admission ⇄ engine-thread truth)

/// Lock-protected counters bridging the caller-thread `submit`/`capacity`
/// surface and the engine thread. The loop publishes a full snapshot after
/// every step; `pendingSubmits` covers requests accepted on the caller
/// thread but not yet picked up by the engine queue (so the `maxWaiting`
/// bound holds even while a step blocks the queue).
final class CBv2EngineGauges: @unchecked Sendable {
    private let lock = NSLock()
    private var snapshot: CBv2CapacitySnapshot
    private var pendingSubmits = 0

    init(
        kvBytesCapacity: Int, kvBytesBackendCapacity: Int = 0, kvBytesReserved: Int = 0,
        pagedStorage: PagedKVStorageSnapshot? = nil
    ) {
        // Seed backend truth at construction: heartbeats read `capacity()`
        // on IDLE engines (zero steps published), and a paged slot must
        // report its pool ceiling from the first beat, not after the
        // first request.
        self.snapshot = CBv2CapacitySnapshot(
            activeRequests: 0, waitingRequests: 0, kvBytesInUse: 0,
            kvBytesCapacity: kvBytesCapacity,
            kvBytesBackendCapacity: kvBytesBackendCapacity,
            kvBytesReserved: kvBytesReserved, activeTokens: 0, pagedStorage: pagedStorage)
    }

    func update(_ newValue: CBv2CapacitySnapshot) {
        lock.lock()
        snapshot = newValue
        lock.unlock()
    }

    func read() -> CBv2CapacitySnapshot {
        lock.lock()
        defer { lock.unlock() }
        var value = snapshot
        value.waitingRequests += pendingSubmits
        return value
    }

    /// Fast-path `maxWaiting` bound; the scheduler's own check (on the
    /// engine thread) is authoritative.
    func beginSubmit(maxWaiting: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard snapshot.waitingRequests + pendingSubmits < maxWaiting else { return false }
        pendingSubmits += 1
        return true
    }

    func endSubmit() {
        lock.lock()
        pendingSubmits = max(0, pendingSubmits - 1)
        lock.unlock()
    }

    var hasPendingSubmissions: Bool { lock.withLock { pendingSubmits != 0 } }

    /// Point update for runtime KV-capacity changes: an idle engine
    /// publishes no step snapshots, so `capacity()` must reflect a
    /// re-sliced ceiling and the backend's post-resize truth —
    /// without waiting for the next step. Refreshing only the ledger here
    /// would leave `kvBytesBackendCapacity` stale-small after an idle
    /// grow-back, and min-binding consumers (provider heartbeats) would
    /// under-advertise exactly the slots that just freed capacity. The
    /// loop's next full-snapshot publish carries the same live values.
    /// Paged storage remains the complete last queue capture: changing
    /// even its grant alone would mix two observations under one sequence.
    func updateKVBytesCapacity(_ bytes: Int, backendCapacity: Int) {
        lock.lock()
        snapshot.kvBytesCapacity = bytes
        snapshot.kvBytesBackendCapacity = backendCapacity
        lock.unlock()
    }
}

// MARK: - EngineV2

/// Production continuous-batching engine v2 (WS-B).
///
/// ```swift
/// let engine = EngineV2(
///     model: adapter, layerKinds: kinds, backend: kvBackend,
///     cacheProvider: layerCacheFactory)
/// let events = try engine.submit(request)
/// for await event in events { ... }
/// ```
/// `@unchecked Sendable` justification (contract `CBv2Engine: Sendable`):
/// all mutable state is either lock-protected (`stateLock`,
/// `CBv2EngineGauges`) or confined to the engine's serial dispatch queue
/// inside `EngineLoopV2`; the only cross-thread surfaces are `submit`
/// (lock + queue hop), resident-prefix preflight (index lock, advisory only),
/// `cancel` (lock), `capacity()` (lock), and `shutdown()`
/// (queue-synchronized drain).
public final class EngineV2: CBv2Engine, CBv2NativeWorkShutdownReporting, @unchecked Sendable {
    public let nativeShutdownEngineID: UUID
    /// Nil for untracked engines; metadata only, available before shutdown so
    /// a host can reject foreign registration without draining that engine.
    public var nativeShutdownExecutionContractID: UUID? { nativeShutdownState?.contractID }
    /// Whether `submit` accepts a request with `sampling.topLogprobs > 0`: an
    /// untracked engine always does, a native-tracked engine only when its
    /// issued contract qualifies logprob capture.
    public var acceptsLogprobRows: Bool {
        nativeShutdownState == nil || issuedNativeExecutionContract?.supportsLogprobCapture == true
    }
    /// Whether `submit` accepts a request with a `tokenConstraint` (the
    /// sampler must support constraints too): an untracked engine always does,
    /// a native-tracked engine only when its issued contract qualifies them.
    public var acceptsTokenConstraints: Bool {
        nativeShutdownState == nil
            || issuedNativeExecutionContract?.supportsTokenConstraints == true
    }
    /// A sealed failure only, never a positive drain/refund assertion. Allows
    /// the existing host fault registry to refuse other native admissions
    /// immediately after a failed warm preparation, without another fence.
    public var nativeCompletionFault: CBv2NativeShutdownFault? {
        if case .incomplete(let fault)? = nativeShutdownState?.outcome { return fault }
        return nil
    }
    private let nativeShutdownState: CBv2NativeShutdownState?
    /// Module-only read-only tracking presence for split checkpoint extensions.
    /// Contract ID alone is insufficient: an unsupported tracked engine may
    /// have no issued ID and still must reject untracked checkpoint consumers.
    var hasNativeCompletionTracking: Bool { nativeShutdownState != nil }
    private let issuedNativeExecutionContract: CBv2NativeExecutionContract?
    private let loop: EngineLoopV2
    /// Live Exact Turn Continuation requests. The lock also serializes a
    /// continuation's idle check and registration against the cancellation
    /// scan an arriving request runs after its own registration.
    private let continuationLock = NSLock()
    private var liveContinuations: Set<CBv2RequestID> = []
    private let admission: AdmissionV2

    /// Reports the actual admission owner, not a provider capability marker.
    public var usesProcessMemoryOwner: Bool { admission.hasProcessMemoryOwner }

    /// Exact identity is required before delegating the bridge's request charge.
    public func usesProcessMemoryOwner(_ expected: any CBv2ProcessMemoryOwner) -> Bool {
        admission.usesProcessMemoryOwner(expected)
    }
    /// Retained for runtime KV re-slicing (`updateKVBytesCapacity`); all
    /// step-path access goes through the loop.
    private let backend: CBv2KVBackend

    /// Call after a completed benchmark operation; logical extents are not
    /// physical allocator receipts or admission capacity credits.
    @_spi(Diagnostics)
    public func selectiveKVStatistics() -> CBv2SelectiveKVStatistics? {
        (backend as? CBv2ContiguousKVBackend)?.selectiveKVStatistics
    }
    /// Immutable experiment configuration; observing it does not read live rows.
    @_spi(Diagnostics)
    public func selectiveKVPolicy() -> CBv2SelectiveKVPolicy? {
        (backend as? CBv2ContiguousKVBackend)?.config.selectiveRetention
    }
    let schedulerConfig: CBv2SchedulerConfig
    private let loopConfig: CBv2EngineLoopConfig
    private let gauges: CBv2EngineGauges
    let layerKinds: [CBv2LayerKind]
    private let requiredPositionAxisCount: Int?
    private let supportsPositionedForwarding: Bool
    private let samplerSupportsTokenConstraints: Bool
    public let supportsReasoningBudgets: Bool
    /// Non-nil only when active (instance supplied AND
    /// `schedulerConfig.enablePrefixCache`). Lookup + prefix slicing run on
    /// the submit thread (hashing is host work — never on the engine step
    /// thread); adoption and donation are handled by the loop.
    private let prefixCache: CBv2PrefixCache?
    /// Optional physical-page L1 discovered from the paged backend. Hash
    /// preparation is submit-thread safe; index lookup/claim stays on the
    /// serial engine queue.
    private let residentPrefixBackend: (any CBv2PagedPrefixSharingBackend)?
    public let prefixReuseCapability: CBv2PrefixReuseCapability
    public let modelCapabilities: CBv2ModelCapabilities
    public let hybridPrefixCache: CBv2HybridPrefixCache?
    /// The plan kind bank adoptions target: the backend's own, captured at
    /// construction because lookups run on submitting threads.
    let hybridPrefixReuseBackend: CBv2PrefixReuseBackend
    public let completePrefixCache: (any CBv2CompletePrefixCache)?
    let completeCheckpointCodec: CBv2CompleteCheckpointCodec?
    let completeCheckpointCapture: CBv2CompleteCheckpointCapture?
    private let nativeCompletePrefixContract: CBv2NativeExecutionContract?
    /// Exact fixed per-request charge after recurrent/MTP capability
    /// resolution. Shared/global budget bridges must use this value rather
    /// than recomputing the base recurrent peak from the model spec.
    public let resolvedFixedBytesPerRequest: Int
    /// Exact non-target charge per reserved token after the same resolution
    /// (a bounded MTP drafter's linear growth plus caller auxiliary state).
    /// A request reserving `n` tokens pays `resolvedFixedBytesPerRequest +
    /// n * resolvedAuxiliaryBytesPerToken` beside its target KV. Budget bridges
    /// sizing per-request bytes must add the `n * resolvedAuxiliaryBytesPerToken`
    /// term: a bounded drafter that declares per-token growth (GLM's MTP layer)
    /// is no longer fully contained in `resolvedFixedBytesPerRequest`.
    public let resolvedAuxiliaryBytesPerToken: Int
    /// Nil preserves the legacy drafter accounting contract. A bounded value
    /// replaces ONLY its inferred variable term; its fixed amount is already
    /// included above. Providers must consume this same resolution.
    public let resolvedMTPAdmission: CBv2MTPAdmissionResolution?
    /// Metadata only, not completed grouped-kernel execution or memory credit.
    private let rectangularDenseBudget: MiMoV26RectangularDenseBudget?
    package var rectangularDenseSubmittedCalls: Int { rectangularDenseBudget?.submittedCalls ?? 0 }
    package let rectangularDenseScratchBytes: Int
    public let groupedPrefillScratchBytes: Int
    public let groupedPrefillInactiveReason: String?

    private let stateLock = NSLock()
    private var rejectingSubmissions = false

    /// Engine health (step watchdog): false while a step exceeds the
    /// configured step timeout. Providers surface this in heartbeats.
    public var isHealthy: Bool { loop.isHealthy }
    /// Fired (once per wedge, from the watchdog thread) when a step exceeds
    /// the step timeout.
    public var onStepWedge: (@Sendable (TimeInterval) -> Void)? {
        get { loop.onStepWedge }
        set { loop.onStepWedge = newValue }
    }
    /// Telemetry/test hooks.
    public var stepCount: Int { loop.stepCount }
    public var chainedStepCount: Int { loop.chainedStepCount }
    /// Early layer submission (`CBv2LayerSubmission`): unchained steps that
    /// ran inside a scope, and steps with prompt work that decode-only
    /// submission kept whole-graph. Read at quiescent points.
    public var layerSubmissionScopeSteps: Int { loop.layerSubmissionScopeSteps }
    public var layerSubmissionPromptStepsKept: Int { loop.layerSubmissionPromptStepsKept }
    public var preemptionCount: Int { loop.preemptionCount }
    /// Decode steps and rows whose tokens came through `CBv2CertifiedTokenRequest`.
    public var certifiedTokenSteps: Int { loop.certifiedTokenSteps }
    public var certifiedTokenRows: Int { loop.certifiedTokenRows }
    /// Reset only at an idle benchmark boundary after warmup. Ordinary
    /// engines never allocate a recorder; snapshots add no device evaluation.
    @_spi(Benchmarking)
    public func beginForwardShapeObservation() throws -> CBv2ForwardShapeSnapshot {
        try loop.beginForwardShapeObservation()
    }

    @_spi(Benchmarking)
    public func forwardShapeSnapshot() -> CBv2ForwardShapeSnapshot {
        loop.forwardShapeSnapshot()
    }
    /// Reset and start a new profile scope at an idle engine boundary. Throws
    /// `CBv2EngineProfileError.profilerDisabled` when profiling is off.
    @_spi(Benchmarking)
    public func beginEngineProfileObservation() throws -> CBv2EngineProfileReceipt {
        try loop.beginEngineProfileObservation()
    }

    /// Bounded phase samples, low-cardinality events, and engine counters.
    /// Returns `.disabled` when profiling is off; adds no device evaluation.
    @_spi(Benchmarking)
    public func engineProfileReceipt() -> CBv2EngineProfileReceipt {
        loop.engineProfileSnapshot()
    }
    /// Steps that evaluated the eager caches' offset/KV inner state (DAR-325
    /// guard). Test hook; engine-thread owned, read at quiescent points.
    public var offsetChainEvalSteps: Int { loop.offsetChainEvalSteps }

    /// Packed-prefill capability AND cumulative execution evidence. The
    /// counters move only where `executeMixed` issues a rectangular
    /// `[B > 1, chunk]` forward, so a model that claims packing and never
    /// packs reads `isSupported == true, didExecute == false`. Plain counter
    /// reads (no lock, no step-path cost); poll from a benchmark harness or
    /// heartbeat, ideally at a quiescent point.
    public func packedPrefillActivity() -> CBv2PackedPrefillActivity {
        loop.packedPrefillActivity()
    }

    /// Cumulative MTP (speculative decoding) counters, or nil when MTP is
    /// inactive (no drafter, config/kill-switch off, or a model that cannot
    /// drive rounds). Lock-protected snapshot — safe to poll from any
    /// thread (provider heartbeats/telemetry).
    public func mtpMetricsSnapshot() -> CBv2MTPMetrics? { loop.mtp?.metricsSnapshot() }
    /// The MTP configuration the round driver runs (the drafter's required
    /// verification mode applied), or nil when MTP is off. Fixed at init.
    public var mtpEffectiveConfig: CBv2MTPConfig? { loop.mtp?.config }
    /// Forgets the MTP depth policy's measured step costs while the engine is
    /// idle, so the next request measures them again. The policy keeps one
    /// plain-step sample per engine for its whole life; when that sample came
    /// from a cold step (a load warm-up's first kernels, cold caches) it drafts
    /// too deep from then on (one row, M5 Ultra: 61 vs 123 tok/s). Call after a
    /// warm-up and before serving. Tokens are unaffected. False when the engine
    /// has work or no MTP driver.
    @discardableResult
    public func resetMTPCostLearning() -> Bool { loop.resetMTPCostLearning() }
    /// Construction-time reason MTP is inactive. nil means the driver is
    /// active. Providers can surface this alongside the nil metrics snapshot.
    public let mtpInactiveReason: String?
    /// Source-only step-owned paging stays opt-in; refusal is recoverable at
    /// submit and available to the production assembler before publication.
    public var pagedAttentionWorkInactiveReason: String? {
        guard let pool = (backend as? PagedKVBackend)?.pool, pool.usesStepOwnedAttention else {
            return nil
        }
        return pool.attentionWorkEngineRefusal
    }
    public var pagedAttentionWorkBytesReserved: Int {
        guard let pool = (backend as? PagedKVBackend)?.pool, pool.usesStepOwnedAttention else {
            return 0
        }
        return pool.attentionWorkBytesReserved
    }
    /// Internal test hook (engine-queue synchronized).
    var loopForTesting: EngineLoopV2 { loop }
    /// Internal test hook: the admission ledger, for asserting byte
    /// reservation accounting at construction and across resizes.
    var admissionForTesting: AdmissionV2 { admission }

    /// The per-token charge the caller's admission states for the GLM step
    /// envelope check (`GLM5NextPagedModelBinding.validateStepEnvelope`); nil
    /// keeps the row-and-context bound.
    public let glm5NextAdmittedBytesPerContextToken: Int?

    /// Exclusive bound on admitted prompt token ids: the smallest token table
    /// the caller or the model states, never above what `Int32` holds.
    public let tokenIDLimit: Int

    public init(
        model: CBv2SteppableModel,
        layerKinds: [CBv2LayerKind],
        backend: CBv2KVBackend,
        cacheProvider: CBv2LayerCacheProvider,
        sampler: CBv2StepSampler = CBv2DefaultSampler(),
        detokenizerFactory: CBv2DetokenizerFactory = CBv2NullDetokenizerFactory(),
        schedulerConfig: CBv2SchedulerConfig = CBv2SchedulerConfig(),
        loopConfig: CBv2EngineLoopConfig = CBv2EngineLoopConfig(),
        admissionConfig: AdmissionV2.Config = AdmissionV2.Config(),
        prefixCache: CBv2PrefixCache? = nil,
        hybridPrefixCache: CBv2HybridPrefixCacheConfig? = nil,
        completePrefixCache: (any CBv2CompletePrefixCache)? = nil,
        checkpointQuantization: PagedKVQuantizationConfig? = nil,
        completeCheckpointKVDTypes: [DType]? = nil,
        mtpDrafter: (any CBv2MTPDrafter)? = nil,
        mtpConfig: CBv2MTPConfig = CBv2MTPConfig(),
        processMemoryOwner: (any CBv2ProcessMemoryOwner)? = nil,
        nativeCompletionTracking: Bool = false,
        nativeExecutionContract: CBv2NativeExecutionContract? = nil,
        automaticMiMoPrefill: Bool = false,
        miMoPrefillMemoryBudget: MiMoV26PrefillMemoryBudget? = nil,
        reasoningBudgetsEnabled: Bool = CBv2ReasoningBudget.enabled(),
        glm5NextAdmittedBytesPerContextToken: Int? = nil,
        tokenTableRowCount: Int? = nil
    ) {
        self.glm5NextAdmittedBytesPerContextToken = glm5NextAdmittedBytesPerContextToken
        self.tokenIDLimit = CBv2TokenIDBounds.limit(
            rowCounts: [
                tokenTableRowCount,
                (model as? any CBv2TokenTableProviding)?.cbv2TokenTables?.rowCount,
            ].compactMap { $0 })
        // Explicit SDK scheduler choices stay unchanged unless the native
        // factory requests this optional default profile. Commit a wider copy
        // only after repricing and genuine budget installation below.
        var schedulerConfig = schedulerConfig
        // A query-conditioned working set is not an exact reusable prefix.
        // Fence every cache form, including direct SDK callers.
        let selective = (backend as? CBv2ContiguousKVBackend)?.config.selectiveRetention != nil
        if selective { schedulerConfig.enablePrefixCache = false }
        let prefixCache = selective ? nil : prefixCache
        let hybridPrefixCache = selective ? nil : hybridPrefixCache
        let completePrefixCache = selective ? nil : completePrefixCache
        let nativeID = UUID()
        self.nativeShutdownEngineID = nativeID
        self.issuedNativeExecutionContract = nativeExecutionContract
        self.loopConfig = loopConfig
        self.layerKinds = layerKinds
        self.requiredPositionAxisCount =
            (model as? any CBv2PositionAxisProviding)?.cbv2PositionAxisCount
        self.supportsPositionedForwarding = Self.modelSupportsPositionedForwarding(model)
        self.backend = backend
        self.samplerSupportsTokenConstraints = sampler.supportsTokenConstraints
        self.supportsReasoningBudgets = reasoningBudgetsEnabled && sampler.supportsReasoningBudgets
        let modelCapabilities =
            (model as? any CBv2ModelCapabilityProviding)?.cbv2Capabilities ?? .attentionOnly
        self.modelCapabilities = modelCapabilities
        if modelCapabilities.parallelArgMaxSampling, let sampler = sampler as? CBv2DefaultSampler {
            sampler.enableParallelArgMax()
        }
        // The top-k-first draw only serves the top-k-first path; its
        // self-check runs here, at load.
        if modelCapabilities.topKFirstDrawVocabulary > 0, LogitsPipelineV2.topKFirstEnabled,
            let sampler = sampler as? CBv2DefaultSampler
        {
            sampler.enableTopKFirstDraw(vocabulary: modelCapabilities.topKFirstDrawVocabulary)
        }
        if CBv2TopPDraw.requested || CBv2TopPDraw.verifyRequested,
            modelCapabilities.topPDrawVocabulary == CBv2TopPDraw.vocabulary,
            let sampler = sampler as? CBv2DefaultSampler
        {
            sampler.enableTopPDraw(
                steps: CBv2TopPDraw.requested, windows: CBv2TopPDraw.verifyRequested)
        }
        if let violation = Self.backendCapabilityViolation(
            capabilities: modelCapabilities, backend: backend)
        {
            preconditionFailure(violation)
        }
        let prefixReuseCapability = CBv2PrefixReuseCapability.derive(
            layerKinds: layerKinds,
            backend: backend.prefixReuseBackend,
            modelSupportsPrefixReuse: modelCapabilities.supportsPrefixReuse)
        self.prefixReuseCapability = prefixReuseCapability
        let activePrefixCache =
            schedulerConfig.enablePrefixCache && prefixReuseCapability.isSupported
            ? prefixCache : nil
        self.prefixCache = activePrefixCache
        let residentCandidate = backend as? any CBv2PagedPrefixSharingBackend
        self.residentPrefixBackend =
            schedulerConfig.enablePrefixCache && prefixReuseCapability.isSupported
                && residentCandidate?.residentPrefixCacheStats != nil
            ? residentCandidate : nil
        if let violation = Self.prefixCachePairingViolation(
            backend: backend, prefixCache: activePrefixCache)
        {
            preconditionFailure(violation)
        }
        // The ledger's token→byte conversion asks the BACKEND what a row
        // occupies (`CBv2KVResidencyPolicy`): contiguous windowed rows own
        // their whole fixed ring from the first write, paged rows own only
        // the pages `PagedKVPool.pageDemand` reserves.
        // MTP verification bypasses the sampler and emits raw target
        // argmaxes. Only the two known argmax-equivalent implementations may
        // activate it; custom samplers fail safe to ordinary target decode.
        let samplerSupportsMTP =
            !selective && (sampler is CBv2DefaultSampler || sampler is CBv2GreedySampler)
        let assistantTablesFit = Self.assistantTokenTablesFit(drafter: mtpDrafter, model: model)
        let mtpDriver: CBv2MTPRoundDriver?
        if samplerSupportsMTP && modelCapabilities.supportsMTP && assistantTablesFit {
            mtpDriver = CBv2MTPRoundDriver.build(
                model: model, drafter: mtpDrafter, config: mtpConfig,
                supportsRectangularCacheBank:
                    cacheProvider.supportsMTPRectangularVerification,
                supportsOrdinaryDecodeChaining: (backend as? PagedKVBackend)?
                    .supportsOrdinaryDecodeChaining ?? true)
        } else {
            mtpDriver = nil
        }

        // One construction-time metadata read for the explicit new codec.
        // This does not enable a model, backend or store by default.
        let contiguousCheckpointTypes: [DType]? = {
            guard schedulerConfig.enablePrefixCache, completePrefixCache != nil,
                backend is any CBv2ContiguousHistoricalBackend,
                (model as? any CBv2HistoricalAttentionCheckpointProviding)?
                    .cbv2SupportsHistoricalAttentionCheckpoint == true,
                (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec == nil
            else { return nil }
            let asymmetric = layerKinds.contains { $0.headDim != $0.valueHeadDim }
            guard asymmetric || completeCheckpointKVDTypes != nil || checkpointQuantization != nil,
                !(mtpDriver?.tracksPersistentHistory ?? false)
                    || (asymmetric
                        && mtpDriver?.drafter is any CBv2HistoricalMTPPrefixCheckpointCoding)
            else { return nil }
            let declared = (model as? any CBv2CompleteCheckpointKVTypeProviding)?
                .cbv2CompleteCheckpointKVDTypes
            // An observed table enables ordinary generic models, never an
            // override of a model contract or a package-issued native binding.
            guard
                completeCheckpointKVDTypes == nil || declared == nil
                    || declared == completeCheckpointKVDTypes,
                let types = declared
                    ?? (nativeCompletionTracking ? nil : completeCheckpointKVDTypes),
                (try? CBv2HistoricalAttentionLayout(
                    layerKinds: layerKinds, dtypes: types, allowAsymmetric: true)) != nil
            else { return nil }
            return types
        }()
        var admissionConfig = admissionConfig
        if let types = contiguousCheckpointTypes {
            let requested = admissionConfig.layerElementBytes
            let requestedDefault = admissionConfig.elementBytes
            admissionConfig.layerElementBytes = types.enumerated().map { i, dtype in
                // Native storage can raise an underspecified two-byte ledger;
                // never reduce a caller's conservative existing byte reserve.
                let old = requested?.count == types.count ? requested![i] : requestedDefault
                return max(old, dtype.size)
            }
        }
        if let paged = backend as? PagedKVBackend {
            // Native storage and the token ledger consume the same resolved
            // table, including mixed BF16/FP32 layers after RoPE promotion.
            admissionConfig.layerElementBytes = paged.pool.layerDTypes.map(\.size)
            if paged.pool.config.quantization != nil {
                do {
                    admissionConfig = try paged.pool.admissionStorageConfig(admissionConfig)
                } catch {
                    // An unresolved physical quotation must refuse requests;
                    // later recurrent/MTP fixed pricing cannot clear this gate.
                    admissionConfig.minimumRequestTransientBytes = Int.max
                }
            }
        }
        // Capture allocator policy once, outside Admission. Failed projection
        // makes capacity unavailable instead of admitting logical-only bytes.
        let fixedTargetOnly =
            mtpDriver?.config.fixedDraftTokens == 0
            || mtpDriver?.config.maxDraftTokens == 0
        let boundedDrafter =
            fixedTargetOnly
            ? nil
            : (mtpDriver?.drafter as? any CBv2MTPBoundedAllocationProviding)
        let callerFixedBytes = admissionConfig.fixedBytesPerRequest
        // A sequence-scaled drafter also sizes its captured verify windows
        // owner-wide: the host reserves them once (`ownerBytes`).
        let ownerWideWindows =
            (boundedDrafter as? any CBv2MTPSequenceScaledAllocationProviding) != nil
        let roundBounds = mtpDriver.map { CBv2MTPAllocationLimits.roundBounds($0.config) }
        var ownerWindowBytes = 0
        let pricesAllocatorFootprints = (backend as? PagedKVBackend)?.pool.segmentGrant != nil
        // The bounded contract always prices independent allocations, including
        // the actual contiguous backend. Legacy drafters do not add a query.
        let allocationPolicy =
            (pricesAllocatorFootprints || boundedDrafter != nil)
            ? Memory.allocationFootprintPolicy() : nil
        if pricesAllocatorFootprints && allocationPolicy == nil {
            admissionConfig.fixedBytesPerRequest = Int.max
        } else if let recurrent = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec {
            let perGeneration: Int
            if let allocationPolicy {
                perGeneration =
                    (try? recurrent.allocationBytesPerGeneration(policy: allocationPolicy))
                    ?? Int.max
            } else {
                perGeneration = (try? recurrent.fixedBytesPerRequest()) ?? Int.max
            }
            let usesCompactRectangularReplay =
                modelCapabilities.supportsCompactRecurrentMTPReplay
                && (mtpDriver.map { $0.config.verificationMode != .serialTarget } ?? false)
            let recurrentDepth =
                mtpDriver?.config.fixedDraftTokens ?? mtpDriver?.config.maxDraftTokens ?? 0
            let compactContinuationHeadroom = usesCompactRectangularReplay && recurrentDepth >= 2
            let capturedContinuationHeadroom =
                !usesCompactRectangularReplay && recurrentDepth > 0
                && mtpDriver?.config.verificationMode != .serialTarget
                && (model as? any CBv2RecurrentMTPSteppableModel)?.supportsCapturedVerifyWindow
                    == true
            let extraGenerations: Int
            if compactContinuationHeadroom {
                // One strict-prefix tape can survive into its successor.
                extraGenerations = 1
            } else if mtpDriver?.usesRequestStatefulDrafter == true && !usesCompactRectangularReplay
            {
                // The base three generations cover seed plus depth one.
                extraGenerations = max(0, recurrentDepth - 1)
            } else {
                extraGenerations = 0
            }
            let generations: Int
            let countOverflow: Bool
            if capturedContinuationHeadroom, ownerWideWindows, let config = mtpDriver?.config {
                // Each request keeps the ordinary committed and pending
                // generations; the two live captured windows' excess over
                // them at the depth policy's worst decode width is charged
                // once per engine.
                let windows = CBv2MTPAllocationLimits.capturedWindowGenerations(
                    config, perRequest: CBv2RecurrentStateSpec.maximumLiveGenerations)
                let (owner, ownerOverflow) = perGeneration.multipliedReportingOverflow(by: windows)
                ownerWindowBytes = ownerOverflow ? Int.max : owner
                generations = CBv2RecurrentStateSpec.maximumLiveGenerations
                countOverflow = false
            } else if capturedContinuationHeadroom {
                // A committed prefix is a view retaining the previous whole
                // window. Its successor builds another whole captured stack.
                let (width, widthOverflow) = recurrentDepth.addingReportingOverflow(1)
                let (count, overlapOverflow) = width.multipliedReportingOverflow(by: 2)
                generations = count
                countOverflow = widthOverflow || overlapOverflow
            } else {
                (generations, countOverflow) = CBv2RecurrentStateSpec.maximumLiveGenerations
                    .addingReportingOverflow(extraGenerations)
            }
            let (bytes, byteOverflow) = perGeneration.multipliedReportingOverflow(by: generations)
            admissionConfig.fixedBytesPerRequest = countOverflow || byteOverflow ? Int.max : bytes
            if boundedDrafter != nil {
                // Keep caller-owned fixed state as well as the resolved target
                // recurrence generations. No old-drafter behavior changes.
                admissionConfig.fixedBytesPerRequest =
                    CBv2MTPBoundedAdmission.add(
                        admissionConfig.fixedBytesPerRequest, callerFixedBytes) ?? Int.max
            }
        }
        var boundedResolution: CBv2MTPAdmissionResolution?
        var sequenceScaledDraftSpecs: [CBv2AuxiliaryAllocationSpec]?
        if let boundedDrafter {
            // SchedulerV2.config is an immutable value copy. Neither runtime
            // KV re-slicing nor the optional mixed-step cap can grow this work
            // budget. Larger max-batched/solo stripes require engine rebuild.
            let limits = CBv2MTPAllocationLimits(
                maximumPrefillTokens: max(
                    schedulerConfig.maxBatchedTokensPerStep,
                    schedulerConfig.soloPrefillStripeTokens ?? 0),
                maximumDraftTokens: mtpDriver?.config.fixedDraftTokens
                    ?? mtpDriver?.config.maxDraftTokens ?? 0,
                maximumWindowPositions: roundBounds?.positions,
                maximumRoundDraftSteps: roundBounds?.steps,
                maximumHistoryCopies: mtpDriver.map {
                    CBv2MTPAllocationLimits.historyCopies(
                        $0.config, requests: schedulerConfig.maxConcurrentRequests)
                },
                maximumRoundDepth: mtpDriver.map {
                    CBv2MTPAllocationLimits.roundDepth(
                        $0.config, requests: schedulerConfig.maxConcurrentRequests)
                })
            let resolution = CBv2MTPBoundedAdmission.resolve(
                spec: boundedDrafter.boundedRequestAllocation(limits: limits),
                limits: limits, policy: allocationPolicy)
            boundedResolution = CBv2MTPBoundedAdmission.apply(resolution, to: &admissionConfig)
            if let scaled = boundedDrafter as? any CBv2MTPSequenceScaledAllocationProviding,
                let applied = boundedResolution
            {
                // State that grows with the request is charged per reserved token.
                sequenceScaledDraftSpecs = scaled.boundedRequestTokenAllocation(limits: limits)
                boundedResolution = CBv2MTPBoundedAdmission.applyTokenAllocation(
                    specs: sequenceScaledDraftSpecs, policy: allocationPolicy,
                    resolution: applied, to: &admissionConfig)
                if case .bounded(var value)? = boundedResolution {
                    if let total = CBv2MTPBoundedAdmission.add(value.ownerBytes, ownerWindowBytes),
                        ownerWindowBytes < Int.max
                    {
                        value.ownerBytes = total
                        boundedResolution = .bounded(value)
                    } else {
                        admissionConfig.fixedBytesPerRequest = Int.max
                        boundedResolution = .unavailable(.chargeOverflow)
                    }
                }
            }
            CBv2MTPBoundedAdmission.preserveCallerProjectionForTarget(
                model: model, config: &admissionConfig)
        } else {
            admissionConfig.auxiliaryBytesPerToken =
                fixedTargetOnly ? 0 : (mtpDriver?.drafter.requestStateBytesPerToken ?? 0)
            admissionConfig.auxiliaryTokenGranularity =
                fixedTargetOnly ? 1 : (mtpDriver?.drafter.requestStateTokenGranularity ?? 1)
            admissionConfig.auxiliaryTokenAllocationPadding =
                fixedTargetOnly ? 0 : (mtpDriver?.drafter.requestStateTokenAllocationPadding ?? 0)
        }
        if boundedDrafter == nil, let allocationPolicy, admissionConfig.auxiliaryBytesPerToken > 0 {
            // Unknown stateful drafters get the conservative one-byte fragmented
            // envelope until they declare their independent allocation geometry.
            let specs =
                mtpDriver?.drafter.requestStateAllocationSpecs ?? [
                    CBv2AuxiliaryAllocationSpec(
                        bytesPerToken: 1, allocationCount: admissionConfig.auxiliaryBytesPerToken,
                        tokenGranularity: admissionConfig.auxiliaryTokenGranularity,
                        tokenPadding: admissionConfig.auxiliaryTokenAllocationPadding,
                        partitioned: true)
                ]
            if let projection = CBv2AuxiliaryAllocationProjection(
                policy: allocationPolicy, buffers: specs),
                !specs.isEmpty
            {
                admissionConfig.auxiliaryAllocationProjection = projection
            } else {
                admissionConfig.fixedBytesPerRequest = Int.max
            }
        }
        CBv2TargetAuxiliaryAdmission.apply(
            model: model, config: &admissionConfig, policy: allocationPolicy,
            draftSpecs: boundedDrafter != nil
                ? sequenceScaledDraftSpecs
                : (fixedTargetOnly ? [] : mtpDriver?.drafter.requestStateAllocationSpecs))
        // Optional grouping uses the same admission and exact cache owner.
        // Wider defaults are tentative scalar copies until the final install;
        // every refusal retains the original scheduler and all original charges.
        var blockBatchBudget: MiMoV26BlockBatchBudget?
        var blockBatchReason: String? = "not_requested"
        if MiMoV26BlockBatchAttention.requested {
            blockBatchReason = "unsupported_model_or_policy"
            if MiMoV26NAXAttention.requested, CBv2AttentionV1.queryBlockSize == 128,
                let owner = model as? any MiMoV26BlockBatchAllocatingModel,
                let layers = owner.cbv2MiMoBlockBatchLayerCount
            {
                blockBatchReason = "unsupported_device"
                if MiMoV26NAXGatherQMM.gpuStream(.default), MiMoV26NAXGatherQMM.naxAvailable {
                    blockBatchReason = "unavailable_scratch_bound"
                    if let policy = allocationPolicy ?? Memory.allocationFootprintPolicy() {
                        let originalWidth = max(
                            schedulerConfig.prefillChunkSize,
                            max(
                                schedulerConfig.maxBatchedTokensPerStep,
                                schedulerConfig.soloPrefillStripeTokens ?? 0))
                        // Paging/checkpoint profiles keep their issued envelope.
                        // A genuine managed-media engine may widen TEXT requests;
                        // its actual media requests retain their previous stripe
                        // through the shared scheduler/projection ceiling below.
                        let mayWiden =
                            automaticMiMoPrefill && nativeExecutionContract != nil
                            && !(backend is PagedKVBackend)
                            && !schedulerConfig.enablePrefixCache && prefixCache == nil
                            && hybridPrefixCache == nil && completePrefixCache == nil
                            && (mtpDriver == nil || fixedTargetOnly || boundedDrafter != nil)
                        let maximum = (model as? any MiMoV26PrefillDefaultProviding)?
                            .cbv2MiMoAutomaticPrefillMaximumTokens
                        let wider = MiMoV26PrefillPolicy.widerWidths(
                            requested: mayWiden, naxAvailable: true,
                            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
                            maximumTokens: maximum, originalWidth: originalWidth)
                        for width in wider + [originalWidth] {
                            var candidateScheduler = schedulerConfig
                            var candidateAdmission = admissionConfig
                            var candidateResolution = boundedResolution
                            if width > originalWidth {
                                candidateScheduler.soloPrefillStripeTokens = width
                                if let boundedDrafter {
                                    guard case .bounded(let previous)? = boundedResolution else {
                                        continue
                                    }
                                    let limits = CBv2MTPAllocationLimits(
                                        maximumPrefillTokens: max(
                                            candidateScheduler.maxBatchedTokensPerStep,
                                            candidateScheduler.soloPrefillStripeTokens ?? 0),
                                        maximumDraftTokens: mtpDriver?.config.fixedDraftTokens
                                            ?? mtpDriver?.config.maxDraftTokens ?? 0)
                                    let resolution = CBv2MTPBoundedAdmission.resolve(
                                        spec: boundedDrafter.boundedRequestAllocation(
                                            limits: limits),
                                        limits: limits, policy: allocationPolicy)
                                    // Only a fixed charge is replaced here.
                                    guard case .bounded(let replacement) = resolution,
                                        previous.auxiliaryBytesPerToken == 0,
                                        replacement.auxiliaryBytesPerToken == 0,
                                        let fixed = MiMoV26PrefillPolicy.replacingMTPCharge(
                                            current: candidateAdmission.fixedBytesPerRequest,
                                            previous: previous.fixedBytesPerRequest,
                                            replacement: replacement.fixedBytesPerRequest)
                                    else { continue }
                                    candidateAdmission.fixedBytesPerRequest = fixed
                                    candidateResolution = resolution
                                }
                            }
                            guard
                                let candidate = try? MiMoV26BlockBatchBudget(
                                    engineID: nativeID,
                                    model: model, backend: backend, cacheProvider: cacheProvider,
                                    maximumQueries: width, layerCount: layers, policy: policy),
                                let charged = MiMoV26PrefillPolicy.addingGroupedCharge(
                                    to: candidateAdmission,
                                    scratchBytes: candidate.fixedRequestBytes,
                                    capacityBytes: backend.bytesCapacity)
                            else { continue }
                            if let budget = miMoPrefillMemoryBudget,
                                !budget.admits(
                                    fixedBytesPerRequest: charged.fixedBytesPerRequest,
                                    concurrency: candidateScheduler.maxConcurrentRequests,
                                    capacityBytes: backend.bytesCapacity,
                                    watermarkFraction: charged.watermarkFraction)
                            {
                                blockBatchReason = "insufficient_concurrent_memory_budget"
                                continue
                            }
                            guard owner.cbv2TryInstallBlockBatchBudget(candidate) else {
                                blockBatchReason = "unassociated_or_already_bound_resources"
                                break
                            }
                            if width > originalWidth {
                                // Install succeeded. Capture the actual previous
                                // media policy, including nil/plain and an existing
                                // stricter ceiling, before publishing the text width.
                                candidateScheduler.soloPrefillStripeMediaCeiling =
                                    schedulerConfig.resolvedSoloPrefillStripeTokens(
                                        isMultimodal: true)
                                    ?? schedulerConfig.prefillChunkSize
                            }
                            schedulerConfig = candidateScheduler
                            admissionConfig = charged
                            boundedResolution = candidateResolution
                            blockBatchBudget = candidate
                            blockBatchReason = nil
                            break
                        }
                    }
                }
            }
        }
        // Model-mandated partitions take precedence over a template hint.
        if let grid = schedulerConfig.canonicalPrefillGridTokens,
            grid <= 0 || grid > schedulerConfig.maxBatchedTokensPerStep
                || modelCapabilities.prefillChunkAlignment != nil
                || modelCapabilities.requiresFixedPrefillChunkGrid
                || modelCapabilities.prefillPartitionIgnoresCompany
                || ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_CANONICAL_PREFILL"] == "0"
        {
            schedulerConfig.canonicalPrefillGridTokens = nil
            schedulerConfig.canonicalBoundaryRule = nil
        }
        self.schedulerConfig = schedulerConfig
        // MiMo target-only EXTRA scratch is independent of the assistant bound.
        // Charge every request conservatively; only a real admitted verification
        // scope can use it. Direct adapters/untracked engines remain unarmed.
        var rectangularDenseBudget: MiMoV26RectangularDenseBudget?
        if nativeCompletionTracking,
            mtpDriver?.config.verificationMode == .rectangular,
            nativeExecutionContract?.mtpVerificationMode == .rectangular,
            let owner = model as? any MiMoV26RectangularDenseAllocatingModel,
            let spec = owner.cbv2MiMoRectangularDenseScratch,
            let policy = allocationPolicy ?? Memory.allocationFootprintPolicy(),
            let candidate = try? MiMoV26RectangularDenseBudget(
                engineID: nativeID,
                model: model, backend: backend, cacheProvider: cacheProvider,
                spec: spec, policy: policy),
            let total = CBv2MTPBoundedAdmission.add(
                admissionConfig.fixedBytesPerRequest,
                candidate.fixedRequestBytes),
            total < backend.bytesCapacity,
            miMoPrefillMemoryBudget?.admits(
                fixedBytesPerRequest: total,
                concurrency: schedulerConfig.maxConcurrentRequests,
                capacityBytes: backend.bytesCapacity,
                watermarkFraction: admissionConfig.watermarkFraction) != false
        {
            admissionConfig.fixedBytesPerRequest = total
            rectangularDenseBudget = candidate
        }
        self.rectangularDenseBudget = rectangularDenseBudget
        // Native MiMo's rectangular verify reproduces serial decode only through
        // the admitted scalar-dense scratch; without it the bulk trunk would
        // score drafts with different reductions. A tracked (serving) engine
        // never drafts in that state; untracked test engines keep the bulk path.
        if nativeCompletionTracking, rectangularDenseBudget == nil,
            mtpDriver?.config.verificationMode == .rectangular,
            model is any MiMoV26RectangularDenseAllocatingModel
        {
            mtpDriver?.suppressSpeculativeRounds(reason: "rectangular_exact_scratch_unavailable")
        }
        self.rectangularDenseScratchBytes = rectangularDenseBudget?.fixedRequestBytes ?? 0
        self.groupedPrefillScratchBytes = blockBatchBudget?.fixedRequestBytes ?? 0
        self.groupedPrefillInactiveReason = blockBatchReason
        if boundedResolution != nil, admissionConfig.fixedBytesPerRequest == Int.max {
            if case .bounded? = boundedResolution {
                boundedResolution = .unavailable(.chargeOverflow)
            }
        }
        self.resolvedMTPAdmission = boundedResolution
        self.resolvedFixedBytesPerRequest = admissionConfig.fixedBytesPerRequest
        self.resolvedAuxiliaryBytesPerToken = admissionConfig.auxiliaryBytesPerToken
        let admission = AdmissionV2(
            layerKinds: layerKinds, bytesCapacity: backend.bytesCapacity,
            config: admissionConfig, residency: backend.kvResidency,
            processMemoryOwner: processMemoryOwner)
        self.admission = admission
        if let driver = mtpDriver,
            driver.drafter is any CBv2AdmittedMTPRequestStatefulDrafter,
            let targetIdentity = driver.model.mtpTargetIdentity,
            case .bounded(let resolved)? = boundedResolution,
            let policy = allocationPolicy
        {
            driver.admittedMTPBindingIssuer = CBv2MTPAdmissionIssuer(
                admission: admission, target: targetIdentity,
                drafter: ObjectIdentifier(driver.drafter), resolved: resolved, policy: policy)
        }
        let segmentedPool = (backend as? PagedKVBackend)?.pool
        let nativePagedSerialMTP =
            nativeCompletionTracking
            && nativeExecutionContract?.supportsNativePagedSerialMTP == true
            && (backend as? PagedKVBackend)?.nativeModelBinding?.supportsNativeMTP == true
            && mtpDriver?.config.verificationMode == .serialTarget
            && mtpConfig.verificationMode == .serialTarget
            && mtpConfig.maxSpeculativeBatch == 1
            && CBv2NativeMTPDepth.supported.contains(mtpConfig.maxDraftTokens)
            && ((backend as? PagedKVBackend)?.nativeModelBinding?.isGLM5Next != true
                || (mtpConfig.maxDraftTokens == 1 && mtpDriver?.config.maxDraftTokens == 1
                    && mtpDrafter is any CBv2AdmittedMTPRequestStatefulDrafter
                    && mtpDriver?.admittedMTPBindingIssuer != nil))
        // Only the GLM page bank issued for its rectangular profile verifies a
        // captured window; its recurrent target must expose that exact seam.
        let nativePagedRectangularMTP =
            nativeCompletionTracking
            && nativeExecutionContract?.supportsNativePagedRectangularMTP == true
            && (backend as? PagedKVBackend)?.nativeModelBinding?.supportsRectangularMTP == true
            && mtpDriver?.config.verificationMode == .rectangular
            && mtpConfig.verificationMode == .rectangular
            && CBv2NativeMTPBatch.rectangular.contains(mtpConfig.maxSpeculativeBatch)
            && CBv2NativeMTPDepth.supported.contains(mtpConfig.maxDraftTokens)
            && CBv2NativeMTPDepth.supported.contains(mtpDriver?.config.maxDraftTokens ?? 0)
            && mtpDrafter is any CBv2AdmittedMTPRequestStatefulDrafter
            && mtpDriver?.admittedMTPBindingIssuer != nil
            && (model as? any CBv2RecurrentMTPSteppableModel)?.supportsCapturedVerifyWindow == true
        let nativePagedMTP = nativePagedSerialMTP || nativePagedRectangularMTP
        let nativePagedPrefixBinding: CBv2NativePagedModelBinding? = {
            guard nativeCompletionTracking, schedulerConfig.enablePrefixCache,
                nativeExecutionContract?.supportsNativePagedTarget == true,
                nativeExecutionContract?.supportsNativeCompletePrefix == true,
                mtpDrafter == nil || nativePagedMTP,
                let store = completePrefixCache as? any CBv2NativeCompletePrefixCache,
                let binding = (backend as? PagedKVBackend)?.nativeModelBinding
            else { return nil }
            do {
                try binding.validateCompletePrefix(
                    store: store, identity: store.identity,
                    assistant: mtpDrafter.map { $0 as AnyObject },
                    processMemoryOwner: processMemoryOwner)
                return binding
            } catch { return nil }
        }()
        if segmentedPool?.segmentGrant != nil {
            segmentedPool?.bindAdmission(admission)
        }
        if let pool = segmentedPool, pool.usesStepOwnedAttention {
            let glmTargetOnlyPrefix =
                !nativeCompletionTracking && mtpDrafter == nil
                && completePrefixCache != nil && modelCapabilities.supportsRecurrentCheckpointReuse
                && (backend as? PagedKVBackend)?.glm5NextModelBinding?.matches(
                    (model as? any CBv2MTPSteppableModel)?.mtpTargetIdentity
                        ?? ObjectIdentifier(model)) == true
            let maximumQuery = max(
                schedulerConfig.maxBatchedTokensPerStep,
                schedulerConfig.soloPrefillStripeTokens ?? 0)
            if processMemoryOwner == nil {
                pool.attentionWorkEngineRefusal =
                    "step-owned paging requires a real native process-memory owner"
            } else if let limits = pool.config.gatheredAttention,
                schedulerConfig.maxConcurrentRequests <= limits.maximumBatchSize,
                maximumQuery <= limits.maximumQueryTokens,
                layerKinds.allSatisfy({ $0.headDim != $0.valueHeadDim }),
                mtpDrafter == nil || nativePagedMTP,
                nativePagedPrefixBinding != nil || glmTargetOnlyPrefix
                    || (!schedulerConfig.enablePrefixCache && completePrefixCache == nil),
                prefixCache == nil, hybridPrefixCache == nil,
                pool.attentionWorkCaches.count == layerKinds.count
            {
                // Both scheduler envelopes are immutable copies. A larger
                // batch/solo stripe requires rebuilding and re-resolving.
                if pool.attentionWorkEngineRefusal == nil,
                    let glm = (backend as? PagedKVBackend)?.glm5NextModelBinding
                {
                    // One row's query per step: its prefill chunk or solo
                    // stripe, or an MTP verification of 1 + draft tokens.
                    let rowTokens = max(
                        schedulerConfig.prefillChunkSize,
                        schedulerConfig.soloPrefillStripeTokens ?? 0,
                        mtpDrafter == nil ? 1 : 1 + mtpConfig.maxDraftTokens)
                    do {
                        try glm.validateStepEnvelope(
                            maximumRequests: schedulerConfig.maxConcurrentRequests,
                            maximumStepTokens: maximumQuery, maximumRowTokens: rowTokens,
                            admissibleBytes: admission.admissibleBytesCapacity,
                            admittedBytesPerContextToken: glm5NextAdmittedBytesPerContextToken)
                    } catch {
                        pool.attentionWorkEngineRefusal =
                            "GLM worst-case step scratch exceeds the engine envelope (\(error)); reduce the context, step tokens or concurrency"
                    }
                }
                pool.attentionWorkEnginePrepared = pool.attentionWorkEngineRefusal == nil
            } else {
                pool.attentionWorkEngineRefusal =
                    "step-owned paging envelope/cache bank or MTP/prefix composition is unqualified"
            }
        }
        let gauges = CBv2EngineGauges(
            kvBytesCapacity: backend.bytesCapacity,
            kvBytesBackendCapacity: backend.bytesCapacity,
            kvBytesReserved: segmentedPool?.segmentGrant != nil ? admission.bytesReserved : 0,
            pagedStorage: (backend as? PagedKVBackend)?.pool.segmentStorageSnapshot)
        self.gauges = gauges
        let mtpInactiveReason: String?
        if mtpDriver != nil {
            mtpInactiveReason = nil
        } else if mtpDrafter == nil {
            mtpInactiveReason = "no drafter supplied"
        } else if !mtpConfig.enabled {
            mtpInactiveReason = "configuration disabled"
        } else if !CBv2MTPConfig.envEnabled {
            mtpInactiveReason = "DARKBLOOM_CBV2_MTP kill switch"
        } else if !samplerSupportsMTP {
            mtpInactiveReason =
                "sampler \(type(of: sampler)) is not proven argmax-equivalent"
        } else if mtpDrafter?.requiresExactAcceptance == true, mtpConfig.acceptance != .exact {
            mtpInactiveReason = "drafter requires exact acceptance"
        } else if !assistantTablesFit {
            mtpInactiveReason = "drafter token tables do not fit the target's output"
        } else {
            mtpInactiveReason =
                "model/drafter pair cannot prove matching MTP target identity or capture layers"
        }
        self.mtpInactiveReason = mtpInactiveReason
        if mtpDrafter != nil, mtpConfig.enabled, let mtpInactiveReason {
            log.info(
                "CBv2 MTP inactive despite a bound drafter: \(mtpInactiveReason, privacy: .public) — plain decode"
            )
        }
        // Mixed-step prefill quota (opt-in, default OFF ⇒ byte-identical
        // planning). When set, a step that also carries decode work admits
        // at most this many PROMPT tokens, so newly arriving prompts cannot
        // park an actively decoding request behind ~1.6s of prefill in one
        // asyncEval/readback boundary. Pure-prefill steps stay uncapped.
        let scheduler = SchedulerV2(config: schedulerConfig, capacity: admission)
        scheduler.reserveFullSequenceTokens = segmentedPool?.segmentGrant != nil
        scheduler.prefillChunkAlignment = modelCapabilities.prefillChunkAlignment
        scheduler.fixedPrefillChunkGrid =
            modelCapabilities.prefillChunkAlignment == nil
                && modelCapabilities.requiresFixedPrefillChunkGrid
            ? schedulerConfig.prefillChunkSize : nil
        if modelCapabilities.prefillChunkAlignment == nil,
            modelCapabilities.prefillPartitionIgnoresCompany,
            !modelCapabilities.requiresFixedPrefillChunkGrid
        {
            // The stripe a lone request took becomes every request's grid,
            // so a lone request keeps its partition and a batched one matches it.
            scheduler.fixedPrefillChunkGrid =
                schedulerConfig.resolvedSoloPrefillStripeTokens(isMultimodal: false)
                ?? schedulerConfig.prefillChunkSize
            scheduler.disarmsSoloStripe = true
            if mtpDriver?.tracksPersistentHistory == true,
                scheduler.fixedPrefillChunkGrid == 2048 || scheduler.fixedPrefillChunkGrid == 4096
            {
                scheduler.mixedPrefillLayers = modelCapabilities.mixedPrefillLayers
            }
        }
        if let cap = schedulerConfig.prefillHoldWaitersCap {
            log.info(
                "CBv2 prefill hold waiters cap: \(cap, privacy: .public) steps")
        }
        if schedulerConfig.mixedStepPrefillTokenCap == nil,
            let raw = ProcessInfo.processInfo.environment[
                "DARKBLOOM_CBV2_MIXED_PREFILL_CAP"],
            let cap = Int(raw), cap >= 0
        {
            scheduler.mixedStepPrefillTokenCap = cap
            log.info(
                "CBv2 mixed-step prefill cap: \(cap, privacy: .public) tokens")
        }
        if let cap = schedulerConfig.multiDecodeHoldCap {
            log.info(
                "CBv2 multi-decode hold cap: \(cap, privacy: .public) steps")
        }
        if schedulerConfig.decodePriorityEnabled {
            log.info(
                "CBv2 decode priority active: maxRows=\(schedulerConfig.prefillDecodeMaxRows ?? 0, privacy: .public) budget=\(schedulerConfig.prefillDecodeBudget ?? 0, privacy: .public)"
            )
        }
        if let budget = schedulerConfig.prefillDecodeBudget {
            log.info(
                "CBv2 prefill-decode budget: budget=\(budget, privacy: .public) fixed=\(schedulerConfig.decodeFixedCost, privacy: .public) row=\(schedulerConfig.decodeRowCost, privacy: .public) token=\(schedulerConfig.prefillTokenCost, privacy: .public)"
            )
        }
        // Prove every range through the checkpoint, including inherited ranges.
        let checkpointGrid =
            modelCapabilities.authenticatesCheckpointGrid
            ? scheduler.fixedPrefillChunkGrid : nil
        scheduler.projectsCheckpointGrid = checkpointGrid != nil
        let fullRecurrentCheckpointEligible =
            modelCapabilities.supportsRecurrentCheckpointReuse
            && (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
            && !layerKinds.isEmpty
            && layerKinds.allSatisfy { kind in
                if case .full = kind.attention { return kind.sharesKVWithLayer == nil }
                return false
            }
            && (!(mtpDriver?.tracksPersistentHistory ?? false)
                || mtpDriver?.drafter is any CBv2MTPPrefixCheckpointDrafter)
            && schedulerConfig.enablePrefixCache
            // A solo stripe gives a cold prompt a partition other than the
            // chunk grid that chunk-aligned checkpoints assume.
            && (!modelCapabilities.alignsRecurrentCheckpointsToPrefillChunks
                || schedulerConfig.resolvedSoloPrefillStripeTokens(isMultimodal: false) == nil)
        // Recurrent state beside sliding-window attention: windowed rows keep
        // the historical window export, the state follows the target tensors.
        let windowedRecurrentCheckpointEligible =
            !fullRecurrentCheckpointEligible
            && modelCapabilities.supportsRecurrentCheckpointReuse
            && (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
            && layerKinds.contains { kind in
                if case .slidingWindow = kind.attention { return true }
                return false
            }
            && layerKinds.allSatisfy { kind in
                kind.sharesKVWithLayer == nil && kind.valueHeadDim == kind.headDim
                    && kind.qwen4IndexerCompressRatio == nil && !kind.isBidirectional
            }
            && (!(mtpDriver?.tracksPersistentHistory ?? false)
                || mtpDriver?.drafter is any CBv2HistoricalMTPPrefixCheckpointCoding)
            && checkpointQuantization == nil
            && (backend as? PagedKVBackend)?.nativeModelBinding == nil
            && schedulerConfig.enablePrefixCache
            // Grid-cut stripes keep the chunk-aligned boundaries.
            && (!modelCapabilities.alignsRecurrentCheckpointsToPrefillChunks
                || modelCapabilities.requiresFixedPrefillChunkGrid
                || schedulerConfig.resolvedSoloPrefillStripeTokens(isMultimodal: false) == nil)
        let hybridEligible =
            fullRecurrentCheckpointEligible
            && ((backend.prefixReuseBackend == .contiguousUnquantized
                && !backend.requiresMaterializedSnapshots)
                || (hybridPrefixCache?.permitsPagedStorage == true
                    && Self.hostsPagedHybridBank(backend)))
        let pagedCheckpointConfig = segmentedPool.flatMap { pool -> PagedKVPoolConfig? in
            guard pool.segmentGrant != nil, pool.config.layerDTypes != nil else { return nil }
            return pool.config
        }
        self.hybridPrefixCache =
            hybridEligible
            ? hybridPrefixCache.flatMap { $0.isValid ? CBv2HybridPrefixCache(config: $0) : nil }
            : nil
        self.hybridPrefixReuseBackend = backend.prefixReuseBackend
        if fullRecurrentCheckpointEligible, hybridEligible || pagedCheckpointConfig != nil,
            let completePrefixCache,
            let recurrentSpec = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec,
            let kvDTypes = (model as? any CBv2CompleteCheckpointKVTypeProviding)?
                .cbv2CompleteCheckpointKVDTypes,
            kvDTypes.count == layerKinds.count,
            let qwen4Geometries = Self.checkpointQwen4Geometries(
                model: model, layerKinds: layerKinds),
            pagedCheckpointConfig == nil || kvDTypes == segmentedPool?.layerDTypes,
            !(mtpDriver?.tracksPersistentHistory ?? false)
                || mtpDriver?.drafter is any CBv2MTPPrefixCheckpointCoding,
            (backend as? PagedKVBackend)?.nativeModelBinding?.isGLM5Next != true
                || nativePagedPrefixBinding != nil
        {
            let codec = CBv2CompleteCheckpointCodec(
                identity: completePrefixCache.identity, layerKinds: layerKinds,
                recurrentSpec: recurrentSpec, kvDTypes: kvDTypes,
                assistant: mtpDriver?.tracksPersistentHistory == true
                    ? mtpDriver?.drafter as? any CBv2MTPPrefixCheckpointCoding : nil,
                admission: admission, pagedConfig: pagedCheckpointConfig,
                checkpointQuantization: checkpointQuantization,
                qwen4Geometries: qwen4Geometries,
                nativePagedBinding: nativePagedPrefixBinding,
                glm5NextBackend: backend as? PagedKVBackend,
                historicalPrefillPolicy: checkpointGrid.map { .fixed($0) } ?? .ordinary)
            self.completePrefixCache = completePrefixCache
            self.completeCheckpointCodec = codec
            self.completeCheckpointCapture = .init(codec: codec, store: completePrefixCache)
        } else if let types = contiguousCheckpointTypes, let completePrefixCache {
            let codec = CBv2CompleteCheckpointCodec(
                identity: completePrefixCache.identity, layerKinds: layerKinds,
                recurrentSpec: nil, kvDTypes: types,
                assistant: mtpDriver?.tracksPersistentHistory == true
                    ? mtpDriver?.drafter as? any CBv2HistoricalMTPPrefixCheckpointCoding : nil,
                admission: admission, checkpointQuantization: checkpointQuantization,
                contiguousHistorical: true)
            self.completePrefixCache = completePrefixCache
            self.completeCheckpointCodec = codec
            self.completeCheckpointCapture = .init(codec: codec, store: completePrefixCache)
        } else if let nativePagedPrefixBinding, let completePrefixCache,
            let pagedCheckpointConfig, let segmentedPool
        {
            let codec = CBv2CompleteCheckpointCodec(
                identity: completePrefixCache.identity,
                layerKinds: layerKinds, recurrentSpec: nil, kvDTypes: segmentedPool.layerDTypes,
                assistant: mtpDriver?.tracksPersistentHistory == true
                    ? mtpDriver?.drafter as? any CBv2HistoricalMTPPrefixCheckpointCoding : nil,
                admission: admission, pagedConfig: pagedCheckpointConfig,
                checkpointQuantization: checkpointQuantization,
                nativePagedBinding: nativePagedPrefixBinding)
            self.completePrefixCache = completePrefixCache
            self.completeCheckpointCodec = codec
            self.completeCheckpointCapture = .init(codec: codec, store: completePrefixCache)
        } else if windowedRecurrentCheckpointEligible, let completePrefixCache,
            let pagedCheckpointConfig, pagedCheckpointConfig.quantization == nil,
            let segmentedPool,
            let recurrentSpec = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec,
            (try? CBv2HistoricalAttentionLayout(
                layerKinds: layerKinds, dtypes: segmentedPool.layerDTypes)) != nil,
            case let codec = CBv2CompleteCheckpointCodec(
                identity: completePrefixCache.identity, layerKinds: layerKinds,
                recurrentSpec: recurrentSpec, kvDTypes: segmentedPool.layerDTypes,
                assistant: mtpDriver?.tracksPersistentHistory == true
                    ? mtpDriver?.drafter as? any CBv2HistoricalMTPPrefixCheckpointCoding : nil,
                admission: admission, pagedConfig: pagedCheckpointConfig,
                historicalRecurrent: true),
            codec.historicalRecurrent
        {
            self.completePrefixCache = completePrefixCache
            self.completeCheckpointCodec = codec
            self.completeCheckpointCapture = .init(codec: codec, store: completePrefixCache)
        } else if schedulerConfig.enablePrefixCache,
            (model as? any CBv2HistoricalAttentionCheckpointProviding)?
                .cbv2SupportsHistoricalAttentionCheckpoint == true,
            (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec == nil,
            !(mtpDriver?.checkpointsRequireAssistantHistory ?? false),
            let completePrefixCache, let pagedCheckpointConfig, let segmentedPool,
            (try? CBv2HistoricalAttentionLayout(
                layerKinds: layerKinds, dtypes: segmentedPool.layerDTypes)) != nil
        {
            // The caller explicitly supplied a durable store. Observed native
            // storage dtypes, including borrower rows, define this loaded codec.
            let needsGrid =
                (model as? any CBv2HistoricalAttentionCheckpointProviding)?
                .cbv2RequiresHistoricalPrefillGrid == true
            let policy = CBv2CompleteCheckpointCodec.HistoricalPrefillPolicy.select(
                schedulerConfig, needsGrid: needsGrid, hasMTP: mtpDriver != nil,
                quantizedCheckpoint: checkpointQuantization != nil,
                quantizedPages: pagedCheckpointConfig.quantization != nil)
            if policy == .recompute {
                // Do not bind a store whose codec skips every capture and rejects
                // every restore: leaving completePrefixCache nil lets callers
                // (e.g. EngineV2Bridge) close the store instead of advertising an
                // inactive ready tier.
                log.info(
                    "CBv2 complete prefix cache disabled: HistoricalPrefillPolicy.recompute (maxConcurrentRequests=\(schedulerConfig.maxConcurrentRequests, privacy: .public))"
                )
                self.completePrefixCache = nil
                self.completeCheckpointCodec = nil
                self.completeCheckpointCapture = nil
            } else {
                let codec = CBv2CompleteCheckpointCodec(
                    identity: completePrefixCache.identity, layerKinds: layerKinds,
                    recurrentSpec: nil, kvDTypes: segmentedPool.layerDTypes,
                    assistant: nil, admission: admission, pagedConfig: pagedCheckpointConfig,
                    checkpointQuantization: checkpointQuantization,
                    historicalPrefillPolicy: policy)
                self.completePrefixCache = completePrefixCache
                self.completeCheckpointCodec = codec
                self.completeCheckpointCapture = .init(codec: codec, store: completePrefixCache)
            }
        } else {
            self.completePrefixCache = nil
            self.completeCheckpointCodec = nil
            self.completeCheckpointCapture = nil
        }
        let nativePrefix =
            nativeCompletionTracking
            && nativeExecutionContract?.supportsNativeCompletePrefix == true
            && completePrefixCache is any CBv2NativeCompletePrefixCache
            && self.completeCheckpointCodec != nil && self.completeCheckpointCapture != nil
            && schedulerConfig.enablePrefixCache
        self.nativeCompletePrefixContract = nativePrefix ? nativeExecutionContract : nil
        let nativePagedTarget =
            nativeCompletionTracking
            && nativeExecutionContract?.supportsNativePagedTarget == true
            && (backend as? PagedKVBackend)?.nativeModelBinding != nil
            && (mtpDrafter == nil || nativePagedMTP)
            && ((nativePrefix && nativePagedPrefixBinding != nil)
                || (!schedulerConfig.enablePrefixCache && completePrefixCache == nil))
            && prefixCache == nil && hybridPrefixCache == nil
            && processMemoryOwner != nil
        let nativeGLMTarget =
            nativePagedTarget
            && (backend as? PagedKVBackend)?.nativeModelBinding?.isGLM5Next == true
            && (nativeExecutionContract?.supportsNativePagedSerialMTP == true
                || nativeExecutionContract?.supportsNativePagedRectangularMTP == true)
            && (model as? any CBv2RecurrentMTPSteppableModel)?.recurrentStateSpec != nil
        let nativeState: CBv2NativeShutdownState?
        if nativeCompletionTracking {
            // The package-issued contract binds the actual strict-loaded MiMo
            // model/assistant/backend/cache bank, not names or a generic marker.
            // Tokenizer/detokenizer and policy callbacks must remain host-only.
            let consumersSupported =
                prefixCache == nil && hybridPrefixCache == nil
                && (nativePrefix
                    || (completePrefixCache == nil && !schedulerConfig.enablePrefixCache))
                && (!(backend is PagedKVBackend) || nativePagedTarget)
                && (nativePrefix || nativePagedTarget || processMemoryOwner == nil)
                && (!(model is any CBv2RecurrentSteppableModel) || nativeGLMTarget)
                && (cacheProvider is CBv2LayerCacheBank
                    || nativeExecutionContract?.supportsManagedDecodedMedia == true)
                && (sampler is CBv2DefaultSampler || sampler is CBv2GreedySampler)
                && (detokenizerFactory is CBv2NullDetokenizerFactory
                    || detokenizerFactory is CBv2TextDetokenizerFactory)
                && (mtpDrafter == nil
                    || (mtpDrafter is any CBv2NativeMTPCompletionSplitting
                        && mtpDriver != nil
                        && (mtpConfig.verificationMode == .serialTarget
                            || mtpConfig.verificationMode == .rectangular)
                        && mtpDriver?.config.verificationMode == mtpConfig.verificationMode
                        && nativeExecutionContract?.mtpVerificationMode
                            == mtpConfig.verificationMode
                        && (mtpConfig.maxSpeculativeBatch == 1
                            || (nativePagedRectangularMTP
                                && CBv2NativeMTPBatch.rectangular.contains(
                                    mtpConfig.maxSpeculativeBatch)))
                        && CBv2NativeMTPDepth.supported.contains(mtpConfig.maxDraftTokens)))
            let exact =
                consumersSupported
                && (nativeExecutionContract?.consume(
                    model: model,
                    backend: backend, cacheProvider: cacheProvider,
                    assistant: mtpDrafter.map { $0 as AnyObject },
                    mtpVerificationMode: mtpDrafter == nil
                        ? .serialTarget : mtpConfig.verificationMode,
                    completePrefixCache: nativePrefix ? completePrefixCache : nil,
                    processMemoryOwner: processMemoryOwner) ?? false)
            nativeState = .init(
                engineID: nativeID, contractID: nativeExecutionContract?.id, supported: exact)
        } else {
            nativeState = nil
        }
        self.nativeShutdownState = nativeState
        let nativeCleanup: (@Sendable () -> Void)?
        if nativeState != nil {
            nativeCleanup = { admission.closeProcessMemoryOwner() }
        } else {
            nativeCleanup = nil
        }
        self.loop = EngineLoopV2(
            model: model,
            layerKinds: layerKinds,
            backend: backend,
            cacheProvider: cacheProvider,
            sampler: sampler,
            detokenizerFactory: detokenizerFactory,
            scheduler: scheduler,
            capacity: admission,
            prefixCache: activePrefixCache,
            residentPrefixBackend: residentPrefixBackend,
            hybridPrefixCache: self.completePrefixCache == nil
                || modelCapabilities.dualTierCheckpoints
                ? self.hybridPrefixCache : nil,
            completeCheckpointCapture: self.completeCheckpointCapture,
            recurrentCheckpointChunkGrid: checkpointGrid ?? schedulerConfig.canonicalPrefillGridTokens
                ?? ((modelCapabilities.alignsRecurrentCheckpointsToPrefillChunks
                    || modelCapabilities.requiresFixedPrefillChunkGrid)
                    ? schedulerConfig.prefillChunkSize : nil),
            causalMediaCheckpoints: modelCapabilities.supportsCausalMediaCheckpointReuse,
            prefixReuseCapability: prefixReuseCapability,
            nominalFullKVBytesPerToken: admission.fullKVBytesPerToken,
            mtp: mtpDriver,
            config: loopConfig,
            gauges: gauges,
            nativeShutdownState: nativeState,
            blockBatchBudget: blockBatchBudget,
            rectangularDenseBudget: rectangularDenseBudget,
            nativeQuiescentCleanup: nativeCleanup)
        nativeState?.installEngine(self)
        loop.nativeConstrainedMTPVerification =
            nativeState?.supported == true
            && nativeExecutionContract?.supportsConstrainedMTPVerification == true
        if nativePagedTarget, let binding = (backend as? PagedKVBackend)?.nativeModelBinding {
            loop.configureNativePaged(binding: binding, retaining: self)
        }
        if let contract = self.nativeCompletePrefixContract {
            loop.configureNativeCompletePrefix(contract: contract)
        }
        // Certified tokens: build and compile at load, not on the first request.
        if CBv2CertifiedTokenRequest.enabled, sampler is CBv2DefaultSampler,
            let certifying = model as? any CBv2CertifiedTokenModel,
            certifying.cbv2SupportsCertifiedTokens
        {
            certifying.cbv2WarmCertifiedTokens()
        }
        loop.start()
    }

    /// False when the drafter states token tables of its own
    /// (`CBv2MTPAssistantTokenTableProviding`) that do not fit the output of a
    /// model that states its tables (`CBv2TokenTables.assistantFits`).
    static func assistantTokenTablesFit(
        drafter: (any CBv2MTPDrafter)?, model: CBv2SteppableModel
    ) -> Bool {
        guard
            let stated = (drafter as? any CBv2MTPAssistantTokenTableProviding)?
                .cbv2AssistantTokenTables,
            let target = (model as? any CBv2TokenTableProviding)?.cbv2TokenTables
        else { return true }
        return stated.assistantFits(targetLogitsWidth: target.logitsWidth)
    }

    /// Structural safety check for the (backend, prefix-cache) pairing,
    /// enforced by `init` as a precondition: a backend whose donated
    /// snapshot views reference RECYCLABLE storage
    /// (`CBv2KVBackend.requiresMaterializedSnapshots`, e.g. the paged
    /// slabs) must never feed a `PrefixCacheV2` configured with
    /// `materializeOnDonate: false` — its entries would silently decay
    /// into other requests' bytes once the donor's pages are recycled.
    /// Returns the violation description, or nil when the pairing is safe.
    /// Custom `CBv2PrefixCache` implementations cannot be inspected
    /// structurally; they own this obligation themselves (see the
    /// `requiresMaterializedSnapshots` contract doc). Internal so tests
    /// can assert the rule without tripping the precondition.
    static func prefixCachePairingViolation(
        backend: CBv2KVBackend, prefixCache: CBv2PrefixCache?
    ) -> String? {
        guard backend.requiresMaterializedSnapshots,
            let concrete = prefixCache as? PrefixCacheV2,
            !concrete.config.materializeOnDonate
        else { return nil }
        return """
            EngineV2: \(type(of: backend)) donates snapshot views over recyclable \
            storage (requiresMaterializedSnapshots), but the prefix cache is \
            configured with materializeOnDonate: false — cached entries would \
            reference recycled pages. Use materializeOnDonate: true (the default).
            """
    }

    /// Production factories check this before the initializer's invariant.
    /// Recurrent models opt into paging only after their state transactions
    /// are proven, and can require the observed native segmented layout.
    public static func backendCapabilityViolation(
        capabilities: CBv2ModelCapabilities, backend: CBv2KVBackend
    ) -> String? {
        if capabilities.requiresPagedKV, !(backend is PagedKVBackend) {
            return "EngineV2: model requires paged KV; \(type(of: backend)) is refused"
        }
        // A grid cell is one prompt write, and a paged row refuses a windowed
        // write longer than the pool's prefill chunk.
        if let alignment = capabilities.prefillChunkAlignment {
            guard alignment > 0 else {
                return "EngineV2: prefill chunk alignment \(alignment) is not positive"
            }
            if let paged = backend as? PagedKVBackend, paged.pool.config.maxPrefillChunk < alignment
            {
                return
                    "EngineV2: model cuts prompts into \(alignment)-token cells; the paged pool's maxPrefillChunk \(paged.pool.config.maxPrefillChunk) cannot hold one"
            }
        }
        // Packed storage disables legacy prefix reuse, not paged execution.
        guard backend is PagedKVBackend || backend.prefixReuseBackend == .pagedFP16 else {
            return nil
        }
        guard capabilities.supportsPagedKV else {
            return "EngineV2: model capability vetoes paged KV for request-owned recurrent state"
        }
        if capabilities.requiresNativePagedKV {
            guard let paged = backend as? PagedKVBackend,
                paged.pool.config.segmentSizeBytes != nil,
                paged.pool.config.layerDTypes != nil
            else {
                return
                    "EngineV2: model requires segmented paged KV with observed native layer dtypes"
            }
        }
        return nil
    }

    // MARK: Submission preparation

    private func normalizedRequest(_ request: CBv2Request) -> CBv2Request {
        var request = request
        if request.positionState == nil {
            request.positionState = request.multimodal?.positionState
        }
        return request
    }

    private func requireAcceptingSubmissions() throws {
        if nativeShutdownState?.isIncomplete == true {
            throw CBv2NativeShutdownError.operationClosed
        }
        if let reason = pagedAttentionWorkInactiveReason {
            throw CBv2KVError.backendIneligible(reason: reason)
        }
        let rejecting = stateLock.withLock { rejectingSubmissions }
        guard !rejecting else {
            throw CBv2KVError.capacityExhausted(needed: 1, available: 0)
        }
    }

    /// A positioned multimodal request exercises two seams: embedding
    /// prefill and token decode. Structural conformance must prove both, and
    /// runtime-capability adapters must additionally confirm that their
    /// wrapped model implements both. This makes the execution guards
    /// invariant assertions rather than request-dependent fatal paths.
    private static func modelSupportsPositionedForwarding(
        _ model: CBv2SteppableModel
    ) -> Bool {
        guard
            (model as? any CBv2PositionedForwardingCapabilityProviding)?
                .supportsPositionedForwarding == true
        else { return false }

        if let recurrent = model as? any CBv2RecurrentSteppableModel,
            recurrent.recurrentStateSpec != nil
        {
            return model is any CBv2PositionedRecurrentSteppableModel
                && model is any CBv2PositionedMultimodalSteppableModel
        }
        return model is any CBv2PositionedSteppableModel
            && model is any CBv2PositionedEmbeddingSteppableModel
    }

    private func validateRequest(_ request: CBv2Request) throws {
        if request.reasoningBudget != nil {
            guard supportsReasoningBudgets, request.tokenConstraint == nil else {
                throw CBv2ReasoningBudgetError.unsupported
            }
        }
        guard
            request.mimoClusterImages == nil && request.clusterStillImages == nil
                && request.clusterGLMMedia == nil && request.clusterQwenMedia == nil
        else {
            throw CBv2MultimodalError.unsupportedBackend(
                "encoded cluster media requires the native cluster worker")
        }
        if nativeShutdownState != nil,
            request.positionState != nil
                || (request.tokenConstraint != nil && !acceptsTokenConstraints)
                || (request.sampling.topLogprobs != 0 && !acceptsLogprobRows)
        {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        if nativeShutdownState != nil, let media = request.multimodal,
            media.nativeMediaToken == nil,
            issuedNativeExecutionContract?.supportsPreparedCausalMedia == true
        {
            // Producer-evaluated causal embeddings at scalar cache offsets.
            guard media.attention == .causal, media.positionState == nil,
                request.positionState == nil, media.deepstackEmbeddings == nil
            else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
        } else if nativeShutdownState != nil, request.multimodal != nil {
            guard issuedNativeExecutionContract?.supportsManagedDecodedMedia == true,
                let token = request.multimodal?.nativeMediaToken
            else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
            try loop.onEngineQueueSync {
                guard token.stream == nil, token.matches(request, engineID: nativeShutdownEngineID)
                else {
                    throw CBv2NativeShutdownError.unsupportedConsumer
                }
            }
        } else if request.multimodal?.nativeMediaToken != nil {
            // SDK-owned roots may never escape into an untracked engine.
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        if let positions = request.positionState {
            guard positions.promptLength == request.promptTokens.count else {
                throw CBv2MultimodalError.invalidSpans(
                    "position length \(positions.promptLength) != prompt length "
                        + "\(request.promptTokens.count)")
            }
            guard request.multimodal != nil else {
                throw CBv2MultimodalError.invalidSpans(
                    "explicit model positions require multimodal input")
            }
            if let requiredAxes = requiredPositionAxisCount,
                positions.axisCount != requiredAxes
            {
                throw CBv2MultimodalError.invalidSpans(
                    "position axes \(positions.axisCount) != model axes \(requiredAxes)")
            }
            guard supportsPositionedForwarding else {
                throw CBv2MultimodalError.unsupportedModel(
                    "request-owned positions require positioned model forwarding")
            }
        }
        if request.multimodal?.attention == .causal, request.positionState == nil,
            (loop.model as? any CBv2MultimodalSteppableModel)?.causalPositionRequirement
                != .scalarCacheOffset
        {
            throw CBv2MultimodalError.invalidSpans(
                "causal multimodal input requires request-owned position state")
        }
        if let constraint = request.tokenConstraint {
            guard samplerSupportsTokenConstraints else {
                throw CBv2SchedulerError.tokenConstraintUnsupportedBySampler
            }
            guard constraint.maxTokens == request.maxTokens else {
                throw CBv2SchedulerError.tokenConstraintBudgetMismatch(
                    request: request.maxTokens,
                    constraint: constraint.maxTokens)
            }
        }
    }

    private func validatedMultimodalBlocks(
        for request: CBv2Request
    ) throws -> [CBv2ImageSpan] {
        guard let input = request.multimodal else { return [] }
        return try CBv2MultimodalPlan.validate(
            input,
            promptTokenCount: request.promptTokens.count,
            model: loop.model,
            cacheProvider: loop.cacheProvider,
            maxBatchedTokensPerStep: schedulerConfig.maxBatchedTokensPerStep)
    }

    private func requireRequestCanEverFit(_ request: CBv2Request) throws {
        let pool = (backend as? PagedKVBackend)?.pool
        let completion =
            pool?.segmentGrant != nil ? max(request.maxTokens, 1) : max(request.maxTokens, 0)
        let (tokens, overflow) = request.promptTokens.count.addingReportingOverflow(completion)
        let overhead: Int
        if let pool, pool.segmentGrant != nil {
            overhead =
                overflow
                ? Int.max
                : (pool.minimumSegmentedOverhead(
                    tokens: tokens, layerKinds: layerKinds) ?? Int.max)
        } else {
            overhead = 0
        }
        guard !overflow,
            admission.canEverFit(
                promptTokens: request.promptTokens.count,
                maxTokens: completion,
                additionalBackendBytes: overhead)
        else {
            let allocated = overflow ? Int.max : admission.allocatedBytes(forTokens: tokens)
            let (needed, sumOverflow) = allocated.addingReportingOverflow(overhead)
            throw CBv2KVError.capacityExhausted(
                needed: sumOverflow ? Int.max : needed,
                available: admission.admissibleBytesCapacity)
        }
    }

    private func registerSubmission(_ request: CBv2Request) throws -> CBv2OutputStream {
        if let tracking = nativeShutdownState {
            guard tracking.beginCommit() else { throw CBv2NativeShutdownError.operationClosed }
        }
        defer { nativeShutdownState?.endCommit() }
        if nativeShutdownState != nil {
            // Recheck at registration: shutdown may have started after the
            // public submit preflight. This prevents a new pending owner after
            // the reporting barrier inspected the queue.
            guard !stateLock.withLock({ rejectingSubmissions }) else {
                throw CBv2NativeShutdownError.operationClosed
            }
        }
        guard gauges.beginSubmit(maxWaiting: schedulerConfig.maxWaiting) else {
            throw CBv2KVError.capacityExhausted(needed: 1, available: 0)
        }
        let generation = CBv2StreamGenerationBox()
        let stream = CBv2OutputStream(
            id: request.id,
            capacity: loopConfig.eventBufferCapacity,
            onBackpressure: { [loop] id, paused in loop.setPaused(id, paused) },
            onAbandoned: { [loop, generation] id in
                guard let token = generation.generation else { return }
                loop.requestCancel(id, streamGeneration: token)
            })
        guard let streamGeneration = loop.registerWithGeneration(stream: stream) else {
            gauges.endSubmit()
            throw CBv2SchedulerError.duplicateRequestID(request.id)
        }
        generation.generation = streamGeneration
        return stream
    }

    // MARK: CBv2Engine

    /// Package producer only: exact issued owner/processor, never conformance
    /// or caller model spelling. Does not reopen native construction.
    package func prepareNativeMedia(
        processor: AnyObject, loadedOwner: AnyObject,
        _ body: (CBv2NativeMediaPreparation) throws -> CBv2Request
    ) throws -> CBv2Request {
        try requireAcceptingSubmissions()
        guard let contract = issuedNativeExecutionContract,
            contract.matchesMedia(processor: processor, owner: loadedOwner),
            nativeShutdownState?.supported == true
        else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        return try loop.prepareNativeMedia(processor: processor, owner: loadedOwner, body)
    }
    package func requireNativeMediaCanEverFit(promptTokens: [Int], maximumOutputTokens: Int) throws
    {
        try requireAcceptingSubmissions()
        try requireRequestCanEverFit(
            .init(id: .init(0), promptTokens: promptTokens, maxTokens: maximumOutputTokens))
    }

    /// Cold refusal/cancellation cleanup only. A bound stream is deliberately
    /// untouched; its actual request retirement owns disposal. Incomplete work
    /// retains the exact loan/roots and cannot be retried into a healthy refund.
    public func discardUnsubmittedNativeMedia(_ input: CBv2MultimodalInput) {
        guard let token = input.nativeMediaToken, token.work.engineID == nativeShutdownEngineID
        else { return }
        loop.discardPreparedMedia(token)
    }

    /// Submit a request; events stream until `.finished`. Throws
    /// `CBv2KVError.capacityExhausted` when truthful admission fails (worst
    /// case could never fit), the waiting queue is full, or the engine is
    /// shutting down — the provider maps this to 429/503 exactly as today.
    /// Throws `CBv2SchedulerError.duplicateRequestID` when the id is still
    /// live: the duplicate is rejected BEFORE any stream registration, so
    /// the original request's stream is never touched (PR#62 review).
    /// Throws `CBv2TokenIDOutOfRange`, before any other work, for a prompt id
    /// outside `0..<tokenIDLimit`.
    public func submit(_ request: CBv2Request) throws -> AsyncStream<CBv2Event> {
        // Without a retirement acknowledgement the terminal is the caller's
        // only release signal, so it keeps following checkpoint publication.
        var request = request
        request.terminalPrecedesCheckpointPublication = false
        return try submitOrdinary(request).events
    }

    /// Ordinary scheduling with an acknowledgement for this exact stream
    /// generation. Terminal delivery and caller cancellation do not release
    /// engine ownership: wait for `retirement` before reusing shared capacity.
    /// This applies to ordinary autoregressive engines as well as native ones;
    /// it does not grant a native shutdown or physical-memory-release proof.
    public func submitWithRetirement(_ request: CBv2Request) throws
        -> (events: AsyncStream<CBv2Event>, retirement: CBv2RequestRetirement)
    {
        if let tracking = nativeShutdownState {
            guard tracking.supported else {
                throw CBv2NativeShutdownError.unsupportedConsumer
            }
            try tracking.requireWork()
        }
        let submitted = try submitOrdinary(request)
        return (
            submitted.events,
            submitted.registeredStream.map { CBv2RequestRetirement(stream: $0) }
                ?? .acknowledged
        )
    }

    /// Ordinary scheduling plus the actual registered stream generation's
    /// ownership acknowledgement. Only the tracked native profile may expose
    /// this serving guarantee. Terminal delivery/caller cancellation alone is
    /// not retirement; an incomplete native shutdown can leave wait() pending
    /// permanently. The host must transfer that wait and its real shared C
    /// owner to fault cleanup, never replace it with an acknowledged handle.
    public func submitWithNativeRetirement(_ request: CBv2Request) throws
        -> (events: AsyncStream<CBv2Event>, retirement: CBv2RequestRetirement)
    {
        guard let tracking = nativeShutdownState, tracking.supported else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try tracking.requireWork()
        return try submitWithRetirement(request)
    }

    /// One normalization/admission/registration/scheduling body for both
    /// ordinary APIs. Nil means the genuine zero-work immediate path: no
    /// stream generation, scheduler row, native work or request KV was owned.
    private func submitOrdinary(_ request: CBv2Request) throws
        -> (events: AsyncStream<CBv2Event>, registeredStream: CBv2OutputStream?)
    {
        let request = normalizedRequest(request)
        try CBv2TokenIDBounds.validate(request.promptTokens, limit: tokenIDLimit)
        try requireAcceptingSubmissions()
        if request.multimodal?.nativeMediaToken != nil
            || (nativeShutdownState != nil && request.multimodal != nil)
        {
            try validateRequest(request)
        }
        // Degenerate requests: uniform event surface, no engine round-trip.
        if request.maxTokens <= 0 {
            return (
                Self.immediateStream(
                    reason: .length,
                    usage: CBv2Usage(promptTokens: request.promptTokens.count, completionTokens: 0)),
                nil
            )
        }
        if request.promptTokens.isEmpty {
            return (
                Self.immediateStream(
                    reason: .error("empty prompt"),
                    usage: CBv2Usage(promptTokens: 0, completionTokens: 0)), nil
            )
        }
        try validateRequest(request)

        // Vision requests, CHEAP half only: span structure, model/backend
        // capability, block-vs-budget — no provider call, no MLX graphs.
        // The heavy embedding materialization waits until EVERY cheap
        // admission gate (canEverFit, maxWaiting, duplicate id) has passed,
        // so a rejected request never runs the vision tower and heavy work
        // is always counted in `pendingSubmits` (PR#63 review). All
        // multimodal failures remain submit-time throws
        // (`CBv2MultimodalError`); nothing reaches the scheduler.
        let multimodalBlocks = try validatedMultimodalBlocks(for: request)

        // Truthful admission: reject what could NEVER fit; everything else
        // is admitted optimistically (preemption is the backstop).
        try requireRequestCanEverFit(request)
        // Registration doubles as the duplicate-id gate: it refuses to
        // replace a live stream, so the FIRST request keeps delivering and
        // the duplicate fails here — before the scheduler ever sees it.
        // (The scheduler's own `duplicateRequestID` rejection remains the
        // engine-thread backstop.)
        let stream = try registerSubmission(request)
        cancelContinuations(forArrivalOf: request)

        // Vision requests, HEAVY half: materialize the image embeddings ONCE,
        // here on the submit thread (the one provider call per request —
        // never on the engine step thread), now that every cheap gate has
        // passed. A failure must unwind the registration + pending-submit
        // count taken above (the stream was never handed to the caller).
        var multimodal: CBv2ResolvedMultimodal? = nil
        if let input = request.multimodal {
            do {
                if let token = input.nativeMediaToken {
                    multimodal = try loop.bindPreparedMedia(token, request: request, stream: stream)
                } else {
                    multimodal = try CBv2MultimodalPlan.materialize(
                        input, blocks: multimodalBlocks, model: loop.model)
                }
            } catch {
                loop.unregister(request.id)
                gauges.endSubmit()
                throw error
            }
        }

        loop.enqueue(
            request,
            prefixLookup: makePrefixLookup(for: request),
            residentPrefixProbe: makeResidentPrefixProbe(for: request),
            multimodal: multimodal,
            endsPromptPreparation: Self.promptPreparation?.take(for: loop) == true)
        return (stream.makeStream(), stream)
    }

    /// Announces a request that is being rendered and tokenized for this
    /// engine. While any are announced, an idle engine holds the first prompt
    /// step of a lone queued request until they are queued too, at most
    /// `DARKBLOOM_CBV2_PREP_HOLD_MAX_MS` (default 500; 0 disables). A running
    /// request is never held. Submit inside `EngineV2.$promptPreparation
    /// .withValue(preparation)`, which ends it as its request is queued, and
    /// call `endPromptPreparation(_:)` on every path (later calls do nothing).
    public func beginPromptPreparation() -> CBv2PromptPreparation {
        loop.beginPromptPreparation()
    }

    /// Ends `preparation` if its submit has not. Idempotent.
    public func endPromptPreparation(_ preparation: CBv2PromptPreparation) {
        preparation.end()
    }

    /// The preparation a submit on this task ends (`beginPromptPreparation()`).
    @TaskLocal public static var promptPreparation: CBv2PromptPreparation?

    /// Submit only when the authoritative engine-queue projection can reach
    /// this request's first token by the absolute monotonic deadline.
    ///
    /// The caller owns the anchored deadline and conservative phase rates; the
    /// verdict subtracts elapsed time only inside the serialized engine-queue
    /// closure, so waiting for that closure never resets the budget.
    /// Raw multimodal requests fail closed before image materialization.
    /// Native sealed causal features have already completed that work under
    /// their retained loan; only their remaining target tokens are projected.
    /// The engine queue revalidates and binds the seal only at admission.
    public func submit(
        _ request: CBv2Request,
        firstTokenDeadline: CBv2FirstTokenDeadlineAdmission
    ) async throws -> CBv2FirstTokenDeadlineResult {
        let request = normalizedRequest(request)
        try CBv2TokenIDBounds.validate(request.promptTokens, limit: tokenIDLimit)
        try requireAcceptingSubmissions()
        // An invalidated/mutated seal is not a zero-work success, including
        // when payload mutation has removed the token from a native request.
        if request.multimodal?.nativeMediaToken != nil
            || (nativeShutdownState != nil && request.multimodal != nil)
        {
            try validateRequest(request)
        }

        let zeroWork = CBv2FirstTokenProjectedWork.bounded(
            work: CBv2FirstTokenScheduledWork(
                prefillTokens: 0,
                decodeTokens: 0,
                scheduledSteps: 0,
                mixedSteps: 0),
            serviceDuration: .zero)
        if request.maxTokens <= 0 {
            return .admitted(
                stream: Self.immediateStream(
                    reason: .length,
                    usage: CBv2Usage(
                        promptTokens: request.promptTokens.count,
                        completionTokens: 0)),
                projectedWork: zeroWork,
                admittedAt: .now,
                retirement: .acknowledged)
        }
        if request.promptTokens.isEmpty {
            return .admitted(
                stream: Self.immediateStream(
                    reason: .error("empty prompt"),
                    usage: CBv2Usage(promptTokens: 0, completionTokens: 0)),
                projectedWork: zeroWork,
                admittedAt: .now,
                retirement: .acknowledged)
        }
        try validateRequest(request)

        if request.multimodal != nil {
            _ = try validatedMultimodalBlocks(for: request)
            guard request.multimodal?.nativeMediaToken != nil else {
                return .deadlineUnreachable(projectedWork: .unbounded(reason: .multimodalWork))
            }
        }
        guard loop.isHealthy else {
            throw CBv2KVError.capacityExhausted(needed: 1, available: 0)
        }

        try requireRequestCanEverFit(request)
        let stream = try registerSubmission(request)
        cancelContinuations(forArrivalOf: request)

        let outcome = await loop.enqueueForFirstTokenDeadline(
            request,
            prefixLookup: makePrefixLookup(for: request),
            residentPrefixProbe: makeResidentPrefixProbe(for: request),
            admission: firstTokenDeadline)
        // Admitted or refused, this request no longer holds another's step.
        if Self.promptPreparation?.take(for: loop) == true {
            loop.promptPreparationEnded(recheck: true)
        }
        return try await withTaskCancellationHandler {
            switch outcome {
            case .admitted(let projectedWork, let admittedAt):
                let retirement = CBv2RequestRetirement(stream: stream)
                if Task.isCancelled {
                    loop.requestCancel(request.id)
                    throw CBv2FirstTokenAdmissionCancellation(
                        stream: stream.makeStream(),
                        retirement: retirement)
                }
                return .admitted(
                    stream: stream.makeStream(),
                    projectedWork: projectedWork,
                    admittedAt: admittedAt,
                    retirement: retirement)
            case .deadlineUnreachable(let projectedWork):
                return .deadlineUnreachable(projectedWork: projectedWork)
            case .cancelled:
                throw CancellationError()
            case .schedulerRejected(let error):
                throw error
            case .mediaRejected(let error):
                throw error
            case .capacityRejected:
                throw CBv2KVError.capacityExhausted(needed: 1, available: 0)
            }
        } onCancel: {
            // Never block a Swift cancellation handler: a permanently wedged
            // engine queue may never retire the row. The operation returns a
            // typed ownership-transfer error if commit already won.
            loop.requestCancel(request.id)
        }
    }

    /// Prefix-cache lookup on the SUBMIT thread (SHA-256 hashing is host
    /// work; slicing is graph-only). The capability derives the exact
    /// match-specific M/C/R plan. Safe layouts slice full rows to C; hybrid
    /// contiguous native-float layouts retain full rows through M for frozen replay.
    /// The lookup pin travels with the adoption; the loop balances it in
    /// every outcome.
    private func makePrefixLookup(for request: CBv2Request) -> CBv2PrefixLookup {
        // Submit-thread duration of hashing + lookup + plan derivation
        // (`CBv2RequestTiming.prefixLookupNanos`); rides the lookup into
        // `enqueue` so no engine-queue clock read is needed.
        guard prefixCache != nil || hybridPrefixCache != nil || completePrefixCache != nil else {
            return resolvePrefixLookup(for: request)
        }
        let started = DispatchTime.now().uptimeNanoseconds
        var lookup = resolvePrefixLookup(for: request)
        lookup.lookupNanos = max(1, DispatchTime.now().uptimeNanoseconds &- started)
        return lookup
    }

    private func resolvePrefixLookup(for request: CBv2Request) -> CBv2PrefixLookup {
        if modelCapabilities.dualTierCheckpoints, let hybridPrefixCache, completePrefixCache != nil
        {
            let resident = hybridPrefixLookup(for: request, cache: hybridPrefixCache)
            let durable = completeCheckpointLookup(for: request)
            if resident.adoption != nil, durable.adoption != nil {
                if resident.matchedTokens >= durable.matchedTokens {
                    durable.adoption?.completeCheckpoint?.close()
                    return resident
                }
                if let pin = resident.adoption?.hybridPin {
                    hybridPrefixCache.endAdoption(pin: pin)
                }
                return durable
            }
            if resident.adoption != nil { return resident }
            if durable.adoption != nil { return durable }
            if durable.outcome == .adoptionFailed { return durable }
            if resident.outcome == .adoptionFailed { return resident }
            if resident.outcome == .miss || durable.outcome == .miss {
                return .init(
                    adoption: nil, outcome: .miss,
                    matchedTokens: max(resident.matchedTokens, durable.matchedTokens))
            }
            return durable
        }
        if completePrefixCache != nil {
            return completeCheckpointLookup(for: request)
        }
        if let hybridPrefixCache {
            return hybridPrefixLookup(for: request, cache: hybridPrefixCache)
        }
        guard prefixCache != nil || residentPrefixBackend != nil else {
            return CBv2PrefixLookup(adoption: nil, outcome: .disabled, matchedTokens: 0)
        }
        guard request.allowsSharedPrefixCache else {
            return CBv2PrefixLookup(adoption: nil, outcome: .skippedPolicy, matchedTokens: 0)
        }
        guard cbv2LayerKindsAllowPrefixReuse(layerKinds) else {
            return CBv2PrefixLookup(adoption: nil, outcome: .skippedPolicy, matchedTokens: 0)
        }
        // Vision requests NEVER look up the prefix cache (v1 policy — the
        // donation side is excluded symmetrically in
        // `EngineLoopV2.donationIntent`): token-id hashes cannot see image
        // content, so an adopted "hit" over another request's image span
        // would be silently wrong KV.
        guard request.multimodal == nil else {
            return CBv2PrefixLookup(adoption: nil, outcome: .skippedPolicy, matchedTokens: 0)
        }
        guard let prefixCache else {
            // The engine-queue resident lookup has not run yet.
            return CBv2PrefixLookup(adoption: nil, outcome: .miss, matchedTokens: 0)
        }
        let cacheRequestID = request.prefixCacheReceiptID ?? request.id
        guard
            let hit = prefixCache.lookup(
                requestID: cacheRequestID, tokens: request.promptTokens, layerKinds: layerKinds,
                cacheSalt: request.cacheSalt)
        else {
            return CBv2PrefixLookup(adoption: nil, outcome: .miss, matchedTokens: 0)
        }
        var exactStagedFullKVBytes = 0
        var byteOverflow = false
        for entry in hit.prefix {
            guard let entry else { continue }
            let (entryBytes, entryOverflow) = entry.keys.nbytes.addingReportingOverflow(
                entry.values.nbytes)
            let (sum, sumOverflow) = exactStagedFullKVBytes.addingReportingOverflow(entryBytes)
            if entryOverflow || sumOverflow {
                byteOverflow = true
                break
            }
            exactStagedFullKVBytes = sum
        }
        // The fixed sliding rings are deliberately NOT added on top of the
        // plan's capacity adjustment. Since Bug A (paged-KV plan §7 item
        // 0.1) the ledger charges every windowed layer its WHOLE ring
        // inside the token reservation itself
        // (`AdmissionV2.allocatedBytes(forTokens:)`), and `applyAdoption`
        // reserves `plan.capacityReservationTokens` — always > 0 for a
        // non-nil plan — before it touches the backend. Routing the
        // shortfall through `initialAdditionalCapacityBytes` as well would
        // charge the rings twice and starve adoption on Gemma-style
        // hybrids. Accounting overflow still fails cold: `reserve` throws
        // `capacityExhausted` and adoption falls back to a full prefill.
        guard !byteOverflow,
            let plan = prefixReuseCapability.plan(
                matchedBoundary: hit.matched,
                exactStagedFullKVBytes: exactStagedFullKVBytes,
                maximumSequenceLength:
                    request.promptTokens.count + max(request.maxTokens, 1),
                nominalFullKVBytesPerToken: admission.fullKVBytesPerToken,
                reserveFullSequenceTokens: (backend as? PagedKVBackend)?.pool.segmentGrant != nil)
        else {
            prefixCache.endAdoption(
                requestID: cacheRequestID, tokens: request.promptTokens, matched: hit.matched,
                cacheSalt: request.cacheSalt)
            return CBv2PrefixLookup(
                adoption: nil, outcome: .skippedPolicy, matchedTokens: hit.matched)
        }
        let prefix = hit.prefix.map { entry -> (keys: MLXArray, values: MLXArray, offset: Int)? in
            guard let entry else { return nil }
            let restored = plan.restoredFullTokens
            guard entry.offset >= restored else { return nil }
            guard entry.offset != restored else { return entry }
            return (
                keys: entry.keys[.ellipsis, 0 ..< restored, 0...],
                values: entry.values[.ellipsis, 0 ..< restored, 0...],
                offset: restored
            )
        }
        // Every storage-owning full row must survive the graph-only slice.
        for (index, kind) in layerKinds.enumerated()
        where kind.sharesKVWithLayer == nil {
            if case .full = kind.attention, prefix[index] == nil {
                prefixCache.endAdoption(
                    requestID: cacheRequestID,
                    tokens: request.promptTokens,
                    matched: hit.matched,
                    cacheSalt: request.cacheSalt)
                return CBv2PrefixLookup(
                    adoption: nil,
                    outcome: .adoptionFailed,
                    matchedTokens: hit.matched)
            }
        }
        return CBv2PrefixLookup(
            adoption: CBv2PrefixAdoption(
                requestID: cacheRequestID, tokens: request.promptTokens, matched: hit.matched,
                plan: plan, prefix: prefix, cacheSalt: request.cacheSalt),
            outcome: .adoptionFailed, matchedTokens: hit.matched)
    }

    /// Pure submit-thread hash preparation for the resident paged L1. The
    /// mutable index and physical page refs are intentionally untouched here.
    private func makeResidentPrefixProbe(for request: CBv2Request) -> CBv2PagedPrefixProbe? {
        guard let residentPrefixBackend,
            request.allowsSharedPrefixCache,
            cbv2LayerKindsAllowPrefixReuse(layerKinds)
        else { return nil }
        let mediaKey: CBv2PrefixMediaKey?
        if request.multimodal != nil {
            guard CBv2BlockHasher.mediaBlockKeysDefaultEnabled,
                let key = request.prefixMediaBlockKey
            else { return nil }
            mediaKey = key
        } else {
            mediaKey = nil
        }
        return residentPrefixBackend.preparePrefixProbe(
            tokens: request.promptTokens, cacheSalt: request.cacheSalt, mediaKey: mediaKey)
    }

    /// Advisory only: no page reference is taken here. A generation-checked
    /// claim still runs on the serial engine queue after submission, so a page
    /// recycled in between produces a cold fallback rather than stale KV.
    public func residentPrefixCandidate(
        for request: CBv2Request
    ) -> CBv2ResidentPrefixCandidate? {
        if let hybridPrefixCache,
            request.permitsHybridCheckpoint(
                layerKinds: layerKinds,
                causalMedia: modelCapabilities.supportsCausalMediaCheckpointReuse)
        {
            return hybridPrefixCache.candidate(
                for: request,
                maximumChunkSize: max(
                    schedulerConfig.prefillChunkSize, schedulerConfig.soloPrefillStripeTokens ?? 0),
                dualTier: modelCapabilities.dualTierCheckpoints)
        }
        guard let residentPrefixBackend,
            let probe = makeResidentPrefixProbe(for: request),
            let match = residentPrefixBackend.peekResidentPrefix(for: probe)
        else { return nil }
        let completionBudget = max(request.maxTokens, 1)
        let (maxLength, overflow) = request.promptTokens.count.addingReportingOverflow(
            completionBudget)
        guard !overflow,
            let plan = prefixReuseCapability.plan(
                matchedBoundary: match.matchedTokens,
                maximumSequenceLength: maxLength,
                nominalFullKVBytesPerToken: admission.fullKVBytesPerToken,
                reserveFullSequenceTokens: (backend as? PagedKVBackend)?.pool.segmentGrant != nil),
            plan.prefillTokensSaved > 0
        else { return nil }
        return CBv2ResidentPrefixCandidate(
            matchedTokens: match.matchedTokens,
            prefillTokensSaved: plan.prefillTokensSaved)
    }

    /// Cancel promptly: the in-flight step completes, the row is dropped
    /// O(1) at the next step boundary.
    public func cancel(_ id: CBv2RequestID) {
        loop.requestCancel(id)
    }

    /// Truthful capacity snapshot (actual bytes/tokens, not worst case),
    /// published by the engine thread after every step.
    public func capacity() -> CBv2CapacitySnapshot {
        gauges.read()
    }

    /// Current ceiling after the real admission watermark and external carve.
    /// Host reporting may narrow this further, but cannot advertise these bytes
    /// as available to requests. Thread-safe across runtime grant changes.
    public var admissibleKVBytesCapacity: Int {
        max(0, admission.admissibleBytesCapacity)
    }

    /// The admission ledger's capacity and admissible ceiling from one ledger
    /// read. A host that derives a grant floor from both reads this pair, not
    /// `capacity().kvBytesCapacity` (the step-published gauge) beside
    /// `admissibleKVBytesCapacity` (the live ledger): a resize can land
    /// between those two reads.
    public var admissionCeilings: CBv2AdmissionCeilings {
        admission.ceilings
    }

    /// Runtime KV-budget update (multi-model co-residency re-slicing): fans
    /// out to the admission ledger and the KV backend. Safe from any thread
    /// — both ledgers are lock-protected, and a step racing the update sees
    /// either the old or the new ceiling: a shrink that lands mid-step is
    /// absorbed by the loop's capacity-requeue path (backend admissions are
    /// atomic; losers requeue to waiting). Ordering keeps the soft gate at
    /// or under the hard gate throughout: on shrink the admission ledger
    /// tightens FIRST, on grow the backend widens FIRST, so admission never
    /// admits work the backend would still refuse at the old ceiling.
    /// In-flight reservations above a new lower ceiling are untouched; new
    /// admissions fail (`capacityExhausted`) until the pool drains below
    /// the new ceiling; grow admits immediately.
    public func updateKVBytesCapacity(_ bytes: Int) {
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return } }
        defer { nativeShutdownState?.endCommit() }
        let total = max(0, bytes)
        let hybridReservation =
            hybridPrefixCache?.resizeReservation(
                to: min(hybridPrefixCache?.config.maximumBytes ?? 0, total / 4)) ?? 0
        let clamped = max(0, total - hybridReservation)
        if clamped < admission.bytesCapacity {
            admission.updateBytesCapacity(clamped)
            backend.updateBytesCapacity(clamped)
        } else {
            backend.updateBytesCapacity(clamped)
            admission.updateBytesCapacity(clamped)
        }
        // Read the backend after resize. Segmented and contiguous backends
        // report the new grant; the fixed reference retains its ceiling.
        gauges.updateKVBytesCapacity(clamped, backendCapacity: backend.bytesCapacity)
    }

    /// Metadata-only factory handed to the separately validated import plan.
    /// The closure rechecks exact store/codec/loaded generation at allocation.
    /// No raw model/bank/array crosses the provider's asynchronous I/O boundary.
    func nativeCompletePrefixWorkFactory(
        store: any CBv2CompletePrefixCache,
        codec: CBv2CompleteCheckpointCodec, request: CBv2Request
    )
        throws -> (@Sendable () throws -> CBv2NativeCompletePrefixWork)?
    {
        guard nativeShutdownState != nil else { return nil }
        guard let contract = nativeCompletePrefixContract,
            completePrefixCache === store, completeCheckpointCodec === codec,
            request.multimodal == nil, request.positionState == nil,
            request.maxTokens > 0, request.promptTokens.count > 1, request.allowsSharedPrefixCache,
            request.prefixCacheReceiptID != nil
        else {
            throw CBv2NativeShutdownError.unsupportedConsumer
        }
        try loop.onEngineQueueSync {
            try contract.validateCompletePrefix(store: store, codec: codec)
        }
        return { [weak loop] in
            guard let loop else { throw CBv2NativeShutdownError.operationClosed }
            let streams = [StreamOrDevice.cpu.stream, StreamOrDevice.default.stream]
            return try loop.onEngineQueueSync {
                try loop.makeNativeCompletePrefixWork(
                    purpose: .importing,
                    request: request, operationStreams: streams)
            }
        }
    }

    /// Graceful drain: new submissions are rejected, waiting requests are
    /// cancelled, running requests finish naturally, then the loop stops.
    /// Bounded by `CBv2EngineLoopConfig.shutdownTimeout` (default 10 s): if
    /// the engine queue is wedged, live streams are force-finished with
    /// `.error` and this returns instead of hanging forever.
    public func shutdown() async {
        if nativeShutdownState != nil {
            _ = await shutdownReportingNativeCompletion()
            return  // Never run legacy post-timeout cleanup for a tracked engine.
        }
        beginRejectingSubmissions()
        completeCheckpointCapture?.close()
        completePrefixCache?.close()
        await loop.drain()
        if CBv2Qwen4IndexerRelease.hasPending { await CBv2Qwen4IndexerRelease.drained() }
        hybridPrefixCache?.close()
        admission.closeProcessMemoryOwner()
    }

    public func shutdownReportingNativeCompletion() async -> CBv2NativeShutdownOutcome {
        guard nativeShutdownState != nil else {
            return .incomplete(
                .init(engineID: nativeShutdownEngineID, generation: 1, reason: .notTracked))
        }
        beginRejectingSubmissions()
        // Admission close is part of the loop's one post-fence commit, not a
        // repeated/unconditional action by each concurrent shutdown waiter.
        return await loop.drainReportingNativeCompletion()
    }

    /// Synchronous helper: `NSLock` is not async-safe to hold across
    /// suspension points, so the flag flip lives outside the async context.
    private func beginRejectingSubmissions() {
        stateLock.lock()
        rejectingSubmissions = true
        stateLock.unlock()
    }

    // MARK: Helpers

    private static func immediateStream(
        reason: CBv2FinishReason, usage: CBv2Usage
    ) -> AsyncStream<CBv2Event> {
        AsyncStream { continuation in
            continuation.yield(.finished(reason: reason, usage: usage))
            continuation.finish()
        }
    }
}

// MARK: - Teacher-forced top-1 scoring (backend parity measurement)

extension EngineV2 {
    /// Force `continuation` through THIS engine and return the argmax at
    /// each continuation position (`CBv2Engine.teacherForcedTop1`).
    ///
    /// Runs on the engine queue against a private KV row allocated from the
    /// same backend as any request: the prompt through the loop's own
    /// `prefillOutput` in the chunks `SchedulerV2` would cut, then one
    /// `[1, 1]` forward per forced token through the same eager caches the
    /// decode step uses. Backend, cache provider, chunking and masks are
    /// the engine's, which is the entire point — scoring outside the engine
    /// would measure the model, and the two backends share the model.
    ///
    /// Never enters the scheduler, the decode chain or the step watchdog,
    /// and never samples: no sampler is consulted, so `CBv2SamplingParams`,
    /// temperature, seeds and token constraints cannot reach it. Repeated
    /// calls with the same arguments return the same ids.
    ///
    /// Throws `CBv2TeacherForcingError.engineBusy` rather than scoring
    /// beside an in-flight step, `.engineNotRunning` after `shutdown()`,
    /// `.nothingToScore` for an empty prompt or continuation, and
    /// `CBv2KVError.capacityExhausted` when the pool cannot seat the row.
    public func teacherForcedTop1(promptTokens: [Int], continuation: [Int]) throws -> [Int] {
        let loan = try nativeShutdownState?.beginLoan()
        defer { loop.nativeDiagnosticLoanEnded(loan) }
        return try loop.teacherForcedTop1(promptTokens: promptTokens, continuation: continuation)
    }

    /// Bounded numerical observation of ordinary teacher-forced target logits.
    /// This does not execute or certify speculative verification.
    @_spi(Diagnostics)
    public func teacherForcedScores(_ request: CBv2TeacherForcedScoreRequest) throws
        -> CBv2TeacherForcedScoreSnapshot
    {
        // Rich diagnostic packet consumers need their own root/loan audit.
        if nativeShutdownState != nil { throw CBv2NativeShutdownError.unsupportedConsumer }
        return try loop.teacherForcedScores(request)
    }

    /// Cumulative evidence that the scoring above drove real engine
    /// forwards. Counters move at the forwards themselves, so a harness can
    /// assert `decodeForwardsExecuted` grew by exactly
    /// `continuation.count - 1` across a call instead of trusting that the
    /// witness exists.
    public func teacherForcedScoringActivity() -> CBv2TeacherForcedScoringActivity {
        loop.teacherForcedScoringActivity()
    }
}

// MARK: - Prefill logit digest (backend parity measurement)

/// One-shot delivery box for the captured frontier logits. The capture runs
/// on the engine queue; the digest caller blocks on the semaphore. Only the
/// FIRST delivery is kept — a probe has exactly one prompt frontier, and a
/// second one would mean the row was re-prefilled after preemption, in
/// which case the first (uninterrupted) vector is the one that matches a
/// quiescent arm.
private final class CBv2FrontierLogitBox: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var captured: MLXArray?

    func deliver(_ logits: MLXArray) {
        lock.lock()
        let isFirst = captured == nil
        if isFirst { captured = logits }
        lock.unlock()
        if isFirst { semaphore.signal() }
    }

    /// nil means the frontier never fired inside the window — the caller
    /// MUST throw rather than digest anything.
    func wait(seconds: TimeInterval) -> MLXArray? {
        guard semaphore.wait(timeout: .now() + seconds) == .success else { return nil }
        lock.lock()
        defer { lock.unlock() }
        return captured
    }
}

extension EngineV2 {
    /// Ceiling on how long a probe prefill may take before the digest call
    /// refuses. Generous: this is a once-per-arm measurement over a whole
    /// prompt on a cold engine, not a step-path budget.
    private static let digestProbeTimeout: TimeInterval = 120

    /// Serializes probes: the loop holds ONE capture hook, so two concurrent
    /// digests would fight over it.
    private static let digestProbeLock = NSLock()
    private nonisolated(unsafe) static var digestProbeCounter: UInt64 = .max

    private static func nextDigestProbeID() -> CBv2RequestID {
        digestProbeCounter &-= 1
        return CBv2RequestID(digestProbeCounter)
    }

    /// SHA-256 of the final-position prefill logit vector this engine
    /// produces for `promptTokens`, taken on the engine's OWN prefill path.
    ///
    /// A probe request (`maxTokens: 1`, greedy, prefix cache off) is
    /// submitted through the ordinary `submit` surface, so the vector is
    /// computed by the real scheduler, the real chunking, the real layer
    /// caches and the real KV backend. The capture sits at the prompt
    /// frontier BEFORE the sampler, so nothing downstream of the logits can
    /// launder a backend difference away. There is no second prefill
    /// implementation here to drift from the first.
    ///
    /// The prefix cache is disabled FOR THE PROBE ONLY (both directions):
    /// an adopted prefix would make the digest a function of some other
    /// request's donated KV, and a donation would make later traffic a
    /// function of the measurement. Neither is a property of the arm under
    /// test.
    ///
    /// Blocking and synchronous by design — the harness calls it once per
    /// arm at a quiescent point. Never call it from the engine queue.
    ///
    /// Throws `CBv2PrefillLogitDigestError.emptyPrompt`,
    /// `.prefillProducedNoLogits` when no frontier fired inside the window
    /// (wedged step, cancelled row), `.unexpectedLogitShape` when the
    /// frontier is not a single vector, and whatever `submit` throws
    /// (`CBv2KVError.capacityExhausted` when the probe cannot be admitted,
    /// including after `shutdown()`). It never returns a fabricated digest.
    public func prefillLogitDigest(_ promptTokens: [Int]) throws -> CBv2PrefillLogitDigest {
        guard !promptTokens.isEmpty else {
            throw CBv2PrefillLogitDigestError.emptyPrompt
        }
        Self.digestProbeLock.lock()
        defer { Self.digestProbeLock.unlock() }

        let probeID = Self.nextDigestProbeID()
        let box = CBv2FrontierLogitBox()
        let loan = try nativeShutdownState?.beginLoan(owner: box)
        defer { loop.nativeDiagnosticLoanEnded(loan) }
        loop.setPrefillFrontierCapture { id, logits in
            guard id == probeID else { return }
            box.deliver(logits)
        }
        defer { loop.setPrefillFrontierCapture(nil) }

        // The stream must outlive the wait: dropping it trips
        // `CBv2OutputStream.onAbandoned`, which cancels the row — possibly
        // before it ever prefills.
        let stream = try submit(
            CBv2Request(
                id: probeID,
                promptTokens: promptTokens,
                sampling: CBv2SamplingParams(temperature: 0),
                maxTokens: 1,
                prefixCacheEnabled: false))
        let captured = box.wait(seconds: Self.digestProbeTimeout)
        cancel(probeID)
        withExtendedLifetime(stream) {}

        guard let captured else {
            throw CBv2PrefillLogitDigestError.prefillProducedNoLogits(
                seconds: Self.digestProbeTimeout)
        }
        // Evaluate on the engine queue: the captured handle is a lazy graph
        // node over the same slabs a live step may still be writing, and MLX
        // graph work is not safe to run beside the step thread.
        return try loop.onEngineQueueSync {
            try loop.requireNativeWork()
            let mark = nativeShutdownState?.rootMark ?? 0
            loop.retainNativeWork([captured], owners: [box])
            do {
                let result: CBv2PrefillLogitDigest
                if let tracking = nativeShutdownState {
                    result = try withError {
                        try Self.digest(frontierLogits: captured, retaining: tracking)
                    }
                } else {
                    result = try Self.digest(frontierLogits: captured)
                }
                try loop.requireNativeWork()
                if let tracking = nativeShutdownState {
                    tracking.retireCompleted(tracking.rootIDs(since: mark))
                }
                return result
            } catch {
                if let tracking = nativeShutdownState, tracking.mayExecute {
                    do {
                        try tracking.fenceCapturedStreams()
                        tracking.retireCompleted(tracking.rootIDs(since: mark))
                    } catch { loop.failNativeCompletion(.capturedFenceFailed) }
                }
                throw error
            }
        }
    }

    /// Metadata-only benchmark diagnostic. Requires idle, MTP-off, full-attention owners.
    @_spi(Diagnostics)
    public func configureAttentionMetadata(_ configuration: CBv2AttentionMetadataConfig?) throws {
        if nativeShutdownState != nil { throw CBv2NativeShutdownError.unsupportedConsumer }
        try loop.configureAttentionMetadata(configuration)
    }

    @_spi(Diagnostics)
    public func takeAttentionMetadataSnapshot() throws -> CBv2AttentionMetadataSnapshot? {
        try loop.takeAttentionMetadataSnapshot()
    }

    /// One owner's native attention bytes, retained only through its existing step fence.
    @_spi(Diagnostics)
    public func configureAttentionPacket(_ configuration: CBv2AttentionPacketConfig?) throws {
        if nativeShutdownState != nil { throw CBv2NativeShutdownError.unsupportedConsumer }
        try loop.configureAttentionPacket(configuration)
    }

    @_spi(Diagnostics)
    public func takeAttentionPacketSnapshot() throws -> CBv2AttentionPacketSnapshot? {
        try loop.takeAttentionPacketSnapshot()
    }

    /// Offline-only, bounded capture. Install/clear only while the engine is
    /// idle; nil leaves the serving path without diagnostic tensor work.
    @_spi(Diagnostics)
    public func configureLogitDiagnostic(_ configuration: CBv2LogitDiagnosticConfig?) throws {
        if nativeShutdownState != nil { throw CBv2NativeShutdownError.unsupportedConsumer }
        try loop.configureLogitDiagnostic(configuration)
    }

    /// Drain immutable host records at an idle boundary. This never evaluates
    /// tensors or refills the configured record budget.
    @_spi(Diagnostics)
    public func takeLogitDiagnosticSnapshot() throws -> CBv2LogitDiagnosticSnapshot? {
        try loop.takeLogitDiagnosticSnapshot()
    }

    /// Hash the RAW bytes of the frontier vector in the dtype the model
    /// produced. No `asType`: an upcast here would make a bf16 arm and an
    /// fp32 arm hash identically for values that differ below fp16
    /// precision, which is exactly the drift this seam has to see.
    static func digest(frontierLogits: MLXArray, retaining tracking: CBv2NativeShutdownState? = nil)
        throws -> CBv2PrefillLogitDigest
    {
        let vector: MLXArray
        switch frontierLogits.ndim {
        case 1: vector = frontierLogits
        case 2 where frontierLogits.dim(0) == 1: vector = frontierLogits[0]
        default: throw CBv2PrefillLogitDigestError.unexpectedLogitShape(frontierLogits.shape)
        }
        let maxAbs: Float
        if let tracking {
            tracking.captureStreams()
            let maximum = MLX.abs(vector).max()
            tracking.retain([vector, maximum])
            try tracking.requireWork()
            maxAbs = maximum.item(Float.self)
        } else {
            maxAbs = MLX.abs(vector).max().item(Float.self)
        }
        let raw = vector.asData(access: .copy)
        try tracking?.requireWork()
        var hasher = SHA256()
        hasher.update(data: raw.data)
        let hex = hasher.finalize().reduce(into: "") { $0 += String(format: "%02x", $1) }
        return CBv2PrefillLogitDigest(
            dtype: Self.dtypeName(raw.dType),
            count: vector.dim(0),
            sha256: hex,
            maxAbs: maxAbs)
    }

    /// Stable, MLX-canonical dtype spelling. A `String(describing:)` on
    /// `DType` would be a Swift enum case name and would silently change
    /// shape if mlx-swift renames one; the harness compares these across
    /// arms and across builds.
    static func dtypeName(_ dtype: DType) -> String {
        switch dtype {
        case .bool: return "bool"
        case .uint8: return "uint8"
        case .uint16: return "uint16"
        case .uint32: return "uint32"
        case .uint64: return "uint64"
        case .int8: return "int8"
        case .int16: return "int16"
        case .int32: return "int32"
        case .int64: return "int64"
        case .float16: return "float16"
        case .float32: return "float32"
        case .bfloat16: return "bfloat16"
        case .complex64: return "complex64"
        case .float64: return "float64"
        }
    }
}

// MARK: - Idle residency heartbeat

extension EngineV2 {
    /// Keeps the engine's GPU queue active while it idles: one tiny command
    /// buffer per `interval` of continuous idle (any step restarts the clock;
    /// nothing while draining or stopped). nil or zero turns it off; otherwise
    /// the interval is at least 100 ms. Off unless set. The provider's Qwen4
    /// wired residency sets it while its ticket is held, so the driver keeps the
    /// residency sets (it drops them after ~1.8-2.5 s of queue idle). Scheduling
    /// only: every step computes what it computed.
    public func setIdleResidencyHeartbeat(interval: Duration?) {
        loop.setIdleResidencyHeartbeat(interval: interval)
    }
}

// MARK: - Exact Turn Continuation

/// The frontier (first-token) logits of one request, captured on the
/// engine's own prefill path with its prefix cache in force.
@_spi(Benchmarking)
public struct CBv2FrontierLogits: Sendable {
    public let digest: CBv2PrefillLogitDigest
    /// The vector's raw bytes in the dtype the model produced.
    public let raw: Data
}

extension EngineV2 {
    /// Re-prefill the next turn's known prefix while the engine is idle, so
    /// the exact resident bank holds that prefix's state when the turn
    /// arrives. `promptTokens` should end on the canonical grid: the bank
    /// keeps only grid boundaries. Nothing is submitted (nil) while another
    /// request is live; the caller tries again at the next idle point. The
    /// request is prefill-only (its one sampled token is discarded) and has
    /// the lowest priority, and any later submission cancels it. A cancelled
    /// continuation still publishes the grid boundaries it finished.
    public func submitContinuation(
        id: CBv2RequestID, promptTokens: [Int], cacheSalt: String?
    ) throws -> AsyncStream<CBv2Event>? {
        try submitContinuation(
            CBv2Request(id: id, promptTokens: promptTokens, maxTokens: 1, cacheSalt: cacheSalt))
    }

    /// As above for a caller-built request (a provider slot that staged its
    /// durable tier under `prefixCacheReceiptID`). Only the id, prompt, cache
    /// scope and receipt are kept; the rest is the continuation's own.
    public func submitContinuation(_ input: CBv2Request) throws -> AsyncStream<CBv2Event>? {
        guard input.allowsSharedPrefixCache, !input.hasOutOfBandCheckpointInput,
            schedulerConfig.canonicalPrefillGridTokens != nil, input.promptTokens.count > 1,
            hybridPrefixCache != nil || prefixCache != nil || residentPrefixBackend != nil
                || completePrefixCache != nil
        else { return nil }
        var request = CBv2Request(
            id: input.id, promptTokens: input.promptTokens,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 1, priority: Int.min / 2,
            cacheSalt: input.cacheSalt, prefixCacheEnabled: true,
            prefixCacheReceiptID: input.prefixCacheReceiptID)
        request.isContinuation = true
        let id = request.id
        continuationLock.lock()
        defer { continuationLock.unlock() }
        guard loop.registeredStreamCount() == 0 else { return nil }
        let events = try submitOrdinary(request).events
        liveContinuations = [id]
        return events
    }

    /// Any other submission cancels the live continuations. It runs after
    /// the arrival registered its own stream, so a continuation either sees
    /// the arrival in its idle check or is registered before this scan.
    private func cancelContinuations(forArrivalOf request: CBv2Request) {
        guard !request.isContinuation else { return }
        continuationLock.lock()
        let ids = liveContinuations
        liveContinuations.removeAll()
        continuationLock.unlock()
        for id in ids { cancel(id) }
    }

    /// Benchmark seam: start capturing `requestID`'s frontier logits. The loop
    /// holds one capture hook; callers serialize captures.
    @_spi(Benchmarking)
    public func beginFrontierLogitCapture(requestID: CBv2RequestID) -> AnyObject {
        let box = CBv2FrontierLogitBox()
        loop.setPrefillFrontierCapture { id, logits in
            guard id == requestID else { return }
            box.deliver(logits)
        }
        return box
    }

    /// Benchmark seam: wait for the capture begun above, hash and copy the
    /// vector on the engine queue, and clear the hook.
    @_spi(Benchmarking)
    public func finishFrontierLogitCapture(_ handle: AnyObject, timeout: TimeInterval) throws
        -> CBv2FrontierLogits
    {
        defer { loop.setPrefillFrontierCapture(nil) }
        guard nativeShutdownState == nil,
            let box = handle as? CBv2FrontierLogitBox,
            let captured = box.wait(seconds: timeout)
        else {
            throw CBv2PrefillLogitDigestError.prefillProducedNoLogits(seconds: timeout)
        }
        return try loop.onEngineQueueSync {
            let digest = try Self.digest(frontierLogits: captured)
            let vector = captured.ndim == 2 ? captured[0] : captured
            return CBv2FrontierLogits(digest: digest, raw: vector.asData(access: .copy).data)
        }
    }

    /// Benchmark seam: per-tensor SHA-256 of the resident checkpoint at
    /// exactly `tokens.count` in the `cacheSalt` scope (full-attention rows
    /// `[0, p)`, recurrent conv and SSM state), or nil without one.
    @_spi(Benchmarking)
    public func residentCheckpointDigests(cacheSalt: String?, tokens: [Int]) -> [String: String]? {
        guard let arrays = hybridPrefixCache?.checkpointArrays(cacheSalt: cacheSalt, tokens: tokens)
        else { return nil }
        return loop.onEngineQueueSync {
            var result: [String: String] = [:]
            for (name, array) in arrays {
                let bytes = array.asData(access: .copy).data
                result[name] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            }
            return result
        }
    }

    /// Benchmark seam: the resident bank's counters, if it exists.
    @_spi(Benchmarking)
    public var residentBankStats: CBv2HybridPrefixCacheStats? { hybridPrefixCache?.stats }

    /// Benchmark seam: the resident page index's counters, if it exists.
    @_spi(Benchmarking)
    public var benchmarkResidentPageStats: String? {
        (backend as? PagedKVBackend)?.residentPrefixCacheStats.map { "\($0)" }
    }

    /// Benchmark seam: the scheduler geometry this engine runs.
    @_spi(Benchmarking)
    public var benchmarkSchedulerConfig: CBv2SchedulerConfig { schedulerConfig }

    /// Benchmark seam: which prefix tiers this engine hosts.
    @_spi(Benchmarking)
    public var benchmarkPrefixTiers: [String] {
        var tiers: [String] = []
        if hybridPrefixCache != nil { tiers.append("resident_recurrent_bank") }
        if prefixCache != nil { tiers.append("snapshot_prefix_cache") }
        if residentPrefixBackend != nil { tiers.append("resident_paged_blocks") }
        if (backend as? PagedKVBackend)?.residentPrefixIndex != nil {
            tiers.append("resident_paged_index")
        }
        if completePrefixCache != nil { tiers.append("ssd_complete_checkpoints") }
        return tiers
    }
}
