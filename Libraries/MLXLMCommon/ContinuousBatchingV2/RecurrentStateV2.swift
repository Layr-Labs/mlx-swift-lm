// RecurrentStateV2.swift
//
// Request-owned recurrent state for hybrid CBv2 target models. Recurrent
// state is deliberately separate from attention KV: it has fixed per-request
// residency, model-specific tensor shapes, and transactional step lifecycle.

import Foundation
import MLX

/// Explicit model/backend feature gates. Attention-only models inherit the
/// historical all-enabled defaults; first-generation recurrent adapters opt
/// out of paths whose state semantics have not been proven.
public struct CBv2ModelCapabilities: Sendable, Equatable {
    public var supportsPrefixReuse: Bool
    /// Exact committed recurrent state paired with its attention KV.
    public var supportsRecurrentCheckpointReuse: Bool
    public var supportsPagedKV: Bool
    /// Models validated only on observed native types and dynamic segmented
    /// ownership must not enter the historical fixed-precision pool.
    public var requiresNativePagedKV: Bool
    public var supportsCompiledDecode: Bool
    public var supportsPackedPrefill: Bool
    public var supportsMTP: Bool
    /// The model's rectangular MTP forward stages compact recurrence inputs
    /// and can reconstruct a strict accepted prefix without retaining one
    /// full recurrent state per verify position.
    public var supportsCompactRecurrentMTPReplay: Bool
    /// Prefill output depends on the chunk partition, so a recurrent
    /// checkpoint reproduces a cold prefill only where the cold run also has
    /// a boundary: the engine captures only at multiples of its fixed
    /// prefill chunk reached by whole chunks (`CBv2RecurrentCheckpointGeometry`).
    public var alignsRecurrentCheckpointsToPrefillChunks: Bool
    /// Prefill output depends on the chunk partition, so a row's state must
    /// not depend on what else runs in its steps: the scheduler cuts every
    /// prompt into the fixed grid of `prefillChunkSize` from position 0
    /// (`SchedulerV2.fixedPrefillChunkGrid`) instead of shortening a chunk to
    /// the budget left by other rows. The engine also feeds that grid to
    /// recurrent checkpoint geometry, so prompt-end sub-block capture is
    /// refused.
    public var requiresFixedPrefillChunkGrid: Bool
    /// A row's prompt must be cut into the same chunks whatever else the
    /// engine runs (exact multirow serving: a batched row's output equals the
    /// row served alone). The engine then cuts every text prompt on one fixed
    /// grid, the solo stripe when the operator configured one (the partition
    /// a request alone took), else the plain chunk, and disarms the solo
    /// stripe so a lone request is cut on the same grid. Default false.
    public var prefillPartitionIgnoresCompany = false
    package var authenticatesCheckpointGrid = false
    package var dualTierCheckpoints = false

    /// Target layers per mixed MTP turn. Zero keeps whole-cell execution.
    package var mixedPrefillLayers = 0
    /// The sampler's argmaxes (sampled draws, greedy rows beside sampled ones,
    /// MTP verify windows) and the decode step's non-finite flags run through
    /// `CBv2ParallelArgMax` (MLX's `ArgMax` comparator and the same flag, on
    /// many threadgroups a row) instead of MLX's one-threadgroup reductions.
    /// The same tokens and flags. Default false: every model keeps MLX's ops
    /// unless it opts in.
    public var parallelArgMaxSampling = false
    /// The vocabulary of a model whose sampled rows, when every sampled row of
    /// a batch takes the top-k-first path (`DARKBLOOM_CBV2_TOPK_FIRST`), draw
    /// from that path's candidates (`CBv2TopKFirstDraw`: the kept tokens with
    /// their masked-row probabilities and uniforms in one launch a row, MLX's
    /// own log1p / negative / maximum / divide on those few, MLX's argmax
    /// comparator) instead of the token-order masked row, its softmax, the
    /// full-vocabulary noise and the argmax; the step draw and MTP verification
    /// together. The engine runs the draw's self-check at this vocabulary at
    /// load. The same tokens. Default 0: off.
    public var topKFirstDrawVocabulary = 0
    /// The vocabulary of a model whose batches with top-p and neither top-k nor
    /// min-p may draw without the full sort (`DARKBLOOM_CBV2_TOPP_DRAW`,
    /// `CBv2TopPDraw`, which covers one width). The same tokens. Default 0: off.
    public var topPDrawVocabulary = 0
    /// Causal media embeddings substituted at scalar positions are the only
    /// out-of-band input, so a media request bound to an identity of its
    /// evaluated embeddings and spans may capture and restore recurrent
    /// checkpoints in that identity's scope (`permitsHybridCheckpoint`).
    public var supportsCausalMediaCheckpointReuse: Bool
    /// The model runs only on paged KV storage: the engine refuses any other
    /// backend instead of serving it from contiguous rows. Default off.
    public var requiresPagedKV: Bool
    /// The model's prompt bytes depend on where a prompt is cut into chunks.
    /// When set, the scheduler cuts a text prompt only at multiples of this
    /// many tokens, at the prompt end and at a boundary a prefix restore
    /// requires, and runs each such cell whole or not at all, so the cuts
    /// depend on the prompt alone (`SchedulerV2.prefillChunkAlignment`).
    /// Default off.
    public var prefillChunkAlignment: Int?

    public init(
        supportsPrefixReuse: Bool = true,
        supportsRecurrentCheckpointReuse: Bool = false,
        supportsPagedKV: Bool = true,
        requiresNativePagedKV: Bool = false,
        supportsCompiledDecode: Bool = true,
        supportsPackedPrefill: Bool = true,
        supportsMTP: Bool = true,
        supportsCompactRecurrentMTPReplay: Bool = false,
        alignsRecurrentCheckpointsToPrefillChunks: Bool = false,
        supportsCausalMediaCheckpointReuse: Bool = false,
        requiresFixedPrefillChunkGrid: Bool = false,
        requiresPagedKV: Bool = false,
        prefillChunkAlignment: Int? = nil
    ) {
        self.supportsPrefixReuse = supportsPrefixReuse
        self.supportsRecurrentCheckpointReuse = supportsRecurrentCheckpointReuse
        self.supportsPagedKV = supportsPagedKV
        self.requiresNativePagedKV = requiresNativePagedKV
        self.supportsCompiledDecode = supportsCompiledDecode
        self.supportsPackedPrefill = supportsPackedPrefill
        self.supportsMTP = supportsMTP
        self.supportsCompactRecurrentMTPReplay = supportsCompactRecurrentMTPReplay
        self.alignsRecurrentCheckpointsToPrefillChunks = alignsRecurrentCheckpointsToPrefillChunks
        self.requiresFixedPrefillChunkGrid = requiresFixedPrefillChunkGrid
        self.supportsCausalMediaCheckpointReuse = supportsCausalMediaCheckpointReuse
        self.requiresPagedKV = requiresPagedKV
        self.prefillChunkAlignment = prefillChunkAlignment
    }

    public static let attentionOnly = CBv2ModelCapabilities()
    public static let initialRecurrentTarget = CBv2ModelCapabilities(
        supportsPrefixReuse: false,
        supportsPagedKV: false,
        supportsCompiledDecode: false,
        supportsPackedPrefill: false,
        supportsMTP: false,
        supportsCompactRecurrentMTPReplay: false)
}

public protocol CBv2ModelCapabilityProviding {
    var cbv2Capabilities: CBv2ModelCapabilities { get }
}

/// Tensor shapes for one recurrent model layer. Shapes include the singleton
/// request row so `elements` is also the exact per-request element count.
public struct CBv2RecurrentLayerStateSpec: Sendable, Equatable {
    public let modelLayerIndex: Int
    public let convShape: [Int]
    public let convDType: DType
    public let ssmShape: [Int]
    public let ssmDType: DType

    public init(
        modelLayerIndex: Int,
        convShape: [Int], convDType: DType,
        ssmShape: [Int], ssmDType: DType = .float32
    ) {
        self.modelLayerIndex = modelLayerIndex
        self.convShape = convShape
        self.convDType = convDType
        self.ssmShape = ssmShape
        self.ssmDType = ssmDType
    }

    /// A convolution-only recurrent layer (for example LFM2 short
    /// convolutions). Its SSM shape has zero elements and request state
    /// carries `ssm == nil`: no SSM tensor is allocated, staged, charged,
    /// captured or encoded into a checkpoint.
    public static func convolutionOnly(
        modelLayerIndex: Int, convShape: [Int], convDType: DType
    ) -> CBv2RecurrentLayerStateSpec {
        CBv2RecurrentLayerStateSpec(
            modelLayerIndex: modelLayerIndex, convShape: convShape, convDType: convDType,
            ssmShape: [1, 0], ssmDType: .float32)
    }

    /// False for convolution-only layers (an SSM shape with zero elements).
    public var hasSSMState: Bool { !ssmShape.contains(0) }

    /// Whether `ssm` is this layer's exact SSM tensor, or absent when the
    /// layer declares no SSM state.
    public func admitsSSM(_ ssm: MLXArray?) -> Bool {
        guard hasSSMState else { return ssm == nil }
        guard let ssm else { return false }
        return ssm.shape == ssmShape && ssm.dtype == ssmDType
    }
}

public enum CBv2RecurrentStateError: Error, Equatable {
    case invalidSpec(String)
    case byteCountOverflow
    case lifecycleViolation(String)
}

/// Complete fixed-residency description for one request.
public struct CBv2RecurrentStateSpec: Sendable, Equatable {
    /// One committed generation plus the two pending generations retained by
    /// chained decode and serial MTP verification before finalization.
    public static let maximumLiveGenerations = 3

    public let layers: [CBv2RecurrentLayerStateSpec]

    public init(layers: [CBv2RecurrentLayerStateSpec]) {
        self.layers = layers
    }

    /// Exact fixed bytes for one live request. Every multiplication and sum
    /// is checked; malformed or hostile configurations fail instead of
    /// wrapping into an artificially small admission charge.
    public func fixedBytesPerRequest() throws -> Int {
        var total = 0
        var seen = Set<Int>()
        for layer in layers {
            guard seen.insert(layer.modelLayerIndex).inserted else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "duplicate recurrent model layer \(layer.modelLayerIndex)")
            }
            let conv = try Self.byteCount(shape: layer.convShape, dtype: layer.convDType)
            let ssm = try Self.byteCount(shape: layer.ssmShape, dtype: layer.ssmDType)
            let (layerBytes, layerOverflow) = conv.addingReportingOverflow(ssm)
            let (newTotal, totalOverflow) = total.addingReportingOverflow(layerBytes)
            guard !layerOverflow, !totalOverflow else {
                throw CBv2RecurrentStateError.byteCountOverflow
            }
            total = newTotal
        }
        return total
    }

    public func peakBytesPerRequest() throws -> Int {
        let (bytes, overflow) = try fixedBytesPerRequest().multipliedReportingOverflow(
            by: Self.maximumLiveGenerations)
        guard !overflow else { throw CBv2RecurrentStateError.byteCountOverflow }
        return bytes
    }

    /// Per-generation allocator bound, including a request row that aliases
    /// a larger batched allocation. This runs only during engine construction.
    func allocationBytesPerGeneration(policy: AllocationFootprintPolicy) throws -> Int {
        _ = try fixedBytesPerRequest()
        var total = 0
        for layer in layers {
            for (shape, dtype) in [
                (layer.convShape, layer.convDType), (layer.ssmShape, layer.ssmDType),
            ] {
                let logical = try Self.byteCount(shape: shape, dtype: dtype)
                // An absent tensor (convolution-only layer) allocates nothing.
                guard logical > 0 else { continue }
                guard
                    let bytes = CBv2AuxiliaryAllocationProjection.maximumBytesPerUnit(
                        logical, policy: policy)
                else {
                    throw CBv2RecurrentStateError.byteCountOverflow
                }
                let (next, overflow) = total.addingReportingOverflow(bytes)
                guard !overflow else { throw CBv2RecurrentStateError.byteCountOverflow }
                total = next
            }
        }
        return total
    }

    public var modelLayerIndices: [Int] { layers.map(\.modelLayerIndex) }

    private static func byteCount(shape: [Int], dtype: DType) throws -> Int {
        guard !shape.isEmpty, shape.allSatisfy({ $0 >= 0 }) else {
            throw CBv2RecurrentStateError.invalidSpec(
                "recurrent shapes must be nonempty and nonnegative")
        }
        var elements = 1
        for dimension in shape {
            let (next, overflow) = elements.multipliedReportingOverflow(by: dimension)
            guard !overflow else { throw CBv2RecurrentStateError.byteCountOverflow }
            elements = next
        }
        let (bytes, overflow) = elements.multipliedReportingOverflow(by: dtype.size)
        guard !overflow else { throw CBv2RecurrentStateError.byteCountOverflow }
        return bytes
    }
}

public struct CBv2RecurrentLayerState {
    public let conv: MLXArray?
    public let ssm: MLXArray?
    /// Set when this state is row `batchRow` of one batched step's new-state
    /// tensors (`CBv2RecurrentBatchCarry`). Nil for every other state.
    public let batchOrigin: CBv2RecurrentBatchOrigin?
    public let batchRow: Int

    /// One optional prefix per committed layer. Replacement and release drop it
    /// with its exact SSM generation. Rollback keeps that generation intact.
    public struct PendingReplay {
        public let base: MLXArray
        public let tape: MLXArray
        public let tapeGB: MLXArray
        public let keep: Int

        public init(base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int) {
            self.base = base
            self.tape = tape
            self.tapeGB = tapeGB
            self.keep = keep
        }
    }

    public let pendingReplay: PendingReplay?

    public init(conv: MLXArray?, ssm: MLXArray?) {
        self.init(conv: conv, ssm: ssm, pendingReplay: nil)
    }

    public init(conv: MLXArray?, ssm: MLXArray?, pendingReplay: PendingReplay?) {
        self.pendingReplay = pendingReplay
        self.conv = conv
        self.ssm = ssm
        self.batchOrigin = nil
        self.batchRow = 0
    }

    /// Row `row` of a batched step. `conv`/`ssm` are the same one-row views a
    /// plain split of the batched tensors produces.
    public init(origin: CBv2RecurrentBatchOrigin, row: Int) {
        self.pendingReplay = nil
        self.conv = origin.conv[row ..< row + 1]
        self.ssm = origin.ssm[row ..< row + 1]
        self.batchOrigin = origin
        self.batchRow = row
    }
}

/// The new-state tensors of one batched recurrent step, shared by the row
/// states split from it. The row views already keep these allocations alive,
/// so holding the tensors themselves retains nothing more.
public final class CBv2RecurrentBatchOrigin {
    public let conv: MLXArray
    public let ssm: MLXArray
    public let rows: Int

    public init(conv: MLXArray, ssm: MLXArray) {
        precondition(conv.dim(0) == ssm.dim(0), "recurrent batch origin row count mismatch")
        self.conv = conv
        self.ssm = ssm
        self.rows = conv.dim(0)
    }
}

/// Batched recurrent state carried from one step to the next.
///
/// A recurrent layer splits its new state into one-row views, one per
/// request, and the next step used to join those views back into a batch: a
/// copy of every row's state, per layer, per step. When the next step's rows
/// are exactly the previous step's rows in the same order, the join of the
/// views of X is X, so the layer can take X as it is. Any other case (a row
/// joined or left, another order, a rollback to an older generation, a state
/// built by another path) returns nil and the caller joins the rows as before.
/// The values that reach the layer are the same either way.
/// `DARKBLOOM_RECURRENT_BATCH_CARRY=0` turns the carry off.
public enum CBv2RecurrentBatchCarry {
    public static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_RECURRENT_BATCH_CARRY"] != "0"

    private final class Counts: @unchecked Sendable {
        let lock = NSLock()
        var carried = 0
        var joined = 0
    }
    private static let counts = Counts()

    /// The batch origin every state in `states` is a row of, in order; nil
    /// when the rows must be joined.
    public static func carried(_ states: [CBv2RecurrentLayerState?]) -> CBv2RecurrentBatchOrigin? {
        guard states.count > 1 else { return nil }
        let origin = match(states)
        counts.lock.lock()
        if origin != nil { counts.carried += 1 } else { counts.joined += 1 }
        counts.lock.unlock()
        return origin
    }

    private static func match(_ states: [CBv2RecurrentLayerState?]) -> CBv2RecurrentBatchOrigin? {
        guard enabled, let origin = states[0]?.batchOrigin, origin.rows == states.count else {
            return nil
        }
        for (row, state) in states.enumerated() {
            guard let state, state.batchOrigin === origin, state.batchRow == row else {
                return nil
            }
        }
        return origin
    }

    /// Batched layer calls that took the carried tensors and that joined the
    /// rows, since the last reset (counts only; for benchmarks and tests).
    public static func snapshotCounts(reset: Bool = false) -> (carried: Int, joined: Int) {
        counts.lock.lock()
        defer { counts.lock.unlock() }
        let value = (counts.carried, counts.joined)
        if reset {
            counts.carried = 0
            counts.joined = 0
        }
        return value
    }
}

/// Owned recurrent rows for a request that has stopped stepping.
///
/// A request's committed state is a one-row view of its last step's batched
/// new-state tensors, and an MLX view keeps the whole allocation alive. While
/// the request steps, that lasts one step. A request paused by backpressure
/// would keep the batch of every lane it last stepped with alive until it
/// resumes. A paused request therefore copies its own row out, when it is
/// paused and on every plain commit that settles while it stays paused. The
/// copy is a one-row gather: the same bits, no floating arithmetic.
/// `DARKBLOOM_RECURRENT_REOWN_ON_PAUSE=0` turns the rule off; `=always`
/// applies it to every request on every plain commit (measurement only).
public enum CBv2RecurrentRowOwnership {
    public enum Mode: Sendable { case off, onPause, always }

    public static let mode: Mode = {
        switch ProcessInfo.processInfo.environment["DARKBLOOM_RECURRENT_REOWN_ON_PAUSE"] {
        case "0": return .off
        case "always": return .always
        default: return .onPause
        }
    }()

    private final class Counts: @unchecked Sendable {
        let lock = NSLock()
        var layers = 0
        var pauses = 0
    }
    private static let counts = Counts()

    static func ownedRow(_ x: MLXArray) -> MLXArray {
        take(x, MLXArray([Int32(0)]), axis: 0)
    }

    static func record(layers: Int) {
        counts.lock.lock()
        counts.layers += layers
        counts.lock.unlock()
    }

    static func recordPause() {
        counts.lock.lock()
        counts.pauses += 1
        counts.lock.unlock()
    }

    /// Layer states copied out since the last reset (a count only; for
    /// benchmarks and tests).
    public static func snapshotCount(reset: Bool = false) -> Int {
        counts.lock.lock()
        defer { counts.lock.unlock() }
        let value = counts.layers
        if reset { counts.layers = 0 }
        return value
    }

    /// Pauses of requests with recurrent state since the last reset, in every
    /// mode (a count only; for benchmarks and tests).
    public static func snapshotPauses(reset: Bool = false) -> Int {
        counts.lock.lock()
        defer { counts.lock.unlock() }
        let value = counts.pauses
        if reset { counts.pauses = 0 }
        return value
    }
}

/// One layer's compact representation of a rectangular recurrent verify.
/// The replay closure is invoked only for a strict accepted prefix. Full
/// acceptance may lazily materialize an exact final state; rollback discards
/// both commit paths.
public struct CBv2RecurrentPrefixReplayStage {
    public let positions: Int
    public let finalState: CBv2RecurrentLayerState
    public let materializedByteCount: Int
    public let evaluationRoots: [MLXArray]
    /// Additional materialized roots retained only after a strict-prefix
    /// commit. They stay charged until a later recurrent generation commits.
    public let strictReplayRetainedByteCount: Int
    public let strictReplayRetainedRoots: [MLXArray]
    /// Roots needed by a lazy full-accept materialization until its successor
    /// evaluates and commits. The final state itself remains covered by the
    /// request's ordinary one-generation charge.
    public let fullAcceptanceRetainedByteCount: Int
    public let fullAcceptanceRetainedRoots: [MLXArray]
    /// Optional commit-time materialization for full acceptance. This keeps
    /// rejectable exact-tail copies out of the verify graph.
    fileprivate let fullAcceptance: (() -> CBv2RecurrentLayerState)?
    /// When true, `finalState.ssm` is a lazy fallback graph (e.g. a paired
    /// window's seam state) and is skipped from eager forward evaluation roots.
    public let deferFinalSSM: Bool
    fileprivate let replay: (Int) -> CBv2RecurrentLayerState

    public init(
        positions: Int,
        finalConv: MLXArray,
        finalSSM: MLXArray,
        materializedByteCount: Int,
        evaluationRoots: [MLXArray],
        strictReplayRetainedByteCount: Int,
        strictReplayRetainedRoots: [MLXArray],
        fullAcceptanceRetainedByteCount: Int = 0,
        fullAcceptanceRetainedRoots: [MLXArray] = [],
        fullAcceptance: (() -> CBv2RecurrentLayerState)? = nil,
        deferFinalSSM: Bool = false,
        replay: @escaping (Int) -> CBv2RecurrentLayerState
    ) throws {
        guard positions >= 2 else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "prefix replay requires at least two positions")
        }
        guard materializedByteCount >= 0,
            strictReplayRetainedByteCount >= 0,
            fullAcceptanceRetainedByteCount >= 0
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "prefix replay materialized bytes must be nonnegative")
        }
        self.positions = positions
        self.finalState = CBv2RecurrentLayerState(conv: finalConv, ssm: finalSSM)
        self.materializedByteCount = materializedByteCount
        self.evaluationRoots = evaluationRoots
        self.strictReplayRetainedByteCount = strictReplayRetainedByteCount
        self.strictReplayRetainedRoots = strictReplayRetainedRoots
        self.fullAcceptanceRetainedByteCount = fullAcceptanceRetainedByteCount
        self.fullAcceptanceRetainedRoots = fullAcceptanceRetainedRoots
        self.fullAcceptance = fullAcceptance
        self.deferFinalSSM = deferFinalSSM
        self.replay = replay
    }
}

/// One request's recurrent state. Mutated only by the engine thread.
public final class CBv2RecurrentRequestState {
    public let spec: CBv2RecurrentStateSpec
    public let byteCount: Int
    private let requiredLayers: Set<Int>
    private let sortedLayerIndices: [Int]
    private let convolutionOnlyLayers: Set<Int>

    /// `DARKBLOOM_CBV2_RECURRENT_STATIC_LAYOUT`: cache the immutable sorted
    /// recurrent layer ordering and required layer set on each request state,
    /// avoiding repeated set/sort/flatMap allocations on every transaction.
    /// Unset/`1`: on; `0/off/false/no`: recompute per transaction. Read once.
    static let staticLayoutEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_RECURRENT_STATIC_LAYOUT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public var materializedByteCount: Int {
        var total = committed.isEmpty ? 0 : byteCount
        let (retainedTotal, retainedOverflow) = total.addingReportingOverflow(
            committedTransitionRetainedByteCount)
        if retainedOverflow { return Int.max }
        total = retainedTotal
        for generation in pending {
            let generationBytes: Int
            if let replay = generation.prefixReplay {
                generationBytes = replay.values.reduce(0) { partial, stage in
                    let (sum, overflow) = partial.addingReportingOverflow(
                        stage.materializedByteCount)
                    return overflow ? Int.max : sum
                }
            } else {
                let generations = generation.capturedPositions ?? 1
                let (bytes, overflow) = byteCount.multipliedReportingOverflow(
                    by: generations)
                generationBytes = overflow ? Int.max : bytes
            }
            let (sum, overflow) = total.addingReportingOverflow(generationBytes)
            if overflow { return Int.max }
            total = sum
        }
        return total
    }

    private struct Generation {
        let id: UInt64
        let layers: [Int: CBv2RecurrentLayerState]
        /// Non-nil marks a CAPTURED verify-window generation: every layer's
        /// conv/ssm array carries a leading per-position axis of this length
        /// (`[S, ...]` instead of the spec's `[1, ...]`). Such a generation
        /// can only leave `pending` through `commit(keepPositions:)` (which
        /// selects one position) or `rollback()`.
        let capturedPositions: Int?
        /// Non-nil marks a compact replay verify generation. It is mutually
        /// exclusive with `capturedPositions`; `layers` contains its final
        /// full-window states.
        let prefixReplay: [Int: CBv2RecurrentPrefixReplayStage]?
        /// Layer-sliced prompt transaction: `layers` carries only the
        /// recurrent layers staged by this slice and commit merges them into
        /// the committed state, leaving untouched layers (including
        /// never-initialized ones) as they were.
        let layerSlice: Bool
    }

    private var committed: [Int: CBv2RecurrentLayerState] = [:]
    private var committedTransitionGeneration: UInt64?
    private var committedTransitionRetainedByteCount = 0
    private var committedTransitionRetainedRoots: [MLXArray] = []
    // Retention is charged per window. A partial overwrite cannot drop that
    // charge while an untouched layer may still reference the window.
    private var transitionLayers: Set<Int> = []

    /// What a settled verify window still holds beside the committed state
    /// (its replay inputs, or the kept window's backing) until the next
    /// committed generation or release. Inspection only (allocation checks).
    public var retainedTransitionArrays: [MLXArray] { committedTransitionRetainedRoots }
    private var pending: [Generation] = []
    /// True while the request is paused (`CBv2RecurrentRowOwnership`).
    private var ownsCommittedRows = CBv2RecurrentRowOwnership.mode == .always
    private var nextGeneration: UInt64 = 0
    private var bindingOpen = false
    public private(set) var isReleased = false

    /// What verify-window commits dropped while `CBv2MTPGapReorder` is on:
    /// freeing it is host work that no launch waits for, so the engine frees
    /// it after its step submitted (`releaseHeldArrays`). Never read.
    private var held: [Any] = []
    public var holdsReleasedArrays: Bool { !held.isEmpty }

    fileprivate func hold(_ object: Any) { held.append(object) }

    /// Frees what commits dropped since the last call.
    public func releaseHeldArrays() { held.removeAll(keepingCapacity: true) }

    public init(spec: CBv2RecurrentStateSpec) throws {
        self.spec = spec
        self.byteCount = try spec.fixedBytesPerRequest()
        let indices = spec.modelLayerIndices
        self.requiredLayers = Set(indices)
        self.sortedLayerIndices = indices.sorted()
        self.convolutionOnlyLayers = Set(
            spec.layers.filter { !$0.hasSSMState }.map(\.modelLayerIndex))
    }

    public init(
        spec: CBv2RecurrentStateSpec,
        adoptedCommitted layers: [Int: CBv2RecurrentLayerState]
    ) throws {
        self.spec = spec
        self.byteCount = try spec.fixedBytesPerRequest()
        let indices = spec.modelLayerIndices
        self.requiredLayers = Set(indices)
        self.sortedLayerIndices = indices.sorted()
        self.convolutionOnlyLayers = Set(
            spec.layers.filter { !$0.hasSSMState }.map(\.modelLayerIndex))
        var adopted: [Int: CBv2RecurrentLayerState] = [:]
        for layer in spec.layers {
            guard let state = layers[layer.modelLayerIndex] else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted recurrent state is missing layer \(layer.modelLayerIndex)")
            }
            guard let conv = state.conv, state.ssm != nil || !layer.hasSSMState else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted recurrent layer \(layer.modelLayerIndex) is incomplete")
            }
            guard conv.shape == layer.convShape else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted conv shape \(conv.shape) != spec \(layer.convShape) "
                        + "at layer \(layer.modelLayerIndex)")
            }
            guard layer.admitsSSM(state.ssm) else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted ssm \(state.ssm.map { "\($0.shape)/\($0.dtype)" } ?? "absent") "
                        + "!= spec \(layer.ssmShape)/\(layer.ssmDType) "
                        + "at layer \(layer.modelLayerIndex)")
            }
            adopted[layer.modelLayerIndex] = CBv2RecurrentLayerState(conv: conv, ssm: state.ssm)
        }
        guard adopted.count == spec.layers.count else {
            throw CBv2RecurrentStateError.invalidSpec(
                "adopted recurrent state layer count mismatch")
        }
        self.committed = adopted
    }

    /// The latest CONFIRMED per-layer state, or nil when none exists.
    ///
    /// This is deliberately NOT `state(modelLayerIndex:)`, which returns
    /// the newest VISIBLE state — `pending.last` when a speculative
    /// generation exists (a chained-decode successor, a pipelined prefill
    /// successor, an unresolved MTP verify window). Those are positions
    /// the engine has not confirmed and may roll back, so a boundary
    /// snapshot must never come from one.
    ///
    /// **Caller contract:** which POSITION this state belongs to is the
    /// caller's knowledge, not this type's. `committed` advances exactly
    /// once per `commit()`, so a caller that commits a generation and then
    /// reads this — as `EngineLoopV2.finalize` does — sees the state after
    /// that generation's tokens, even when a successor is already pending.
    /// A caller that reads it at an arbitrary time learns only "the last
    /// confirmed state", which is why the prefix bank tracks the position
    /// itself in `CBv2RecurrentCaptureGeometry` rather than inferring it
    /// from the scheduler's optimistically advanced token cursor.
    public func confirmedStateSnapshot() -> [Int: CBv2RecurrentLayerState]? {
        guard !isReleased, !committed.isEmpty else { return nil }
        // Prefix snapshots can outlive this request. Export only the model state.
        return committed.mapValues { CBv2RecurrentLayerState(conv: $0.conv, ssm: $0.ssm) }
    }

    /// Bind the latest visible generation for a target forward. A chained
    /// decode therefore reads the previous still-pending generation without
    /// prematurely committing it.
    public func bind() throws -> CBv2RecurrentStateEvaluation {
        guard !isReleased else {
            throw CBv2RecurrentStateError.lifecycleViolation("bind after release")
        }
        guard !bindingOpen else {
            throw CBv2RecurrentStateError.lifecycleViolation("overlapping recurrent bindings")
        }
        let last = pending.last
        if let captured = last?.capturedPositions {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "bind over an unresolved captured verify window (\(captured) positions)")
        }
        if last?.prefixReplay != nil {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "bind over an unresolved compact prefix replay window")
        }
        bindingOpen = true
        let input: [Int: CBv2RecurrentLayerState]
        if let last, last.layerSlice {
            var merged = committed
            for generation in pending {
                merged.merge(generation.layers) { _, new in new }
            }
            input = merged
        } else {
            input = last?.layers ?? committed
        }
        let useStaticLayout = Self.staticLayoutEnabled
        let evaluation = CBv2RecurrentStateEvaluation(
            owner: self, generation: nextGeneration, input: input,
            requiredLayers: useStaticLayout ? requiredLayers : Set(spec.modelLayerIndices),
            sortedLayerIndices: useStaticLayout ? sortedLayerIndices : nil,
            convolutionOnlyLayers: convolutionOnlyLayers)
        nextGeneration &+= 1
        return evaluation
    }

    fileprivate func evaluate(
        generation: UInt64, layers: [Int: CBv2RecurrentLayerState],
        capturedPositions: Int?,
        prefixReplay: [Int: CBv2RecurrentPrefixReplayStage]?,
        layerSlice: Bool = false
    ) throws {
        guard bindingOpen, !isReleased else {
            throw CBv2RecurrentStateError.lifecycleViolation("evaluate without an active binding")
        }
        guard capturedPositions == nil || prefixReplay == nil else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix captured and compact replay generations")
        }
        pending.append(
            Generation(
                id: generation, layers: layers,
                capturedPositions: capturedPositions, prefixReplay: prefixReplay,
                layerSlice: layerSlice))
        bindingOpen = false
    }

    fileprivate func abandonBinding() {
        bindingOpen = false
    }

    fileprivate func commit(generation: UInt64, keepPositions: Int? = nil) throws {
        guard !isReleased, let first = pending.first, first.id == generation else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent commits must follow evaluation order")
        }
        let holds =
            CBv2MTPGapReorder.enabled
            && (first.capturedPositions != nil || first.prefixReplay != nil)
        func clearOlderTransitionRetention() {
            if holds {
                hold(first)
                hold(committed)
            }
            guard let retainedGeneration = committedTransitionGeneration,
                generation > retainedGeneration
            else { return }
            if first.layerSlice {
                transitionLayers.subtract(first.layers.keys)
                guard transitionLayers.isEmpty else { return }
            }
            transitionLayers = []
            if holds { hold(committedTransitionRetainedRoots) }
            committedTransitionGeneration = nil
            committedTransitionRetainedByteCount = 0
            committedTransitionRetainedRoots.removeAll(keepingCapacity: false)
        }
        if let captured = first.capturedPositions {
            guard let keep = keepPositions, (1 ... captured).contains(keep) else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "captured commit requires keepPositions in 1...\(captured) "
                        + "(got \(String(describing: keepPositions)))")
            }
            clearOlderTransitionRetention()
            committed = first.layers.mapValues { layer in
                CBv2RecurrentLayerState(
                    conv: layer.conv.map { $0[(keep - 1) ..< keep] },
                    ssm: layer.ssm.map { $0[(keep - 1) ..< keep] })
            }
            // MLX slices share their allocation: selecting one prefix does
            // not release the other positions in the captured backing stack.
            // Preserve that obligation through rollback of later work, until
            // a newer committed generation replaces these views or release.
            if captured > 1 {
                let (retained, overflow) = byteCount.multipliedReportingOverflow(by: captured - 1)
                committedTransitionGeneration = generation
                transitionLayers = requiredLayers
                committedTransitionRetainedByteCount = overflow ? Int.max : retained
                committedTransitionRetainedRoots = first.layers.values.flatMap {
                    [$0.conv, $0.ssm].compactMap { $0 }
                }
            }
        } else if let replay = first.prefixReplay {
            guard let positions = replay.values.first?.positions,
                let keep = keepPositions, (1 ... positions).contains(keep)
            else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "prefix replay commit requires a valid keepPositions")
            }
            clearOlderTransitionRetention()
            let fullAcceptance = keep == positions
            if fullAcceptance {
                committed = replay.mapValues { stage in
                    stage.fullAcceptance?() ?? stage.finalState
                }
            } else {
                committed = replay.mapValues { $0.replay(keep) }
            }
            var retainedBytes = 0
            var retainedRoots: [MLXArray] = []
            let replayIndices = Self.staticLayoutEnabled ? sortedLayerIndices : replay.keys.sorted()
            for index in replayIndices {
                guard let stage = replay[index] else { continue }
                let stageBytes =
                    fullAcceptance
                    ? stage.fullAcceptanceRetainedByteCount
                    : stage.strictReplayRetainedByteCount
                let (sum, overflow) = retainedBytes.addingReportingOverflow(stageBytes)
                retainedBytes = overflow ? Int.max : sum
                let stageRoots =
                    fullAcceptance
                    ? stage.fullAcceptanceRetainedRoots
                    : stage.strictReplayRetainedRoots
                if !stageRoots.isEmpty {
                    if retainedRoots.isEmpty {
                        retainedRoots.reserveCapacity(replayIndices.count * stageRoots.count)
                    }
                    retainedRoots.append(contentsOf: stageRoots)
                }
            }
            if retainedBytes > 0 || !retainedRoots.isEmpty {
                committedTransitionGeneration = generation
                transitionLayers = requiredLayers
                committedTransitionRetainedByteCount = retainedBytes
                committedTransitionRetainedRoots = retainedRoots
            }
        } else {
            guard keepPositions == nil else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "keepPositions is only valid for captured or prefix replay verify windows")
            }
            clearOlderTransitionRetention()
            if first.layerSlice {
                var merged = committed
                merged.merge(first.layers) { _, new in new }
                committed = merged
            } else {
                committed = first.layers
            }
            if ownsCommittedRows { reownCommittedRows() }
        }
        pending.removeFirst()
    }

    fileprivate func rollback(generation: UInt64) throws {
        guard !isReleased, let last = pending.last, last.id == generation else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent rollback must target the newest pending generation")
        }
        pending.removeLast()
    }

    /// Create a detached evaluation over `layerIndices` seeded with the exact
    /// full-acceptance post-verify recurrent states (`finalConv`, `finalSSM`)
    /// staged in the newest pending prefix-replay generation. The returned
    /// evaluation does NOT hold `bindingOpen` and its `deinit` never calls
    /// `abandonBinding()`, so discarding it on a speculative prefix miss has
    /// zero side effects on `self`.
    package func makeDetachedFullAcceptPrefixEvaluation(
        layerIndices: [Int]
    ) -> CBv2RecurrentStateEvaluation? {
        guard !isReleased, !layerIndices.isEmpty, Set(layerIndices).count == layerIndices.count,
            let newest = pending.last,
            let replays = newest.prefixReplay
        else { return nil }
        var input: [Int: CBv2RecurrentLayerState] = [:]
        input.reserveCapacity(layerIndices.count)
        for index in layerIndices {
            guard requiredLayers.contains(index),
                let stage = replays[index],
                let finalConv = stage.finalState.conv,
                let finalSSM = stage.finalState.ssm
            else { return nil }
            input[index] = CBv2RecurrentLayerState(conv: finalConv, ssm: finalSSM)
        }
        return CBv2RecurrentStateEvaluation(
            detachedInput: input,
            requiredLayers: Set(layerIndices))
    }

    /// Test/integration inspection of the latest visible state.
    public func state(modelLayerIndex: Int) -> CBv2RecurrentLayerState? {
        for generation in pending.reversed() {
            if let layer = generation.layers[modelLayerIndex] { return layer }
            if !generation.layerSlice { break }
        }
        return committed[modelLayerIndex]
    }

    /// The engine paused or resumed this request (backpressure). While it is
    /// paused its committed rows are owned copies (`CBv2RecurrentRowOwnership`).
    public func setPaused(_ paused: Bool) {
        if paused { CBv2RecurrentRowOwnership.recordPause() }
        let mode = CBv2RecurrentRowOwnership.mode
        guard mode != .off else { return }
        ownsCommittedRows = paused || mode == .always
        if paused { reownCommittedRows() }
    }

    private func reownCommittedRows() {
        // A settled verify window accounts for its own backing; leave it.
        guard !isReleased, !committed.isEmpty, committedTransitionRetainedRoots.isEmpty,
            committedTransitionGeneration == nil,
            committed.values.allSatisfy({ $0.pendingReplay == nil })
        else { return }
        var owned: [Int: CBv2RecurrentLayerState] = [:]
        var roots: [MLXArray] = []
        for (index, state) in committed {
            let conv = state.conv.map(CBv2RecurrentRowOwnership.ownedRow)
            let ssm = state.ssm.map(CBv2RecurrentRowOwnership.ownedRow)
            owned[index] = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
            if let conv { roots.append(conv) }
            if let ssm { roots.append(ssm) }
        }
        eval(roots)
        committed = owned
        CBv2RecurrentRowOwnership.record(layers: owned.count)
    }

    /// The engine has stopped and synchronized a failed planned cohort. No
    /// forward/evaluation object may remain reachable when this is called.
    /// Committed state is released by the ordinary request retirement next.
    func discardPendingAfterSynchronization() {
        bindingOpen = false
        pending.removeAll()
    }

    public func release() throws {
        guard !bindingOpen, pending.isEmpty else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "release with recurrent work still in flight")
        }
        committed.removeAll(keepingCapacity: false)
        transitionLayers = []
        committedTransitionGeneration = nil
        committedTransitionRetainedByteCount = 0
        committedTransitionRetainedRoots.removeAll(keepingCapacity: false)
        held.removeAll(keepingCapacity: false)
        isReleased = true
    }
}

/// A single forward's recurrent transaction. The model reads its row-local
/// input and stages one output for every declared recurrent layer. The engine
/// then calls `evaluate()` before submitting the arrays to MLX and later
/// chooses exactly one of `commit()` or `rollback()` at finalization.
public final class CBv2RecurrentStateEvaluation {
    package var layerSlice: CBv2PrefillLayerSlice?

    func resume(_ slice: CBv2PrefillLayerSlice) {
        layerSlice = slice
        swap(&staged, &slice.states)
    }

    func suspend(_ slice: CBv2PrefillLayerSlice) -> [MLXArray] {
        precondition(!isDetached && !evaluated && !isCaptured && !layerSliceMode)
        swap(&staged, &slice.states)
        owner?.abandonBinding()
        evaluated = true
        return sliceRoots
    }

    private var sliceRoots: [MLXArray] = []
    private weak var owner: CBv2RecurrentRequestState?
    private let generation: UInt64
    private var input: [Int: CBv2RecurrentLayerState]
    private let requiredLayers: Set<Int>
    private let sortedLayerIndices: [Int]?
    /// Declared layers without SSM state; they stage `ssm == nil`.
    private let convolutionOnlyLayers: Set<Int>
    private var staged: [Int: CBv2RecurrentLayerState] = [:]
    private var stagedCapturedPositions: Int?
    private var stagedPrefixReplay: [Int: CBv2RecurrentPrefixReplayStage] = [:]
    private var layerSliceMode = false
    private var evaluated = false
    private var finalized = false
    private let isDetached: Bool

    /// True when this transaction staged per-position captured stacks
    /// (MTP capture-verify) and must be finalized via
    /// `commit(keepPositions:)` or `rollback()`.
    public var isCaptured: Bool {
        stagedCapturedPositions != nil || !stagedPrefixReplay.isEmpty
    }

    fileprivate init(
        owner: CBv2RecurrentRequestState, generation: UInt64,
        input: [Int: CBv2RecurrentLayerState], requiredLayers: Set<Int>,
        sortedLayerIndices: [Int]? = nil,
        convolutionOnlyLayers: Set<Int>
    ) {
        self.owner = owner
        self.generation = generation
        self.input = input
        self.requiredLayers = requiredLayers
        self.convolutionOnlyLayers = convolutionOnlyLayers
        self.sortedLayerIndices = sortedLayerIndices
        self.isDetached = false
    }

    fileprivate init(
        detachedInput: [Int: CBv2RecurrentLayerState],
        requiredLayers: Set<Int>, convolutionOnlyLayers: Set<Int> = []
    ) {
        self.owner = nil
        self.generation = 0
        self.input = detachedInput
        self.requiredLayers = requiredLayers
        self.sortedLayerIndices = nil
        self.convolutionOnlyLayers = convolutionOnlyLayers
        self.isDetached = true
    }

    deinit {
        if !isDetached && !evaluated { owner?.abandonBinding() }
    }

    /// The first of two neighbouring prompt windows that one forward reads
    /// layer by layer (`CBv2PromptPiecesForwardable`): a detached evaluation
    /// over this one's input. This one then carries the second window, each
    /// layer from the state the first staged for it (`takeInput`).
    package func makeLeadingWindow() -> CBv2RecurrentStateEvaluation? {
        guard !isDetached, !evaluated, !finalized, layerSlice == nil, !layerSliceMode,
            staged.isEmpty, stagedPrefixReplay.isEmpty, stagedCapturedPositions == nil
        else { return nil }
        return CBv2RecurrentStateEvaluation(
            detachedInput: input, requiredLayers: requiredLayers,
            convolutionOnlyLayers: convolutionOnlyLayers)
    }

    package func takeInput(_ index: Int, from leading: CBv2RecurrentStateEvaluation) {
        precondition(leading.isDetached && !evaluated && staged[index] == nil)
        guard let state = leading.staged[index] else {
            preconditionFailure("the leading prompt window staged no state for layer \(index)")
        }
        input[index] = state
    }

    /// What a leading prompt window staged: the request's state between the two
    /// windows. Nil until every declared layer staged.
    package var leadingWindowStates: [Int: CBv2RecurrentLayerState]? {
        isDetached && staged.count == requiredLayers.count ? staged : nil
    }

    /// A sibling of makeDetachedFullAcceptPrefixEvaluation for an interleaved
    /// forward. Each input is bound once, immediately after its source layer.
    package func makeAdjacentEvaluation(_ indices: [Int]) -> CBv2RecurrentStateEvaluation? {
        guard !isDetached, !evaluated, !finalized, !indices.isEmpty else { return nil }
        let req: Set<Int>
        if let sorted = sortedLayerIndices, indices == sorted {
            req = requiredLayers
        } else {
            let built = Set(indices)
            guard built.count == indices.count, built.isSubset(of: requiredLayers) else {
                return nil
            }
            req = built
        }
        var detachedInput: [Int: CBv2RecurrentLayerState] = [:]
        detachedInput.reserveCapacity(req.count)
        return CBv2RecurrentStateEvaluation(
            detachedInput: detachedInput, requiredLayers: req,
            convolutionOnlyLayers: convolutionOnlyLayers.intersection(req))
    }

    package func seedAdjacent(_ index: Int, from first: CBv2RecurrentStateEvaluation) -> Bool {
        guard isDetached, !evaluated, !finalized, input[index] == nil,
            !first.isDetached, !first.evaluated, !first.finalized,
            requiredLayers.contains(index), let stage = first.stagedPrefixReplay[index],
            stage.positions == 4, let conv = stage.finalState.conv, let ssm = stage.finalState.ssm
        else { return false }
        // Keep the actual objects for matchesInputIdentity on the next step.
        input[index] = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
        return true
    }

    /// An empty detached evaluation over `indices`, seeded layer by layer with
    /// `seedFromDetached` (windows two and three ahead of the one in flight).
    package static func detachedChain(_ indices: [Int]) -> CBv2RecurrentStateEvaluation? {
        guard !indices.isEmpty else { return nil }
        let req = Set(indices)
        guard req.count == indices.count else { return nil }
        var detachedInput: [Int: CBv2RecurrentLayerState] = [:]
        detachedInput.reserveCapacity(req.count)
        return CBv2RecurrentStateEvaluation(detachedInput: detachedInput, requiredLayers: req)
    }

    /// `seedAdjacent` from a detached window's own staged full-acceptance
    /// state: the same objects, so the next step's identity check holds.
    package func seedFromDetached(_ index: Int, from source: CBv2RecurrentStateEvaluation) -> Bool {
        guard isDetached, !evaluated, !finalized, input[index] == nil,
            source !== self, source.isDetached, requiredLayers.contains(index),
            let stage = source.stagedPrefixReplay[index],
            stage.positions == 4, let conv = stage.finalState.conv, let ssm = stage.finalState.ssm
        else { return false }
        input[index] = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
        return true
    }

    /// Collect the exact arrays that must be asynchronously evaluated for a
    /// detached speculative prefix over `layerIndices`. Returns `nil` unless
    /// every layer in `layerIndices` staged a compact prefix replay.
    package func detachedStagedEvaluationRoots(for layerIndices: [Int]) -> [MLXArray]? {
        guard isDetached, !layerIndices.isEmpty else { return nil }
        var roots: [MLXArray] = []
        roots.reserveCapacity(layerIndices.count * 5)
        for index in layerIndices {
            guard let stage = stagedPrefixReplay[index] else { return nil }
            if let finalConv = stage.finalState.conv { roots.append(finalConv) }
            if !stage.deferFinalSSM, let finalSSM = stage.finalState.ssm { roots.append(finalSSM) }
            roots.append(contentsOf: stage.evaluationRoots)
        }
        return roots
    }

    /// Check mode: every array a layer's compact replay stage holds, in a
    /// fixed order. Nil where the layer staged none.
    package func replayStageArrays(modelLayerIndex: Int) -> [MLXArray]? {
        guard let stage = stagedPrefixReplay[modelLayerIndex] else { return nil }
        return [stage.finalState.conv, stage.finalState.ssm].compactMap { $0 }
            + stage.evaluationRoots
    }

    /// Strict object-identity check confirming that every layer in
    /// `layerIndices` sees the exact same input `conv` and `ssm` `MLXArray`
    /// instances (`===`) as `detached` (and neither carries a `PendingReplay`),
    /// proving round N committed full acceptance on the exact states that
    /// `detached` computed from.
    package func matchesInputIdentity(
        with detached: CBv2RecurrentStateEvaluation,
        layerIndices: [Int]
    ) -> Bool {
        guard !isDetached, detached.isDetached, !evaluated, !layerIndices.isEmpty else {
            return false
        }
        for index in layerIndices {
            guard let ours = input[index], let theirs = detached.input[index] else {
                return false
            }
            guard ours.pendingReplay == nil, theirs.pendingReplay == nil else { return false }
            guard let oc = ours.conv, let tc = theirs.conv, oc === tc,
                let os = ours.ssm, let ts = theirs.ssm, os === ts
            else { return false }
        }
        return true
    }

    /// Adopt pre-staged prefix-replay entries from `detached` into `self` for
    /// `layerIndices`. All checks run up front so a failure mutates nothing.
    package func adoptPrefixReplayStages(
        from detached: CBv2RecurrentStateEvaluation,
        layerIndices: [Int]
    ) -> Bool {
        guard matchesInputIdentity(with: detached, layerIndices: layerIndices),
            !layerSliceMode, layerSlice == nil, Set(layerIndices).count == layerIndices.count,
            staged.isEmpty, stagedCapturedPositions == nil,
            !layerIndices.isEmpty
        else { return false }
        var stages: [(Int, CBv2RecurrentPrefixReplayStage)] = []
        stages.reserveCapacity(layerIndices.count)
        var expectedPositions = stagedPrefixReplay.values.first?.positions
        for index in layerIndices {
            guard requiredLayers.contains(index),
                stagedPrefixReplay[index] == nil,
                let stage = detached.stagedPrefixReplay[index]
            else { return false }
            if let existing = expectedPositions, existing != stage.positions {
                return false
            }
            expectedPositions = stage.positions
            stages.append((index, stage))
        }
        for (index, stage) in stages {
            stagedPrefixReplay[index] = stage
        }
        return true
    }

    public func inputState(modelLayerIndex: Int) -> CBv2RecurrentLayerState? {
        input[modelLayerIndex]
    }

    /// Stage one layer's next state. `ssm` must be nil exactly for layers
    /// declared convolution-only (`CBv2RecurrentLayerStateSpec.convolutionOnly`).
    public func stage(modelLayerIndex: Int, conv: MLXArray, ssm: MLXArray?) throws {
        guard stagedCapturedPositions == nil, stagedPrefixReplay.isEmpty else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix captured, compact replay, and plain recurrent stages")
        }
        try stageRaw(modelLayerIndex: modelLayerIndex, conv: conv, ssm: ssm)
    }

    /// Stage one layer's new state as the model built it. A state that is one
    /// row of a batched step keeps its batch origin, so the next step can take
    /// the batched tensors without joining the rows again
    /// (`CBv2RecurrentBatchCarry`). Same transaction rules as
    /// `stage(modelLayerIndex:conv:ssm:)`.
    public func stage(modelLayerIndex: Int, state: CBv2RecurrentLayerState) throws {
        guard stagedCapturedPositions == nil, stagedPrefixReplay.isEmpty else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix captured, compact replay, and plain recurrent stages")
        }
        guard state.conv != nil else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "plain recurrent stage for layer \(modelLayerIndex) needs convolution state")
        }
        try stageRaw(modelLayerIndex: modelLayerIndex, state: state)
    }

    private func stageRaw(modelLayerIndex: Int, conv: MLXArray, ssm: MLXArray?) throws {
        try stageRaw(
            modelLayerIndex: modelLayerIndex, state: CBv2RecurrentLayerState(conv: conv, ssm: ssm))
    }

    private func stageRaw(modelLayerIndex: Int, state: CBv2RecurrentLayerState) throws {
        guard !evaluated, requiredLayers.contains(modelLayerIndex) else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "stage for undeclared or already-evaluated recurrent layer \(modelLayerIndex)")
        }
        guard (state.ssm == nil) == convolutionOnlyLayers.contains(modelLayerIndex) else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent stage for layer \(modelLayerIndex) "
                    + (state.ssm == nil
                        ? "omits its declared SSM state" : "carries an undeclared SSM state"))
        }
        guard staged[modelLayerIndex] == nil else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "duplicate recurrent stage for layer \(modelLayerIndex)")
        }
        if staged.isEmpty { staged.reserveCapacity(requiredLayers.count) }
        staged[modelLayerIndex] = state
        if layerSlice != nil, let conv = state.conv {
            sliceRoots.append(conv)
            if let ssm = state.ssm { sliceRoots.append(ssm) }
        }
    }

    /// Stage one layer's CAPTURED per-position states for an MTP verify
    /// window: `conv`/`ssm` carry a leading position axis of length
    /// `positions` (`[S, ...]`) where index `s` is the state after consuming
    /// window token `s`. Index `positions - 1` must equal the state a plain
    /// `stage` would have produced for the whole window. Mixing captured and
    /// plain stages in one transaction is a lifecycle violation.
    public func stageCaptured(
        modelLayerIndex: Int, conv: MLXArray, ssm: MLXArray, positions: Int
    ) throws {
        guard !layerSliceMode, layerSlice == nil else {
            throw CBv2RecurrentStateError.lifecycleViolation("captured stage in prefill slice")
        }
        guard positions >= 1 else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured stage requires at least one position")
        }
        if let existing = stagedCapturedPositions, existing != positions {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured position count changed mid-transaction "
                    + "(\(existing) -> \(positions))")
        }
        if stagedCapturedPositions == nil,
            !staged.isEmpty || !stagedPrefixReplay.isEmpty
        {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix captured, compact replay, and plain recurrent stages")
        }
        guard conv.dim(0) == positions, ssm.dim(0) == positions else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured stacks must carry the position axis first "
                    + "(conv \(conv.shape), ssm \(ssm.shape), positions \(positions))")
        }
        try stageRaw(modelLayerIndex: modelLayerIndex, conv: conv, ssm: ssm)
        stagedCapturedPositions = positions
    }

    /// Stage compact recurrence inputs for one layer. Every layer in the
    /// transaction must use this mode and the same verify width.
    public func stagePrefixReplay(
        modelLayerIndex: Int,
        positions: Int,
        finalConv: MLXArray,
        finalSSM: MLXArray,
        materializedByteCount: Int,
        evaluationRoots: [MLXArray],
        strictReplayRetainedByteCount: Int,
        strictReplayRetainedRoots: [MLXArray],
        fullAcceptanceRetainedByteCount: Int = 0,
        fullAcceptanceRetainedRoots: [MLXArray] = [],
        fullAcceptance: (() -> CBv2RecurrentLayerState)? = nil,
        deferFinalSSM: Bool = false,
        replay: @escaping (Int) -> CBv2RecurrentLayerState
    ) throws {
        guard !layerSliceMode, layerSlice == nil, !evaluated,
            stagedCapturedPositions == nil, staged.isEmpty
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix compact replay with captured or plain recurrent stages")
        }
        guard requiredLayers.contains(modelLayerIndex),
            stagedPrefixReplay[modelLayerIndex] == nil
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "compact replay stage for undeclared, duplicate, or evaluated layer "
                    + "\(modelLayerIndex)")
        }
        if let width = stagedPrefixReplay.values.first?.positions, width != positions {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "compact replay position count changed mid-transaction "
                    + "(\(width) -> \(positions))")
        }
        if stagedPrefixReplay.isEmpty { stagedPrefixReplay.reserveCapacity(requiredLayers.count) }
        stagedPrefixReplay[modelLayerIndex] = try CBv2RecurrentPrefixReplayStage(
            positions: positions,
            finalConv: finalConv,
            finalSSM: finalSSM,
            materializedByteCount: materializedByteCount,
            evaluationRoots: evaluationRoots,
            strictReplayRetainedByteCount: strictReplayRetainedByteCount,
            strictReplayRetainedRoots: strictReplayRetainedRoots,
            fullAcceptanceRetainedByteCount: fullAcceptanceRetainedByteCount,
            fullAcceptanceRetainedRoots: fullAcceptanceRetainedRoots,
            fullAcceptance: fullAcceptance,
            deferFinalSSM: deferFinalSSM,
            replay: replay)
    }

    /// Layer-sliced prompt forwards stage only the recurrent layers that ran
    /// in this slice. The transaction commits just those layers, merging over
    /// the committed state so untouched layers keep their previous state and
    /// never-initialized layers stay nil (the model's own initial-state path).
    public func stageUnchangedLayersForLayerSlice() throws {
        guard !isDetached, layerSlice == nil, !evaluated, !finalized,
            stagedCapturedPositions == nil,
            stagedPrefixReplay.isEmpty
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "layer-slice carry-over requires a plain recurrent transaction")
        }
        layerSliceMode = true
    }

    @discardableResult
    public func evaluate() throws -> [MLXArray] {
        guard !isDetached, let owner else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "detached recurrent evaluation cannot be evaluated via request transaction")
        }
        if layerSliceMode {
            guard !evaluated, stagedCapturedPositions == nil, stagedPrefixReplay.isEmpty,
                staged.keys.allSatisfy({ requiredLayers.contains($0) })
            else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "invalid layer-slice recurrent evaluation")
            }
            try owner.evaluate(
                generation: generation, layers: staged,
                capturedPositions: nil, prefixReplay: nil, layerSlice: true)
            evaluated = true
            let ordered = (sortedLayerIndices ?? staged.keys.sorted()).filter {
                staged[$0] != nil
            }
            var roots: [MLXArray] = []
            roots.reserveCapacity(ordered.count * 2)
            for index in ordered {
                let layer = staged[index]!
                if let conv = layer.conv { roots.append(conv) }
                if let ssm = layer.ssm { roots.append(ssm) }
            }
            return roots
        }
        let replayMode = !stagedPrefixReplay.isEmpty
        if let ordered = sortedLayerIndices {
            guard !evaluated,
                (replayMode ? stagedPrefixReplay.count : staged.count) == requiredLayers.count
            else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "recurrent evaluation did not stage every declared layer")
            }
            let stagedLayers =
                replayMode
                ? stagedPrefixReplay.mapValues(\.finalState)
                : staged
            try owner.evaluate(
                generation: generation, layers: stagedLayers,
                capturedPositions: stagedCapturedPositions,
                prefixReplay: replayMode ? stagedPrefixReplay : nil)
            evaluated = true
            var roots: [MLXArray] = []
            if replayMode {
                var stages: [CBv2RecurrentPrefixReplayStage] = []
                stages.reserveCapacity(ordered.count)
                var capacity = ordered.count * 2
                for index in ordered {
                    let stage = stagedPrefixReplay[index]!
                    stages.append(stage)
                    capacity += stage.evaluationRoots.count
                }
                roots.reserveCapacity(capacity)
                for stage in stages {
                    if let conv = stage.finalState.conv { roots.append(conv) }
                    if !stage.deferFinalSSM, let ssm = stage.finalState.ssm { roots.append(ssm) }
                }
                for stage in stages {
                    roots.append(contentsOf: stage.evaluationRoots)
                }
            } else {
                roots.reserveCapacity(ordered.count * 2)
                for index in ordered {
                    let layer = stagedLayers[index]!
                    if let conv = layer.conv { roots.append(conv) }
                    if let ssm = layer.ssm { roots.append(ssm) }
                }
            }
            return roots
        }
        let stagedLayers =
            replayMode
            ? stagedPrefixReplay.mapValues(\.finalState)
            : staged
        guard !evaluated, Set(stagedLayers.keys) == requiredLayers else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent evaluation did not stage every declared layer")
        }
        try owner.evaluate(
            generation: generation, layers: stagedLayers,
            capturedPositions: stagedCapturedPositions,
            prefixReplay: replayMode ? stagedPrefixReplay : nil)
        evaluated = true
        var roots = stagedLayers.keys.sorted().flatMap { index in
            let deferSSM = replayMode && stagedPrefixReplay[index]?.deferFinalSSM == true
            return [stagedLayers[index]!.conv, deferSSM ? nil : stagedLayers[index]!.ssm].compactMap
            { $0 }
        }
        for index in stagedPrefixReplay.keys.sorted() {
            roots.append(contentsOf: stagedPrefixReplay[index]!.evaluationRoots)
        }
        return roots
    }

    public func commit() throws {
        guard !isDetached, let owner, evaluated, !finalized, stagedCapturedPositions == nil,
            stagedPrefixReplay.isEmpty
        else {
            throw CBv2RecurrentStateError.lifecycleViolation("invalid recurrent commit")
        }
        try owner.commit(generation: generation)
        finalized = true
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
    }

    /// Finalize a captured verify window by committing the state after
    /// `keepPositions` consumed window tokens (1-based; the accepted prefix
    /// length including the seed column).
    public func commit(keepPositions: Int) throws {
        guard !isDetached, let owner, evaluated, !finalized,
            stagedCapturedPositions != nil || !stagedPrefixReplay.isEmpty
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured commit on a non-captured recurrent transaction")
        }
        try owner.commit(generation: generation, keepPositions: keepPositions)
        finalized = true
        if CBv2MTPGapReorder.enabled {
            owner.hold((input, staged, stagedPrefixReplay))
        }
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
        stagedPrefixReplay.removeAll(keepingCapacity: false)
    }

    public func rollback() throws {
        guard !isDetached, let owner, evaluated, !finalized else {
            throw CBv2RecurrentStateError.lifecycleViolation("invalid recurrent rollback")
        }
        try owner.rollback(generation: generation)
        finalized = true
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
        stagedPrefixReplay.removeAll(keepingCapacity: false)
    }
}

/// Model-level target seam used by `CBv2SteppableLanguageModelAdapter`.
public protocol CBv2RecurrentLanguageModelForwardable: CBv2ModelCapabilityProviding {
    var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec { get }
    func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray
}

public protocol CBv2PositionedRecurrentLanguageModelForwardable:
    CBv2RecurrentLanguageModelForwardable
{
    func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray
}

/// Engine-facing optional refinement. The optional spec keeps the generic
/// language-model adapter source-compatible for attention-only models.
public protocol CBv2RecurrentSteppableModel: CBv2SteppableModel, CBv2ModelCapabilityProviding {
    var recurrentStateSpec: CBv2RecurrentStateSpec? { get }
    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray
}

/// Optional recurrent forward with explicit request-owned model positions.
public protocol CBv2PositionedRecurrentSteppableModel:
    CBv2RecurrentSteppableModel, CBv2PositionedForwardingCapabilityProviding
{
    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray
}
