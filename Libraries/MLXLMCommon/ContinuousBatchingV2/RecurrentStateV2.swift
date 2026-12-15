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
    /// the budget left by other rows.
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

    public init(conv: MLXArray?, ssm: MLXArray?) {
        self.conv = conv
        self.ssm = ssm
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
        self.replay = replay
    }
}

/// Pre-computed dense slot layout for a request's declared recurrent layers.
/// Eliminates per-step `Set<Int>`, `.sorted()`, and dictionary allocations in
/// `bind()`, `inputState()`, `stage*()`, `evaluate()`, and `commit()`.
private final class CBv2RecurrentLayerLayout {
    /// Unique declared model layer indices in ascending order.
    let sortedLayerIndices: [Int]
    let count: Int
    /// O(1) direct lookup table for non-negative layer indices `< 4096`
    /// (`-1` means undeclared).
    let directSlot: [Int]
    /// Fallback map for negative or `>= 4096` layer indices.
    let fallbackSlot: [Int: Int]

    init(spec: CBv2RecurrentStateSpec) {
        let sorted = spec.layers.map(\.modelLayerIndex).sorted()
        self.sortedLayerIndices = sorted
        self.count = sorted.count
        if let minIdx = sorted.first, let maxIdx = sorted.last,
            minIdx >= 0, maxIdx < 4096
        {
            var table = [Int](repeating: -1, count: maxIdx + 1)
            for (slot, layerIndex) in sorted.enumerated() {
                table[layerIndex] = slot
            }
            self.directSlot = table
            self.fallbackSlot = [:]
        } else {
            self.directSlot = []
            var map: [Int: Int] = [:]
            map.reserveCapacity(sorted.count)
            for (slot, layerIndex) in sorted.enumerated() {
                map[layerIndex] = slot
            }
            self.fallbackSlot = map
        }
    }

    @inline(__always)
    func slot(for modelLayerIndex: Int) -> Int? {
        if modelLayerIndex >= 0 && modelLayerIndex < directSlot.count {
            let s = directSlot[modelLayerIndex]
            return s >= 0 ? s : nil
        }
        return fallbackSlot[modelLayerIndex]
    }
}

/// One request's recurrent state. Mutated only by the engine thread.
public final class CBv2RecurrentRequestState {
    public let spec: CBv2RecurrentStateSpec
    public let byteCount: Int
    private let layout: CBv2RecurrentLayerLayout

    public var materializedByteCount: Int {
        var total = committed.isEmpty ? 0 : byteCount
        let (retainedTotal, retainedOverflow) = total.addingReportingOverflow(
            committedTransitionRetainedByteCount)
        if retainedOverflow { return Int.max }
        total = retainedTotal
        for generation in pending {
            let generationBytes: Int
            if let replay = generation.prefixReplay {
                generationBytes = replay.reduce(0) { partial, stage in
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
        /// Dense slot-indexed layer states (`count == layout.count`), aligned
        /// with `layout.sortedLayerIndices`.
        let layers: [CBv2RecurrentLayerState]
        /// Non-nil marks a CAPTURED verify-window generation: every layer's
        /// conv/ssm array carries a leading per-position axis of this length
        /// (`[S, ...]` instead of the spec's `[1, ...]`). Such a generation
        /// can only leave `pending` through `commit(keepPositions:)` (which
        /// selects one position) or `rollback()`.
        let capturedPositions: Int?
        /// Non-nil marks a compact replay verify generation. It is mutually
        /// exclusive with `capturedPositions`; `layers` contains its final
        /// full-window states. Dense slot-indexed (`count == layout.count`).
        let prefixReplay: [CBv2RecurrentPrefixReplayStage]?
    }

    /// Empty until the first generation commits; otherwise dense slot-indexed
    /// (`count == layout.count`).
    private var committed: [CBv2RecurrentLayerState] = []
    /// Non-nil when `committed` holds a captured verify stack whose per-slot
    /// `[keep-1 ..< keep]` slice is applied lazily on read.
    private var committedSliceRange: Range<Int>?
    private var committedTransitionGeneration: UInt64?
    private var committedTransitionRetainedByteCount = 0
    private var committedTransitionRetainedRoots: [MLXArray] = []
    /// True when `committed` itself holds the captured verify backing stacks
    /// (avoiding a 96-element copy + 192 ARC ops per round on the hot path).
    private var committedTransitionAliasesCommitted = false

    @inline(__always)
    private static func sliceLayer(
        _ layer: CBv2RecurrentLayerState, range: Range<Int>
    ) -> CBv2RecurrentLayerState {
        CBv2RecurrentLayerState(
            conv: layer.conv.map { $0[range] },
            ssm: layer.ssm.map { $0[range] })
    }

    /// What a settled verify window still holds beside the committed state
    /// (its replay inputs, or the kept window's backing) until the next
    /// committed generation or release. Inspection only (allocation checks).
    public var retainedTransitionArrays: [MLXArray] {
        guard committedTransitionAliasesCommitted else { return committedTransitionRetainedRoots }
        var roots: [MLXArray] = []
        roots.reserveCapacity(committed.count * 2)
        for layer in committed {
            if let conv = layer.conv { roots.append(conv) }
            if let ssm = layer.ssm { roots.append(ssm) }
        }
        return roots
    }
    private var pending: [Generation] = []
    private var nextGeneration: UInt64 = 0
    private var bindingOpen = false
    public private(set) var isReleased = false

    public init(spec: CBv2RecurrentStateSpec) throws {
        self.spec = spec
        self.byteCount = try spec.fixedBytesPerRequest()
        self.layout = CBv2RecurrentLayerLayout(spec: spec)
    }

    public init(
        spec: CBv2RecurrentStateSpec,
        adoptedCommitted layers: [Int: CBv2RecurrentLayerState]
    ) throws {
        self.spec = spec
        self.byteCount = try spec.fixedBytesPerRequest()
        let layout = CBv2RecurrentLayerLayout(spec: spec)
        self.layout = layout
        var adopted = [CBv2RecurrentLayerState?](repeating: nil, count: layout.count)
        var adoptedCount = 0
        for layer in spec.layers {
            guard let state = layers[layer.modelLayerIndex] else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted recurrent state is missing layer \(layer.modelLayerIndex)")
            }
            guard let conv = state.conv, let ssm = state.ssm else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted recurrent layer \(layer.modelLayerIndex) is incomplete")
            }
            guard conv.shape == layer.convShape else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted conv shape \(conv.shape) != spec \(layer.convShape) "
                        + "at layer \(layer.modelLayerIndex)")
            }
            guard ssm.shape == layer.ssmShape, ssm.dtype == layer.ssmDType else {
                throw CBv2RecurrentStateError.invalidSpec(
                    "adopted ssm \(ssm.shape)/\(ssm.dtype) != spec "
                        + "\(layer.ssmShape)/\(layer.ssmDType) "
                        + "at layer \(layer.modelLayerIndex)")
            }
            if let slot = layout.slot(for: layer.modelLayerIndex) {
                adopted[slot] = state
                adoptedCount += 1
            }
        }
        guard adoptedCount == spec.layers.count else {
            throw CBv2RecurrentStateError.invalidSpec(
                "adopted recurrent state layer count mismatch")
        }
        var dense: [CBv2RecurrentLayerState] = []
        dense.reserveCapacity(layout.count)
        for slot in 0 ..< layout.count {
            dense.append(adopted[slot]!)
        }
        self.committed = dense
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
        var snapshot: [Int: CBv2RecurrentLayerState] = [:]
        snapshot.reserveCapacity(layout.count)
        if let range = committedSliceRange {
            for (slot, layerIndex) in layout.sortedLayerIndices.enumerated() {
                snapshot[layerIndex] = Self.sliceLayer(committed[slot], range: range)
            }
        } else {
            for (slot, layerIndex) in layout.sortedLayerIndices.enumerated() {
                snapshot[layerIndex] = committed[slot]
            }
        }
        return snapshot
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
        let input = last?.layers ?? committed
        let evaluation = CBv2RecurrentStateEvaluation(
            owner: self, generation: nextGeneration, layout: layout, input: input,
            inputSliceRange: last == nil ? committedSliceRange : nil)
        nextGeneration &+= 1
        return evaluation
    }

    fileprivate func evaluate(
        generation: UInt64, layers: [CBv2RecurrentLayerState],
        capturedPositions: Int?,
        prefixReplay: [CBv2RecurrentPrefixReplayStage]?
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
                capturedPositions: capturedPositions, prefixReplay: prefixReplay))
        bindingOpen = false
    }

    fileprivate func abandonBinding() {
        bindingOpen = false
    }

    fileprivate func commit(
        generation: UInt64, keepPositions: Int? = nil, deferredReleases: inout [Any]?
    ) throws {
        guard !isReleased, let first = pending.first, first.id == generation else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent commits must follow evaluation order")
        }
        func clearOlderTransitionRetention() {
            guard let retainedGeneration = committedTransitionGeneration,
                generation > retainedGeneration
            else { return }
            committedTransitionGeneration = nil
            committedTransitionRetainedByteCount = 0
            committedTransitionAliasesCommitted = false
            if !committedTransitionRetainedRoots.isEmpty {
                if deferredReleases != nil {
                    deferredReleases!.append(committedTransitionRetainedRoots)
                    committedTransitionRetainedRoots = []
                } else {
                    committedTransitionRetainedRoots.removeAll(keepingCapacity: false)
                }
            }
        }
        if let captured = first.capturedPositions {
            guard let keep = keepPositions, (1 ... captured).contains(keep) else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "captured commit requires keepPositions in 1...\(captured) "
                        + "(got \(String(describing: keepPositions)))")
            }
            clearOlderTransitionRetention()
            let sliceRange = (keep - 1) ..< keep
            if deferredReleases != nil, !committed.isEmpty {
                deferredReleases!.append(committed)
            }
            committed = first.layers
            committedSliceRange = sliceRange
            if captured > 1 {
                // MLX slices share their allocation: selecting one prefix does
                // not release the other positions in the captured backing stack.
                // `committed` already retains every conv/ssm root; alias it
                // lazily in `retainedTransitionArrays`.
                let (retained, overflow) = byteCount.multipliedReportingOverflow(by: captured - 1)
                committedTransitionGeneration = generation
                committedTransitionRetainedByteCount = overflow ? Int.max : retained
                committedTransitionAliasesCommitted = true
            }
        } else if let replay = first.prefixReplay {
            guard let positions = replay.first?.positions,
                let keep = keepPositions, (1 ... positions).contains(keep)
            else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "prefix replay commit requires a valid keepPositions")
            }
            clearOlderTransitionRetention()
            let fullAcceptance = keep == positions
            var nextCommitted: [CBv2RecurrentLayerState] = []
            nextCommitted.reserveCapacity(replay.count)
            var retainedBytes = 0
            var retainedRoots: [MLXArray] = []
            for stage in replay {
                if fullAcceptance {
                    nextCommitted.append(stage.fullAcceptance?() ?? stage.finalState)
                } else {
                    nextCommitted.append(stage.replay(keep))
                }
                let stageBytes =
                    fullAcceptance
                    ? stage.fullAcceptanceRetainedByteCount
                    : stage.strictReplayRetainedByteCount
                let (sum, overflow) = retainedBytes.addingReportingOverflow(stageBytes)
                retainedBytes = overflow ? Int.max : sum
                retainedRoots.append(
                    contentsOf: fullAcceptance
                        ? stage.fullAcceptanceRetainedRoots
                        : stage.strictReplayRetainedRoots)
            }
            committed = nextCommitted
            committedSliceRange = nil
            if retainedBytes > 0 || !retainedRoots.isEmpty {
                committedTransitionGeneration = generation
                committedTransitionRetainedByteCount = retainedBytes
                committedTransitionRetainedRoots = retainedRoots
            }
        } else {
            guard keepPositions == nil else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "keepPositions is only valid for captured or prefix replay verify windows")
            }
            clearOlderTransitionRetention()
            committed = first.layers
            committedSliceRange = nil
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

    /// Test/integration inspection of the latest visible state.
    public func state(modelLayerIndex: Int) -> CBv2RecurrentLayerState? {
        guard let slot = layout.slot(for: modelLayerIndex) else { return nil }
        if let last = pending.last {
            return last.layers[slot]
        }
        guard !committed.isEmpty else { return nil }
        let raw = committed[slot]
        return committedSliceRange.map { Self.sliceLayer(raw, range: $0) } ?? raw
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
        committedSliceRange = nil
        committedTransitionGeneration = nil
        committedTransitionRetainedByteCount = 0
        committedTransitionAliasesCommitted = false
        committedTransitionRetainedRoots.removeAll(keepingCapacity: false)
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
        if slice.states.count == staged.count {
            swap(&staged, &slice.states)
            swap(&stagedCount, &slice.stagedCount)
        }
    }

    func suspend(_ slice: CBv2PrefillLayerSlice) -> [MLXArray] {
        precondition(!evaluated && !isCaptured)
        if slice.states.count != staged.count {
            slice.states = [CBv2RecurrentLayerState?](repeating: nil, count: staged.count)
            slice.stagedCount = 0
        }
        swap(&staged, &slice.states)
        swap(&stagedCount, &slice.stagedCount)
        owner.abandonBinding()
        evaluated = true
        return sliceRoots
    }

    private var sliceRoots: [MLXArray] = []
    private unowned let owner: CBv2RecurrentRequestState
    private let generation: UInt64
    private let layout: CBv2RecurrentLayerLayout
    /// Dense slot-indexed input states (empty before first committed generation).
    private var input: [CBv2RecurrentLayerState]
    private let inputSliceRange: Range<Int>?
    /// Dense slot-indexed staged states (`count == layout.count`).
    private var staged: [CBv2RecurrentLayerState?]
    private var stagedCount = 0
    private var stagedCapturedPositions: Int?
    /// Allocated lazily only when `stagePrefixReplay` is used.
    private var stagedPrefixReplay: [CBv2RecurrentPrefixReplayStage?]?
    private var stagedPrefixReplayCount = 0
    private var stagedPrefixReplayPositions: Int?
    private var evaluated = false
    private var finalized = false

    /// True when this transaction staged per-position captured stacks
    /// (MTP capture-verify) and must be finalized via
    /// `commit(keepPositions:)` or `rollback()`.
    public var isCaptured: Bool {
        stagedCapturedPositions != nil || stagedPrefixReplayCount > 0
    }

    fileprivate init(
        owner: CBv2RecurrentRequestState, generation: UInt64,
        layout: CBv2RecurrentLayerLayout, input: [CBv2RecurrentLayerState],
        inputSliceRange: Range<Int>? = nil
    ) {
        self.owner = owner
        self.generation = generation
        self.layout = layout
        self.input = input
        self.inputSliceRange = inputSliceRange
        self.staged = [CBv2RecurrentLayerState?](repeating: nil, count: layout.count)
    }

    deinit {
        if !evaluated { owner.abandonBinding() }
    }

    public func inputState(modelLayerIndex: Int) -> CBv2RecurrentLayerState? {
        guard !input.isEmpty, let slot = layout.slot(for: modelLayerIndex) else { return nil }
        let raw = input[slot]
        guard let range = inputSliceRange else { return raw }
        return CBv2RecurrentLayerState(
            conv: raw.conv.map { $0[range] },
            ssm: raw.ssm.map { $0[range] })
    }

    public func stage(modelLayerIndex: Int, conv: MLXArray, ssm: MLXArray) throws {
        guard stagedCapturedPositions == nil, stagedPrefixReplayCount == 0 else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix captured, compact replay, and plain recurrent stages")
        }
        try stageRaw(modelLayerIndex: modelLayerIndex, conv: conv, ssm: ssm)
    }

    private func stageRaw(modelLayerIndex: Int, conv: MLXArray, ssm: MLXArray) throws {
        guard !evaluated, let slot = layout.slot(for: modelLayerIndex) else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "stage for undeclared or already-evaluated recurrent layer \(modelLayerIndex)")
        }
        guard staged[slot] == nil else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "duplicate recurrent stage for layer \(modelLayerIndex)")
        }
        staged[slot] = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
        stagedCount += 1
        if layerSlice != nil { sliceRoots += [conv, ssm] }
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
            stagedCount > 0 || stagedPrefixReplayCount > 0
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
        replay: @escaping (Int) -> CBv2RecurrentLayerState
    ) throws {
        guard !evaluated, stagedCapturedPositions == nil, stagedCount == 0 else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "cannot mix compact replay with captured or plain recurrent stages")
        }
        guard let slot = layout.slot(for: modelLayerIndex),
            stagedPrefixReplay?[slot] == nil
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "compact replay stage for undeclared, duplicate, or evaluated layer "
                    + "\(modelLayerIndex)")
        }
        if let width = stagedPrefixReplayPositions, width != positions {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "compact replay position count changed mid-transaction "
                    + "(\(width) -> \(positions))")
        }
        let stage = try CBv2RecurrentPrefixReplayStage(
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
            replay: replay)
        if stagedPrefixReplay == nil {
            stagedPrefixReplay = [CBv2RecurrentPrefixReplayStage?](
                repeating: nil, count: layout.count)
        }
        stagedPrefixReplay![slot] = stage
        stagedPrefixReplayCount += 1
        stagedPrefixReplayPositions = positions
    }

    @discardableResult
    public func evaluate() throws -> [MLXArray] {
        let replayMode = stagedPrefixReplayCount > 0
        let count = layout.count
        guard !evaluated, (replayMode ? stagedPrefixReplayCount : stagedCount) == count else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "recurrent evaluation did not stage every declared layer")
        }
        var denseLayers: [CBv2RecurrentLayerState] = []
        denseLayers.reserveCapacity(count)
        var denseReplay: [CBv2RecurrentPrefixReplayStage]?
        var roots: [MLXArray] = []
        roots.reserveCapacity(count * 2)
        if replayMode, let replaySlots = stagedPrefixReplay {
            var unwrappedReplay: [CBv2RecurrentPrefixReplayStage] = []
            unwrappedReplay.reserveCapacity(count)
            for slot in 0 ..< count {
                let stage = replaySlots[slot]!
                unwrappedReplay.append(stage)
                let finalState = stage.finalState
                denseLayers.append(finalState)
                if let conv = finalState.conv { roots.append(conv) }
                if let ssm = finalState.ssm { roots.append(ssm) }
            }
            for stage in unwrappedReplay {
                roots.append(contentsOf: stage.evaluationRoots)
            }
            denseReplay = unwrappedReplay
        } else {
            for slot in 0 ..< count {
                let layer = staged[slot]!
                denseLayers.append(layer)
                if let conv = layer.conv { roots.append(conv) }
                if let ssm = layer.ssm { roots.append(ssm) }
            }
        }
        try owner.evaluate(
            generation: generation, layers: denseLayers,
            capturedPositions: stagedCapturedPositions,
            prefixReplay: denseReplay)
        evaluated = true
        return roots
    }

    public func commit() throws {
        guard evaluated, !finalized, stagedCapturedPositions == nil,
            stagedPrefixReplayCount == 0
        else {
            throw CBv2RecurrentStateError.lifecycleViolation("invalid recurrent commit")
        }
        var noDefer: [Any]? = nil
        try owner.commit(generation: generation, deferredReleases: &noDefer)
        finalized = true
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
    }

    /// Finalize a captured verify window by committing the state after
    /// `keepPositions` consumed window tokens (1-based; the accepted prefix
    /// length including the seed column).
    public func commit(keepPositions: Int) throws {
        guard evaluated, !finalized,
            stagedCapturedPositions != nil || stagedPrefixReplayCount > 0
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured commit on a non-captured recurrent transaction")
        }
        var noDefer: [Any]? = nil
        try owner.commit(
            generation: generation, keepPositions: keepPositions, deferredReleases: &noDefer)
        finalized = true
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
        stagedPrefixReplay = nil
    }

    /// Commits a captured verify transaction while returning the previous committed/input/staged
    /// `MLXArray` containers so the caller can release them after the next round submits to GPU.
    public func commitDeferringRelease(keepPositions: Int) throws -> [Any] {
        guard evaluated, !finalized,
            stagedCapturedPositions != nil || stagedPrefixReplayCount > 0
        else {
            throw CBv2RecurrentStateError.lifecycleViolation(
                "captured commit on a non-captured recurrent transaction")
        }
        var deferred: [Any]? = []
        deferred!.reserveCapacity(5)
        try owner.commit(
            generation: generation, keepPositions: keepPositions, deferredReleases: &deferred)
        finalized = true
        if !input.isEmpty {
            deferred!.append(input)
            input = []
        }
        if !staged.isEmpty {
            deferred!.append(staged)
            staged = []
        }
        if let replay = stagedPrefixReplay {
            deferred!.append(replay)
            stagedPrefixReplay = nil
        }
        return deferred!
    }

    public func rollback() throws {
        guard evaluated, !finalized else {
            throw CBv2RecurrentStateError.lifecycleViolation("invalid recurrent rollback")
        }
        try owner.rollback(generation: generation)
        finalized = true
        input.removeAll(keepingCapacity: false)
        staged.removeAll(keepingCapacity: false)
        stagedPrefixReplay = nil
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
