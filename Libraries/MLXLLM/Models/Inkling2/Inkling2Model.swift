// Inkling 2 (`inkling2_loop`) text model: normed embedding, 24 stored layers
// with layers 6..<18 run three times (passes 2 and 3 restart from the pre-loop
// state and take messages from the previous pass), block attention residuals,
// final residual mix, norm, unembedding and logit softcap. Reference:
// transformers PR 51050 `Inkling2LoopTextModel` (Apache-2.0).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// No-cache full-recompute state: every call attends only its own tokens and
/// keeps no K/V and no convolution state. This is the test oracle path.
public final class Inkling2FullSequenceState: Inkling2StepState {
    public let positions: MLXArray

    /// `positions`: `[B, L]` or `[1, L]`; defaults to `0 ..< L`.
    public init(length: Int, positions: MLXArray? = nil) {
        self.positions =
            positions ?? MLXArray((0 ..< length).map { Int32($0) }).reshaped(1, length)
    }

    public func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? { nil }
    public func setConvState(
        slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray
    ) {}

    public func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        Inkling2ReferenceAttention.attend(
            inputs, keys: inputs.keys, values: inputs.values, keyPositions: inputs.positions)
    }
}

/// Hidden states captured for the drafter: the partial state entering each
/// requested visit (`[B, L, hidden]`, model dtype), and the final-norm output
/// under the key `visitCount`.
public typealias Inkling2CapturedHidden = [Int: MLXArray]

/// RAM gate and opt-in switch policy for Layer-0 vocabulary precompute tables:
/// - `Inkling2TextModel.prepareFirstVisit()`: `[V, H]` normed embeddings + `[V, N]` Layer-0
///   attention projections (`4,383,931,392 B` / `4.083 GiB` at `V = 201,024, H = 2,304, N = 8,600`).
/// - `Inkling2DSparkModel.prepareSeedTable(_:)`: `[V + 1, QKV]` Layer-0 DSpark seed+mask QKV
///   (`2,058,496,000 B` / `1.917 GiB` at `V = 201,024, QKV = 5,120`).
///
/// Default OFF (`0 B` allocated) until `d-inference` budgets the 6.000 GiB residency in
/// `SlotSizingSnapshot`. Opt-in via `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1`, still gated to hosts
/// with `physicalMemory >= 96 GiB` (`96 * 1024^3 B`).
public enum Inkling2Layer0Precompute {
    public static let minimumPhysicalMemoryBytes: UInt64 = 96 * 1024 * 1024 * 1024
    static let masterSwitchKey = "DARKBLOOM_INKLING2_L0_PRECOMPUTE"
    static let firstVisitSwitchKey = "DARKBLOOM_INKLING2_FIRST_VISIT_TABLE"
    static let seedTableSwitchKey = "DARKBLOOM_INKLING2_DSPARK_SEED_TABLE"

    @TaskLocal static var enabledOverride: Bool? = nil
    @TaskLocal static var firstVisitOverride: Bool? = nil
    @TaskLocal static var seedTableOverride: Bool? = nil
    @TaskLocal static var physicalMemoryOverride: UInt64? = nil
    @TaskLocal static var headroomReserveBytesOverride: Int? = nil

    enum Table {
        case firstVisit
        case seedTable

        var switchKey: String {
            switch self {
            case .firstVisit: Inkling2Layer0Precompute.firstVisitSwitchKey
            case .seedTable: Inkling2Layer0Precompute.seedTableSwitchKey
            }
        }

        var enabledFromEnvironment: Bool {
            switch self {
            case .firstVisit: Inkling2Layer0Precompute.firstVisitEnabledFromEnvironment
            case .seedTable: Inkling2Layer0Precompute.seedTableEnabledFromEnvironment
            }
        }

        var override: Bool? {
            switch self {
            case .firstVisit: Inkling2Layer0Precompute.firstVisitOverride
            case .seedTable: Inkling2Layer0Precompute.seedTableOverride
            }
        }
    }

    static let enabledFromEnvironment: Bool = Inkling2Env.bool(
        masterSwitchKey, default: false)
    static let firstVisitEnabledFromEnvironment: Bool = Inkling2Env.bool(
        firstVisitSwitchKey, default: true)
    static let seedTableEnabledFromEnvironment: Bool = Inkling2Env.bool(
        seedTableSwitchKey, default: true)

    /// Single gate evaluated by both production (`prepareFirstVisit`, `firstVisit`,
    /// `prepareSeedTable`, `seedQKV`) and unit tests.
    static func isActive(
        table: Table? = nil,
        physicalMemory: UInt64? = nil,
        environment: [String: String]? = nil
    ) -> Bool {
        let mem =
            physicalMemory ?? physicalMemoryOverride ?? ProcessInfo.processInfo.physicalMemory
        guard mem >= minimumPhysicalMemoryBytes else { return false }
        let master: Bool
        if let environment {
            master = Inkling2Env.bool(masterSwitchKey, default: false, environment: environment)
        } else {
            master = enabledOverride ?? enabledFromEnvironment
        }
        guard master else { return false }
        guard let table else { return true }
        if let environment {
            return Inkling2Env.bool(table.switchKey, default: true, environment: environment)
        }
        return table.override ?? table.enabledFromEnvironment
    }

    /// Checks device working-set and max-buffer headroom before materializing a table of `bytes`
    /// retained bytes and `peakBytes` transient build peak (defaults to `bytes`).
    static func hasDeviceHeadroom(
        bytes: Int, peakBytes: Int? = nil, largestBuffer: Int
    ) -> Bool {
        let requiredPeak = max(bytes, peakBytes ?? bytes)
        guard bytes > 0, largestBuffer > 0, Device.defaultDevice().deviceType == .gpu else {
            return false
        }
        let gpu = GPU.deviceInfo()
        let recommended = Int(clamping: gpu.maxRecommendedWorkingSetSize)
        let afterPeak = Memory.activeMemory + requiredPeak
        let wireCap = min(64 << 30, Int(Double(recommended) * 0.80))
        let reserve = headroomReserveBytesOverride ?? (16 << 30)
        return gpu.maxBufferSize >= largestBuffer
            && afterPeak <= wireCap
            && afterPeak + reserve <= min(recommended, Memory.memoryLimit)
    }
}

private final class Inkling2PreparedModelCell: @unchecked Sendable {
    final class Snapshot: @unchecked Sendable {
        let dtype: DType
        let hidden: Int
        let layers: [Inkling2Kernels.PreparedLayer?]
        let messageQuerySrc, messageQueryFP32: MLXArray
        init(
            _ dtype: DType, _ hidden: Int, _ layers: [Inkling2Kernels.PreparedLayer?],
            _ src: MLXArray, _ fp32: MLXArray
        ) {
            self.dtype = dtype
            self.hidden = hidden
            self.layers = layers
            self.messageQuerySrc = src
            self.messageQueryFP32 = fp32
        }
    }

    private let lock = NSLock()
    private var current: Snapshot?
    private var first: Inkling2TextModel.FirstVisit?
    private var copies: Inkling2WeightCopies?
    private var generation: UInt64 = 0

    func weightCopies(for model: Inkling2TextModel) -> Inkling2WeightCopies {
        let (hit, version) = lock.withLock { (copies, generation) }
        if let hit { return hit }
        let built = Inkling2WeightCopies(layers: model.layers)
        return lock.withLock {
            // A reader racing invalidation can finish but cannot repopulate the next generation.
            guard version == generation else { return built }
            if let copies { return copies }
            copies = built
            return built
        }
    }

    var firstVisit: Inkling2TextModel.FirstVisit? {
        get { lock.withLock { first } }
        set { lock.withLock { first = newValue } }
    }

    func invalidate() {
        let dropped = lock.withLock {
            let previous = (current, copies)
            generation &+= 1
            current = nil
            copies = nil
            first = nil
            return previous
        }
        // Generation cleanup can enter other caches. Keep it outside this lock.
        withExtendedLifetime(dropped.1) {
            for layer in dropped.0?.layers ?? [] { layer?.clearExpertIds() }
        }
    }

    func clearExpertIds() {
        let snap = lock.withLock { current }
        for layer in snap?.layers ?? [] { layer?.clearExpertIds() }
    }

    func clearExpertIds(for sequences: [any CBv2SequenceKV]) {
        guard !sequences.isEmpty else { return }
        let snap = lock.withLock { current }
        for layer in snap?.layers ?? [] {
            for seq in sequences { layer?.clearExpertIds(for: seq) }
        }
    }

    func snapshot(for model: Inkling2TextModel, dtype: DType, hidden: Int) -> Snapshot {
        let owner = weightCopies(for: model)
        let mq = model.messageInput.query
        if let s = lock.withLock({ copies === owner ? current : nil }),
            s.dtype == dtype, s.hidden == hidden,
            s.messageQuerySrc === mq
        {
            return s
        }
        let prepared = Inkling2WeightCopies.$current.withValue(owner) {
            model.layers.map {
                Inkling2Kernels.prepareLayer($0, dtype: dtype, hidden: hidden)
            }
        }
        let built = Snapshot(
            dtype, hidden, prepared, mq, mq.dtype == .float32 ? mq : mq.asType(.float32))
        let replaced: Snapshot? = lock.withLock {
            guard copies === owner else { return nil }
            let prev = current
            current = built
            return prev
        }
        for layer in replaced?.layers ?? [] { layer?.clearExpertIds() }
        return built
    }

    func prepare(for model: Inkling2TextModel, dtype: DType) {
        let s = snapshot(for: model, dtype: dtype, hidden: model.configuration.hiddenSize)
        var v = s.layers.compactMap { $0?.preparedViewsToEval }.flatMap { $0 }
        if s.messageQueryFP32 !== s.messageQuerySrc { v.append(s.messageQueryFP32) }
        if !v.isEmpty { eval(v) }
    }
}

public final class Inkling2TextModel: Module {
    public let configuration: Inkling2TextConfiguration
    @ModuleInfo(key: "embed") var embedding: Embedding
    @ModuleInfo(key: "embed_norm") var embeddingNorm: Inkling2RMSNorm
    let layers: [Inkling2DecoderLayer]
    @ModuleInfo(key: "message_input") var messageInput: Inkling2MessageAttentionResidual
    @ModuleInfo(key: "final_input") var finalInput: Inkling2BlockAttentionResidual
    @ModuleInfo(key: "norm") var norm: Inkling2RMSNorm
    private let _prepared = Inkling2PreparedModelCell()

    public init(_ c: Inkling2TextConfiguration, expertFormat: Inkling2ExpertFormat = .dense) {
        configuration = c
        _embedding.wrappedValue = Embedding(
            embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _embeddingNorm.wrappedValue = Inkling2RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        layers = (0 ..< c.hiddenLayers).map {
            Inkling2DecoderLayer(c, index: $0, expertFormat: expertFormat)
        }
        _messageInput.wrappedValue = Inkling2MessageAttentionResidual(
            loopLayers: c.loopLayerCount, hidden: c.hiddenSize)
        _finalInput.wrappedValue = Inkling2BlockAttentionResidual(hidden: c.hiddenSize, queries: 1)
        _norm.wrappedValue = Inkling2RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    deinit {
        _prepared.invalidate()
        Inkling2ExactFP32.invalidate(self)
        Inkling2MoEPrefill.invalidate(self)
        Inkling2StageFusion.invalidateSigmoidTable()
        Inkling2Fused.invalidateLUTs()
        Inkling2BytesProjection.invalidate(self)
        Inkling2NVFP4Scales5.invalidate(self)
        Inkling2Kernels.invalidateHalfCopies(for: self)
    }

    func withWeightCopies<T>(_ body: () -> T) -> T {
        Inkling2WeightCopies.$current.withValue(_prepared.weightCopies(for: self), operation: body)
    }

    func prepareFusedLayers(dtype: DType) { _prepared.prepare(for: self, dtype: dtype) }

    func clearLayerRoutingHints() { _prepared.clearExpertIds() }

    func clearLayerRoutingHints(for sequences: [any CBv2SequenceKV]) {
        _prepared.clearExpertIds(for: sequences)
    }

    func preparedLayersSnapshot(dtype: DType, hidden: Int) -> [Inkling2Kernels.PreparedLayer?] {
        _prepared.snapshot(for: self, dtype: dtype, hidden: hidden).layers
    }

    func invalidateDecodeProjections(lmHead: MLXArray? = nil) {
        _prepared.invalidate()
        Inkling2ExactFP32.invalidate(self)
        Inkling2MoEPrefill.invalidate(self)
        Inkling2StageFusion.invalidateSigmoidTable()
        Inkling2Fused.invalidateLUTs()
        Inkling2BytesProjection.invalidate(self, lmHead: lmHead)
        Inkling2NVFP4Scales5.invalidate(self)
        Inkling2Kernels.invalidateHalfCopies(for: self)
        for layer in layers { layer.invalidatePreparedState() }
    }

    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateDecodeProjections()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    private static let firstVisitKernel = MLXFast.metalKernel(
        name: "inkling2_first_visit_gather",
        inputNames: ["ids", "embedRows", "projRows", "liveRows"],
        outputNames: ["hidden", "products"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = thread_position_in_grid.y;
            const int id = ids[r];
            const uint row = uint(id < 0 ? id + int(V) : id);
            if (i >= uint(H_V4 + N_V4) || row >= uint(V)) return;
            if (i < uint(H_V4)) {
                reinterpret_cast<device uint4*>(hidden)[r * uint(H_V4) + i] =
                    reinterpret_cast<const device uint4*>(embedRows)[row * uint(H_V4) + i];
            } else if (int(r) < max(1, liveRows[0])) {
                const uint j = i - uint(H_V4);
                reinterpret_cast<device uint4*>(products)[r * uint(N_V4) + j] =
                    reinterpret_cast<const device uint4*>(projRows)[row * uint(N_V4) + j];
            }
            """)

    fileprivate struct FirstVisit {
        let key: Inkling2BytesProjection.ActivationKey
        let embeddings, projected: MLXArray
        let gathers: [Int: MLXFast.MLXFastKernel.Launch]
        let residentBytes: Int

        func gather(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
            guard let launch = gathers[ids.dim(1)] else { return nil }
            let out = launch([ids, embeddings, projected, Inkling2Kernels.liveRowsScalar()])
            return (out[0], out[1])
        }
    }

    var isFirstVisitTablePopulated: Bool { _prepared.firstVisit != nil }
    var firstVisitResidentBytes: Int { _prepared.firstVisit?.residentBytes ?? 0 }

    /// Persistent / load-time prerequisites for materializing the Layer-0 first-visit table.
    /// (`Inkling2RowExact.active` is a per-step `@TaskLocal` bound to `true` by `Inkling2CBv2`
    /// during decode/verify steps and `false` at model-load time, so load-time preparation checks
    /// persistent switches while per-step lookup checks `canUseFirstVisit`.)
    private var canPrepareFirstVisit: Bool {
        Inkling2Layer0Precompute.isActive(table: .firstVisit)
            && Inkling2Kernels.fusedLayerActive && Inkling2Kernels.narrowOperands
            && Inkling2BytesProjection.projectionPairsEnabled
            && Inkling2StageFusion.active && Inkling2StageFusion.rmsNormCastFuseEnabled
            && [3, 4].contains { Inkling2BytesProjection.pairedRows($0) }
    }

    private var canUseFirstVisit: Bool {
        canPrepareFirstVisit
            && Inkling2RowExact.active
            && !Inkling2PrefillStep.active && Inkling2Diagnostics.section == nil
    }

    private func firstVisitSources(_ layer: Inkling2DecoderLayer) -> [MLXArray] {
        let a = layer.attention
        return [
            embedding.weight, embeddingNorm.weight, layer.inputNorm!.weight,
            a.queryProjection.weight, a.relativeLinear.weight, a.sinkProjection.weight,
            a.outputGate.weight, a.keyProjection.weight, a.valueProjection.weight,
        ]
    }

    /// Precomputes Layer-0 normed embeddings `[V, H]` and attention projections `[V, N]`
    /// (bf16; `4,383,931,392 B` / `4.083 GiB` at `V = 201,024, H = 2,304, N = 8,600`).
    /// Opt-in via `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1` (default OFF) on hosts with
    /// `physicalMemory >= 96 GiB`, verified bit-exact (`0-ULP`) on GPU before installation,
    /// and evicted on `invalidateDecodeProjections()` and `deinit`.
    func prepareFirstVisit() {
        let v = embedding.weight.dim(0)
        let h = configuration.hiddenSize
        guard canPrepareFirstVisit, !Inkling2PrefillStep.active, Inkling2Diagnostics.section == nil,
            CBv2MTPVerificationRowLimit.current == nil,
            v > 0, h > 0, h % 32 == 0,
            configuration.loop.coreStart > 0,
            embedding.weight.shape == [v, h], embedding.weight.dtype == .bfloat16,
            embeddingNorm.weight.shape == [h], embeddingNorm.weight.strides[0] == 1,
            embeddingNorm.weight.dtype == .bfloat16 || embeddingNorm.weight.dtype == .float32,
            let layer = layers.first, !layer.isFull, layer.index == 0,
            layer.attentionInput == nil, layer.inputNorm != nil,
            _prepared.firstVisit == nil,
            let prep = _prepared.snapshot(for: self, dtype: .bfloat16, hidden: h).layers[0],
            prep.matches(layer, dtype: .bfloat16, hidden: h), let plan = prep.pairedShared,
            let spec = prep.projShared, spec.weightType == .bfloat16,
            spec.sk == Inkling2Kernels.segmentedSplitK(h, outputs: spec.total)
        else { return }
        let n = spec.sizes.reduce(0, +)
        guard n > 0, n % 8 == 0 else { return }
        let totalBytes = v * (n + h) * 2
        let largestBuffer = v * n * 2
        // Transient build peak holds `embeddings` [V, H], `rowMix` output `x` [V, H], and
        // `projected` [V, N] simultaneously after `eval(embeddings)` releases the raw lookup.
        let peakBytes = totalBytes + v * h * 2
        guard
            Inkling2Layer0Precompute.hasDeviceHeadroom(
                bytes: totalBytes, peakBytes: peakBytes, largestBuffer: largestBuffer),
            let key = Inkling2BytesProjection.ActivationKey(
                firstVisitSources(layer), eps: [embeddingNorm.eps, layer.attention.eps])
        else { return }

        // Use the row-exact decode MMA with the same split-K as live decode, even at
        // vocabulary size. A prefill GEMM would change the reduction order.
        let embeddings = embed(MLXArray(0 ..< v).asType(.int32).reshaped(1, v))
        eval(embeddings)
        let x = Inkling2Kernels.rowMix(
            partial: embeddings.reshaped(v, h), convolved: nil, blocks: [], queries: nil,
            norms: prep.inputNorms, gates: false, messages: nil, msg0: 0,
            eps: layer.attention.eps, dtype: .bfloat16, rows: v, hidden: h,
            epsParams: prep.epsParams)[0].reshaped(v, h)
        let projected = Inkling2Kernels.segmentedProduct(
            [x], prepared: spec, dtype: .bfloat16, rows: v, outType: .bfloat16, tryCoded: false)
        eval(projected)

        let hV4 = h / 8
        let nV4 = n / 8
        let gridX = ((hV4 + nV4 + 127) / 128) * 128
        var gathers = [Int: MLXFast.MLXFastKernel.Launch]()
        for rows in [3, 4] where Inkling2BytesProjection.pairedRows(rows) {
            gathers[rows] = Self.firstVisitKernel.prepare(
                template: [("V", v), ("H_V4", hV4), ("N_V4", nV4)],
                grid: (gridX, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, h], [rows, n]], outputDTypes: [.bfloat16, .bfloat16])
        }
        guard !gathers.isEmpty else { return }
        let table = FirstVisit(
            key: key, embeddings: embeddings, projected: projected, gathers: gathers,
            residentBytes: totalBytes)
        // Exercise both packed live layouts, including the last 16-byte vector.
        // Never install on a mismatch or a missing coded binding.
        let probeIds: [Int32] = [0, Int32(v - 1), Int32(min(63, v - 1)), Int32(min(64, v - 1))]
        for rows in gathers.keys {
            let ids = MLXArray(Array(probeIds.prefix(rows))).reshaped(1, rows)
            let ref = embed(ids)
            var pairs: MLXArray?
            _ = Inkling2Kernels.rowMix(
                partial: ref.reshaped(rows, h), convolved: nil, blocks: [], queries: nil,
                norms: prep.inputNorms, gates: false, messages: nil, msg0: 0,
                eps: layer.attention.eps, dtype: .bfloat16, rows: rows, hidden: h,
                epsParams: prep.epsParams, onProjectionPairs: { pairs = $0 }, pairsOnly: true)
            guard let pairs, let y = plan.product(pairs, rows: rows, touch: nil),
                let sample = table.gather(ids),
                (ref.view(dtype: .uint16) .== sample.hidden.view(dtype: .uint16)).all().item(
                    Bool.self),
                (y.view(dtype: .uint16) .== sample.products.view(dtype: .uint16)).all().item(
                    Bool.self)
            else { return }
        }
        _prepared.firstVisit = table
    }

    func firstVisit(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
        guard canUseFirstVisit, ids.dtype == .int32,
            ids.ndim == 2, ids.dim(0) == 1, Inkling2BytesProjection.pairedRows(ids.dim(1)),
            let table = _prepared.firstVisit, let layer = layers.first,
            layer.attentionInput == nil, layer.inputNorm != nil,
            table.key.matches(
                firstVisitSources(layer), eps: [embeddingNorm.eps, layer.attention.eps])
        else { return nil }
        return table.gather(ids)
    }

    /// Normed token embeddings in the model dtype.
    public func embed(_ tokens: MLXArray) -> MLXArray {
        let raw = embedding(tokens)
        return Inkling2StageFusion.rmsNormCast(embeddingNorm, raw, dtype: raw.dtype)
    }

    /// Runs every visit. `inputs`: normed embeddings `[B, L, hidden]`. Returns
    /// the final-norm hidden state in the model dtype and the requested captures.
    /// Runs one visit alone: `hidden` is the partial state entering it,
    /// `blocks` the completed block states, `messages` (`[B, L, 4, hidden]`)
    /// the previous pass's messages in later loop passes. Oracle checks feed
    /// reference inputs here to test each application in isolation.
    public func runVisit(
        _ visit: Int, hidden: MLXArray, blocks: [MLXArray], messages: MLXArray?,
        state: Inkling2StepState
    ) -> MLXArray {
        let (layer, pass) = configuration.visits[visit]
        return withWeightCopies {
            layers[layer](
                hidden, blocks: blocks, messages: messages,
                slot: configuration.slot(layer: layer, pass: pass), state: state)
        }
    }

    /// Messages of every loop layer, `[B, L, loop layers, 4, hidden]`, from the
    /// previous pass's block states (after the pre-loop ones) and final partial state.
    public func loopMessages(previousBlocks: [MLXArray], previousHidden: MLXArray) -> MLXArray {
        messageInput(blocks: previousBlocks, partial: previousHidden)
    }

    /// `norm(final_input(blocks, hidden))` in the model dtype of `hidden`.
    public func finalNorm(blocks: [MLXArray], hidden: MLXArray, dtype: DType) -> MLXArray {
        if Inkling2RowExact.active, Inkling2Kernels.fusedLayerActive,
            hidden.ndim >= 2, Inkling2Kernels.supportsActivation(dtype),
            Inkling2Kernels.supportsActivation(norm.weight.dtype),
            hidden.dtype == dtype || hidden.dtype == .float32,
            blocks.count <= 6, blocks.allSatisfy({ $0.dtype == dtype && $0.shape == hidden.shape })
        {
            let h = hidden.dim(-1)
            let rows = hidden.size / h
            if h % 32 == 0, rows > 0 {
                let fq = finalInput.query
                let out = Inkling2Kernels.rowMix(
                    partial: hidden.reshaped(rows, h), convolved: nil,
                    blocks: blocks.map { $0.reshaped(rows, h) },
                    queries: fq.dtype == .float32 ? fq : fq.asType(.float32),
                    norms: [norm.weight], gates: false, messages: nil, msg0: 0,
                    eps: norm.eps, dtype: dtype, rows: rows, hidden: h)[0]
                return out.squeezed(axis: 0).reshaped(hidden.shape)
            }
        }
        if !Inkling2RowExact.active,
            let fused = Inkling2ResidualMix.mixNormCast1(
                queries: finalInput.query, states: blocks + [hidden], norm: norm, dtype: dtype)
        {
            return fused
        }
        return Inkling2StageFusion.rmsNormCast(
            norm, finalInput(blocks: blocks, partial: hidden)[.ellipsis, 0, 0...], dtype: dtype)
    }

    /// Enlarged command-buffer limits for prefill submissions (`DARKBLOOM_INKLING2_PREFILL_CB_OPS`,
    /// single definition owned by `Inkling2PrefillSwitches`: unset or `0` keeps MLX defaults).
    static var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        Inkling2PrefillSwitches.prefillCommandBufferLimits
    }

    /// Periodic prefill flush cadence: stride (default 12; 0 = single flush at visit 8)
    /// and first visit (default 2 when periodic, 8 when single; 0 disables early flushes).
    static let prefillEarlyStride: Int = max(
        0, Inkling2Env.int("DARKBLOOM_INKLING2_PREFILL_EARLY_STRIDE", default: 12))
    static let prefillEarlyFirst: Int = {
        if let v = Inkling2Env.int("DARKBLOOM_INKLING2_PREFILL_EARLY_FIRST") { return max(0, v) }
        return prefillEarlyStride == 0 ? 8 : 2
    }()

    static func withPrefillLimits(_ body: () -> Void) {
        Inkling2PrefillSwitches.withPrefillCommandBufferLimits(body)
    }

    static let boundedPrefillKey = "DARKBLOOM_INKLING2_BOUNDED_PREFILL"
    static let boundedPrefillEnabled = resolveBoundedPrefill(environment: Inkling2Env.current)

    static func resolveBoundedPrefill(environment: [String: String]) -> Bool {
        guard Inkling2Env.bool(boundedPrefillKey, default: false, environment: environment) else {
            return false
        }
        return Inkling2Env.firstRaw(
            [
                "DARKBLOOM_INKLING2_PREFILL_EARLY_STRIDE", "DARKBLOOM_INKLING2_PREFILL_EARLY_FIRST",
                Inkling2PrefillSwitches.prefillCommandBufferOperationsKey,
            ], environment: environment) == nil
    }

    @TaskLocal static var boundPrefillOverride: Bool? = nil

    static func boundPrefill(batch: Int, length: Int, width: Int, dtype: DType) -> Bool {
        batch == 1 && length >= 1024 && width == 2304 && dtype == .bfloat16
    }

    /// `visitOutput` receives each visit's output. When `lastRowOnly` is true,
    /// returns only the last position `[B, 1, hidden]` with zero prefix copies.
    public func callAsFunction(
        embeddings inputs: MLXArray, state: Inkling2StepState, capture: Set<Int> = [],
        visitOutput: ((Int, MLXArray) -> Void)? = nil, lastRowOnly: Bool = false
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        withWeightCopies {
            forwardVisits(
                embeddings: inputs, state: state, capture: capture, visitOutput: visitOutput,
                lastRowOnly: lastRowOnly)
        }
    }

    private func forwardVisits(
        embeddings inputs: MLXArray, state: Inkling2StepState, capture: Set<Int>,
        visitOutput: ((Int, MLXArray) -> Void)?, lastRowOnly: Bool
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        let c = configuration
        var captured = Inkling2CapturedHidden()
        var visit = 0
        var hidden = inputs
        var blocks: [MLXArray] = []

        let rowExact = Inkling2RowExact.active
        let isLongPrefill = !rowExact && inputs.dim(1) > 16 && Inkling2Diagnostics.section == nil
        let stepCtx =
            (rowExact && Inkling2Kernels.fusedLayerActive)
            ? Inkling2Kernels.StepContext(inputs: inputs, state: state) : nil
        let snap = stepCtx.map { _prepared.snapshot(for: self, dtype: $0.dtype, hidden: $0.h) }
        var preparedLayers = snap?.layers
        let engine = stepCtx?.engine ?? (state as? Inkling2EngineStepState)
        let totalVisits = c.visitCount
        let dropPrefix =
            lastRowOnly && Inkling2PromptTail.enabled && !rowExact && capture.isEmpty
            && visitOutput == nil && inputs.ndim == 3 && inputs.dim(1) > 1
            && Inkling2Diagnostics.section == nil
        var nextPrefillFlush = isLongPrefill ? Self.prefillEarlyFirst : 0
        // Smaller lazy graphs, same prompt grid and asynchronous Metal submissions.
        let bounded =
            isLongPrefill && Inkling2PrefillStep.active && engine != nil
            && (Self.boundPrefillOverride
                ?? (Self.boundedPrefillEnabled
                    && Self.boundPrefill(
                        batch: inputs.dim(0), length: inputs.dim(1), width: inputs.dim(2),
                        dtype: inputs.dtype)))
        let stride = bounded ? 4 : Self.prefillEarlyStride

        func run(
            _ layer: Int, pass: Int, messages: MLXArray?, flatMessages: MLXArray? = nil,
            factoredMessages: Inkling2FactoredMessages? = nil
        ) {
            if !capture.isEmpty, capture.contains(visit) { captured[visit] = hidden }
            let decoder = layers[layer]
            let slot = c.slot(layer: layer, pass: pass)
            let prep: Inkling2Kernels.PreparedLayer?
            if let step = stepCtx, let candidate = preparedLayers?[layer] {
                if (pass != 0 && visitOutput == nil)
                    || candidate.matches(decoder, dtype: step.dtype, hidden: step.h)
                {
                    prep = candidate
                } else {
                    prep = nil
                    if visitOutput == nil { preparedLayers?[layer] = nil }
                }
            } else {
                prep = nil
            }
            let next: MLXArray
            if let step = stepCtx, let prep,
                let y = Inkling2Kernels.decoderLayer(
                    decoder, prepared: prep, hidden, blocks: blocks,
                    flatMessages: flatMessages, messages: messages, slot: slot, state: state,
                    step: step)
            {
                next = y
            } else {
                let full =
                    messages
                    ?? flatMessages?.reshaped(inputs.dim(0), inputs.dim(1), 4, inputs.dim(2))
                if dropPrefix && visit == totalVisits - 1 {
                    next = Inkling2PromptTail.$dropPrefix.withValue(true) {
                        decoder(
                            hidden, blocks: blocks, messages: full,
                            factoredMessages: factoredMessages, slot: slot, state: state)
                    }
                } else {
                    next = decoder(
                        hidden, blocks: blocks, messages: full,
                        factoredMessages: factoredMessages, slot: slot, state: state)
                }
            }
            if decoder.isBlockBoundary { blocks.append(hidden) }
            hidden = next
            visitOutput?(visit, next)
            visit += 1
            if nextPrefillFlush > 0 && visit == nextPrefillFlush && visit < totalVisits {
                Self.withPrefillLimits {
                    if let engine { engine.flushEarly(hidden: next) } else { asyncEval(next) }
                }
                nextPrefillFlush = stride > 0 ? nextPrefillFlush + stride : 0
            }
        }

        for layer in 0 ..< c.loop.coreStart { run(layer, pass: 0, messages: nil) }
        let preLoopHidden = hidden
        let preLoopBlocks = blocks
        for layer in c.loop.coreStart ..< c.loop.coreEnd { run(layer, pass: 0, messages: nil) }
        for pass in 1 ..< max(c.loop.passes, 1) {
            // The first loop block is the pre-loop partial state; skip it.
            let previousBlocks = Array(blocks[(preLoopBlocks.count + 1)...])
            let previousHidden = hidden
            hidden = preLoopHidden
            blocks = preLoopBlocks
            // Row-exact steps take every loop layer's messages from one kernel
            // launch per pass (decode kernels); prefill factors the 2-state
            // mix across all loop layers in one pass when eligible.
            let precomputedFlat: MLXArray? = stepCtx.flatMap { step in
                snap.flatMap {
                    Inkling2Kernels.loopMessagesFlat(
                        queries: $0.messageQueryFP32, blocks: previousBlocks,
                        partial: previousHidden, launchCache: step.launchCache)
                }
            }
            let precomputed: MLXArray? =
                (precomputedFlat == nil && rowExact)
                ? Inkling2Kernels.loopMessages(
                    queries: messageInput.query, blocks: previousBlocks, partial: previousHidden)
                : nil
            let precomputedFactored =
                (!rowExact && precomputedFlat == nil && precomputed == nil
                    && Inkling2StageFusion.active && Inkling2StageFusion.messageGateNormFuseEnabled
                    && Inkling2StageFusion.rmsNormCastFuseEnabled && Inkling2GateInput.enabled
                    && Inkling2ExactFP32.active && Inkling2Diagnostics.section == nil
                    && previousBlocks.count == 1)
                ? Inkling2ResidualMix.prepareLoopMessages(
                    queries: messageInput.query, s0: previousBlocks[0], s1: previousHidden)
                : nil
            for (i, layer) in (c.loop.coreStart ..< c.loop.coreEnd).enumerated() {
                if let precomputedFlat {
                    run(
                        layer, pass: pass, messages: nil,
                        flatMessages: Inkling2Kernels.plane(precomputedFlat, i))
                } else if let pf = precomputedFactored {
                    let f = Inkling2FactoredMessages(
                        s0: pf.s0, s1: pf.s1, inv0: pf.inv0, inv1: pf.inv1,
                        weights: pf.weights[i ..< i + 1].squeezed(axis: 0))
                    run(layer, pass: pass, messages: nil, factoredMessages: f)
                } else {
                    let messages: MLXArray
                    if let precomputed {
                        messages = Inkling2Kernels.plane(precomputed, i)
                    } else if !rowExact {
                        let q = messageInput.query[i ..< i + 1].squeezed(axis: 0)
                        let states = previousBlocks + [previousHidden]
                        messages =
                            Inkling2ResidualMix.supported(queries: q, states: states)
                            ? Inkling2ResidualMix.mix(queries: q, states: states)
                            : messageInput(
                                layer: i, blocks: previousBlocks, partial: previousHidden)
                    } else {
                        messages = messageInput(
                            layer: i, blocks: previousBlocks, partial: previousHidden)
                    }
                    run(layer, pass: pass, messages: messages)
                }
            }
        }
        for layer in c.loop.coreEnd ..< c.hiddenLayers { run(layer, pass: 0, messages: nil) }

        let output: MLXArray
        if dropPrefix, hidden.ndim == 3 {
            output = finalNorm(
                blocks: blocks.map { $0[0..., ($0.dim(1) - 1)..., 0...] },
                hidden: hidden.dim(1) > 1 ? hidden[0..., (hidden.dim(1) - 1)..., 0...] : hidden,
                dtype: inputs.dtype)
        } else {
            output = finalNorm(blocks: blocks, hidden: hidden, dtype: inputs.dtype)
        }
        if !capture.isEmpty, capture.contains(c.visitCount) { captured[c.visitCount] = output }
        if isLongPrefill, let engine {
            Self.withPrefillLimits { engine.flushEarly(hidden: output) }
        }
        return (output, captured)
    }
}

public final class Inkling2Model: Module, LLMModel {
    public let configuration: Inkling2Configuration
    @ModuleInfo(key: "model") public var model: Inkling2TextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    /// Paged attention used by the CBv2 path: the paged kernel by default;
    /// `Inkling2GatheredAttentionCore` is the plain-MLX reference.
    public var pagedAttentionCore: any Inkling2PagedAttentionCore = Inkling2KernelAttentionCore()
    /// Certified greedy unembedding, built on first use (`Inkling2BytesCertified.swift`).
    let certifiedHead = Inkling2CertifiedHeadCell()

    public var vocabularySize: Int { configuration.text.unpaddedVocabularySize }
    public var loraLayers: [Module] { model.layers }

    public init(_ configuration: Inkling2Configuration) {
        self.configuration = configuration
        let text = configuration.text
        _model.wrappedValue = Inkling2TextModel(text)
        _lmHead.wrappedValue = Linear(text.hiddenSize, text.unpaddedVocabularySize, bias: false)
    }

    public convenience init(text: Inkling2TextConfiguration) throws {
        let data = try JSONEncoder().encode(text)
        try self.init(JSONDecoder().decode(Inkling2Configuration.self, from: data))
    }

    /// Prefill products of this model's engine steps: calls of this many rows
    /// (chunk-invariant prefill: any chunking of a prompt, and a restore at
    /// any checkpoint boundary, gives the bits of the one-shot prefill), or
    /// nil for MLX's own kernel choice, which varies with the chunk length, so
    /// engines keep the fixed chunk grid and grid-aligned checkpoints
    /// (`cbv2Capabilities`). An engine reads it when it is built. Default:
    /// `DARKBLOOM_INKLING2_INVARIANT_PREFILL=1` gives
    /// `DARKBLOOM_INKLING2_PREFILL_BLOCK_ROWS` (64) rows, otherwise nil.
    public var invariantPrefillBlockRows: Int? =
        Inkling2RowExact.invariantPrefillDefault ? Inkling2RowExact.prefillBlockRowsDefault : nil

    /// FP32 softcapped logits for normed hidden states.
    public func logits(_ hidden: MLXArray) -> MLXArray {
        if let placeholder = certifiedLogits(hidden) { return placeholder }
        if !Inkling2RowExact.active, invariantPrefillBlockRows == nil,
            let coded = Inkling2BytesProjection.prefillGemv(hidden, lmHead.weight)
        {
            return Inkling2Math.softcap(
                coded.asType(.float32), configuration.text.finalLogitSoftcap)
        }
        return Inkling2RowExact.withPrefill(blockRows: invariantPrefillBlockRows) {
            Inkling2Math.softcap(
                // Prefill needs one row here; 64-row calls keep it cheap and invariant.
                Inkling2RowExact.linear(lmHead, hidden, prefillBlockRows: 64).asType(.float32),
                configuration.text.finalLogitSoftcap)
        }
    }

    /// `embed_norm(embed(tokens))` in the model dtype: the hidden state entering layer 0.
    public func scaledInputEmbeddings(_ tokens: MLXArray) -> MLXArray {
        model.embed(tokens)
    }

    /// One forward over `tokens` or already-normed `inputEmbedding` with `state`
    /// holding K/V history and convolution states.
    public func forward(
        _ tokens: MLXArray?, inputEmbedding: MLXArray? = nil, state: Inkling2StepState,
        capture: Set<Int> = [], visitOutput: ((Int, MLXArray) -> Void)? = nil
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        let embeddings = inputEmbedding ?? model.embed(tokens!)
        let (hidden, captured) = model(
            embeddings: embeddings, state: state, capture: capture, visitOutput: visitOutput)
        return (logits(hidden), captured)
    }

    /// Full-recompute forward over `tokens` (or normed `inputEmbedding`), no
    /// cache: the test oracle path.
    public func forwardNoCache(
        _ tokens: MLXArray?, inputEmbedding: MLXArray? = nil, positions: MLXArray? = nil,
        capture: Set<Int> = [], visitOutput: ((Int, MLXArray) -> Void)? = nil
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        let length = inputEmbedding?.dim(1) ?? tokens!.dim(1)
        return forward(
            tokens, inputEmbedding: inputEmbedding,
            state: Inkling2FullSequenceState(length: length, positions: positions),
            capture: capture, visitOutput: visitOutput)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        // Paged KV only: the model keeps no contiguous K/V. Without a CBv2 engine
        // cache the forward recomputes the whole sequence it is given.
        precondition(
            cache?.isEmpty ?? true,
            "Inkling 2 serves through the CBv2 paged engine; contiguous KV caches are not supported"
        )
        return forwardNoCache(inputs).logits
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }

    deinit {
        certifiedHead.invalidate()
        Inkling2BytesProjection.invalidate(weights: [lmHead.weight])
    }

    /// Evicts all prepared layer snapshots, Layer-0 precompute tables, certified head sidecars,
    /// fused decode projections, and lossless codec caches for this model.
    public func invalidateDecodeProjections() {
        certifiedHead.invalidate()
        model.invalidateDecodeProjections(lmHead: lmHead.weight)
    }

    /// `LanguageModel.prepare()`: concatenated attention projections and
    /// message gates per layer (`Inkling2DecoderLayer.prepareForInference`),
    /// exact BF16 router/gate weight copies, M5 NAX MoE prefill warmup, fused
    /// decode layer views, and GPU-verified 0-ULP lossless codec banks.
    public func prepare() throws {
        model.withWeightCopies { prepareWeights() }
    }

    /// The one part of `prepare()` for a wrapper that serves without the others: the coded
    /// attention tiles, where they are switched on (`Inkling2BytesProjection.warmTiles`).
    public func prepareCodedTiles() {
        Inkling2BytesProjection.warmTiles(model)
    }

    /// Bytes `prepareCodedTiles()` keeps beside the parameters, for the host's memory budget.
    public var codedTileBytes: Int { Inkling2BytesProjection.attentionBankBytes(of: model) }

    private func prepareWeights() {
        let warmRouter = Inkling2ExactFP32.active && Inkling2PrefillSwitches.exactRouterActive
        let warmGateWeights = Inkling2ExactFP32.exactWeightCacheActive
        for layer in model.layers {
            layer.prepareForInference()
            if warmRouter {
                Inkling2ExactFP32.warmRouterWeight(layer.mlp.router.weight)
            }
            if warmGateWeights {
                for gate in layer.controllers?.gates ?? [] {
                    _ = Inkling2ExactFP32.exactWeight(gate.forget)
                    _ = Inkling2ExactFP32.exactWeight(gate.gain)
                }
            }
        }
        model.prepareFusedLayers(dtype: activationDType)
        if Inkling2MoEPrefill.active {
            if let first = model.layers.first,
                first.mlp.gateSoftcap.isFinite, first.mlp.gateSoftcap > 0,
                first.mlp.upSoftcap.isFinite, first.mlp.upSoftcap > 0
            {
                _ = Inkling2MoEPrefill.constants.activationFactors(
                    first.mlp.gateSoftcap, first.mlp.upSoftcap)
            }
            Inkling2MoEPrefill.warm(self)
        }
        Inkling2BytesProjection.warm(self)
        Inkling2NVFP4Scales5.warm(self)
    }

    /// A parameter update anywhere below drops the concatenated projections
    /// until the next `prepare()` (the loader calls it after every update).
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateDecodeProjections()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    /// The checkpoint's vision tower: no load of this model reads it.
    public static let unreadNamespaces = ["model.visual"]
    public var excludedCheckpointNamespaces: [String] { Self.unreadNamespaces }

    // MARK: Checkpoint

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(weights: checkpoint.weights)
        for (index, layer) in model.layers.enumerated() {
            let prefix = "model.layers.\(index).mlp.experts.w13"
            let format: Inkling2ExpertFormat
            if checkpoint.weights["\(prefix).global_scale"] != nil {
                format = .nvfp4
            } else if checkpoint.weights["\(prefix).scales"] != nil {
                format = .mxfp8
            } else {
                format = .dense
            }
            layer.mlp.experts.install(format: format)
        }
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try Inkling2Checkpoint.sanitize(weights, configuration: configuration.text)
    }
}

/// Checkpoint renames and layout conversion (transformers `conversion_mapping.py`
/// `inkling2_loop_text`), keeping the experts' native NVFP4 / MXFP8 bytes.
public enum Inkling2Checkpoint {
    public enum Failure: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self {
            case .malformed(let what): "Inkling2 checkpoint: \(what)"
            }
        }
    }

    /// Keys loaded in FP32 like the reference's `_keep_in_fp32_modules_strict`.
    static func keepsFP32(_ key: String) -> Bool {
        key.hasSuffix("mlp.gate.weight") || key.hasSuffix("mlp.gate.bias")
            || key.contains("attn_sconv.") || key.contains("mlp_sconv.")
            || (key.contains("_sconv.weight") && !key.contains("weight_proj"))
            || key.hasSuffix("static_w")
            || key.hasSuffix("forget_weight") || key.hasSuffix("gain_weight")
            || key.hasSuffix(".query")
    }

    /// `keepVision`: pass `model.visual.*` through unchanged for the VLM wrapper;
    /// the text-only model drops it.
    public static func sanitize(
        _ weights: [String: MLXArray], configuration c: Inkling2TextConfiguration,
        keepVision: Bool = false
    ) throws -> [String: MLXArray] {
        var out = [String: MLXArray]()
        var experts = [String: [String: MLXArray]]()
        var messageQueries: MLXArray?
        var messageKVQueries: MLXArray?

        for (rawKey, value) in weights {
            var key = rawKey
            if key.hasPrefix("model.visual.") || key.hasPrefix("visual.") {
                if keepVision { out[key] = value }
                continue
            }
            if key.hasPrefix("model.llm.") {
                key = "model." + key.dropFirst("model.llm.".count)
            } else if key.hasPrefix("language_model.") {
                key = "model." + key.dropFirst("language_model.".count)
            }
            if key == "model.unembed.weight" {
                out["lm_head.weight"] = value[0 ..< c.unpaddedVocabularySize]
                continue
            }
            if key == "model.middle_cycle_cross_pass_queries" {
                messageQueries = value
                continue
            }
            if key == "model.middle_cycle_cross_pass_kv_queries" {
                messageKVQueries = value
                continue
            }
            if let range = key.range(of: "model.attn_res.attn_queries.") {
                guard let i = Int(key[range.upperBound...]) else {
                    throw Failure.malformed("attention query \(key)")
                }
                out["model.layers.\(i + 1).attention_input.query"] = value.asType(.float32)
                continue
            }
            if let range = key.range(of: "model.attn_res.mlp_queries.") {
                guard let i = Int(key[range.upperBound...]) else {
                    throw Failure.malformed("mlp query \(key)")
                }
                out["model.layers.\(i).mlp_input.query"] = value.asType(.float32)
                continue
            }
            if key == "model.attn_res.output_query" {
                out["model.final_input.query"] = value.asType(.float32)
                continue
            }
            if let range = key.range(of: ".mlp.experts.") {
                let prefix = String(key[..<range.lowerBound])
                experts[prefix, default: [:]][String(key[range.upperBound...])] = value
                continue
            }
            out[key] = keepsFP32(key) ? value.asType(.float32) : value
        }

        if let q = messageQueries, let kv = messageKVQueries {
            // [query, mlp] and [key, value] per loop layer -> [q, k, v, mlp].
            let loop = q.dim(0) / 2
            let qm = q.reshaped(loop, 2, -1)
            let kvm = kv.reshaped(loop, 2, -1)
            out["model.message_input.query"] = concatenated(
                [qm[0..., 0 ..< 1], kvm, qm[0..., 1 ..< 2]], axis: 1
            ).asType(.float32)
        } else if messageQueries != nil || messageKVQueries != nil {
            throw Failure.malformed("message queries need both query tensors")
        }

        for (prefix, tensors) in experts {
            let converted = try convertExperts(tensors, configuration: c, layer: prefix)
            for (name, value) in converted { out["\(prefix).mlp.experts.\(name)"] = value }
        }
        return out
    }

    /// Native bank tensors for `w13` / `w2`: the stored bytes viewed as `uint32`,
    /// the FP8 scale bytes as is, and stored row order (no re-layout).
    static func convertExperts(
        _ t: [String: MLXArray], configuration c: Inkling2TextConfiguration, layer: String
    ) throws -> [String: MLXArray] {
        var out = [String: MLXArray]()
        for bank in ["w13", "w2"] {
            guard let weight = t["\(bank)_weight"] else {
                // Dense exports name the merged banks directly.
                if let dense = t["\(bank).weight"] { out["\(bank).weight"] = dense }
                continue
            }
            if let amax = t["\(bank)_weight_amax"] {
                guard let scale = t["\(bank)_weight_scale"],
                    let denominator = t["\(bank)_weight_outer_scale_denominator"],
                    weight.dtype == .uint8, scale.dtype == .uint8
                else { throw Failure.malformed("\(layer) \(bank) NVFP4 tensors") }
                out["\(bank).weight"] = weight.view(dtype: .uint32)
                out["\(bank).scales"] = scale
                // MLX applies global_scale / (448 * 6); the reference factor is
                // amax / denominator. With the stored denominator 2688 this is amax exactly.
                out["\(bank).global_scale"] =
                    amax.asType(.float32)
                    * (Float(448 * 6) / denominator.asType(.float32).reshaped([]))
            } else if let scale = t["\(bank)_weight_scale"] {
                guard weight.dtype == .uint8, scale.dtype == .uint8 else {
                    throw Failure.malformed("\(layer) \(bank) MXFP8 tensors")
                }
                out["\(bank).weight"] = weight.view(dtype: .uint32)
                out["\(bank).scales"] = scale
            } else {
                out["\(bank).weight"] = weight
            }
        }
        return out
    }
}
