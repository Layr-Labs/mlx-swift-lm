// Inkling 2 on the CBv2 paged engine. Each sequence owns 48 slots (pass 1 of
// every stored layer, then passes 2 and 3 of the loop layers): 8 full and 40
// sliding-window paged K/V layers, and per slot four short-convolution states
// carried as request-owned recurrent state. K/V lives only in pages; attention
// reads per-row gathered views of them (a compute view, not storage).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Attention over a slot's paged history. The default computes with plain MLX
/// ops over gathered pages; the paged kernel replaces it behind this seam.
public protocol Inkling2PagedAttentionCore: AnyObject {
    /// `cache` holds the slot's pages for the rows of `inputs`. Writes the
    /// step's K/V into the pages and returns `[B, L, heads * headDim]`.
    func attend(
        slot: Int, cache: any CBv2AttendingLayerCache, rowOffsets: [Int],
        _ inputs: Inkling2AttentionInputs
    ) -> MLXArray
}

/// Gathered-view attention: `updateKVAndAdvanceOffsets` writes the K/V into
/// the row's pages and returns its attendable history, then the reference math
/// runs per row (rows never share a reduction, so a row is batch-invariant).
public final class Inkling2GatheredAttentionCore: Inkling2PagedAttentionCore {
    public init() {}

    public func attend(
        slot: Int, cache: any CBv2AttendingLayerCache, rowOffsets: [Int],
        _ inputs: Inkling2AttentionInputs
    ) -> MLXArray {
        guard let gathered = cache as? any CBv2Qwen4GatheredCache else {
            preconditionFailure("Inkling2 slot \(slot): the layer cache cannot expose page views")
        }
        let (b, l) = (inputs.queries.dim(0), inputs.queries.dim(2))
        let width = inputs.queries.dim(1) * inputs.queries.dim(3)
        guard gathered.qwen4ValidateProjectedKV(keys: inputs.keys, values: inputs.values) else {
            return MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
        }
        let views = gathered.updateKVAndAdvanceOffsets(keys: inputs.keys, values: inputs.values)
        if gathered.qwen4HasWriteFault || views.count != b {
            return MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
        }
        var rows: [MLXArray] = []
        rows.reserveCapacity(b)
        for (row, view) in views.enumerated() {
            let t = view.keys.dim(2)
            let end = rowOffsets[row] + l
            let viewStart = end - t
            guard l > 1, Inkling2RowExact.active else {
                let keyPositions = MLXArray((viewStart ..< end).map { Int32($0) })
                rows.append(
                    Inkling2ReferenceAttention.attend(
                        inputs.row(row), keys: view.keys, values: view.values,
                        keyPositions: keyPositions))
                continue
            }
            // Verify windows: each query attends exactly the keys a decode step
            // at its position would see, with the same shapes.
            let rowInputs = inputs.row(row)
            var columns: [MLXArray] = []
            for j in 0 ..< l {
                let position = rowOffsets[row] + j
                let first = max(viewStart, inputs.window.map { position - $0 + 1 } ?? viewStart)
                let range = (first - viewStart) ..< (position + 1 - viewStart)
                columns.append(
                    Inkling2ReferenceAttention.attend(
                        rowInputs.column(j), keys: view.keys[0..., 0..., range, 0...],
                        values: view.values[0..., 0..., range, 0...],
                        keyPositions: MLXArray((first ... position).map { Int32($0) })))
            }
            rows.append(concatenated(columns, axis: 1))
        }
        return rows.count == 1 ? rows[0] : concatenated(rows, axis: 0)
    }
}

extension Inkling2AttentionInputs {
    /// The inputs of query position `j` alone (keys and values unchanged).
    public func column(_ j: Int) -> Inkling2AttentionInputs {
        Inkling2AttentionInputs(
            queries: queries[0..., 0..., j ..< j + 1], keys: keys, values: values,
            relativeLogits: relativeLogits[0..., 0..., j ..< j + 1],
            relativeStates: relativeStates[0..., j ..< j + 1],
            relativeProjection: relativeProjection,
            sinks: sinks[0..., 0..., j ..< j + 1], positions: positions[0..., j ..< j + 1],
            window: window, scale: scale, isPrefill: isPrefill)
    }

    /// The inputs of one batch row.
    public func row(_ i: Int) -> Inkling2AttentionInputs {
        func pick(_ x: MLXArray) -> MLXArray { x.dim(0) == 1 ? x : x[i ..< i + 1] }
        return Inkling2AttentionInputs(
            queries: pick(queries), keys: pick(keys), values: pick(values),
            relativeLogits: pick(relativeLogits), relativeStates: pick(relativeStates),
            relativeProjection: relativeProjection, sinks: pick(sinks),
            positions: pick(positions), window: window, scale: scale, isPrefill: isPrefill)
    }
}

/// One CBv2 step: positions from the slot caches' host offsets, conv states
/// gathered from and staged into the rows' recurrent transactions.
final class Inkling2EngineStepState: Inkling2StepState {
    var firstVisitProducts: MLXArray?

    struct PackedConvSlot {
        let conv, postAttention, postMLP: MLXArray
        fileprivate var keyValue: (key: MLXArray, value: MLXArray)?
    }

    let positions: MLXArray
    /// True when the caller supplied explicit 2D `positionIds` (which may differ from
    /// `rowOffsets + t`, e.g. shifted or non-monotonic speculative verification positions).
    let hasExplicitPositions: Bool
    let caches: [any CBv2AttendingLayerCache]
    let recurrentState: [CBv2RecurrentStateEvaluation]
    let rowOffsets: [Int]
    let core: Inkling2PagedAttentionCore
    let configuration: Inkling2TextConfiguration
    let dtype: DType
    /// Verify windows stage every position's state (`stageCaptured`) so the
    /// engine can keep the accepted prefix.
    let capturesPositions: Bool
    let isLongPrefill: Bool
    private let kvCaches: [any KVCache]
    private let pagedCaches: [PagedLayerCache]?
    private var gatheredCaches: [(any CBv2Qwen4GatheredCache)?]?
    private var gatheredSlots: [PackedConvSlot?]
    private var zeroSingleRowSlot: PackedConvSlot?
    private var outputs: [Int: [Inkling2ConvKind: (state: MLXArray, input: MLXArray)]] = [:]
    // The current prefill visit stages this together with its two post-convolution states.
    private var packedPrefillKV: (slot: Int, conv: MLXArray)?
    private(set) var stagedRoots: [MLXArray] = []
    private(set) var flushedStagedRootCount = 0
    private var pendingFlushSlots: [Int] = []
    private var seenFlushIDs = Set<ObjectIdentifier>()
    var hasPendingFlushSlots: Bool { !pendingFlushSlots.isEmpty }

    init(
        configuration: Inkling2TextConfiguration, caches: [any CBv2AttendingLayerCache],
        kvCaches: [any KVCache], pagedCaches: [PagedLayerCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], length: Int, positionIds: MLXArray?,
        core: Inkling2PagedAttentionCore, dtype: DType, capturesPositions: Bool = false
    ) {
        precondition(
            caches.count == configuration.slotLayers.count,
            "Inkling2 CBv2 expects \(configuration.slotLayers.count) slot caches, got \(caches.count)"
        )
        self.configuration = configuration
        self.caches = caches
        self.recurrentState = recurrentState
        self.core = core
        self.dtype = dtype
        self.capturesPositions = capturesPositions
        self.isLongPrefill = !Inkling2RowExact.active && length > 16
        self.kvCaches = kvCaches
        self.pagedCaches = pagedCaches
        self.gatheredCaches =
            pagedCaches != nil ? nil : caches.map { $0 as? any CBv2Qwen4GatheredCache }
        self.gatheredSlots = Array(repeating: nil, count: caches.count)
        stagedRoots.reserveCapacity(caches.count * 2 * recurrentState.count)
        pendingFlushSlots.reserveCapacity(16)
        seenFlushIDs.reserveCapacity(16)
        rowOffsets = caches[0].rows.map(\.absoluteOffset)
        precondition(
            recurrentState.count == rowOffsets.count,
            "Inkling2 CBv2 recurrent rows \(recurrentState.count) != batch \(rowOffsets.count)")
        if let positionIds, positionIds.ndim == 2 {
            positions = positionIds.dtype == .int32 ? positionIds : positionIds.asType(.int32)
            hasExplicitPositions = true
        } else if rowOffsets.count == 1 {
            hasExplicitPositions = false
            let b0 = Int32(rowOffsets[0])
            switch length {
            case 1: positions = MLXArray([b0], [1, 1])
            case 2: positions = MLXArray([b0, b0 + 1], [1, 2])
            case 3: positions = MLXArray([b0, b0 + 1, b0 + 2], [1, 3])
            case 4: positions = MLXArray([b0, b0 + 1, b0 + 2, b0 + 3], [1, 4])
            case 5: positions = MLXArray([b0, b0 + 1, b0 + 2, b0 + 3, b0 + 4], [1, 5])
            default: positions = MLXArray((0 ..< length).map { b0 + Int32($0) }, [1, length])
            }
        } else {
            hasExplicitPositions = false
            let rows = rowOffsets.map { offset in
                (0 ..< length).map { Int32(offset + $0) }
            }
            positions = MLXArray(rows.flatMap { $0 }, [rowOffsets.count, length])
        }
    }

    func packedConvStates(slot: Int) -> PackedConvSlot {
        if let cached = gatheredSlots[slot] { return cached }
        let k = configuration.convKernelSize - 1
        let kv = configuration.kvHeads * configuration.headDim
        let h = configuration.hiddenSize
        let conv: MLXArray
        let ssm: MLXArray
        if recurrentState.count == 1 {
            let st = recurrentState[0].inputState(modelLayerIndex: slot)
            if st == nil {
                if let z = zeroSingleRowSlot {
                    gatheredSlots[slot] = z
                    return z
                }
                let zc = MLXArray.zeros([1, k, 2 * kv], dtype: dtype)
                let (zk, zv) = split(zc, axis: -1)
                let zh = MLXArray.zeros([1, k, h], dtype: dtype)
                let z = PackedConvSlot(
                    conv: zc, postAttention: zh, postMLP: zh, keyValue: (zk, zv))
                zeroSingleRowSlot = z
                gatheredSlots[slot] = z
                return z
            }
            conv = st?.conv ?? MLXArray.zeros([1, k, 2 * kv], dtype: dtype)
            ssm = st?.ssm ?? MLXArray.zeros([1, k, 2 * h], dtype: dtype)
        } else {
            var cr: [MLXArray] = []
            var sr: [MLXArray] = []
            cr.reserveCapacity(recurrentState.count)
            sr.reserveCapacity(recurrentState.count)
            for ev in recurrentState {
                let st = ev.inputState(modelLayerIndex: slot)
                cr.append(st?.conv ?? MLXArray.zeros([1, k, 2 * kv], dtype: dtype))
                sr.append(st?.ssm ?? MLXArray.zeros([1, k, 2 * h], dtype: dtype))
            }
            let p = Inkling2Kernels.gatherRowStates(conv: cr, ssm: sr)
            conv = p?[0] ?? concatenated(cr, axis: 0)
            ssm = p?[1] ?? concatenated(sr, axis: 0)
        }
        let (pas, pms) = split(ssm, axis: -1)
        let res = PackedConvSlot(conv: conv, postAttention: pas, postMLP: pms)
        gatheredSlots[slot] = res
        return res
    }

    func keyValueStates(slot: Int) -> (key: MLXArray, value: MLXArray) {
        var packed = packedConvStates(slot: slot)
        if let views = packed.keyValue { return views }
        let views = split(packed.conv, axis: -1)
        packed.keyValue = views
        gatheredSlots[slot] = packed
        return views
    }

    func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? {
        switch kind {
        case .key: return keyValueStates(slot: slot).key
        case .value: return keyValueStates(slot: slot).value
        case .postAttention: return packedConvStates(slot: slot).postAttention
        case .postMLP: return packedConvStates(slot: slot).postMLP
        }
    }

    /// Stages `slot`'s next states already packed as the transactions store
    /// them (instead of the four `setConvState` calls): `conv` key || value,
    /// `ssm` postAttention || postMLP, in the activation dtype, `[B, kernel - 1, C]`;
    /// with `capturesPositions`, every window position's state,
    /// `[B * length, kernel - 1, C]` (row `b` at `b * length ..< (b + 1) * length`).
    func stagePackedConvStates(slot: Int, conv: MLXArray, ssm: MLXArray, length: Int) {
        precondition(
            outputs[slot] == nil, "Inkling2 CBv2: slot \(slot) mixes packed and per-kind stages")
        do {
            let single = recurrentState.count == 1
            for (row, evaluation) in recurrentState.enumerated() {
                let n = capturesPositions ? length : 1
                let rows =
                    capturesPositions
                    ? ((row * length) ..< ((row + 1) * length)) : (row ..< row + 1)
                let c = single && conv.dim(0) == n ? conv : conv[rows]
                let s = single && ssm.dim(0) == n ? ssm : ssm[rows]
                stagedRoots.append(c)
                stagedRoots.append(s)
                if capturesPositions {
                    try evaluation.stageCaptured(
                        modelLayerIndex: slot, conv: c, ssm: s, positions: length)
                } else {
                    try evaluation.stage(modelLayerIndex: slot, conv: c, ssm: s)
                }
            }
        } catch {
            preconditionFailure("Inkling2 CBv2 recurrent stage failed at slot \(slot): \(error)")
        }
    }

    var allowsPackedPrefillKV: Bool {
        isLongPrefill && !capturesPositions && recurrentState.count == 1
    }

    func setPackedPrefillKV(slot: Int, conv: MLXArray) {
        precondition(allowsPackedPrefillKV && packedPrefillKV == nil && outputs[slot] == nil)
        precondition(
            conv.dtype == dtype
                && conv.shape == [
                    1, configuration.convKernelSize - 1,
                    2 * configuration.kvHeads * configuration.headDim,
                ])
        packedPrefillKV = (slot, conv)
    }

    func prefillAttentionStateForPackedSSM(slot: Int) -> MLXArray? {
        guard isLongPrefill, !capturesPositions, let all = outputs[slot], all[.postMLP] == nil
        else { return nil }
        if let packed = packedPrefillKV {
            guard packed.slot == slot else { return nil }
        } else {
            guard all[.key] != nil, all[.value] != nil else { return nil }
        }
        return all[.postAttention]?.state
    }

    func stagePrefillPackedSSM(slot: Int, ssm: MLXArray, length: Int) {
        let all = outputs.removeValue(forKey: slot)!
        let packed = packedPrefillKV
        precondition(packed == nil || packed?.slot == slot)
        packedPrefillKV = nil
        let conv =
            packed?.conv
            ?? concatenated([all[.key]!.state, all[.value]!.state], axis: -1).asType(dtype)
        stagePackedConvStates(slot: slot, conv: conv, ssm: ssm, length: length)
    }

    func setConvState(
        slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray
    ) {
        let packed = packedPrefillKV
        if let packed {
            precondition(packed.slot == slot && (kind == .postAttention || kind == .postMLP))
        }
        outputs[slot, default: [:]][kind] = (state, input)
        let required = packed == nil ? Inkling2ConvKind.allCases.count : 2
        guard let all = outputs[slot], all.count == required else { return }
        outputs[slot] = nil
        packedPrefillKV = nil
        do {
            if capturesPositions {
                try stageCaptured(slot: slot, all)
                return
            }
            let conv =
                packed?.conv
                ?? concatenated([all[.key]!.state, all[.value]!.state], axis: -1).asType(dtype)
            let ssm = concatenated(
                [all[.postAttention]!.state, all[.postMLP]!.state], axis: -1
            ).asType(dtype)
            let single = recurrentState.count == 1
            for (row, evaluation) in recurrentState.enumerated() {
                let c = single ? conv : conv[row ..< row + 1]
                let s = single ? ssm : ssm[row ..< row + 1]
                stagedRoots.append(c)
                stagedRoots.append(s)
                try evaluation.stage(modelLayerIndex: slot, conv: c, ssm: s)
            }
        } catch {
            preconditionFailure("Inkling2 CBv2 recurrent stage failed at slot \(slot): \(error)")
        }
    }

    /// `[L, kernel - 1, channels]` per row: the state after each window position.
    private func stageCaptured(
        slot: Int, _ all: [Inkling2ConvKind: (state: MLXArray, input: MLXArray)]
    ) throws {
        let p = packedConvStates(slot: slot)
        let keep = configuration.convKernelSize - 1
        func context(_ kind: Inkling2ConvKind, _ prev: MLXArray) -> MLXArray {
            concatenated([prev, all[kind]!.input.asType(dtype)], axis: 1)
        }
        let kv = keyValueStates(slot: slot)
        let conv = concatenated([context(.key, kv.key), context(.value, kv.value)], axis: -1)
        let ssm = concatenated(
            [context(.postAttention, p.postAttention), context(.postMLP, p.postMLP)], axis: -1)
        let positions = conv.dim(1) - keep
        let convStrideT = conv.dim(2)
        let ssmStrideT = ssm.dim(2)
        let convStrideB = conv.dim(1) * convStrideT
        let ssmStrideB = ssm.dim(1) * ssmStrideT
        for (row, evaluation) in recurrentState.enumerated() {
            let c = asStrided(
                conv, [positions, keep, convStrideT],
                strides: [convStrideT, convStrideT, 1],
                offset: row * convStrideB + convStrideT)
            let s = asStrided(
                ssm, [positions, keep, ssmStrideT],
                strides: [ssmStrideT, ssmStrideT, 1],
                offset: row * ssmStrideB + ssmStrideT)
            stagedRoots.append(c)
            stagedRoots.append(s)
            try evaluation.stageCaptured(
                modelLayerIndex: slot, conv: c, ssm: s, positions: positions)
        }
    }

    func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        pendingFlushSlots.append(slot)
        return core.attend(slot: slot, cache: caches[slot], rowOffsets: rowOffsets, inputs)
    }

    func attendFusedPrep(
        slot: Int, batch: Int, queries: Int, queryHeads: Int, kvHeads: Int, headDim: Int,
        window: Int?, scale: Float, relativeProjection: MLXArray,
        prep: Inkling2PagedAttention.FusedPrepInputs,
        fallback: () -> (inputs: Inkling2AttentionInputs, convState: MLXArray)
    ) -> (output: MLXArray, convState: MLXArray, gated: Bool, prepacked: Bool)? {
        // `fused8PrepBody` derives full-attention log scaling from `qstart + t` (the KV-cache
        // offset). Decline fusion on full-attention layers whenever explicit `positionIds` were
        // supplied or slot offsets diverge so `attentionPrepKernel` applies `step.positionsInt32`.
        if prep.isFull {
            let slotOffsetsMatch =
                caches[slot].rows.count == rowOffsets.count
                && zip(caches[slot].rows, rowOffsets).allSatisfy { $0.absoluteOffset == $1 }
            guard !hasExplicitPositions, slotOffsetsMatch else { return nil }
        }
        guard let pagedCore = core as? Inkling2KernelAttentionCore,
            caches[slot] is PagedLayerCache
        else { return nil }
        pendingFlushSlots.append(slot)
        return pagedCore.attendFusedPrep(
            slot: slot, cache: caches[slot], batch: batch, queries: queries,
            queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim, dtype: dtype,
            window: window, scale: scale, relativeProjection: relativeProjection,
            prep: prep, fallback: fallback)
    }

    private func hasPendingWriteFault() -> Bool {
        if let pagedCaches {
            return pendingFlushSlots.contains { pagedCaches[$0].qwen4HasWriteFault }
        }
        return gatheredCaches.map { g in
            pendingFlushSlots.contains { g[$0]?.qwen4HasWriteFault == true }
        } ?? false
    }

    func flushEarly(hidden: MLXArray) {
        guard !hasPendingWriteFault() else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        guard !hasPendingWriteFault() else { return }
        var roots: [MLXArray] = []
        roots.reserveCapacity(
            1 + (stagedRoots.count - flushedStagedRootCount) + pendingFlushSlots.count)
        roots.append(hidden)
        if flushedStagedRootCount < stagedRoots.count {
            roots.append(contentsOf: stagedRoots[flushedStagedRootCount...])
            flushedStagedRootCount = stagedRoots.count
        }
        if !pendingFlushSlots.isEmpty {
            seenFlushIDs.removeAll(keepingCapacity: true)
            for slot in pendingFlushSlots {
                let inner =
                    pagedCaches?[slot].innerState()
                    ?? (slot < kvCaches.count ? kvCaches[slot].innerState() : [])
                for arr in inner where seenFlushIDs.insert(ObjectIdentifier(arr)).inserted {
                    roots.append(arr)
                }
            }
            pendingFlushSlots.removeAll(keepingCapacity: true)
        }
        func submit() {
            if CBv2StepProfiler.enabled {
                let t0 = CFAbsoluteTimeGetCurrent()
                asyncEval(roots)
                CBv2StepProfiler.record(
                    "v2.inkling2.layer.early_submit", seconds: CFAbsoluteTimeGetCurrent() - t0)
            } else {
                asyncEval(roots)
            }
        }
        if isLongPrefill {
            let limits =
                Inkling2Model.prefillCommandBufferLimits
                ?? GPU.CommandBufferLimits(operations: 0, megabytes: 0)
            GPU.withCommandBufferLimits(limits, submit)
        } else {
            submit()
        }
    }
}

extension Inkling2TextConfiguration {
    /// One paged layer per slot; slot index = `modelLayerIndex`.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        slotLayers.enumerated().map { slot, layer in
            CBv2LayerKind(
                attention: isSliding(layer: layer) ? .slidingWindow(slidingWindow) : .full,
                headDim: headDim, kvHeads: kvHeads, queryHeads: attentionHeads,
                modelLayerIndex: slot)
        }
    }

    public func cbv2RecurrentStateSpec(activationDType: DType) -> CBv2RecurrentStateSpec {
        let k = convKernelSize - 1
        return CBv2RecurrentStateSpec(
            layers: slotLayers.indices.map { slot in
                CBv2RecurrentLayerStateSpec(
                    modelLayerIndex: slot,
                    convShape: [1, k, 2 * kvHeads * headDim], convDType: activationDType,
                    ssmShape: [1, k, 2 * hiddenSize], ssmDType: activationDType)
            })
    }
}

extension Inkling2Model {
    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.text.cbv2LayerKinds }

    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try cbv2LayerKinds.enumerated().map { slot, kind in
            try makeLayerCache(kind.modelLayerIndex ?? slot, kind)
        }
    }

    var activationDType: DType { model.embedding.weight.dtype }

    func resolveCaches(_ cache: [KVCache]?) -> (
        [any CBv2AttendingLayerCache], [any KVCache], [PagedLayerCache]?
    ) {
        let kvs = cache ?? []
        var att: [any CBv2AttendingLayerCache] = []
        att.reserveCapacity(kvs.count)
        var paged: [PagedLayerCache]? = kvs.isEmpty ? nil : []
        paged?.reserveCapacity(kvs.count)
        for item in kvs {
            if let p = item as? PagedLayerCache {
                att.append(p)
                paged?.append(p)
            } else if let a = item as? any CBv2AttendingLayerCache {
                att.append(a)
                paged = nil
            } else {
                preconditionFailure("Inkling2 CBv2 target received a legacy KV cache")
            }
        }
        return (att, kvs, paged)
    }

    /// Decode steps and verify windows (at most 16 positions per row) run
    /// row-exact so a row's bits never depend on its batch or window company.
    static func rowExact(_ tokens: MLXArray, _ inputEmbedding: MLXArray?) -> Bool {
        (inputEmbedding?.dim(1) ?? tokens.dim(1)) <= 16
    }

    /// The trunk over the engine's slot caches. Returns the final-norm hidden state.
    func cbv2Hidden(
        _ tokens: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        capture: Set<Int> = [], capturesPositions: Bool = false, lastRowOnly: Bool = false
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        let first =
            capturesPositions && inputEmbedding == nil
            ? model.firstVisit(tokens.dtype == .int32 ? tokens : tokens.asType(.int32))
            : nil
        let embeddings = inputEmbedding ?? first?.hidden ?? model.embed(tokens)
        Inkling2Diagnostics.step(
            self, Inkling2PrefillStep.active ? "prefill" : "forward", embeddings.dim(1))
        let (attending, kvs, paged) = resolveCaches(cache)
        let state = Inkling2EngineStepState(
            configuration: configuration.text, caches: attending,
            kvCaches: kvs, pagedCaches: paged,
            recurrentState: recurrentState, length: embeddings.dim(1), positionIds: positionIds,
            core: pagedAttentionCore, dtype: activationDType,
            capturesPositions: capturesPositions)
        state.firstVisitProducts = first?.products
        let usePrefillLimits =
            Inkling2PrefillStep.active && embeddings.dim(1) > 16
            && Inkling2Diagnostics.section == nil
        let runModel = {
            Inkling2RowExact.withPrefill(blockRows: self.invariantPrefillBlockRows) {
                self.model(
                    embeddings: embeddings, state: state, capture: capture,
                    lastRowOnly: lastRowOnly)
            }
        }
        if usePrefillLimits {
            func flushRemaining() -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
                let res = runModel()
                if !res.captured.isEmpty || state.flushedStagedRootCount < state.stagedRoots.count
                    || state.hasPendingFlushSlots,
                    !attending.contains(where: {
                        ($0 as? any CBv2Qwen4GatheredCache)?.qwen4HasWriteFault == true
                    })
                {
                    var roots: [MLXArray] =
                        [res.hidden] + Array(res.captured.values)
                        + state.stagedRoots[state.flushedStagedRootCount...]
                    var seen = Set<ObjectIdentifier>()
                    for lc in attending {
                        guard let kv = lc as? any KVCache else { continue }
                        for a in kv.innerState() where seen.insert(ObjectIdentifier(a)).inserted {
                            roots.append(a)
                        }
                    }
                    asyncEval(roots)
                }
                return res
            }
            let limits =
                Self.prefillCommandBufferLimits
                ?? GPU.CommandBufferLimits(operations: 0, megabytes: 0)
            return GPU.withCommandBufferLimits(limits, flushRemaining)
        }
        return runModel()
    }

    /// The drafter's view of a CBv2 step: logits plus the hidden states of
    /// `captureVisits` (see `Inkling2CapturedHidden`). `capturesPositions`
    /// stages per-position recurrent stacks for an MTP verify window
    /// (`CBv2RecurrentStateEvaluation.stageCaptured`); otherwise the step
    /// stages final states as a plain forward does. Decode steps and verify
    /// windows run row-exact, as `cbv2Forward` does.
    public func cbv2ForwardCapturing(
        _ tokens: MLXArray, inputEmbedding: MLXArray? = nil, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        captureVisits: Set<Int>, capturesPositions: Bool = false
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        Inkling2RowExact.$active.withValue(Self.rowExact(tokens, inputEmbedding)) {
            let (hidden, captured) = cbv2Hidden(
                tokens, inputEmbedding: inputEmbedding, cache: caches,
                recurrentState: recurrentState, positionIds: positionIds,
                capture: captureVisits, capturesPositions: capturesPositions)
            return (logits(hidden), captured)
        }
    }
}

extension Inkling2Model: CBv2PositionedRecurrentLanguageModelForwardable,
    CBv2PositionedRecurrentEmbeddingForwardable
{
    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        configuration.text.cbv2RecurrentStateSpec(activationDType: activationDType)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        capabilities.supportsPagedKV = true
        capabilities.requiresNativePagedKV = true
        // Pages plus conv state at a boundary restore a prefix exactly.
        capabilities.supportsRecurrentCheckpointReuse = true
        // The DSpark drafter (Inkling2DSparkCBv2.swift) drives MTP rounds;
        // without the flag the engine never builds the round driver.
        capabilities.supportsMTP = true
        // With fixed-row prefill products (invariantPrefillBlockRows) prefill is
        // chunk-invariant (Inkling2InvarianceProbeTests): any partition of a
        // prompt, and a restore at any checkpoint boundary, leaves the bits of
        // the one-shot prefill. With MLX's own products the bits change with
        // the chunk length, so a row's state must not depend on the chunks
        // other rows leave it: fixed grid, grid-aligned checkpoints.
        let partitionDependent = invariantPrefillBlockRows == nil
        capabilities.requiresFixedPrefillChunkGrid = partitionDependent
        capabilities.alignsRecurrentCheckpointsToPrefillChunks = partitionDependent
        return capabilities
    }

    /// Rows of the vocabulary product behind a prompt's last position when
    /// chunk-invariant prefill is enabled (`invariantPrefillBlockRows`).
    static let promptHeadRows = 64

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache], recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        Inkling2RowExact.$active.withValue(Self.rowExact(tokens, nil)) {
            logits(
                cbv2Hidden(
                    tokens, inputEmbedding: nil, cache: caches, recurrentState: recurrentState,
                    positionIds: nil
                ).hidden)
        }
    }

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache], recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?
    ) -> MLXArray {
        Inkling2RowExact.$active.withValue(Self.rowExact(tokens, nil)) {
            logits(
                cbv2Hidden(
                    tokens, inputEmbedding: nil, cache: caches, recurrentState: recurrentState,
                    positionIds: positionIds
                ).hidden)
        }
    }

    public var supportsVisionSpanPrefill: Bool { false }
    public var supportsCausalVisionPrefill: Bool { true }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?
    ) -> MLXArray {
        preconditionFailure("Inkling2 embedding prefill requires request-owned recurrent state")
    }

    /// `inputEmbedding` is already normed (`scaledInputEmbeddings`); no second embed_norm.
    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        Inkling2RowExact.$active.withValue(Self.rowExact(inputs, inputEmbedding)) {
            logits(
                cbv2Hidden(
                    inputs, inputEmbedding: inputEmbedding, cache: cache,
                    recurrentState: recurrentState, positionIds: positionIds
                ).hidden)
        }
    }
}

/// Prompt chunks skip the vocabulary projection of rows nobody reads; every
/// K/V write and recurrent stage is the same as the full forward.
extension Inkling2Model: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool { false }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        if let caches = cache {
            var seen = Set<ObjectIdentifier>()
            var prefillSequences: [any CBv2SequenceKV] = []
            for item in caches {
                if let attending = item as? any CBv2AttendingLayerCache {
                    for seq in attending.rows where seen.insert(ObjectIdentifier(seq)).inserted {
                        prefillSequences.append(seq)
                    }
                }
            }
            if !prefillSequences.isEmpty {
                model.clearLayerRoutingHints(for: prefillSequences)
            }
        }
        let length = inputEmbedding?.dim(1) ?? inputs.dim(1)
        let finalLayer: Int? =
            invariantPrefillBlockRows == nil && length > Self.promptHeadRows
            ? configuration.text.hiddenLayers - 1 : nil
        let hidden = Inkling2PrefillStep.$active.withValue(true) {
            Inkling2PromptTail.$finalLayer.withValue(finalLayer) {
                cbv2Hidden(
                    inputs, inputEmbedding: inputEmbedding, cache: cache,
                    recurrentState: recurrentState, positionIds: positionIds,
                    lastRowOnly: finalLayer != nil
                ).hidden
            }
        }
        Inkling2Diagnostics.step(self, "prefill-built", length)
        let last = hidden.dim(1) - 1
        let tail =
            hidden.dim(1) == 1
            ? hidden.squeezed(axis: 1)
            : hidden[0..., last ..< last + 1, 0...].squeezed(axis: 1)
        switch requirement {
        case .evaluationOnly:
            return tail[0..., 0 ..< 1]
        case .lastPositionLogits:
            return logits(tail)
        }
    }
}

/// Decode steps, and MTP rounds whose rows each carry at most 8 tokens, commit by
/// operation count only (see `FlintDecodeCommandBuffers`); results never depend
/// on the partitioning.
extension Inkling2Model: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.decodeCommandBufferOperations.map {
            GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20)
        }
    }

    /// MTP rounds (the drafter and the verification forward) commit like decode
    /// steps. MLX's defaults commit at 40-50 MB of distinct inputs; each layer's
    /// routed-expert banks (about 650 MB, NVFP4) and BF16 attention (about 55 MB)
    /// pass that, so a round committed after almost every one of a token's 48
    /// layer applications and waited on MLX's ten command buffers in flight.
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.mtpCommandBufferOperations.map {
            GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20)
        }
    }

    /// Operations per decode command buffer: 400 (M5 Max: 400 and 1000 decode
    /// ~10 % faster than 100 at one and eight streams).
    /// `DARKBLOOM_INKLING2_DECODE_CB_OPS` overrides it; 0 keeps MLX's defaults.
    static let decodeCommandBufferOperations = commandBufferOperations(
        Inkling2Env.raw("DARKBLOOM_INKLING2_DECODE_CB_OPS"))

    static let mtpCommandBufferOperationsKey = "DARKBLOOM_INKLING2_MTP_CB_OPS"

    /// Operations per MTP-round command buffer: 400, as decode.
    /// `DARKBLOOM_INKLING2_MTP_CB_OPS` overrides it; 0 keeps MLX's defaults.
    static let mtpCommandBufferOperations = commandBufferOperations(
        Inkling2Env.raw(mtpCommandBufferOperationsKey))

    public var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.prefillCommandBufferLimits
    }

    static var prefillCommandBufferOperationsKey: String {
        Inkling2PrefillSwitches.prefillCommandBufferOperationsKey
    }
    static var prefillCommandBufferOperations: Int? {
        Inkling2PrefillSwitches.prefillCommandBufferOperations
    }
    static var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        Inkling2PrefillSwitches.prefillCommandBufferLimits
    }

    /// A whole number of operations; 0 or less is nil (MLX's defaults); unset
    /// or anything else is 400.
    static func commandBufferOperations(_ raw: String?) -> Int? {
        guard let raw, let value = Int(raw) else { return 400 }
        return value > 0 ? value : nil
    }
}

extension Inkling2Model: CBv2MTPDynamicTreeVerifying {
    public func supportsDynamicTreeVerify(rows: Int) -> Bool {
        let text = configuration.text
        let headDim = text.headDim
        let gqa = text.kvHeads > 0 ? text.attentionHeads / text.kvHeads : Int.max
        return (rows == 3 || rows == 4)
            && Inkling2SiblingVerify.enabled
            && Inkling2DecodeSwitches.paged8Active
            && PagedAttentionKernel.partitionTargetThreadgroups == 0
            && headDim % 32 == 0
            && gqa <= 8
            && text.relativeDimensions <= Inkling2PagedAttention.maximumRelativeDim
            && Inkling2PagedAttention.split8ThreadgroupBytes(headDim: headDim)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            && Inkling2PagedAttention.sequential8ThreadgroupBytes(headDim: headDim)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
    }
}
