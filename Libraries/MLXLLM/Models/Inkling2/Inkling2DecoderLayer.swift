// Inkling 2 decoder layer: block attention residual inputs, attention, the
// post-attention and post-MLP short convolutions and the routed MLP; loop
// layers also take messages from the previous pass. Reference: transformers
// PR 51050 `Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer` (Apache-2.0).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Message gates of a loop layer (`controllers.{attn,k,v,mlp}`).
final class Inkling2Controllers: Module {
    @ModuleInfo(key: "attn") var query: Inkling2MessageGate
    @ModuleInfo(key: "k") var key: Inkling2MessageGate
    @ModuleInfo(key: "v") var value: Inkling2MessageGate
    @ModuleInfo(key: "mlp") var mlp: Inkling2MessageGate

    /// Stacked `[3, ...]` BF16 copies of `(query, key, value)` gate weights for
    /// batched NAX prefill execution.
    struct NAXStacked {
        let down: MLXArray
        let forget: MLXArray
        let gain: MLXArray
    }

    private final class NAXCache: @unchecked Sendable {
        let lock = NSLock()
        var checked = false
        var stacked: NAXStacked?
        var sources: [MLXArray] = []
    }
    private let _naxCache = NAXCache()

    init(hidden: Int, rank: Int) {
        _query.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _key.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _value.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _mlp.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
    }

    var gates: [Inkling2MessageGate] { [query, key, value, mlp] }

    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateNAXGates()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    func prepareNAXGates() {
        for gate in gates { gate.prepareNAXGates() }
        _ = naxStackedWeights()
    }

    func invalidateNAXGates() {
        _naxCache.lock.withLock {
            _naxCache.checked = false
            _naxCache.stacked = nil
            _naxCache.sources = []
        }
        for gate in gates { gate.invalidateNAXGates() }
    }

    func naxStackedWeights() -> NAXStacked? {
        let currentSources = [
            query.down, query.forget, query.gain,
            key.down, key.forget, key.gain,
            value.down, value.forget, value.gain,
        ]
        if let hit = _naxCache.lock.withLock({ () -> NAXStacked?? in
            guard _naxCache.checked, _naxCache.sources.count == currentSources.count,
                zip(_naxCache.sources, currentSources).allSatisfy({ $0 === $1 })
            else { return nil }
            return .some(_naxCache.stacked)
        }) {
            return hit
        }
        let resolved: NAXStacked?
        if let qw = query.naxWeights(), let kw = key.naxWeights(), let vw = value.naxWeights(),
            qw.down.shape == kw.down.shape, qw.down.shape == vw.down.shape,
            qw.forget.shape == kw.forget.shape, qw.forget.shape == vw.forget.shape,
            qw.gain.shape == kw.gain.shape, qw.gain.shape == vw.gain.shape
        {
            let down = MLX.stacked([qw.down, kw.down, vw.down], axis: 0)
            let forget = MLX.stacked([qw.forget, kw.forget, vw.forget], axis: 0)
            let gain = MLX.stacked([qw.gain, kw.gain, vw.gain], axis: 0)
            eval(down, forget, gain)
            resolved = NAXStacked(down: down, forget: forget, gain: gain)
        } else {
            resolved = nil
        }
        _naxCache.lock.withLock {
            _naxCache.checked = true
            _naxCache.stacked = resolved
            _naxCache.sources = currentSources
        }
        return resolved
    }

    /// Batched `J = 3` attention message gates (`inputs.count` is `1` when
    /// shared or `3` when separate). Returns `(q, k, v)` in FP32, or `nil`.
    func applyAttentionGates(inputs: [MLXArray], messages: [MLXArray]) -> (
        MLXArray, MLXArray, MLXArray
    )? {
        guard Inkling2GateNAX.active, inputs.count == 1 || inputs.count == 3,
            messages.count == 3, let stacked = naxStackedWeights()
        else { return nil }
        let outShape = messages[0].shape
        guard outShape.count >= 1,
            inputs.allSatisfy({ $0.shape == outShape }),
            messages.allSatisfy({ $0.shape == outShape })
        else { return nil }
        let d = outShape.last!
        let s = messages[0].size / max(d, 1)
        guard s > 0, d > 0 else { return nil }
        let h =
            inputs.count == 1
            ? inputs[0].reshaped(1, s, d)
            : MLX.stacked(inputs, axis: 0).reshaped(3, s, d)
        let m = MLX.stacked(messages, axis: 0).reshaped(3, s, d)
        guard
            let y = Inkling2GateNAX.apply(
                h: h, m: m, down: stacked.down, forget: stacked.forget, gain: stacked.gain)
        else { return nil }
        return (y[0].reshaped(outShape), y[1].reshaped(outShape), y[2].reshaped(outShape))
    }

    /// Batched `J = 3` shared-input attention message gates (`AJ = 1`).
    /// Returns `[3, S, D]` FP32, or `nil`.
    func applySharedAttentionGatesRaw(_ x: MLXArray, messages: [MLXArray]) -> MLXArray? {
        guard Inkling2GateNAX.active, messages.count == 3, let stacked = naxStackedWeights()
        else { return nil }
        let outShape = x.shape
        guard outShape.count >= 1, messages.allSatisfy({ $0.shape == outShape }) else {
            return nil
        }
        let d = outShape.last!
        let s = x.size / max(d, 1)
        guard s > 0, d > 0 else { return nil }
        return Inkling2GateNAX.apply(
            h: x.reshaped(1, s, d),
            m: MLX.stacked(messages, axis: 0).reshaped(3, s, d),
            down: stacked.down, forget: stacked.forget, gain: stacked.gain)
    }
}

final class Inkling2DecoderLayer: Module {
    let index: Int
    let isFull: Bool
    let isBlockBoundary: Bool

    @ModuleInfo(key: "attention_input") var attentionInput: Inkling2BlockAttentionResidual?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2BlockAttentionResidual
    @ModuleInfo(key: "attn") var attention: Inkling2Attention
    @ModuleInfo(key: "mlp") var mlp: Inkling2SparseMoE
    /// Sliding layers normalize one attention input; full layers normalize q, k and v separately.
    @ModuleInfo(key: "attn_norm") var inputNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "q_input_norm") var queryNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "k_input_norm") var keyNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "v_input_norm") var valueNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "mlp_norm") var mlpNorm: Inkling2RMSNorm
    @ModuleInfo(key: "attn_sconv") var postAttentionConvolution: Inkling2ShortConvolution
    @ModuleInfo(key: "mlp_sconv") var postMLPConvolution: Inkling2ShortConvolution
    @ModuleInfo(key: "controllers") var controllers: Inkling2Controllers?

    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidatePreparedState()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    /// `LanguageModel.prepare()` for this layer: concatenated attention
    /// projections and message gates.
    func prepareForInference() {
        attention.prepareDecodeProjections()
        for gate in controllers?.gates ?? [] { gate.prepareFusedGates() }
        controllers?.prepareNAXGates()
    }

    func invalidatePreparedState() {
        attention.invalidateDecodeProjections()
        for gate in controllers?.gates ?? [] { gate.invalidateFusedGates() }
        controllers?.invalidateNAXGates()
    }

    /// Prefill chunks of fewer than 64 tokens take MLX's per-row expert
    /// kernels, longer ones the sorted tiled route, so a token's expert output
    /// would depend on its chunk's length. Zero tokens pad short prefill
    /// chunks to 64 rows: every chunk then takes the sorted route, where a
    /// token's result does not depend on the tokens beside it
    /// (Inkling2InvarianceProbeTests). Row-exact steps are unchanged.
    static let prefillExpertMinimumTokens = 64

    static func invariantPrefillExperts(_ mlp: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray {
        let tokens = x.size / x.dim(-1)
        guard !Inkling2RowExact.active, Inkling2RowExact.invariantPrefill,
            tokens < prefillExpertMinimumTokens
        else { return mlp(x) }
        // The grouped prefill kernel is invariant for every chunk length: no padding
        // where it takes the call (not for banks or shapes it does not cover).
        if let y = Inkling2MoEPrefill.sparseMoE(mlp, x) { return y }
        let flat = x.reshaped(tokens, x.dim(-1))
        let padded = concatenated(
            [
                flat,
                MLXArray.zeros(
                    [prefillExpertMinimumTokens - tokens, x.dim(-1)], dtype: x.dtype),
            ], axis: 0)
        let out = mlp(padded.expandedDimensions(axis: 0))
        return out[0, 0 ..< tokens].reshaped(x.shape)
    }

    init(_ c: Inkling2TextConfiguration, index: Int, expertFormat: Inkling2ExpertFormat) {
        self.index = index
        isFull = !c.isSliding(layer: index)
        isBlockBoundary = c.isBlockBoundary(index)
        let hidden = c.hiddenSize
        _attentionInput.wrappedValue =
            index > 0
            ? Inkling2BlockAttentionResidual(hidden: hidden, queries: isFull ? 3 : 1) : nil
        _mlpInput.wrappedValue = Inkling2BlockAttentionResidual(hidden: hidden, queries: 1)
        _attention.wrappedValue = Inkling2Attention(c, layer: index)
        _mlp.wrappedValue = Inkling2SparseMoE(c, format: expertFormat)
        if isFull {
            _queryNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
            _keyNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
            _valueNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        } else {
            _inputNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        }
        _mlpNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        _postAttentionConvolution.wrappedValue = Inkling2ShortConvolution(
            channels: hidden, kernel: c.convKernelSize)
        _postMLPConvolution.wrappedValue = Inkling2ShortConvolution(
            channels: hidden, kernel: c.convKernelSize)
        _controllers.wrappedValue =
            c.isLoopLayer(index) ? Inkling2Controllers(hidden: hidden, rank: c.loop.gateRank) : nil
    }

    /// `hidden`: the partial block state entering this layer (model dtype).
    /// `blocks`: completed block states. `messages`: `[B, L, 4, hidden]` FP32
    /// (q, k, v, mlp) in loop passes after the first. Returns the next partial
    /// state in the model dtype.
    func callAsFunction(
        _ hidden: MLXArray, blocks: [MLXArray], messages: MLXArray?, slot: Int,
        state: Inkling2StepState
    ) -> MLXArray {
        if Inkling2RowExact.active,
            let y = Inkling2Kernels.decoderLayer(
                self, hidden, blocks: blocks, messages: messages, slot: slot, state: state)
        {
            return y
        }
        let dtype = hidden.dtype
        let message: (Int) -> MLXArray? = { i in messages?[.ellipsis, i, 0...] }

        let queryInput: MLXArray
        let keyInput: MLXArray
        let valueInput: MLXArray
        if isFull {
            var q = hidden
            var k = hidden
            var v = hidden
            if let attentionInput {
                let mixed = attentionInput(blocks: blocks, partial: hidden)
                (q, k, v) = (
                    mixed[.ellipsis, 0, 0...], mixed[.ellipsis, 1, 0...], mixed[.ellipsis, 2, 0...]
                )
            }
            if let controllers, let mq = message(0), let mk = message(1), let mv = message(2) {
                if let gated = controllers.applyAttentionGates(
                    inputs: attentionInput != nil ? [q, k, v] : [hidden], messages: [mq, mk, mv])
                {
                    (q, k, v) = gated
                } else {
                    q = controllers.query(q, message: mq)
                    k = controllers.key(k, message: mk)
                    v = controllers.value(v, message: mv)
                }
            }
            queryInput = queryNorm!(q).asType(dtype)
            keyInput = keyNorm!(k).asType(dtype)
            valueInput = valueNorm!(v).asType(dtype)
        } else {
            let x =
                attentionInput.map { $0(blocks: blocks, partial: hidden)[.ellipsis, 0, 0...] }
                ?? hidden
            let norm = inputNorm!
            if let controllers, let mq = message(0), let mk = message(1), let mv = message(2) {
                if let gated = controllers.applySharedAttentionGatesRaw(x, messages: [mq, mk, mv]) {
                    let normed = norm(gated).asType(dtype)
                    queryInput = normed[0].reshaped(x.shape)
                    keyInput = normed[1].reshaped(x.shape)
                    valueInput = normed[2].reshaped(x.shape)
                } else {
                    queryInput = norm(controllers.query(x, message: mq)).asType(dtype)
                    keyInput = norm(controllers.key(x, message: mk)).asType(dtype)
                    valueInput = norm(controllers.value(x, message: mv)).asType(dtype)
                }
            } else {
                queryInput = norm(x).asType(dtype)
                keyInput = queryInput
                valueInput = queryInput
            }
        }

        Inkling2Diagnostics.section?("inputs", [queryInput, keyInput, valueInput])
        let attended = attention(
            query: queryInput, key: keyInput, value: valueInput, slot: slot, state: state)
        Inkling2Diagnostics.section?("attention", [attended])
        var residual: MLXArray
        var mlpBlocks = blocks
        if isBlockBoundary { mlpBlocks.append(hidden) }
        var mlpIn: MLXArray
        if !Inkling2RowExact.active, Inkling2Diagnostics.section == nil,
            !state.capturesConvPositions,
            let fusedMix = Inkling2ResidualMix.convolveAndMix(
                postAttentionConvolution, attended, hidden: hidden,
                isBlockBoundary: isBlockBoundary, blocks: mlpBlocks,
                query: mlpInput.query, slot: slot, kind: .postAttention, state: state)
        {
            residual = fusedMix.residual
            mlpIn = fusedMix.mlpIn
        } else {
            // Inkling2StageFusion: the convolution and the residual add in one kernel, same bits.
            if let fused = Inkling2StageFusion.convolution(
                postAttentionConvolution, attended,
                tail: isBlockBoundary ? .widened : .added(hidden),
                slot: slot, kind: .postAttention, state: state)
            {
                residual = fused.output
            } else {
                let (convolved, attentionState) = postAttentionConvolution(
                    attended, state: state.convState(slot: slot, .postAttention))
                state.setConvState(slot: slot, .postAttention, attentionState, input: attended)
                residual = convolved.asType(.float32)
                if !isBlockBoundary {
                    residual = hidden.asType(.float32) + residual
                }
            }
            mlpIn = mlpInput(blocks: mlpBlocks, partial: residual)[.ellipsis, 0, 0...]
        }
        if let controllers, let mm = message(3) {
            mlpIn = controllers.mlp(mlpIn, message: mm)
        }
        let mlpNormed = mlpNorm(mlpIn).asType(dtype)
        Inkling2Diagnostics.section?("post-attention", [mlpNormed, residual])
        let output: MLXArray
        let mlpState: MLXArray
        if !Inkling2RowExact.active, Inkling2Diagnostics.section == nil,
            !state.capturesConvPositions,
            let fused = Inkling2MoEPrefill.sparseMoEAndPostConv(
                mlp, mlpNormed, convolution: postMLPConvolution, residual: residual,
                outputType: dtype, slot: slot, kind: .postMLP, state: state)
        {
            (output, mlpState) = fused
        } else {
            let routed = Self.invariantPrefillExperts(mlp, mlpNormed)
            Inkling2Diagnostics.section?("experts", [routed])
            if let fused = Inkling2StageFusion.convolution(
                postMLPConvolution, routed, tail: .residual(residual, dtype), slot: slot,
                kind: .postMLP, state: state)
            {
                (output, mlpState) = (fused.output, fused.next)
            } else {
                let mixed: MLXArray
                (mixed, mlpState) = postMLPConvolution(
                    routed, state: state.convState(slot: slot, .postMLP))
                state.setConvState(slot: slot, .postMLP, mlpState, input: routed)
                output = (residual + mixed.asType(.float32)).asType(dtype)
            }
        }
        Inkling2Diagnostics.section?("post-mlp", [output, mlpState])
        return output
    }
}
