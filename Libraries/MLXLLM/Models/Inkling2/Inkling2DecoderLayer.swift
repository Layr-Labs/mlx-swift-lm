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

    init(hidden: Int, rank: Int) {
        _query.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _key.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _value.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _mlp.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
    }

    var gates: [Inkling2MessageGate] { [query, key, value, mlp] }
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
    }

    func invalidatePreparedState() {
        attention.invalidateDecodeProjections()
        for gate in controllers?.gates ?? [] { gate.invalidateFusedGates() }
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
        _ hidden: MLXArray, blocks: [MLXArray], messages: MLXArray?,
        factoredMessages: Inkling2FactoredMessages? = nil, slot: Int,
        state: Inkling2StepState
    ) -> MLXArray {
        if Inkling2RowExact.active,
            let y = Inkling2Kernels.decoderLayer(
                self, hidden, blocks: blocks, messages: messages, slot: slot, state: state)
        {
            return y
        }
        let dtype = hidden.dtype
        var cachedMessages = messages
        func fullMessages() -> MLXArray? {
            if let m = cachedMessages { return m }
            guard let f = factoredMessages else { return nil }
            let n0 = (f.s0.asType(.float32) * f.inv0.reshaped(-1, 1)).expandedDimensions(axis: 1)
            let n1 = (f.s1.asType(.float32) * f.inv1.reshaped(-1, 1)).expandedDimensions(axis: 1)
            let m = (f.weights[0..., 0..., 0 ..< 1] * n0 + f.weights[0..., 0..., 1 ..< 2] * n1)
                .expandedDimensions(axis: 0)
            cachedMessages = m
            return m
        }
        let message: (Int) -> MLXArray? = { i in fullMessages()?[.ellipsis, i, 0...] }
        func runGateNorm(
            _ gate: Inkling2MessageGate, _ norm: Inkling2RMSNorm,
            h: MLXArray, m: MLXArray, mixed: MLXArray? = nil, precomputedG: MLXArray? = nil
        ) -> MLXArray {
            if !Inkling2RowExact.active, Inkling2StageFusion.active,
                Inkling2StageFusion.messageGateNormFuseEnabled
            {
                let hf = h.dtype == .float32 ? h : h.asType(.float32)
                let mf = m.dtype == .float32 ? m : m.asType(.float32)
                let g: MLXArray?
                if let precomputedG {
                    g = precomputedG
                } else if let mixIn = mixed
                    ?? (Inkling2GateInput.supported(hf, mf, dtype: gate.down.dtype)
                        ? Inkling2GateInput.normalized(hf, mf, dtype: gate.down.dtype) : nil)
                {
                    g = Inkling2RowExact.matmul(mixIn, transposedWeight: gate.down)
                } else {
                    g = nil
                }
                if let g,
                    let y = Inkling2StageFusion.messageGateNormCast(
                        g, wf: gate.forget, wg: gate.gain, h: hf, m: mf, norm: norm, dtype: dtype)
                {
                    return y
                }
            }
            return Inkling2StageFusion.rmsNormCast(norm, gate(h, message: m), dtype: dtype)
        }

        let queryInput: MLXArray
        let keyInput: MLXArray
        let valueInput: MLXArray
        let noControllers = controllers == nil || (messages == nil && factoredMessages == nil)
        let useFusedAttnMix = (Inkling2PrefillOpt.ctrlOpt & 1) != 0
        if isFull {
            if let attentionInput, noControllers, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixNormCast3(
                    queries: attentionInput.query, states: blocks + [hidden],
                    norms: (queryNorm!, keyNorm!, valueNorm!), dtype: dtype)
            {
                (queryInput, keyInput, valueInput) = fused
            } else if useFusedAttnMix, let attentionInput, let controllers, let factoredMessages,
                !Inkling2RowExact.active, Inkling2StageFusion.active,
                Inkling2StageFusion.messageGateNormFuseEnabled,
                let amg = Inkling2ResidualMix.attnMixGate3Factored(
                    queries: attentionInput.query, states: blocks + [hidden], sharedH: false,
                    messages: factoredMessages, dtype: controllers.query.down.dtype),
                let (g0, g1, g2) = Inkling2PrefillGEMM.matmulGate3(
                    amg.gi0, amg.gi1, amg.gi2,
                    w0: controllers.query.down, w1: controllers.key.down, w2: controllers.value.down
                )
                    ?? Optional(
                        (
                            Inkling2RowExact.matmul(
                                amg.gi0, transposedWeight: controllers.query.down),
                            Inkling2RowExact.matmul(
                                amg.gi1, transposedWeight: controllers.key.down),
                            Inkling2RowExact.matmul(
                                amg.gi2, transposedWeight: controllers.value.down)
                        )),
                let fused3 = Inkling2StageFusion.messageGateNormCast3Factored(
                    g0, g1, g2,
                    gates: (controllers.query, controllers.key, controllers.value),
                    h: amg.h, sharedH: false, messages: factoredMessages,
                    norms: (queryNorm!, keyNorm!, valueNorm!), dtype: dtype)
            {
                (queryInput, keyInput, valueInput) = fused3
            } else {
                var q = hidden
                var k = hidden
                var v = hidden
                var mixedFull: MLXArray? = nil
                if let attentionInput {
                    let mixed = attentionInput(blocks: blocks, partial: hidden)
                    mixedFull = mixed
                    (q, k, v) = (
                        mixed[.ellipsis, 0, 0...], mixed[.ellipsis, 1, 0...],
                        mixed[.ellipsis, 2, 0...]
                    )
                }
                if let controllers, let factoredMessages, !Inkling2RowExact.active,
                    let mixedFull, Inkling2StageFusion.active,
                    Inkling2StageFusion.messageGateNormFuseEnabled,
                    let gi3 = Inkling2GateInput.normalized3Factored(
                        h: mixedFull, sharedH: false, messages: factoredMessages,
                        dtype: controllers.query.down.dtype),
                    let fused3 = Inkling2StageFusion.messageGateNormCast3Factored(
                        Inkling2RowExact.matmul(gi3.0, transposedWeight: controllers.query.down),
                        Inkling2RowExact.matmul(gi3.1, transposedWeight: controllers.key.down),
                        Inkling2RowExact.matmul(gi3.2, transposedWeight: controllers.value.down),
                        gates: (controllers.query, controllers.key, controllers.value),
                        h: mixedFull, sharedH: false, messages: factoredMessages,
                        norms: (queryNorm!, keyNorm!, valueNorm!), dtype: dtype)
                {
                    (queryInput, keyInput, valueInput) = fused3
                } else if let controllers, let messages = fullMessages() {
                    let gi3: (MLXArray, MLXArray, MLXArray)? =
                        (!Inkling2RowExact.active && mixedFull != nil)
                        ? Inkling2GateInput.normalized3(
                            h: mixedFull!, sharedH: false, messages: messages,
                            dtype: controllers.query.down.dtype)
                        : nil
                    if let gi3, let mixedFull, Inkling2StageFusion.active,
                        Inkling2StageFusion.messageGateNormFuseEnabled
                    {
                        let g0 = Inkling2RowExact.matmul(
                            gi3.0, transposedWeight: controllers.query.down)
                        let g1 = Inkling2RowExact.matmul(
                            gi3.1, transposedWeight: controllers.key.down)
                        let g2 = Inkling2RowExact.matmul(
                            gi3.2, transposedWeight: controllers.value.down)
                        if let fused3 = Inkling2StageFusion.messageGateNormCast3(
                            g0, g1, g2,
                            gates: (controllers.query, controllers.key, controllers.value),
                            h: mixedFull, sharedH: false, messages: messages,
                            norms: (queryNorm!, keyNorm!, valueNorm!), dtype: dtype)
                        {
                            (queryInput, keyInput, valueInput) = fused3
                        } else {
                            queryInput = runGateNorm(
                                controllers.query, queryNorm!, h: q, m: message(0)!,
                                precomputedG: g0)
                            keyInput = runGateNorm(
                                controllers.key, keyNorm!, h: k, m: message(1)!, precomputedG: g1)
                            valueInput = runGateNorm(
                                controllers.value, valueNorm!, h: v, m: message(2)!,
                                precomputedG: g2)
                        }
                    } else if let mq = message(0), let mk = message(1), let mv = message(2) {
                        queryInput = runGateNorm(
                            controllers.query, queryNorm!, h: q, m: mq, mixed: gi3?.0)
                        keyInput = runGateNorm(
                            controllers.key, keyNorm!, h: k, m: mk, mixed: gi3?.1)
                        valueInput = runGateNorm(
                            controllers.value, valueNorm!, h: v, m: mv, mixed: gi3?.2)
                    } else {
                        queryInput = Inkling2StageFusion.rmsNormCast(queryNorm!, q, dtype: dtype)
                        keyInput = Inkling2StageFusion.rmsNormCast(keyNorm!, k, dtype: dtype)
                        valueInput = Inkling2StageFusion.rmsNormCast(valueNorm!, v, dtype: dtype)
                    }
                } else {
                    queryInput = Inkling2StageFusion.rmsNormCast(queryNorm!, q, dtype: dtype)
                    keyInput = Inkling2StageFusion.rmsNormCast(keyNorm!, k, dtype: dtype)
                    valueInput = Inkling2StageFusion.rmsNormCast(valueNorm!, v, dtype: dtype)
                }
            }
        } else if let attentionInput, noControllers, !Inkling2RowExact.active,
            let fused = Inkling2ResidualMix.mixNormCast1(
                queries: attentionInput.query, states: blocks + [hidden],
                norm: inputNorm!, dtype: dtype)
        {
            queryInput = fused
            keyInput = fused
            valueInput = fused
        } else if useFusedAttnMix, Inkling2PrefillGEMM.gate3SharedEnabled,
            let attentionInput, let controllers, let factoredMessages,
            !Inkling2RowExact.active, Inkling2StageFusion.active,
            Inkling2StageFusion.messageGateNormFuseEnabled,
            let amg = Inkling2ResidualMix.attnMixGate3SharedFactored(
                queries: attentionInput.query, states: blocks + [hidden],
                messages: factoredMessages, dtype: controllers.query.down.dtype),
            let (g0, g1, g2) = Inkling2PrefillGEMM.matmulGate3Shared(
                rh: amg.rh, m0: amg.m0, m1: amg.m1, m2: amg.m2,
                w0: controllers.query.down, w1: controllers.key.down, w2: controllers.value.down),
            let fused3 = Inkling2StageFusion.messageGateNormCast3Factored(
                g0, g1, g2,
                gates: (controllers.query, controllers.key, controllers.value),
                h: amg.h, sharedH: true, messages: factoredMessages,
                norms: (inputNorm!, inputNorm!, inputNorm!), dtype: dtype)
        {
            (queryInput, keyInput, valueInput) = fused3
        } else if useFusedAttnMix, let attentionInput, let controllers, let factoredMessages,
            !Inkling2RowExact.active, Inkling2StageFusion.active,
            Inkling2StageFusion.messageGateNormFuseEnabled,
            let amg = Inkling2ResidualMix.attnMixGate3Factored(
                queries: attentionInput.query, states: blocks + [hidden], sharedH: true,
                messages: factoredMessages, dtype: controllers.query.down.dtype),
            let (g0, g1, g2) = Inkling2PrefillGEMM.matmulGate3(
                amg.gi0, amg.gi1, amg.gi2,
                w0: controllers.query.down, w1: controllers.key.down, w2: controllers.value.down)
                ?? Optional(
                    (
                        Inkling2RowExact.matmul(amg.gi0, transposedWeight: controllers.query.down),
                        Inkling2RowExact.matmul(amg.gi1, transposedWeight: controllers.key.down),
                        Inkling2RowExact.matmul(amg.gi2, transposedWeight: controllers.value.down)
                    )),
            let fused3 = Inkling2StageFusion.messageGateNormCast3Factored(
                g0, g1, g2,
                gates: (controllers.query, controllers.key, controllers.value),
                h: amg.h, sharedH: true, messages: factoredMessages,
                norms: (inputNorm!, inputNorm!, inputNorm!), dtype: dtype)
        {
            (queryInput, keyInput, valueInput) = fused3
        } else {
            let x =
                attentionInput.map { $0(blocks: blocks, partial: hidden)[.ellipsis, 0, 0...] }
                ?? hidden
            let norm = inputNorm!
            if let controllers, let factoredMessages, !Inkling2RowExact.active,
                x.dtype == .float32, Inkling2StageFusion.active,
                Inkling2StageFusion.messageGateNormFuseEnabled,
                let gi3 = Inkling2GateInput.normalized3Factored(
                    h: x, sharedH: true, messages: factoredMessages,
                    dtype: controllers.query.down.dtype),
                let fused3 = Inkling2StageFusion.messageGateNormCast3Factored(
                    Inkling2RowExact.matmul(gi3.0, transposedWeight: controllers.query.down),
                    Inkling2RowExact.matmul(gi3.1, transposedWeight: controllers.key.down),
                    Inkling2RowExact.matmul(gi3.2, transposedWeight: controllers.value.down),
                    gates: (controllers.query, controllers.key, controllers.value),
                    h: x, sharedH: true, messages: factoredMessages,
                    norms: (norm, norm, norm), dtype: dtype)
            {
                (queryInput, keyInput, valueInput) = fused3
            } else if let controllers, let messages = fullMessages() {
                let gi3: (MLXArray, MLXArray, MLXArray)? =
                    (!Inkling2RowExact.active && x.dtype == .float32)
                    ? Inkling2GateInput.normalized3(
                        h: x, sharedH: true, messages: messages,
                        dtype: controllers.query.down.dtype)
                    : nil
                if let gi3, Inkling2StageFusion.active,
                    Inkling2StageFusion.messageGateNormFuseEnabled
                {
                    let g0 = Inkling2RowExact.matmul(
                        gi3.0, transposedWeight: controllers.query.down)
                    let g1 = Inkling2RowExact.matmul(gi3.1, transposedWeight: controllers.key.down)
                    let g2 = Inkling2RowExact.matmul(
                        gi3.2, transposedWeight: controllers.value.down)
                    if let fused3 = Inkling2StageFusion.messageGateNormCast3(
                        g0, g1, g2,
                        gates: (controllers.query, controllers.key, controllers.value),
                        h: x, sharedH: true, messages: messages,
                        norms: (norm, norm, norm), dtype: dtype)
                    {
                        (queryInput, keyInput, valueInput) = fused3
                    } else {
                        queryInput = runGateNorm(
                            controllers.query, norm, h: x, m: message(0)!, precomputedG: g0)
                        keyInput = runGateNorm(
                            controllers.key, norm, h: x, m: message(1)!, precomputedG: g1)
                        valueInput = runGateNorm(
                            controllers.value, norm, h: x, m: message(2)!, precomputedG: g2)
                    }
                } else if let mq = message(0), let mk = message(1), let mv = message(2) {
                    queryInput = runGateNorm(controllers.query, norm, h: x, m: mq, mixed: gi3?.0)
                    keyInput = runGateNorm(controllers.key, norm, h: x, m: mk, mixed: gi3?.1)
                    valueInput = runGateNorm(controllers.value, norm, h: x, m: mv, mixed: gi3?.2)
                } else {
                    queryInput = Inkling2StageFusion.rmsNormCast(norm, x, dtype: dtype)
                    keyInput = queryInput
                    valueInput = queryInput
                }
            } else {
                queryInput = Inkling2StageFusion.rmsNormCast(norm, x, dtype: dtype)
                keyInput = queryInput
                valueInput = queryInput
            }
        }

        Inkling2Diagnostics.section?("inputs", [queryInput, keyInput, valueInput])
        func routedStage(
            _ residual: MLXArray, _ mlpBlocks: [MLXArray], _ state: Inkling2StepState,
            preNormed: MLXArray? = nil, preGate: (mlpIn: MLXArray, gi: MLXArray)? = nil,
            residualParts: (conv: MLXArray, hidden: MLXArray?)? = nil
        ) -> (output: MLXArray, mlpState: MLXArray) {
            let mlpNormed: MLXArray
            if let preNormed {
                mlpNormed = preNormed
            } else if noControllers, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixNormCast1(
                    queries: mlpInput.query, states: mlpBlocks + [residual],
                    norm: mlpNorm, dtype: dtype)
            {
                mlpNormed = fused
            } else {
                let mlpIn =
                    preGate?.mlpIn
                    ?? mlpInput(blocks: mlpBlocks, partial: residual)[.ellipsis, 0, 0...]
                if let controllers, let factoredMessages, !Inkling2RowExact.active,
                    Inkling2StageFusion.active, Inkling2StageFusion.messageGateNormFuseEnabled,
                    let gi = preGate?.gi
                        ?? Inkling2GateInput.normalizedFactored(
                            h: mlpIn, messages: factoredMessages, qIndex: 3,
                            dtype: controllers.mlp.down.dtype),
                    let fused = Inkling2StageFusion.messageGateNormCastFactored(
                        Inkling2PrefillGEMM.matmulGate1(gi, transposedWeight: controllers.mlp.down)
                            ?? Inkling2RowExact.matmul(gi, transposedWeight: controllers.mlp.down),
                        wf: controllers.mlp.forget, wg: controllers.mlp.gain, h: mlpIn,
                        messages: factoredMessages, qIndex: 3, norm: mlpNorm, dtype: dtype)
                {
                    mlpNormed = fused
                } else if let controllers, let mm = message(3) {
                    mlpNormed = runGateNorm(controllers.mlp, mlpNorm, h: mlpIn, m: mm)
                } else {
                    mlpNormed = Inkling2StageFusion.rmsNormCast(mlpNorm, mlpIn, dtype: dtype)
                }
            }
            Inkling2Diagnostics.section?("post-attention", [mlpNormed, residual])
            let output: MLXArray
            let mlpState: MLXArray
            if !Inkling2RowExact.active,
                let fused = Inkling2MoEPrefill.sparseMoEWithPostMLP(
                    mlp, mlpNormed, postMLPConvolution, residual: residual,
                    residualParts: residualParts, dtype: dtype, slot: slot, state: state)
            {
                (output, mlpState) = (fused.output, fused.next)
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
            return (output, mlpState)
        }

        let length = hidden.dim(1)
        let promptTailRows: Int? =
            (messages == nil && factoredMessages == nil && controllers == nil && hidden.ndim == 3
                && !((state as? Inkling2EngineStepState)?.capturesPositions ?? false))
            ? Inkling2PromptTail.rows(
                layer: index, length: length, kernel: postMLPConvolution.kernel,
                grouped: Inkling2PromptTail.groupedExperts(
                    mlp, rows: postMLPConvolution.kernel, hidden: hidden.dim(2), dtype: dtype))
            : nil
        let attended = attention(
            query: queryInput, key: keyInput, value: valueInput, slot: slot, state: state)
        Inkling2Diagnostics.section?("attention", [attended])
        var residual: MLXArray
        var mlpBlocks = blocks
        var residualParts: (conv: MLXArray, hidden: MLXArray?)? = nil
        var precomputedMlpNormed: MLXArray? = nil
        var precomputedMlpGate: (mlpIn: MLXArray, gi: MLXArray)? = nil
        if isBlockBoundary { mlpBlocks.append(hidden) }
        if Inkling2PrefillOpt.fusePostAttnMlp, !Inkling2RowExact.active, promptTailRows == nil,
            noControllers,
            let fused = Inkling2ResidualMix.postAttnConvMixNorm1(
                postAttentionConvolution, attended: attended, hidden: hidden,
                isBlockBoundary: isBlockBoundary, mlpBlocks: mlpBlocks, queries: mlpInput.query,
                norm: mlpNorm, dtype: dtype, slot: slot, state: state)
        {
            residual = fused.residual
            residualParts = fused.parts
            precomputedMlpNormed = fused.mlpNormed
        } else if Inkling2PrefillOpt.fusePostAttnMlp, !Inkling2RowExact.active,
            promptTailRows == nil, let controllers, let factoredMessages,
            Inkling2StageFusion.active, Inkling2StageFusion.messageGateNormFuseEnabled,
            let fused = Inkling2ResidualMix.postAttnConvMixGate1Factored(
                postAttentionConvolution, attended: attended, hidden: hidden,
                isBlockBoundary: isBlockBoundary, mlpBlocks: mlpBlocks, queries: mlpInput.query,
                messages: factoredMessages, dtype: controllers.mlp.down.dtype, slot: slot,
                state: state)
        {
            residual = fused.residual
            residualParts = fused.parts
            precomputedMlpGate = (fused.mlpIn, fused.gi)
        } else if let fused = Inkling2StageFusion.convolution(
            postAttentionConvolution, attended, tail: isBlockBoundary ? .widened : .added(hidden),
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

        if let tail = promptTailRows {
            let start = length - tail
            let (tailOutput, mlpState) = routedStage(
                residual[0..., start..., 0...], mlpBlocks.map { $0[0..., start..., 0...] },
                Inkling2PromptTailState(positions: state.positions))
            state.setConvState(slot: slot, .postMLP, mlpState, input: tailOutput)
            return Inkling2PromptTail.dropPrefix
                ? tailOutput
                : concatenated([hidden[0..., ..<start, 0...], tailOutput], axis: 1)
        }
        return routedStage(
            residual, mlpBlocks, state,
            preNormed: precomputedMlpNormed, preGate: precomputedMlpGate,
            residualParts: residualParts
        ).output
    }
}

/// Last-visit prompt-tail pruning when callers read only the final row.
enum Inkling2PromptTail {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_TAIL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let rowsOverride: Int? =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_TAIL_ROWS"].flatMap(Int.init)
    @TaskLocal static var finalLayer: Int? = nil
    @TaskLocal static var dropPrefix = false

    static func groupedExperts(
        _ mlp: Inkling2SparseMoE, rows: Int, hidden: Int, dtype: DType
    ) -> Bool {
        guard let gateUp = Inkling2MoEPrefill.Bank(mlp.experts.gateUp),
            let down = Inkling2MoEPrefill.Bank(mlp.experts.down)
        else { return false }
        return Inkling2MoEPrefill.selectTile(
            rows: rows, hidden: hidden, dtype: dtype, topK: mlp.router.topK,
            gateUp: gateUp, down: down) != nil
    }

    static func rows(layer: Int, length: Int, kernel: Int, grouped: Bool) -> Int? {
        guard enabled, !Inkling2RowExact.active, layer == finalLayer, kernel >= 2,
            Inkling2Diagnostics.section == nil, Inkling2Diagnostics.routerIndices == nil,
            Inkling2Diagnostics.routerSelection == nil
        else { return nil }
        let rows = max(
            kernel,
            rowsOverride ?? (grouped ? kernel : Inkling2DecoderLayer.prefillExpertMinimumTokens))
        return length >= 2 * rows ? rows : nil
    }
}

final class Inkling2PromptTailState: Inkling2StepState {
    let positions: MLXArray
    init(positions: MLXArray) { self.positions = positions }
    func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? { nil }
    func setConvState(slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray) {}
    func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        preconditionFailure("Inkling2PromptTailState does not attend")
    }
}
