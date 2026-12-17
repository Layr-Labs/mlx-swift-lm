// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Layer structure

extension MuseGlimmerTextModelConfiguration {
    /// One owning layer per decoder layer: no KV sharing, no sinks.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        (0 ..< hiddenLayers).map {
            CBv2LayerKind(
                attention: isSliding($0) ? .slidingWindow(slidingWindow) : .full,
                headDim: headDimensions, kvHeads: kvHeads, queryHeads: attentionHeads)
        }
    }
}

extension MuseGlimmerTextModel {
    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.cbv2LayerKinds }

    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try cbv2LayerKinds.enumerated().map { try makeLayerCache($0.offset, $0.element) }
    }
}

// MARK: - Capabilities

extension MuseGlimmerTextModel: CBv2ModelCapabilityProviding {
    /// Attention K/V lives only in segmented paged storage with the observed
    /// layer dtypes; a contiguous backend is refused at engine build. Packed
    /// prefill stays off until row independence of the ModelOpt products over
    /// rectangular prompt cohorts is proven. Prompts are cut on the
    /// `prefillChunkAlignment` grid.
    public var cbv2Capabilities: CBv2ModelCapabilities {
        CBv2ModelCapabilities(
            supportsPrefixReuse: true, supportsPagedKV: true, requiresNativePagedKV: true,
            supportsCompiledDecode: false, supportsPackedPrefill: false, supportsMTP: true,
            requiresPagedKV: true, prefillChunkAlignment: prefillChunkAlignment)
    }
}

// MARK: - Speculative round command buffers

/// DFlash rounds of decode and verification rows (at most
/// `EngineLoopV2.speculativeCommandBufferRowTokens` tokens per row) take the
/// plain-decode limits too. Under MLX's defaults every NVFP4/FP8 projection's
/// weight read crosses the input bound, so the drafter's early submission
/// alone opens more than MLX's ten in-flight command buffers and its
/// `asyncEval` waits for the GPU before the verify graph can be built; the
/// verify forward then commits after nearly every projection. A round's
/// temporaries are small (depth + 1 rows; one 16-row block), while prompt
/// prefill chunks keep MLX's default command-buffer limits (`nil`) so large
/// intermediate prefill activations flush normally. Results do not depend on
/// the partitioning.
extension MuseGlimmerCBv2Adapter {
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        MuseGlimmerDecodeCommandBuffers.limits
    }
}

// MARK: - Prompt output

/// A prompt chunk runs the whole trunk and writes every layer's K/V; only the
/// vocabulary projection of rows nothing reads is left out. It keeps MLX's
/// arithmetic with exact windows on too.
extension MuseGlimmerTextModel: CBv2LanguageModelPrefillForwardable {
    public func cbv2Prefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        numerics.prompt {
            let hidden = model(inputEmbedding ?? model.inputEmbeddings(inputs), cache: cache)
            switch requirement {
            case .evaluationOnly: return hidden[0..., -1, 0 ..< 1]
            case .lastPositionLogits: return outputLogits(hidden[0..., -1, 0...])
            }
        }
    }
    // Packed prefill keeps the protocol's fail-closed default.
}

// MARK: - Teacher-forced readout

/// A multi-row teacher-forced forward is read at its last position only. Every
/// row runs each layer's attention and writes its K/V under uniform prompt
/// arithmetic (matching `cbv2Prefill` across all layers); the last layer's
/// gate and output projections, feed-forward half, final norm and readout run
/// on the last row only.
extension MuseGlimmerTextModel: CBv2LastPositionLogitsForwardable {
    public func cbv2LastPositionLogits(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        guard let cache, cache.first is any CBv2AttendingLayerCache else {
            return numerics.prompt {
                let hidden = model(model.inputEmbeddings(inputs), cache: cache)
                return outputLogits(hidden[0..., (hidden.dim(1) - 1)..., 0...])
            }
        }
        // Each finished trunk layer is submitted while the host builds the next,
        // under the decode command-buffer limits. Values do not depend on either.
        return GPU.withCommandBufferLimits(MuseGlimmerDecodeCommandBuffers.limits) {
            numerics.prompt {
                submittedLastPositionLogits(inputs, cache: cache)
            }
        }
    }

    private func submittedLastPositionLogits(_ inputs: MLXArray, cache: [KVCache]) -> MLXArray {
        var h = model.inputEmbeddings(inputs)
        let last = model.layers.count - 1
        var shared: (positions: [Int], offsets: MLXArray)?
        for (index, layer) in model.layers.enumerated() {
            var ropeOffsets: MLXArray?
            if layer.selfAttention.rope != nil,
                let attending = cache[index] as? any CBv2AttendingLayerCache
            {
                let positions = attending.rows.map(\.absoluteOffset)
                if let shared, shared.positions == positions {
                    ropeOffsets = shared.offsets
                } else {
                    let offsets = attending.positionOffsets
                    shared = (positions, offsets)
                    ropeOffsets = offsets
                }
            }
            guard index == last else {
                h = layer(h, mask: .none, cache: cache[index], ropeOffsets: ropeOffsets)
                asyncEval([h])
                continue
            }
            let x = layer.inputLayerNorm(h)
            let attended: MLXArray
            if let attending = cache[index] as? any CBv2AttendingLayerCache {
                let attention = lastPositionAttention(
                    layer.selfAttention, x, cache: attending, ropeOffsets: ropeOffsets)
                attended = layer.postAttentionLayerNorm.addedTo(
                    h[0..., (h.dim(1) - 1)..., 0...], attention)
            } else {
                attended = layer.postAttentionLayerNorm.addedTo(
                    h,
                    layer.selfAttention(
                        x, mask: .none, cache: cache[index], ropeOffsets: ropeOffsets))
            }
            let row = attended[0..., (attended.dim(1) - 1)..., 0...]
            h = layer.postFeedforwardLayerNorm.addedTo(
                row, layer.mlp(layer.preFeedforwardLayerNorm(row)))
        }
        return outputLogits(model.norm(h))
    }

    private func lastPositionAttention(
        _ a: MuseGlimmerTextAttention, _ x: MLXArray,
        cache: any CBv2AttendingLayerCache, ropeOffsets: MLXArray?
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        var queries = numerics.project(a.queryProj, x)
            .reshaped(batch, length, a.heads, a.headDimensions)
        var keys = numerics.project(a.keyProj, x)
            .reshaped(batch, length, a.kvHeads, a.headDimensions)
        let values = numerics.project(a.valueProj, x)
            .reshaped(batch, length, a.kvHeads, a.headDimensions).transposed(0, 2, 1, 3)
        queries = a.qkNorm(queries)
        queries = (queries.asType(.float32) * a.qkScaleFactor)
            .asType(queries.dtype).transposed(0, 2, 1, 3)
        keys = a.qkNorm(keys).transposed(0, 2, 1, 3)
        if let rope = a.rope {
            let offsets = ropeOffsets ?? (cache.positionOffsets + 0)
            queries = rope(queries, offset: offsets)
            keys = rope(keys, offset: offsets)
        }
        let output = cache.updateAndAttend(
            queries: queries, keys: keys, values: values, scale: a.scale, sinks: nil)
        let row = output[0..., 0..., (length - 1)..., 0...].transposed(0, 2, 1, 3)
        let gate = numerics.project(a.gateProj, x[0..., (length - 1)..., 0...])
            .reshaped(batch, 1, a.heads, a.headDimensions)
        let gated = MuseGlimmerFusion.sigmoidGate([row, gate])[0].reshaped(batch, 1, -1)
        return numerics.project(a.outputProj, gated)
    }
}

// MARK: - Complete prefix checkpoints

// All persistent target state is attention K/V, every layer is causal, and no
// layer borrows another's storage.
extension MuseGlimmerTextModel: CBv2HistoricalAttentionCheckpointProviding {
    public var cbv2SupportsHistoricalAttentionCheckpoint: Bool { true }
}

extension MuseGlimmerTextModel: CBv2CompleteCheckpointKVTypeProviding {
    /// The dtype each layer stores K and V in. Both keep the activation
    /// dtype: the K/V projections return it, and the parameterless norms and
    /// RoPE do not change it. Pass this as the paged pool's `layerDTypes`.
    public var kvStorageDTypes: [DType] {
        Array(repeating: activationDType, count: configuration.hiddenLayers)
    }

    public var cbv2CompleteCheckpointKVDTypes: [DType]? { kvStorageDTypes }
}

// MARK: - Parameter residency

/// The target's parameters, keyed by the target: adapters rebuilt per engine
/// around the same loaded tower share one registration, and `MuseGlimmerTextModel.deinit`
/// releases it cleanly.
extension MuseGlimmerCBv2Adapter: CBv2ResidentParametersProviding {
    public var residentParameterKey: ObjectIdentifier { ObjectIdentifier(target) }
    public func residentParameterArrays() -> [MLXArray] {
        target.parameters().flattened().map(\.1)
    }
}

// MARK: - Fused verify forward

/// The exact verify forward with each block-norm boundary in one dispatch:
/// `postAttention` add-norm with the following `preFeedforward` norm, and
/// `postFeedforward` add-norm with the next layer's `input` norm. Every other
/// operation is the tower's own. Bytes equal `forwardWithMTPHidden`; the
/// kernel reproduces MLX's row reduction below 32 rows
/// (`VerifyFusedNorms`). `DARKBLOOM_VERIFY_FUSED_NORMS=0` turns it off.
extension MuseGlimmerTextModel {
    /// Returns `true` ONLY when `fusedVerifyTrunk` is guaranteed to execute with
    /// both `VerifyFusedNorms` AND `VerifyFusedQK` active for `rows` total verify
    /// tokens (exact numerics, supported width/dtype/headDim on every layer).
    /// Dynamic-tree verification MUST NOT be enabled unless this returns `true`.
    public func supportsDynamicTreeVerify(rows: Int) -> Bool {
        guard VerifyFusedNorms.isEnabled, VerifyFusedQK.isEnabled,
            !mtpHiddenLayerIDs.isEmpty,
            numerics.exactWindows, !numerics.buildingPrompt
        else { return false }
        let dtype = activationDType
        guard VerifyFusedNorms.supports(width: configuration.hiddenSize, rows: rows, dtype: dtype)
        else { return false }
        return model.layers.allSatisfy {
            VerifyFusedQK.supports(headDim: $0.selfAttention.headDimensions, dtype: dtype)
        }
    }

    private func fusedVerifyTrunk(_ tokens: MLXArray, cache: [KVCache])
        -> (normed: MLXArray, hidden: MLXArray)?
    {
        guard VerifyFusedNorms.isEnabled, !mtpHiddenLayerIDs.isEmpty,
            cache.count == model.layers.count,
            cache.allSatisfy({ $0 is any CBv2AttendingLayerCache })
        else { return nil }
        var h = model.inputEmbeddings(tokens)
        let rows = MuseGlimmerNumerics.rows(h)
        guard numerics.isExact(h),
            VerifyFusedNorms.supports(width: h.dim(-1), rows: rows, dtype: h.dtype)
        else { return nil }
        warmVerifyFastPaths()

        let layers = model.layers
        let capture = mtpHiddenLayerIDs
        var captured = [Int: MLXArray]()
        var shared: (positions: [Int], offsets: MLXArray)?
        let width = h.dim(-1)
        let dtype = h.dtype
        let allowPreCastFP8 =
            VerifyFusedQK.isEnabled && routesVerifyProjections
            && !MuseGlimmerVerifyProjections.selfTest
            && (1 ... MuseGlimmerVerifyProjections.maximumRows).contains(rows)
        var layerInput: MLXArray
        var layerInputPreCastFP8 = false
        let attn0 = layers[0].selfAttention
        let attn0Layers: [any UnaryLayer] = [
            attn0.queryProj, attn0.keyProj, attn0.valueProj, attn0.gateProj,
        ]
        if allowPreCastFP8, let fp8Attn0 = attn0Layers as? [ModelOptCalibratedLinear],
            let fp8Params0 = CBv2SmallProjection.sharedFP8CastParams(
                fp8Attn0, inputs: width, dtype: dtype),
            let cast0 = VerifyFusedNorms.fusedNormCastFP8(
                x: h, w: layers[0].inputLayerNorm.weight, eps: layers[0].inputLayerNorm.eps,
                multipliers: fp8Params0.multipliers, overflowBound: fp8Params0.overflowBound)
        {
            layerInput = cast0
            layerInputPreCastFP8 = true
        } else {
            layerInput = layers[0].inputLayerNorm(h)
        }
        let flushLayer = MuseGlimmerVerifyProjections.midTrunkFlushLayer
        for (index, layer) in layers.enumerated() {
            var ropeOffsets: MLXArray?
            if layer.selfAttention.rope != nil,
                let attending = cache[index] as? any CBv2AttendingLayerCache
            {
                let positions = attending.rows.map(\.absoluteOffset)
                if let shared, shared.positions == positions {
                    ropeOffsets = shared.offsets
                } else {
                    let offsets = attending.positionOffsets
                    shared = (positions, offsets)
                    ropeOffsets = offsets
                }
            }
            let attention = fusedVerifyAttention(
                layer.selfAttention, layerIndex: index, layerInput,
                cache: cache[index] as! any CBv2AttendingLayerCache, ropeOffsets: ropeOffsets,
                preCastFP8: layerInputPreCastFP8)
            let post = layer.postAttentionLayerNorm
            let pre = layer.preFeedforwardLayerNorm
            let feedLayers: [any UnaryLayer] = [layer.mlp.gateProj, layer.mlp.upProj]
            let mid: MLXArray
            let feed: MLXArray
            if allowPreCastFP8, let fp8Feed = feedLayers as? [ModelOptCalibratedLinear],
                let fp8Params = CBv2SmallProjection.sharedFP8CastParams(
                    fp8Feed, inputs: width, dtype: dtype)
            {
                let (m, feedCast) = VerifyFusedNorms.fusedAddNormNormCastFP8(
                    residual: h, x: attention, w1: post.weight, eps1: post.eps,
                    w2: pre.weight, eps2: pre.eps,
                    multipliers: fp8Params.multipliers, overflowBound: fp8Params.overflowBound)
                mid = m
                feed = groupedVerifyFeed(layer.mlp, feedCast, preCastFP8: true)
            } else {
                let (m, feedInput) = VerifyFusedNorms.fusedAddNormNorm(
                    residual: h, x: attention, w1: post.weight, eps1: post.eps,
                    w2: pre.weight, eps2: pre.eps, fastVec: true)
                mid = m
                feed = groupedVerifyFeed(layer.mlp, feedInput)
            }
            if index + 1 < layers.count {
                let postFF = layer.postFeedforwardLayerNorm
                let nextLayer = layers[index + 1]
                let next = nextLayer.inputLayerNorm
                let nextAttn = nextLayer.selfAttention
                let nextAttnLayers: [any UnaryLayer] = [
                    nextAttn.queryProj, nextAttn.keyProj, nextAttn.valueProj, nextAttn.gateProj,
                ]
                if allowPreCastFP8, let fp8Attn = nextAttnLayers as? [ModelOptCalibratedLinear],
                    let fp8Params = CBv2SmallProjection.sharedFP8CastParams(
                        fp8Attn, inputs: width, dtype: dtype)
                {
                    (h, layerInput) = VerifyFusedNorms.fusedAddNormNormCastFP8(
                        residual: mid, x: feed, w1: postFF.weight, eps1: postFF.eps,
                        w2: next.weight, eps2: next.eps,
                        multipliers: fp8Params.multipliers, overflowBound: fp8Params.overflowBound)
                    layerInputPreCastFP8 = true
                } else {
                    (h, layerInput) = VerifyFusedNorms.fusedAddNormNorm(
                        residual: mid, x: feed, w1: postFF.weight, eps1: postFF.eps,
                        w2: next.weight, eps2: next.eps, fastVec: true)
                    layerInputPreCastFP8 = false
                }
            } else {
                h = layer.postFeedforwardLayerNorm.addedTo(mid, feed)
            }
            if capture.contains(index) { captured[index] = h }
            if flushLayer > 0 && index + 1 == flushLayer {
                asyncEval(h, layerInput)
            }
        }
        let parts = capture.map { captured[$0]! }
        let normed = model.norm(h)
        return (normed, parts.count == 1 ? parts[0] : concatenated(parts, axis: -1))
    }

    func fusedVerifyForwardWithMTPHidden(_ tokens: MLXArray, cache: [KVCache])
        -> (logits: MLXArray, hidden: MLXArray)?
    {
        guard let trunk = fusedVerifyTrunk(tokens, cache: cache) else { return nil }
        return (verifyOutputLogits(trunk.normed), trunk.hidden)
    }

    func fusedVerifyForwardScoredWithMTPHidden(_ tokens: MLXArray, cache: [KVCache])
        -> (
            topTwoIDs: MLXArray, topTwoValues: MLXArray, nonFinite: MLXArray, hidden: MLXArray
        )?
    {
        let rows = tokens.size
        guard lmHead is ModelOptWeightOnlyNVFP4Linear,
            routesVerifyProjections,
            numerics.exactWindows, !numerics.buildingPrompt,
            (1 ... MuseGlimmerVerifyProjections.maximumRows).contains(rows),
            let trunk = fusedVerifyTrunk(tokens, cache: cache)
        else { return nil }
        // `fusedVerifyTrunk` has already mutated `cache` by advancing every layer's
        // KV offsets. Never return `nil` past this point or the caller would re-run
        // a second verify forward on the already-advanced caches.
        if let fused = CBv2VerifyScales.nvfp4ReadoutTopTwo(
            lmHead, trunk.normed,
            outputMultiplier: configuration.outputMultiplier,
            softcap: configuration.finalLogitSoftcapping)
        {
            if MuseGlimmerVerifyProjections.selfTest {
                let refLogits = outputLogits(trunk.normed)
                let batch = refLogits.dim(0)
                let width = refLogits.dim(1)
                let vocabulary = refLogits.dim(2)
                let refTopTwo = cbv2TopTwoRows(refLogits.reshaped([1, batch * width, vocabulary]))
                let refNF = isNaN(sum(refLogits - refLogits, axes: [2])).asType(.int32)
                MuseGlimmerVerifyProjections.requireEqualBits(
                    [fused.ids, fused.values, fused.nonFinite],
                    [
                        refTopTwo.ids.reshaped([batch, width, 2]).asType(.int32),
                        refTopTwo.values.reshaped([batch, width, 2]).asType(.float32),
                        refNF,
                    ],
                    kind: "nvfp4.lm_head.fused_top2",
                    rows: MuseGlimmerNumerics.rows(trunk.normed))
            }
            return (fused.ids, fused.values, fused.nonFinite, trunk.hidden)
        }
        let nvHead = lmHead as? ModelOptWeightOnlyNVFP4Linear
        if let product =
            (MuseGlimmerVerifyProjections.nvfp4LMHeadEnabled
                ? nvHead.flatMap({ CBv2VerifyNVFP4.product($0, trunk.normed) }) : nil)
                ?? CBv2VerifyScales.product(lmHead, trunk.normed),
            product.ndim == 3, product.dtype == .bfloat16
        {
            checkRouted([product], [lmHead], trunk.normed, kind: "nvfp4.lm_head")
            let scored = cbv2FusedReadoutTopTwoAndNonFinite(
                product,
                outputMultiplier: configuration.outputMultiplier,
                softcap: configuration.finalLogitSoftcapping)
            return (scored.ids, scored.values, scored.nonFinite, trunk.hidden)
        }
        let logits = outputLogits(trunk.normed)
        let batch = logits.dim(0)
        let width = logits.dim(1)
        let vocabulary = logits.dim(2)
        let topTwo = cbv2TopTwoRows(logits.reshaped([1, batch * width, vocabulary]))
        let nonFinite = isNaN(sum(logits - logits, axes: [2])).asType(.int32)
        return (
            topTwo.ids.reshaped([batch, width, 2]).asType(.int32),
            topTwo.values.reshaped([batch, width, 2]).asType(.float32),
            nonFinite,
            trunk.hidden
        )
    }

    /// `MuseGlimmerTextAttention`'s CBv2 branch with the q/k norms, the
    /// query scale and RoPE in one dispatch (`VerifyFusedQK`).
    /// Direct single-row KV write and fused output gate run only for `batch == 1`;
    /// `B > 1` batched steps fall through to `VerifyFusedQK.apply` + `attending.updateAndAttend`.
    func fusedVerifyAttention(
        _ a: MuseGlimmerTextAttention, layerIndex: Int, _ x: MLXArray,
        cache attending: any CBv2AttendingLayerCache, ropeOffsets: MLXArray?,
        preCastFP8: Bool = false
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        guard VerifyFusedQK.isEnabled,
            VerifyFusedQK.supports(headDim: a.headDimensions, dtype: x.dtype)
        else {
            precondition(
                CBv2DraftRegime.activeDynamicTreeMeta == nil,
                "Dynamic tree verification requires VerifyFusedQK for tree RoPE positions")
            return a(x, mask: .none, cache: attending as? KVCache, ropeOffsets: ropeOffsets)
        }
        let theta = configuration.layerRopeTheta[layerIndex]
        let usesRope = a.rope != nil
        precondition(usesRope == (theta != 0))
        let p = verifyAttentionProjections(
            [a.queryProj, a.keyProj, a.valueProj, a.gateProj], x, preCastFP8: preCastFP8)
        let dynTreeMeta: MLXArray? =
            (batch == 1 && CBv2DraftRegime.activeDynamicTreeK > 0
                && length == CBv2DraftRegime.activeDynamicTreeK + 1)
            ? CBv2DraftRegime.activeDynamicTreeMeta : nil
        let treePos: UInt32 = 0x7654_3210
        if VerifyFusedQK.fusedWriteEnabled, batch == 1,
            let paged = attending as? PagedLayerCache,
            let target = paged.prepareSingleRowDirectVerifyWrite(count: length, dtype: x.dtype)
        {
            let queriesBLHD = VerifyFusedQK.applyAndWrite(
                queries: p[0], keys: p[1], values: p[2],
                heads: a.heads, kvHeads: a.kvHeads, headDim: a.headDimensions,
                eps: a.qkNorm.eps, queryScale: a.qkScaleFactor,
                ropeBase: usesRope ? theta : nil,
                offsets: usesRope ? (ropeOffsets ?? attending.positionOffsets) : nil,
                posDeltas: treePos,
                treeMeta: dynTreeMeta,
                target: target)
            let gateEligible = PagedOnePassAttention.outputGateEnabled && x.dtype == .bfloat16
            var fp8Layer: ModelOptCalibratedLinear? = nil
            var fp8CastPair: (multipliers: MLXArray, overflowBound: MLXArray)? = nil
            if gateEligible, let fp8 = a.outputProj as? ModelOptCalibratedLinear,
                verifyRows(p[3]) != nil,
                let fp8Params = CBv2SmallProjection.sharedFP8CastParams(
                    [fp8], inputs: a.heads * a.headDimensions, dtype: x.dtype)
            {
                fp8Layer = fp8
                fp8CastPair = (fp8Params.multipliers, fp8Params.overflowBound)
            }
            let useFusedOutGate =
                gateEligible
                && (fp8CastPair != nil || !(a.outputProj is ModelOptCalibratedLinear))
            let gate3D: MLXArray? =
                useFusedOutGate ? p[3].reshaped(batch * length, a.heads, a.headDimensions) : nil
            let (outputBLHD, gateApplied) = paged.attendColumnsPreWrittenWithGate(
                queriesBLHD: queriesBLHD, scale: a.scale, sinks: nil,
                outputGate: gate3D, fp8Cast: fp8CastPair)
            if gateApplied {
                let flat = outputBLHD.reshaped(batch, length, -1)
                if let fp8 = fp8Layer,
                    let projected = CBv2SmallProjection.fp8ProductsPreCast([fp8], preCast: flat)?
                        .first
                {
                    return projected
                }
                return verifyOutputProjection(a.outputProj, flat)
            }
            let gate = p[3].reshaped(batch, length, a.heads, a.headDimensions)
            if let fp8 = a.outputProj as? ModelOptCalibratedLinear,
                verifyRows(p[3]) != nil,
                let preCast = VerifyFusedNorms.fusedSigmoidGateCastFP8(
                    output: outputBLHD, gate: gate,
                    outShape: [batch, length, a.heads * a.headDimensions],
                    layer: fp8),
                let projected = CBv2SmallProjection.fp8ProductsPreCast([fp8], preCast: preCast)?
                    .first
            {
                if MuseGlimmerVerifyProjections.selfTest {
                    let refGated = MuseGlimmerFusion.sigmoidGate([outputBLHD, gate])[0]
                        .reshaped(batch, length, -1)
                    MuseGlimmerVerifyProjections.requireEqualBits(
                        [projected], [numerics.project(a.outputProj, refGated)],
                        kind: "fp8.o.fusedgate", rows: length)
                }
                return projected
            }
            let gated = MuseGlimmerFusion.sigmoidGate([outputBLHD, gate])[0]
                .reshaped(batch, length, -1)
            return verifyOutputProjection(a.outputProj, gated)
        }
        let (queries, keys) = VerifyFusedQK.apply(
            queries: p[0], keys: p[1],
            heads: a.heads, kvHeads: a.kvHeads, headDim: a.headDimensions,
            eps: a.qkNorm.eps, queryScale: a.qkScaleFactor,
            ropeBase: usesRope ? theta : nil,
            offsets: usesRope ? (ropeOffsets ?? attending.positionOffsets) : nil,
            posDeltas: treePos,
            treeMeta: dynTreeMeta)
        let values = p[2]
            .reshaped(batch, length, a.kvHeads, a.headDimensions).transposed(0, 2, 1, 3)
        var output = attending.updateAndAttend(
            queries: queries, keys: keys, values: values, scale: a.scale, sinks: nil)
        // Gate the `[B, L, H, D]` view of the attention output directly: the
        // elementwise kernel reads it strided and writes contiguous rows, so
        // the merge to `[B, L, H * D]` is free.
        let gate = p[3].reshaped(batch, length, a.heads, a.headDimensions)
        output = MuseGlimmerFusion.sigmoidGate([output.transposed(0, 2, 1, 3), gate])[0]
            .reshaped(batch, length, -1)
        return verifyOutputProjection(a.outputProj, output)
    }
}

extension MuseGlimmerTextModel {
    nonisolated(unsafe) private static var fusedVerifyWarmed = Set<ObjectIdentifier>()
    private static let fusedVerifyWarmLock = NSLock()

    nonisolated(unsafe) private static var verifyFastPathsWarmed = Set<ObjectIdentifier>()
    private static let verifyFastPathWarmLock = NSLock()

    /// Warms grouped and fused verify kernels on demand (at DFlash drafter init
    /// or before the first fused verify step), skipping target-only engines and
    /// releasing temporary warmup allocations from MLX's buffer cache afterwards.
    func warmVerifyFastPaths() {
        Self.verifyFastPathWarmLock.lock()
        let claimed = Self.verifyFastPathsWarmed.insert(ObjectIdentifier(self)).inserted
        Self.verifyFastPathWarmLock.unlock()
        guard claimed else { return }
        warmGroupedProjections()
        warmFusedVerifyKernels()
        Memory.clearCache()
    }

    static func releaseWarmTracking(for key: ObjectIdentifier) {
        verifyFastPathWarmLock.lock()
        verifyFastPathsWarmed.remove(key)
        verifyFastPathWarmLock.unlock()
        fusedVerifyWarmLock.lock()
        fusedVerifyWarmed.remove(key)
        fusedVerifyWarmLock.unlock()
        groupedWarmLock.lock()
        groupedWarmed.remove(key)
        groupedWarmLock.unlock()
    }

    /// Evicts static verify projection and readout plan caches referencing this
    /// model's layers so deallocated models do not retain weight references.
    func releaseVerifyCaches() {
        var ids = Set<ObjectIdentifier>()
        ids.reserveCapacity(model.layers.count * 8 + 1)
        func record(_ layer: Any) {
            if type(of: layer) is AnyClass {
                ids.insert(ObjectIdentifier(layer as AnyObject))
            }
        }
        record(lmHead)
        for layer in model.layers {
            let a = layer.selfAttention
            record(a.queryProj)
            record(a.keyProj)
            record(a.valueProj)
            record(a.gateProj)
            record(a.outputProj)
            let mlp = layer.mlp
            record(mlp.gateProj)
            record(mlp.upProj)
            record(mlp.downProj)
        }
        CBv2VerifyNVFP4.evict(layerIDs: ids)
        CBv2VerifyScales.evict(layerIDs: ids)
        CBv2SmallProjection.evict(layerIDs: ids)
    }

    /// Runs each fused verify kernel once per set of template values (the
    /// q/k kernel's include the row count), on zeros, and drops the results.
    /// MLX compiles a custom kernel at its first dispatch; without this the
    /// first verify window of each width compiles while it is served. Once
    /// per model; changes no weight, cache or numerics state.
    func warmFusedVerifyKernels() {
        Self.fusedVerifyWarmLock.lock()
        let claimed = Self.fusedVerifyWarmed.insert(ObjectIdentifier(self)).inserted
        Self.fusedVerifyWarmLock.unlock()
        guard claimed, VerifyFusedNorms.enabled, let first = model.layers.first else { return }
        let dtype = activationDType
        let width = first.inputLayerNorm.weight.dim(-1)
        guard VerifyFusedNorms.supports(width: width, rows: 1, dtype: dtype) else { return }
        var warm = [MLXArray]()
        let zero = MLXArray.zeros([1, 1, width], dtype: dtype)
        let post = first.postAttentionLayerNorm
        let pre = first.preFeedforwardLayerNorm
        let normsVec = VerifyFusedNorms.fusedAddNormNorm(
            residual: zero, x: zero, w1: post.weight, eps1: post.eps,
            w2: pre.weight, eps2: pre.eps, fastVec: true)
        warm += [normsVec.h, normsVec.y]
        let interWidth = configuration.intermediateSize
        for r in 1 ... MuseGlimmerVerifyProjections.maximumRows {
            let zg = MLXArray.zeros([1, r, interWidth], dtype: dtype)
            if let sp = VerifyFusedNorms.fusedSiluProduct(gate: zg, up: zg) {
                warm.append(sp)
            }
        }
        let dummyMu = MLXArray([Float(1), Float(1)])
        let dummyBound = MLXArray([Float(448)])
        let normsCast = VerifyFusedNorms.fusedAddNormNormCastFP8(
            residual: zero, x: zero, w1: post.weight, eps1: post.eps,
            w2: pre.weight, eps2: pre.eps,
            multipliers: dummyMu, overflowBound: dummyBound)
        warm += [normsCast.h, normsCast.yCast]
        if let singleCast = VerifyFusedNorms.fusedNormCastFP8(
            x: zero, w: first.inputLayerNorm.weight, eps: first.inputLayerNorm.eps,
            multipliers: dummyMu, overflowBound: dummyBound)
        {
            warm.append(singleCast)
        }
        let a = first.selfAttention
        // One-pass paged verify attention: one variant per binding class.
        PagedOnePassAttention.warm(
            dtype: dtype, queryHeads: a.heads, kvHeads: a.kvHeads, headDim: a.headDimensions,
            pageSize: 16, softcap: false)
        if VerifyFusedQK.enabled, VerifyFusedQK.supports(headDim: a.headDimensions, dtype: dtype) {
            let thetas = Set(configuration.layerRopeTheta)
            let rope = thetas.first { $0 != 0 }
            var bases = [Float?]()
            if let rope { bases.append(rope) }
            if thetas.contains(0) { bases.append(nil) }
            // Must have >= 8 elements (`device` address space) to match live 18-element `activeDynamicTreeMeta`.
            let dynMeta = MLXArray.zeros([18], type: Int32.self)
            for rows in 1 ... 8 {
                for base in bases {
                    // One request (shared offset) and several (per-request offsets).
                    for batch in [1, 2] {
                        let q = MLXArray.zeros(
                            [batch, rows, a.heads * a.headDimensions], dtype: dtype)
                        let k = MLXArray.zeros(
                            [batch, rows, a.kvHeads * a.headDimensions], dtype: dtype)
                        let out = VerifyFusedQK.apply(
                            queries: q, keys: k, heads: a.heads, kvHeads: a.kvHeads,
                            headDim: a.headDimensions, eps: a.qkNorm.eps,
                            queryScale: a.qkScaleFactor, ropeBase: base,
                            offsets: base == nil
                                ? nil : MLXArray.zeros([batch], type: Int32.self))
                        warm += [out.queries, out.keys]
                        if batch == 1 && rows >= 2 && CBv2DraftRegime.verifyTreeMode != 0
                            && CBv2DraftRegime.dynamicTreeEnabled
                        {
                            let dynOut = VerifyFusedQK.apply(
                                queries: q, keys: k, heads: a.heads, kvHeads: a.kvHeads,
                                headDim: a.headDimensions, eps: a.qkNorm.eps,
                                queryScale: a.qkScaleFactor, ropeBase: base,
                                offsets: base == nil
                                    ? nil : MLXArray.zeros([1], type: Int32.self),
                                treeMeta: dynMeta)
                            warm += [dynOut.queries, dynOut.keys]
                        }
                    }
                }
            }
            warm += VerifyFusedQK.warmDirectWrite(
                heads: a.heads, kvHeads: a.kvHeads, headDim: a.headDimensions, pageSize: 16,
                dtype: dtype, eps: a.qkNorm.eps, queryScale: a.qkScaleFactor, bases: bases,
                warmDynamicTree: CBv2DraftRegime.verifyTreeMode != 0
                    && CBv2DraftRegime.dynamicTreeEnabled)
        }
        eval(warm)
        warmVerifyProjections(dtype: dtype)
    }
}

// MARK: - Grouped verify projections

/// Sibling projections of one activation (attention q, k, v and gate; the
/// feed-forward gate and up) in one dispatch each for 2 to 8 exact rows
/// (`CBv2GroupedProjection`): every output element keeps its own kernel's
/// arithmetic, so the bytes equal the separate row-exact products.
/// `DARKBLOOM_MUSE_GLIMMER_GROUPED_VERIFY=0` turns it off; any other shape
/// runs `numerics.project` projection by projection.
extension MuseGlimmerTextModel {
    func groupedProjections(_ layers: [any UnaryLayer], _ x: MLXArray) -> [MLXArray] {
        if numerics.isExact(x), let grouped = CBv2GroupedProjection.products(layers, x) {
            return grouped
        }
        return layers.map { numerics.project($0, x) }
    }

    func groupedVerifyFeed(
        _ mlp: MuseGlimmerTextMLP, _ x: MLXArray, preCastFP8: Bool = false
    ) -> MLXArray {
        let gu = verifyFeedInputProjections([mlp.gateProj, mlp.upProj], x, preCastFP8: preCastFP8)
        if let rows = verifyRows(gu[0]),
            let fp8 = mlp.downProj as? ModelOptCalibratedLinear,
            let preCast = VerifyFusedNorms.fusedSiluProductCastFP8(
                gate: gu[0], up: gu[1], layer: fp8)
        {
            let useSmallDown = rows < 6 || MuseGlimmerVerifyProjections.fp8DownSmallEnabled
            let projected: MLXArray? =
                useSmallDown
                ? CBv2SmallProjection.fp8ProductsPreCast([fp8], preCast: preCast)?.first
                : CBv2VerifyScales.fp8ProductPreCast(fp8, preCast: preCast)
            if let projected {
                if MuseGlimmerVerifyProjections.selfTest {
                    let refAct = compiledSiluProduct(gu[0], gu[1])
                    MuseGlimmerVerifyProjections.requireEqualBits(
                        [projected], [numerics.project(mlp.downProj, refAct)],
                        kind: "fp8.down.fusedsilu", rows: rows)
                }
                return projected
            }
        }
        if verifyRows(gu[0]) != nil,
            let act = VerifyFusedNorms.fusedSiluProduct(gate: gu[0], up: gu[1])
        {
            if MuseGlimmerVerifyProjections.selfTest {
                let refAct = compiledSiluProduct(gu[0], gu[1])
                MuseGlimmerVerifyProjections.requireEqualBits(
                    [act], [refAct], kind: "silu_prod", rows: MuseGlimmerNumerics.rows(gu[0]))
            }
            return verifyDownProjection(mlp.downProj, act)
        }
        return verifyDownProjection(mlp.downProj, compiledSiluProduct(gu[0], gu[1]))
    }

    nonisolated(unsafe) private static var groupedWarmed = Set<ObjectIdentifier>()
    private static let groupedWarmLock = NSLock()

    /// Compiles the grouped kernels of every distinct shape group at 2 to 8
    /// rows, on zeros, once per model; a no-op until exact windows are on.
    func warmGroupedProjections() {
        guard CBv2GroupedProjection.enabled, numerics.exactWindows else { return }
        Self.groupedWarmLock.lock()
        let claimed = Self.groupedWarmed.insert(ObjectIdentifier(self)).inserted
        Self.groupedWarmLock.unlock()
        guard claimed else { return }
        var seen = Set<String>()
        let dtype = activationDType
        for layer in model.layers {
            let a = layer.selfAttention
            for group in [
                [a.queryProj, a.keyProj, a.valueProj, a.gateProj],
                [layer.mlp.gateProj, layer.mlp.upProj],
            ] {
                if let key = CBv2GroupedProjection.shapeKey(group, dtype: dtype),
                    seen.insert(key).inserted
                {
                    CBv2GroupedProjection.warm(group, dtype: dtype, rows: 2 ... 8)
                }
            }
        }
    }
}

extension MuseGlimmerCBv2Adapter: CBv2FusedVerifyForwarding {
    public func supportsDynamicTreeVerify(rows: Int) -> Bool {
        target.supportsDynamicTreeVerify(rows: rows)
    }

    public func fusedVerifyForwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> (logits: MLXArray, lastHidden: MLXArray)? {
        let kv = caches.compactMap { $0 as? KVCache }
        guard kv.count == caches.count,
            let result = target.fusedVerifyForwardWithMTPHidden(tokens, cache: kv)
        else { return nil }
        return (result.logits, result.hidden)
    }
}

extension MuseGlimmerCBv2Adapter: CBv2FusedVerifyReadoutForwarding {
    public func fusedVerifyForwardScoredWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> (
        topTwoIDs: MLXArray, topTwoValues: MLXArray, nonFinite: MLXArray, lastHidden: MLXArray
    )? {
        let kv = caches.compactMap { $0 as? KVCache }
        guard kv.count == caches.count,
            let result = target.fusedVerifyForwardScoredWithMTPHidden(tokens, cache: kv)
        else { return nil }
        return (result.topTwoIDs, result.topTwoValues, result.nonFinite, result.hidden)
    }
}

// MARK: - Verify projection kernels

/// Exact verify rows (1 to 8 per call) of the trunk projections on finer
/// schedules of the row-exact products. Every output element keeps the stock
/// kernel's arithmetic: the same products, the same lanes summing them in the
/// same order, the same shuffle tree and partial joins, the same rounding
/// points. Anything else (more than 8 total rows, non-exact numerics) falls
/// back to `groupedProjections` / `numerics.project`.
/// `DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ=0` turns the routing off.
/// `DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ_SELFTEST=1` checks bit-exactness against
/// the stock row-exact product on every call.
enum MuseGlimmerVerifyProjections {
    static let environment = ProcessInfo.processInfo.environment
    static let enabled = environment["DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ"] != "0"
    static let selfTest = environment["DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ_SELFTEST"] == "1"
    static let maximumRows = 8
    static let midTrunkFlushLayer = 16
    static let nvfp4GroupedQKVGMode = 1
    static let nvfp4AllEnabled = true
    static let nvfp4LMHeadEnabled = false
    static let denseGroupedEnabled = true
    static let fp8DownSmallEnabled: Bool = CBv2SmallProjection.fp8RowGroups >= 2

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checkedOutputs = 0
    nonisolated(unsafe) private static var checkedElements = 0
    nonisolated(unsafe) private static var checkedByKind = [String: Int]()

    /// Self-test: `routed` and `stock` must match in shape, dtype and every
    /// element's bits (NaN payloads included).
    static func requireEqualBits(
        _ routed: [MLXArray], _ stock: [MLXArray], kind: String, rows: Int
    ) {
        precondition(routed.count == stock.count, "verify-projection self-test: \(kind) count")
        var elements = 0
        for (index, (a, b)) in zip(routed, stock).enumerated() {
            precondition(
                a.shape == b.shape && a.dtype == b.dtype,
                "verify-projection self-test: \(kind) rows \(rows) output \(index): "
                    + "\(a.shape) \(a.dtype) vs \(b.shape) \(b.dtype)")
            let bits: DType = a.dtype.size == 4 ? .uint32 : .uint16
            let differing = (a.view(dtype: bits) .!= b.view(dtype: bits)).asType(.int32).sum()
                .item(Int.self)
            precondition(
                differing == 0,
                "verify-projection self-test: \(kind) rows \(rows) output \(index): "
                    + "\(differing) of \(a.size) elements differ")
            elements += a.size
        }
        let report: String? = lock.withLock {
            checkedOutputs += routed.count
            checkedElements += elements
            let key = "\(kind)@\(rows)"
            let first = checkedByKind[key] == nil
            checkedByKind[key, default: 0] += routed.count
            guard first || checkedOutputs % 2000 < routed.count else { return nil }
            let kinds = checkedByKind.keys.sorted().map { "\($0)=\(checkedByKind[$0]!)" }
            return "[verify-proj-selftest] outputs=\(checkedOutputs) elements=\(checkedElements) "
                + "differing=0 \(kinds.joined(separator: " "))\n"
        }
        if let report { FileHandle.standardError.write(Data(report.utf8)) }
    }
}

extension MuseGlimmerTextModel {
    private var routesVerifyProjections: Bool { MuseGlimmerVerifyProjections.enabled }

    private func verifyRows(_ x: MLXArray) -> Int? {
        guard routesVerifyProjections, numerics.isExact(x) else { return nil }
        let rows = MuseGlimmerNumerics.rows(x)
        return (1 ... MuseGlimmerVerifyProjections.maximumRows).contains(rows) ? rows : nil
    }

    /// The self-test's reference: each layer's own row-exact product.
    private func checkRouted(
        _ routed: [MLXArray], _ layers: [any UnaryLayer], _ x: MLXArray, kind: String
    ) {
        guard MuseGlimmerVerifyProjections.selfTest else { return }
        let stock = layers.map { numerics.project($0, x) }
        MuseGlimmerVerifyProjections.requireEqualBits(
            routed, stock, kind: kind, rows: MuseGlimmerNumerics.rows(x))
    }

    /// Attention q, k, v and gate of one layer: all FP8 through
    /// `CBv2SmallProjection`, all NVFP4 through `CBv2VerifyNVFP4` (4-segment)
    /// or `CBv2VerifyScales`; otherwise the frontier's grouped or per-layer products.
    func verifyAttentionProjections(
        _ layers: [any UnaryLayer], _ x: MLXArray, preCastFP8: Bool = false
    ) -> [MLXArray] {
        if verifyRows(x) != nil {
            var routed: [MLXArray]?
            var kind = ""
            if let fp8 = layers as? [ModelOptCalibratedLinear] {
                routed =
                    preCastFP8
                    ? CBv2SmallProjection.fp8ProductsPreCast(fp8, preCast: x)
                    : CBv2SmallProjection.fp8Products(fp8, x)
                kind = "fp8.qkvg"
            } else if layers.allSatisfy({ $0 is ModelOptWeightOnlyNVFP4Linear }) {
                if MuseGlimmerVerifyProjections.nvfp4AllEnabled,
                    MuseGlimmerVerifyProjections.nvfp4GroupedQKVGMode != 2,
                    let grouped = CBv2VerifyNVFP4.products(layers, x)
                {
                    routed = grouped
                } else if MuseGlimmerVerifyProjections.nvfp4GroupedQKVGMode == 2,
                    let nv = layers as? [ModelOptWeightOnlyNVFP4Linear],
                    let grouped = CBv2SmallProjection.nvfp4Products(nv, x)
                {
                    routed = grouped
                } else {
                    routed = CBv2VerifyScales.products(layers, x)
                }
                kind = "nvfp4.qkvg"
            } else if MuseGlimmerVerifyProjections.denseGroupedEnabled,
                let linear = layers as? [Linear],
                let grouped = CBv2SmallProjection.denseProducts(linear, x)
            {
                routed = grouped
                kind = "dense.qkvg"
            }
            if let routed {
                if !preCastFP8 { checkRouted(routed, layers, x, kind: kind) }
                return routed
            }
        }
        return groupedProjections(layers, x)
    }

    /// The attention output projection: FP8 through `CBv2SmallProjection`
    /// (all eager tiles in one launch), NVFP4 through `CBv2VerifyNVFP4` or `CBv2VerifyScales`.
    func verifyOutputProjection(_ layer: any UnaryLayer, _ x: MLXArray) -> MLXArray {
        if verifyRows(x) != nil {
            var routed: MLXArray?
            var kind = ""
            if let fp8 = layer as? ModelOptCalibratedLinear {
                routed = CBv2SmallProjection.fp8Products([fp8], x)?.first
                kind = "fp8.o"
            } else if let nv = layer as? ModelOptWeightOnlyNVFP4Linear {
                routed =
                    MuseGlimmerVerifyProjections.nvfp4AllEnabled
                    ? (CBv2VerifyNVFP4.product(nv, x) ?? CBv2VerifyScales.product(layer, x))
                    : CBv2VerifyScales.product(layer, x)
                kind = "nvfp4.o"
            }
            if let routed {
                checkRouted([routed], [layer], x, kind: kind)
                return routed
            }
        }
        return numerics.project(layer, x)
    }

    /// The feed-forward gate and up: an NVFP4 pair in one `CBv2VerifyNVFP4`
    /// launch; an FP8 pair through `CBv2SmallProjection` (one cast and one
    /// product launch).
    func verifyFeedInputProjections(
        _ layers: [any UnaryLayer], _ x: MLXArray, preCastFP8: Bool = false
    ) -> [MLXArray] {
        if verifyRows(x) != nil {
            var routed: [MLXArray]?
            var kind = ""
            if !preCastFP8, let pair = CBv2VerifyNVFP4.products(layers, x) {
                routed = pair
                kind = "nvfp4.gate_up"
            } else if let fp8 = layers as? [ModelOptCalibratedLinear] {
                routed =
                    preCastFP8
                    ? CBv2SmallProjection.fp8ProductsPreCast(fp8, preCast: x)
                    : CBv2SmallProjection.fp8Products(fp8, x)
                kind = "fp8.gate_up"
            }
            if let routed {
                if !preCastFP8 { checkRouted(routed, layers, x, kind: kind) }
                return routed
            }
        }
        return groupedProjections(layers, x)
    }

    /// The feed-forward down projection: NVFP4 through `CBv2VerifyNVFP4`
    /// across all verify rows when coalesced routing is active (or 7..8 rows
    /// otherwise); FP8 through `CBv2SmallProjection` or `CBv2VerifyScales`.
    func verifyDownProjection(_ layer: any UnaryLayer, _ x: MLXArray) -> MLXArray {
        if let rows = verifyRows(x) {
            var routed: MLXArray?
            var kind = ""
            if let nv = layer as? ModelOptWeightOnlyNVFP4Linear {
                routed =
                    (MuseGlimmerVerifyProjections.nvfp4AllEnabled || rows >= 7)
                    ? (CBv2VerifyNVFP4.product(nv, x) ?? CBv2VerifyScales.product(layer, x))
                    : CBv2VerifyScales.product(layer, x)
                kind = "nvfp4.down"
            } else if let fp8 = layer as? ModelOptCalibratedLinear {
                let useSmallDown = rows < 6 || MuseGlimmerVerifyProjections.fp8DownSmallEnabled
                routed =
                    useSmallDown
                    ? CBv2SmallProjection.fp8Products([fp8], x)?.first
                    : CBv2VerifyScales.product(layer, x)
                kind = "fp8.down"
            }
            if let routed {
                checkRouted([routed], [layer], x, kind: kind)
                return routed
            }
        }
        return numerics.project(layer, x)
    }

    private static let readoutKernel = MLXFast.metalKernel(
        name: "muse_glimmer_verify_logit_readout",
        inputNames: ["x", "params"],
        outputNames: ["y"],
        source: """
            const uint idx = thread_position_in_grid.x;
            const uint n4 = uint(N4_);
            if (idx >= n4) { return; }
            const float mult = params[0];
            const float cap = params[1];
            const device vec<bfloat16_t, 4>* src = (const device vec<bfloat16_t, 4>*)x;
            device vec<bfloat16_t, 4>* dst = (device vec<bfloat16_t, 4>*)y;
            const vec<bfloat16_t, 4> v = src[idx];
            vec<bfloat16_t, 4> o;
            #pragma unroll
            for (short i = 0; i < 4; i++) {
              const bfloat16_t s = bfloat16_t(float(v[i]) * mult);
              const bfloat16_t q = bfloat16_t(float(s) / cap);
              const bfloat16_t t = bfloat16_t(metal::precise::tanh(float(q)));
              o[i] = bfloat16_t(float(t) * cap);
            }
            dst[idx] = o;
            """)

    /// `outputLogits` for verify rows: an NVFP4 `lm_head` through
    /// `CBv2VerifyScales` (8-row tiles), then the same multiplier and softcap
    /// fused into one vectorized pass. Other calls run `outputLogits` itself.
    func verifyOutputLogits(_ normedHidden: MLXArray) -> MLXArray {
        guard verifyRows(normedHidden) != nil, lmHead is ModelOptWeightOnlyNVFP4Linear,
            let product = CBv2VerifyScales.product(lmHead, normedHidden)
        else { return outputLogits(normedHidden) }
        checkRouted([product], [lmHead], normedHidden, kind: "nvfp4.lm_head")
        let cap = configuration.finalLogitSoftcapping
        if cap > 0, product.dtype == .bfloat16, product.size % 4 == 0 {
            let n4 = product.size / 4
            let tg = 256
            let gridX = ((n4 + tg - 1) / tg) * tg
            let params = cbv2CachedReadoutParams(
                outputMultiplier: configuration.outputMultiplier, softcap: cap)
            return Self.readoutKernel(
                [product, params],
                template: [("N4_", n4)],
                grid: (gridX, 1, 1), threadGroup: (tg, 1, 1),
                outputShapes: [product.shape], outputDTypes: [product.dtype])[0]
        }
        var logits = product * configuration.outputMultiplier
        if cap > 0 { logits = tanh(logits / cap) * cap }
        return logits
    }

    /// Compiles every routed kernel (each distinct projection shape at 1 to
    /// 8 rows) on zeros, so no verify window compiles one while it is served.
    /// Called from `warmFusedVerifyKernels` (once per model); changes no
    /// weight, cache or numerics state.
    func warmVerifyProjections(dtype: DType) {
        guard routesVerifyProjections, numerics.exactWindows else { return }
        func key(_ layers: [any UnaryLayer]) -> String {
            layers.map { layer -> String in
                if let shape = (layer as? any MuseGlimmerRowExactProjection)?.rowExactShape {
                    return "\(shape.format):\(shape.inputs)x\(shape.outputs)"
                }
                if let linear = layer as? Linear {
                    return "dense:\(linear.weight.dim(1))x\(linear.weight.dim(0))"
                }
                return "other"
            }.joined(separator: ",")
        }
        func inputs(_ layer: any UnaryLayer) -> Int? {
            if let w = (layer as? any MuseGlimmerRowExactProjection)?.rowExactShape.inputs {
                return w
            }
            return (layer as? Linear)?.weight.dim(1)
        }
        // Batch-verify NaN-free FP8 weights & non-overflowing output scales once at boot
        // so FP8 projections can use branchless half2+float2 decode.
        var allFP8Layers = [ModelOptCalibratedLinear]()
        for layer in model.layers {
            let a = layer.selfAttention
            let mlp = layer.mlp
            for cand in [
                a.queryProj, a.keyProj, a.valueProj, a.gateProj, a.outputProj, mlp.gateProj,
                mlp.upProj, mlp.downProj,
            ] {
                if let fp8 = cand as? ModelOptCalibratedLinear, fp8.format == .fp8 {
                    allFP8Layers.append(fp8)
                }
            }
        }
        CBv2SmallProjection.warmFP8BranchlessSafe(allFP8Layers)
        var seen = Set<String>()
        for layer in model.layers {
            let a = layer.selfAttention
            let mlp = layer.mlp
            // Pre-populate shared FP8 activation cast parameter cache at boot so no host sync
            // (`asArray(Float.self)`) runs during the first verify step.
            if let fp8Attn = [a.queryProj, a.keyProj, a.valueProj, a.gateProj]
                as? [ModelOptCalibratedLinear],
                let w = inputs(a.queryProj)
            {
                _ = CBv2SmallProjection.sharedFP8CastParams(fp8Attn, inputs: w, dtype: dtype)
            }
            if let fp8Feed = [mlp.gateProj, mlp.upProj] as? [ModelOptCalibratedLinear],
                let w = inputs(mlp.gateProj)
            {
                _ = CBv2SmallProjection.sharedFP8CastParams(fp8Feed, inputs: w, dtype: dtype)
            }
            if let fp8Out = a.outputProj as? ModelOptCalibratedLinear,
                let w = inputs(a.outputProj)
            {
                _ = CBv2SmallProjection.sharedFP8CastParams([fp8Out], inputs: w, dtype: dtype)
            }
            let sites: [(String, [any UnaryLayer])] = [
                ("qkvg", [a.queryProj, a.keyProj, a.valueProj, a.gateProj]),
                ("o", [a.outputProj]),
                ("gate_up", [mlp.gateProj, mlp.upProj]),
                ("down", [mlp.downProj]),
            ]
            for (site, group) in sites {
                guard seen.insert(site + " " + key(group)).inserted,
                    let width = inputs(group[0])
                else { continue }
                var outputs = [MLXArray]()
                for rows in 1 ... MuseGlimmerVerifyProjections.maximumRows {
                    let x = MLXArray.zeros([1, rows, width], dtype: dtype)
                    switch site {
                    case "qkvg":
                        outputs += verifyAttentionProjections(group, x)
                        if let fp8 = group as? [ModelOptCalibratedLinear],
                            let pre = CBv2SmallProjection.fp8ProductsPreCast(fp8, preCast: x)
                        {
                            outputs += pre
                        }
                    case "o":
                        outputs.append(verifyOutputProjection(group[0], x))
                        if let fp8 = group[0] as? ModelOptCalibratedLinear,
                            let preCast = VerifyFusedNorms.fusedSigmoidGateCastFP8(
                                output: x, gate: x, outShape: x.shape, layer: fp8),
                            let pre = CBv2SmallProjection.fp8ProductsPreCast(
                                [fp8], preCast: preCast)
                        {
                            outputs += pre
                        }
                    case "gate_up":
                        outputs += verifyFeedInputProjections(group, x)
                        if let fp8 = group as? [ModelOptCalibratedLinear],
                            let pre = CBv2SmallProjection.fp8ProductsPreCast(fp8, preCast: x)
                        {
                            outputs += pre
                        }
                    default:
                        outputs.append(verifyDownProjection(group[0], x))
                        if let fp8 = group[0] as? ModelOptCalibratedLinear,
                            let preCast = VerifyFusedNorms.fusedSiluProductCastFP8(
                                gate: x, up: x, layer: fp8)
                        {
                            if rows >= 6 && !MuseGlimmerVerifyProjections.fp8DownSmallEnabled,
                                let y = CBv2VerifyScales.fp8ProductPreCast(fp8, preCast: preCast)
                            {
                                outputs.append(y)
                            } else if let y = CBv2SmallProjection.fp8ProductsPreCast(
                                [fp8], preCast: preCast)?.first
                            {
                                outputs.append(y)
                            }
                        }
                    }
                }
                eval(outputs)
            }
        }
        if lmHead is ModelOptWeightOnlyNVFP4Linear, let width = inputs(lmHead) {
            // Evaluate one row count at a time so `[1, r, vocab]` warmup logits
            // do not accumulate across all 8 widths in flight simultaneously.
            for r in 1 ... MuseGlimmerVerifyProjections.maximumRows {
                eval(verifyOutputLogits(MLXArray.zeros([1, r, width], dtype: dtype)))
            }
            if CBv2VerifyScales.fusedLMHeadEnabled {
                var fusedWarm = [MLXArray]()
                for r in 1 ... MuseGlimmerVerifyProjections.maximumRows {
                    if let res = CBv2VerifyScales.nvfp4ReadoutTopTwo(
                        lmHead, MLXArray.zeros([1, r, width], dtype: dtype),
                        outputMultiplier: configuration.outputMultiplier,
                        softcap: configuration.finalLogitSoftcapping)
                    {
                        fusedWarm += [res.ids, res.values, res.nonFinite]
                    }
                }
                if !fusedWarm.isEmpty { eval(fusedWarm) }
            }
            let fusedWarm = cbv2FusedReadoutTopTwoAndNonFinite(
                MLXArray.zeros([1, 1, configuration.vocabularySize], dtype: .bfloat16),
                outputMultiplier: configuration.outputMultiplier,
                softcap: configuration.finalLogitSoftcapping)
            eval(fusedWarm.ids, fusedWarm.values, fusedWarm.nonFinite)
        }
    }
}
