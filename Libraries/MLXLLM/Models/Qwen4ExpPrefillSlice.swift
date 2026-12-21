// Qwen4ExpPrefillSlice.swift
//
// Default-OFF layer-sliced prompt prefill (Q14). A prompt chunk keeps its
// exact fixed-grid token partition; this file only splits the layer loop of
// that chunk across engine steps so decode rows interleave with every slice.
// Every layer calls the same `cbv2ForwardDeferred` with the same residual
// stream, caches and recurrent evaluation in the same order as the parent
// whole-chunk forward. The carry is the model's residual value; evaluation
// boundaries are the existing layer-submission boundaries.

import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpPrefillSlicePayload {
    var residual: Qwen4ExpDecoderLayer.Residual
    var nextLayer: Int
    var attentionIndex: Int
    let tokens: MLXArray
    let lastLayerTailRows: Int
    let forMTPHistory: Bool
    let totalLayers: Int

    init(
        residual: Qwen4ExpDecoderLayer.Residual, tokens: MLXArray,
        lastLayerTailRows: Int, forMTPHistory: Bool, totalLayers: Int
    ) {
        self.residual = residual
        self.nextLayer = 0
        self.attentionIndex = 0
        self.tokens = tokens
        self.lastLayerTailRows = lastLayerTailRows
        self.forMTPHistory = forMTPHistory
        self.totalLayers = totalLayers
    }
}

extension Qwen4ExpTextModel: CBv2RecurrentLayerSlicedPrefillForwardable {
    public var cbv2PrefillSliceLayerCount: Int { model.layers.count }

    public func cbv2RecurrentPrefillSlice(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        state: CBv2PrefillSliceState,
        layersPerSlice: Int,
        forMTPHistory: Bool,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, lastHidden: MLXArray?, finished: Bool) {
        let attending = (cache ?? []).map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        let inner = model
        let layers = inner.layers
        let layerCount = layers.count
        let payload: Qwen4ExpPrefillSlicePayload
        if let existing = state.payload as? Qwen4ExpPrefillSlicePayload {
            precondition(
                existing.totalLayers == layerCount && existing.forMTPHistory == forMTPHistory,
                "Qwen4 prefill slice carry mismatched this forward")
            payload = existing
        } else {
            let tailRows =
                forMTPHistory
                ? 0
                : Qwen4ExpLastLayerTail.rows(width: inputs.dim(1), batch: inputs.dim(0))
            let embedded = Qwen4ExpDecodeProfile.stage("embed+mask") {
                inner.embedAndTile(inputs)
            }
            payload = Qwen4ExpPrefillSlicePayload(
                residual: .hidden(embedded), tokens: inputs,
                lastLayerTailRows: tailRows, forMTPHistory: forMTPHistory,
                totalLayers: layerCount)
            state.payload = payload
        }
        inner.cpuPreramp?.forwardBegan()
        defer { inner.cpuPreramp?.forwardEnded() }
        inner.batchingPolicy.sealOnForward { inner.currentBatchedQSAPolicy }
        let shapeCall =
            CBv2ForwardShapeObservation.isActive
            ? CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: inputs.dim(0), sequenceWidth: inputs.dim(1)) : nil
        defer { shapeCall?.end() }
        precondition(
            payload.nextLayer >= 0 && payload.nextLayer < layerCount,
            "Qwen4 prefill slice carry has no layers left")
        let sliceStart = payload.nextLayer
        let end = min(
            layerCount, payload.nextLayer + max(1, layersPerSlice))
        var residual = payload.residual
        var attentionIndex = payload.attentionIndex
        for modelLayerIndex in payload.nextLayer ..< end {
            let layer = layers[modelLayerIndex]
            let attentionCache: (any CBv2AttendingLayerCache)?
            if layer.isLinear {
                attentionCache = nil
            } else {
                attentionCache = attending[attentionIndex]
                precondition(
                    attentionCache!.kind.modelLayerIndex == nil
                        || attentionCache!.kind.modelLayerIndex == modelLayerIndex,
                    "Qwen4 CBv2 attention cache mapped to the wrong model layer")
                attentionIndex += 1
            }
            residual = layer.cbv2ForwardDeferred(
                residual,
                inputIds: payload.tokens,
                modelLayerIndex: modelLayerIndex,
                attentionCache: attentionCache,
                recurrentState: recurrentState,
                positionIds: positionIds,
                captureRecurrentWindow: false,
                moeTailRows: modelLayerIndex == layerCount - 1 ? payload.lastLayerTailRows : 0,
                promptTail: payload.lastLayerTailRows > 0 && !payload.forMTPHistory,
                decodePLE: false,
                submitFirstMixer: nil,
                preparedInput: nil,
                attentionBranch: nil,
                expertsInput: nil,
                mixerHold: nil)
        }
        payload.residual = residual
        payload.nextLayer = end
        payload.attentionIndex = attentionIndex
        state.evaluationRoots = Self.prefillSliceRoots(residual)
        if cbv2LayerSliceDebug {
            FileHandle.standardError.write(
                Data(
                    "[q14-model-slice] startLayer=\(sliceStart) end=\(end) total=\(layerCount) width=\(inputs.dim(1)) mtp=\(forMTPHistory) finished=\(end == layerCount)\n"
                        .utf8))
        }
        if end < layerCount {
            let hold: MLXArray
            switch residual {
            case .hidden(let hidden):
                hold = hidden[0..., -1, 0 ..< 1]
            case .pending(let branch, _, _):
                hold = branch[0..., -1, 0 ..< 1]
            }
            return (hold, nil, false)
        }
        guard let lastLayer = layers.last else {
            preconditionFailure("Qwen4 model has no layers")
        }
        let residualHidden: MLXArray
        if payload.lastLayerTailRows > 0, Qwen4ExpLastLayerTail.mixVerified,
            Qwen4ExpPromptTailHead.enabledInProcess, Qwen4ExpLastLayerTail.mlpTailEnabled,
            case .pending(let branch, let hyper, let injection) = residual,
            hyper.dim(1) > payload.lastLayerTailRows
        {
            let start = hyper.dim(1) - payload.lastLayerTailRows
            residualHidden = lastLayer.materialize(
                .pending(
                    branch: branch[0..., start..., 0...],
                    hyper: hyper[0..., start..., 0...],
                    injection: injection[0..., start..., 0...]))
        } else {
            residualHidden = lastLayer.materialize(residual)
        }
        let mixed = Qwen4ExpDecodeProfile.stage("final_hc") {
            if payload.lastLayerTailRows > 0, Qwen4ExpLastLayerTail.mixVerified,
                Qwen4ExpPromptTailHead.enabledInProcess,
                residualHidden.dim(1) > payload.lastLayerTailRows
            {
                return inner.hyperConnectionMixer.mix(
                    residualHidden[0..., (residualHidden.dim(1) - payload.lastLayerTailRows)..., 0...])
            }
            return inner.hyperConnectionMixer.mix(residualHidden)
        }
        if payload.forMTPHistory {
            let lastRow = mixed[0..., (mixed.dim(1) - 1)..., 0...]
            switch requirement {
            case .evaluationOnly:
                return (lastRow[0..., 0..., 0 ..< 1], residualHidden, true)
            case .lastPositionLogits:
                return (headLogits(lastRow), residualHidden, true)
            }
        }
        switch requirement {
        case .evaluationOnly:
            return (mixed[0..., -1, 0 ..< 1], nil, true)
        case .lastPositionLogits:
            return (headLogits(mixed[0..., -1, 0...]), nil, true)
        }
    }

    private static func prefillSliceRoots(
        _ residual: Qwen4ExpDecoderLayer.Residual
    ) -> [MLXArray] {
        switch residual {
        case .hidden(let hidden):
            return [hidden]
        case .pending(let branch, let hyper, let injection):
            return [branch, hyper, injection]
        }
    }
}

extension Qwen4ExpModel: CBv2RecurrentLayerSlicedPrefillForwardable {
    public var cbv2PrefillSliceLayerCount: Int {
        languageModel.cbv2PrefillSliceLayerCount
    }

    public func cbv2RecurrentPrefillSlice(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        state: CBv2PrefillSliceState,
        layersPerSlice: Int,
        forMTPHistory: Bool,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, lastHidden: MLXArray?, finished: Bool) {
        languageModel.cbv2RecurrentPrefillSlice(
            inputs, cache: cache, recurrentState: recurrentState,
            positionIds: positionIds, state: state, layersPerSlice: layersPerSlice,
            forMTPHistory: forMTPHistory, requirement: requirement)
    }
}
