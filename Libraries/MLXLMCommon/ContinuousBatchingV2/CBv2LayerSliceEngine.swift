// CBv2LayerSliceEngine.swift
//
// Engine-side layer-sliced prompt prefill (Q14, default OFF). A prompt chunk
// keep its exact fixed-grid token range; its forward is split into slices of
// `DARKBLOOM_QWEN4_PREFILL_SLICE_LAYERS` model layers, one slice per engine
// step beside the step's decode rows. The pending continuation rows ride the
// same mixed/MTP step graph so decoders never wait for a whole chunk.

import Foundation
import MLX

enum CBv2LayerSlicedPrefillConfig {
    static let layersFlag = "DARKBLOOM_QWEN4_PREFILL_SLICE_LAYERS"
    static let pendingFlag = "DARKBLOOM_QWEN4_PREFILL_SLICE_PENDING_ROWS"

    static let layers: Int = {
        guard
            let raw = ProcessInfo.processInfo.environment[layersFlag]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return 0 }
        return min(value, 1 << 10)
    }()

    static let maxPendingChunks: Int = {
        guard
            let raw = ProcessInfo.processInfo.environment[pendingFlag]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return 1 }
        return min(value, 8)
    }()
}

public let cbv2LayerSliceDebug: Bool =
    ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_SLICE_DEBUG"] == "1"
public func cbv2LayerSliceLog(_ text: String) {
    if cbv2LayerSliceDebug {
        FileHandle.standardError.write(Data("[q14-slice] \(text)\n".utf8))
    }
}

struct CBv2PendingPrefillSlice {
    let arrival: UInt64
    let preemptions: Int
    let start: Int
    let count: Int
    let chunkSamples: Bool
    let forMTPHistory: Bool
    let state: CBv2PrefillSliceState

    func owns(_ rec: CBv2ScheduledRequest) -> Bool {
        rec.arrivalSeq == arrival && rec.preemptionCount == preemptions
            && rec.numComputedTokens - count == start
    }
}

extension EngineLoopV2 {
    var layerSlicingModel: (any CBv2LayerSlicedPrefillSteppableModel)? {
        guard CBv2LayerSlicedPrefillConfig.layers > 0,
            let sliced = model as? any CBv2LayerSlicedPrefillSteppableModel,
            sliced.cbv2PrefillLayerCount > 1,
            CBv2LayerSlicedPrefillConfig.layers < sliced.cbv2PrefillLayerCount
        else { return nil }
        return sliced
    }

    var layerSlicePerStep: Int { CBv2LayerSlicedPrefillConfig.layers }

    /// A row is sliceable only on the plain text prompt path: no multimodal
    /// spans, explicit positions, prefix reuse plan, MTP verify adoption or
    /// deferred host fills. Everything else keeps the parent forward.
    func layerSliceEligible(
        rec: CBv2ScheduledRequest, hasMultimodal: Bool, hasPositions: Bool,
        count: Int, hasDecodeCompany: Bool
    ) -> Bool {
        guard layerSlicingModel != nil, hasDecodeCompany, count > 1, !hasMultimodal,
            !hasPositions,
            rec.prefixReusePlan == nil, rec.request.positionState == nil,
            hybridPrefixCache == nil, completeCheckpointCapture == nil,
            CBv2MTPCopyPrefixScope.current == nil,
            CBv2DeferredHostFill.current == nil,
            recurrentStates[rec.id] != nil
        else { return false }
        return true
    }

    func pruneStalePrefillSlices() {
        guard !pendingPrefillSlices.isEmpty else { return }
        for (id, pending) in pendingPrefillSlices {
            let valid: Bool
            if let rec = scheduler.record(for: id), case .running = rec.status,
                rec.numComputedTokens > 0,
                pending.owns(rec),
                scheduler.layerSlicedPrefillPending.contains(id),
                kvStates[id] != nil, recurrentStates[id] != nil
            {
                valid = true
            } else {
                valid = false
            }
            if !valid {
                cbv2LayerSliceLog("prune start=\(pending.start) count=\(pending.count)")
                pendingPrefillSlices.removeValue(forKey: id)
                scheduler.layerSlicedPrefillPending.remove(id)
            }
        }
    }

    /// Run one slice of `rec`'s current prompt chunk. Returns the slice's
    /// output handle (the normal chunk output once `finished`), the MTP
    /// history hidden on the final MTP slice, the recurrent transaction to
    /// commit with this step, and the evaluation roots for cache/residual
    /// state carried to the next slice.
    func runLayerSliceForward(
        rec: CBv2ScheduledRequest,
        inputs: MLXArray,
        caches: [CBv2AttendingLayerCache],
        positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement,
        forMTPHistory: Bool,
        start: Int,
        count: Int,
        chunkSamples: Bool
    ) throws -> (
        output: MLXArray, lastHidden: MLXArray?, finished: Bool,
        evaluation: CBv2RecurrentStateEvaluation, roots: [MLXArray]
    ) {
        guard let sliced = layerSlicingModel else {
            preconditionFailure("CBv2 layer-sliced prefill reached an unsupported model")
        }
        flushDeferredRecurrentCommits()
        guard let recurrentState = recurrentStates[rec.id] else {
            preconditionFailure("CBv2 layer-sliced prefill missing recurrent state")
        }
        let evaluation: CBv2RecurrentStateEvaluation
        do {
            evaluation = try recurrentState.bind()
        } catch {
            preconditionFailure("CBv2 layer-sliced prefill recurrent bind failed: \(error)")
        }
        let pending: CBv2PendingPrefillSlice
        if let existing = pendingPrefillSlices[rec.id] {
            guard existing.owns(rec), existing.start == start, existing.count == count,
                existing.chunkSamples == chunkSamples
            else {
                throw CBv2RecurrentStateError.lifecycleViolation(
                    "layer-sliced prefill continuation changed owner or range")
            }
            pending = existing
        } else {
            pending = CBv2PendingPrefillSlice(
                arrival: rec.arrivalSeq, preemptions: rec.preemptionCount,
                start: start, count: count, chunkSamples: chunkSamples,
                forMTPHistory: forMTPHistory, state: CBv2PrefillSliceState())
            pendingPrefillSlices[rec.id] = pending
            scheduler.layerSlicedPrefillPending.insert(rec.id)
        }
        cbv2LayerSliceLog("run start=\(start) count=\(count) cont=\(pendingPrefillSlices[rec.id] != nil) req=\(requirement) mtp=\(forMTPHistory)")
        let forward: (output: MLXArray, lastHidden: MLXArray?, finished: Bool)
        do {
            forward = try withQwen4PositionScope(ids: [rec.id], positionIds: positionIds) {
                try checkedModelForward(phase: .prefill) {
                    sliced.forwardPrefillSlice(
                        tokens: inputs, caches: caches, recurrentState: [evaluation],
                        positionIds: positionIds, state: pending.state,
                        layersPerSlice: layerSlicePerStep,
                        forMTPHistory: pending.forMTPHistory, requirement: requirement)
                }
            }
        } catch {
            pendingPrefillSlices.removeValue(forKey: rec.id)
            scheduler.layerSlicedPrefillPending.remove(rec.id)
            throw error
        }
        let roots = pending.state.evaluationRoots
        let recurrentRoots: [MLXArray]
        do {
            try evaluation.stageUnchangedLayersForLayerSlice()
            recurrentRoots = try evaluation.evaluate()
        } catch {
            pendingPrefillSlices.removeValue(forKey: rec.id)
            scheduler.layerSlicedPrefillPending.remove(rec.id)
            throw error
        }
        if forward.finished {
            pendingPrefillSlices.removeValue(forKey: rec.id)
            scheduler.layerSlicedPrefillPending.remove(rec.id)
        }
        return (forward.output, forward.lastHidden, forward.finished, evaluation, roots + recurrentRoots)
    }
}
