import Foundation
import MLX

extension EngineLoopV2 {
    func captureRecurrentCheckpoints(_ step: CBv2InFlightStep) {
        guard hybridPrefixCache != nil || completeCheckpointCapture != nil else { return }
        // Mixed historical + recurrent codecs capture through the historical
        // path, which owns both the boundary geometry and the state copy.
        if hybridPrefixCache == nil, completeCheckpointCapture?.codec.historicalRecurrent == true {
            return
        }
        var nativeCaptureWork: CBv2NativeCompletePrefixWork?
        defer { nativeCaptureWork?.finishAfterDroppingConsumers() }
        var roots: [MLXArray] = []
        for (id, range) in step.computedRanges {
            recurrentGeometryObserverForTesting?(
                id, range, step.recurrentCheckpointChunkSizes[id],
                step.packedPrefixRows.contains(id), "range", "")
            guard !step.discard.contains(id), step.recurrentEvaluations[id] != nil,
                let rec = scheduler.record(for: id),
                rec.request.permitsHybridCheckpoint(
                    layerKinds: layerKinds, causalMedia: causalMediaCheckpoints),
                rec.preemptionCount == 0,
                let cap = step.recurrentCheckpointChunkSizes[id]
            else { continue }
            var geometry = recurrentCheckpointGeometry[id] ?? .init()
            let wasArmed = geometry.isArmed
            let boundaryAlignment =
                prefillRowInvarianceRows > 0
                ? CBv2PrefillRowInvariance.promptCutAlignment : nil
            // The cap is provenance for the manifest; the boundary rule is
            // position alignment alone, whatever chunk produced the range,
            // unless the model's prefill output depends on the partition.
            let capture = geometry.record(
                range: range, cap: cap, promptLength: rec.request.promptTokens.count,
                packed: step.packedPrefixRows.contains(id),
                chunkGrid: recurrentCheckpointChunkGrid,
                boundaryAlignment: boundaryAlignment)
            recurrentCheckpointGeometry[id] = geometry
            if !geometry.isArmed { rec.shortCheckpointCaptureDisarmed = true }
            recurrentGeometryObserverForTesting?(
                id, range, cap, step.packedPrefixRows.contains(id), "record",
                capture ? "capture" : (geometry.isArmed ? "skip" : "disarm"))
            // A packed range disarms this donor for the rest of its prompt
            // (the geometry never re-arms), so the armed-to-disarmed edge
            // fires at most once per request: the provider's counter reads
            // requests, not ranges. Geometry disarms are not reported.
            if wasArmed, !geometry.isArmed, geometry.disarmReason == .packed {
                completeCheckpointCapture?.store.recordRecurrentCaptureDisarmed(
                    packedAt: range.lowerBound)
            }
            let promptEndSubBlock = CBv2RecurrentCheckpointGeometry.shouldCapturePromptEndSubBlock(
                geometry: geometry, range: range, cap: cap,
                promptLength: rec.request.promptTokens.count,
                chunkGrid: recurrentCheckpointChunkGrid,
                enabled: CBv2HybridPrefixCache.promptEndSubBlockDefaultEnabled
                    && CBv2PrefillRowInvariance.allowsPromptEndSubBlock(
                        rows: prefillRowInvarianceRows,
                        promptEnd: rec.request.promptTokens.count),
                boundaryCaptured: capture)
            guard capture || promptEndSubBlock,
                let layers = recurrentStates[id]?.confirmedStateSnapshot()
            else { continue }
            if capture, let completeCheckpointCapture,
                !completeCheckpointCapture.codec.historicalRecurrent,
                range.upperBound < rec.request.promptTokens.count,
                rec.request.permitsDurableHybridCheckpoint(layerKinds: layerKinds)
            {
                // Export refuses a checkpoint at the prompt end (it needs a
                // token after it), so a terminal capture could only be
                // staged but never written. The historical path filters
                // `< promptTokens.count` the same way; the resident bank below
                // keeps the endpoint and mirrors L1 RAM alongside L2 SSD.
                if completeCheckpointCapture.codec.isNativePagedGLM5Next, nativeCaptureWork == nil {
                    do {
                        nativeCaptureWork = try completeCheckpointCapture.nativeWorkFactory?(nil)
                        guard nativeCaptureWork != nil else {
                            throw CBv2NativeShutdownError.unsupportedConsumer
                        }
                        try nativeCaptureWork?.captureCurrentStreams()
                    } catch {
                        failNativeCompletion(.nativeWorkFailed)
                        return
                    }
                }
                let assistantState = step.mtpRound?.committedObservationRows.first(where: {
                    $0.id == id
                })?.assistantState
                roots.append(
                    contentsOf: completeCheckpointCapture.capture(
                        requestID: id, position: range.upperBound, chunkSize: cap,
                        layers: layers, assistantState: assistantState,
                        rowStates: kvStates[id] ?? [],
                        mediaIdentity: rec.request.hybridPrefixIdentity,
                        mediaTargetOnly: rec.request.usesTargetOnlyMediaCheckpoint,
                        hintTokens: rec.request.prefixCheckpointTargetTokens,
                        resumedAt: rec.prefixReusePlan?.matchedBoundary ?? 0,
                        nativeWork: nativeCaptureWork,
                        prefix: .init(
                            tokens: rec.request.promptTokens,
                            cacheSalt: rec.request.checkpointCacheSalt),
                        boundaryAlignment: boundaryAlignment))
            }
            // The durable codec already owns the loaded recurrent geometry.
            // Resolve the resident codec's spec only for an actual capture:
            // native model getters may build dtype-probe graphs, so reading
            // them on every decode finalization adds work without a checkpoint.
            guard let cache = hybridPrefixCache,
                let spec = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec
            else { continue }
            var assistant: (any CBv2MTPPrefixCheckpoint)?
            if let mtp, mtp.tracksPersistentHistory, !rec.request.usesTargetOnlyMediaCheckpoint {
                guard let drafter = mtp.drafter as? any CBv2MTPPrefixCheckpointDrafter,
                    let observation = step.mtpRound?.committedObservationRows.first(where: {
                        $0.id == id
                    }),
                    let checkpoint = drafter.capturePrefixCheckpoint(
                        requestState: observation.assistantState, targetInputCount: range.upperBound
                    )
                else { continue }
                assistant = checkpoint
            }
            guard
                let qwen4 = try? CBv2HybridQwen4State.snapshot(
                    model: model, layerKinds: layerKinds, rows: kvStates[id] ?? [],
                    position: range.upperBound)
            else { continue }
            roots.append(
                contentsOf: cache.capture(
                    requestID: id, position: range.upperBound, chunkSize: cap,
                    spec: spec, layers: layers, assistant: assistant, qwen4: qwen4,
                    mediaIdentity: rec.request.hybridPrefixIdentity,
                    mediaTargetOnly: rec.request.usesTargetOnlyMediaCheckpoint,
                    mediaSideStateRequired: !causalMediaCheckpoints,
                    mediaFirstTokenOffset:
                        CBv2Request.sharedMediaPrefixDefaultEnabled
                        ? rec.request.hybridMediaFirstTokenOffset : nil,
                    allowsSubBlockBoundary: promptEndSubBlock,
                    boundaryAlignment: boundaryAlignment))
        }
        // Detach on the sole evaluator of the live graph. Publication/drop
        // may then wait for these events on another queue without a graph race.
        if !roots.isEmpty {
            if completeCheckpointCapture != nil {
                do {
                    try nativeCaptureWork?.retain(arrays: roots)
                    try withError { asyncEval(roots) }
                } catch {
                    nativeCaptureWork?.requiredCompletionFailed()
                    for id in step.computedRanges.keys { discardHybridCheckpoints(id) }
                }
            } else {
                asyncEval(roots)
            }
        }
    }

    func adoptRecurrentCheckpoint(_ checkpoint: CBv2RecurrentCheckpoint, requestID: CBv2RequestID)
        throws
    {
        guard let request = scheduler.record(for: requestID)?.request,
            checkpoint.isMediaCompatible(with: request),
            request.permitsHybridCheckpoint(
                layerKinds: layerKinds, causalMedia: causalMediaCheckpoints),
            let spec = (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec,
            recurrentStates[requestID] == nil
        else { throw CBv2KVError.backendIneligible(reason: "invalid recurrent checkpoint target") }
        let recurrent = try CBv2RecurrentRequestState(
            spec: spec, adoptedCommitted: checkpoint.layers)
        let existing = recurrentStates.values.reduce(0) { Self.saturatingAdd($0, $1.byteCount) }
        let total = Self.saturatingAdd(
            backend.bytesReserved, Self.saturatingAdd(existing, recurrent.byteCount))
        guard total <= backend.bytesCapacity else {
            try recurrent.release()
            throw CBv2KVError.capacityExhausted(
                needed: recurrent.byteCount,
                available: max(0, backend.bytesCapacity - backend.bytesReserved - existing))
        }
        if let mtp, mtp.tracksPersistentHistory, !checkpoint.mediaTargetOnly {
            guard let checkpoint = checkpoint.assistant,
                let drafter = mtp.drafter as? any CBv2MTPPrefixCheckpointDrafter,
                let assistant = drafter.restorePrefixCheckpoint(checkpoint)
            else {
                try recurrent.release()
                throw CBv2KVError.backendIneligible(
                    reason: "assistant checkpoint cannot be restored")
            }
            // A restored donor keeps capturing deeper boundaries, as a cold
            // one does (`mtpTakeHistoryState` installs at its first
            // observation): the context is installed once, before any suffix
            // observation, and checks the restored tokens against the prompt.
            if request.allowsSharedPrefixCache,
                let historical = completeCheckpointCapture?.codec.assistant
                    as? any CBv2HistoricalMTPPrefixCheckpointCoding,
                historical as AnyObject === mtp.drafter as AnyObject
            {
                do {
                    try historical.installPrefixCaptureContext(
                        requestState: assistant, promptTokens: request.promptTokens)
                } catch {
                    mtp.releaseDetachedAssistantState(assistant)
                    try recurrent.release()
                    throw CBv2KVError.backendIneligible(
                        reason: "restored assistant prefix does not match the prompt")
                }
            }
            mtp.restoreAssistantState(assistant, for: requestID)
        } else if checkpoint.assistant != nil {
            try recurrent.release()
            throw CBv2KVError.backendIneligible(
                reason: "unexpected assistant checkpoint on target-only media")
        }
        recurrentStates[requestID] = recurrent
        recurrentCheckpointGeometry[requestID] = .init(
            position: checkpoint.position, chunkSize: checkpoint.chunkSize)
    }

    func hybridPublicationIntent(for rec: CBv2ScheduledRequest, reason: CBv2FinishReason)
        -> CBv2DonationIntent?
    {
        let hasComplete = completeCheckpointCapture?.hasCheckpoints(requestID: rec.id) == true
        let hasHybrid = hybridPrefixCache?.hasStagedCheckpoints(requestID: rec.id) == true
        guard hasComplete || hasHybrid else { return nil }
        let normalFinish: Bool
        switch reason {
        case .stop, .length: normalFinish = rec.generatedTokenCount > 0
        case .cancelled, .error, .terminal: normalFinish = false
        }
        let allowsHybrid =
            hasHybrid && normalFinish
            && rec.request.permitsHybridCheckpoint(
                layerKinds: layerKinds, causalMedia: causalMediaCheckpoints)
        guard hasComplete || allowsHybrid else { return nil }
        var intent = CBv2DonationIntent(
            requestID: rec.id, tokens: rec.request.promptTokens,
            cacheSalt: rec.request.checkpointCacheSalt,
            receiptID: rec.request.prefixCacheReceiptID)
        intent.allowsCompletePublication = hasComplete && normalFinish
        intent.allowsHybridPublication = allowsHybrid
        if allowsHybrid, CBv2Request.sharedMediaPrefixDefaultEnabled,
            rec.request.usesTargetOnlyMediaCheckpoint,
            let first = rec.request.hybridMediaFirstTokenOffset, first > 0
        {
            intent.sharedMediaPrefix = .init(cacheSalt: rec.request.cacheSalt, through: first)
        }
        return intent
    }
}
