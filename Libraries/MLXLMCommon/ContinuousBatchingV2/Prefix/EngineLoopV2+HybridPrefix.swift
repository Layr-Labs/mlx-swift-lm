import Foundation
import MLX

package protocol CBv2CheckpointHostHistoryRestoring {
    func restoreHostHistory(_ prefix: ArraySlice<Int>, requestState: any CBv2MTPRequestState)
}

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
        for (id, range, boundary) in step.checkpointRanges {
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
            if let completeCheckpointCapture, completeCheckpointCapture.terminalGeneratedEnabled,
                step.mtpRound == nil, completeCheckpointCapture.codec.assistant == nil,
                completeCheckpointCapture.codec.contiguousLayout == nil,
                !completeCheckpointCapture.codec.isNativePagedHistorical,
                !completeCheckpointCapture.codec.isNativePagedGLM5Next,
                !completeCheckpointCapture.codec.historicalRecurrent,
                completeCheckpointCapture.codec.glm5NextLayout == nil,
                rec.request.multimodal == nil,
                rec.request.hybridPrefixIdentity == nil,
                geometry.permitsGeneratedBoundary(
                    range: range, promptLength: rec.request.promptTokens.count,
                    chunkGrid: recurrentCheckpointChunkGrid),
                rec.tokens.count == range.upperBound,
                !step.packedPrefixRows.contains(id),
                rec.request.permitsDurableHybridCheckpoint(layerKinds: layerKinds)
            {
                if let layers = recurrentStates[id]?.confirmedStateSnapshot() {
                    roots.append(
                        contentsOf: completeCheckpointCapture.capture(
                            requestID: id, position: range.upperBound,
                            chunkSize: cap > 1
                                ? cap
                                : CBv2RecurrentCheckpointGeometry.recurrentCheckpointStrideTokens,
                            layers: layers, assistantState: nil,
                            rowStates: kvStates[id] ?? [],
                            mediaIdentity: rec.request.hybridPrefixIdentity,
                            mediaTargetOnly: rec.request.usesTargetOnlyMediaCheckpoint,
                            hintTokens: rec.request.prefixCheckpointTargetTokens,
                            resumedAt: rec.prefixReusePlan?.matchedBoundary ?? 0,
                            prefix: .init(
                                tokens: rec.tokens,
                                cacheSalt: rec.request.checkpointCacheSalt),
                            terminalGenerated: true))
                }
                continue
            }
            let wasArmed = geometry.isArmed
            // The cap is provenance for the manifest; the boundary rule is
            // position alignment alone, whatever chunk produced the range,
            // unless the model's prefill output depends on the partition.
            // Set only while the canonical grid is on (`canonicalPartition`).
            let partition = rec.canonicalPartition
            let capture = geometry.record(
                range: range, cap: cap, promptLength: rec.request.promptTokens.count,
                packed: step.packedPrefixRows.contains(id),
                chunkGrid: recurrentCheckpointChunkGrid, partition: partition)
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
            let captureBoundary =
                capture
                && CBv2PrefixCheckpointStride.current.admits(
                    boundary: range.upperBound, chunk: recurrentCheckpointChunkGrid ?? cap,
                    promptLength: rec.request.promptTokens.count,
                    forkTarget: rec.request.prefixCheckpointTargetTokens)
            let promptEndSubBlock = CBv2RecurrentCheckpointGeometry.shouldCapturePromptEndSubBlock(
                geometry: geometry, range: range, cap: cap,
                promptLength: rec.request.promptTokens.count,
                chunkGrid: recurrentCheckpointChunkGrid,
                enabled: CBv2HybridPrefixCache.promptEndSubBlockDefaultEnabled,
                boundaryCaptured: captureBoundary)
            guard captureBoundary || promptEndSubBlock,
                let layers = boundary?.layers ?? recurrentStates[id]?.confirmedStateSnapshot()
            else { continue }
            if captureBoundary, let completeCheckpointCapture,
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
                        assistantCheckpoint: boundary?.assistant,
                        rowStates: kvStates[id] ?? [],
                        maximumPooledIndexBlocks: boundary?.pooledIndexBlocks ?? .max,
                        mediaIdentity: rec.request.hybridPrefixIdentity,
                        mediaTargetOnly: rec.request.usesTargetOnlyMediaCheckpoint,
                        hintTokens: rec.request.prefixCheckpointTargetTokens,
                        resumedAt: rec.prefixReusePlan?.matchedBoundary ?? 0,
                        nativeWork: nativeCaptureWork,
                        prefix: .init(
                            tokens: rec.request.promptTokens,
                            cacheSalt: rec.request.checkpointCacheSalt)))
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
                    let checkpoint = boundary?.assistant
                        ?? drafter.capturePrefixCheckpoint(
                            requestState: observation.assistantState,
                            targetInputCount: range.upperBound)
                else { continue }
                assistant = checkpoint
            }
            guard
                let qwen4 = try? CBv2HybridQwen4State.snapshot(
                    model: model, layerKinds: layerKinds, rows: kvStates[id] ?? [],
                    position: range.upperBound,
                    maximumPooledBlocks: boundary?.pooledIndexBlocks ?? .max)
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
                        && rec.request.qualifiesForSharedMediaPrefixReuse
                        ? rec.request.hybridMediaFirstTokenOffset : nil,
                    allowsSubBlockBoundary: promptEndSubBlock || partition != nil))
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
            let position = checkpoint.position
            guard let assistantCheckpoint = checkpoint.assistant,
                let drafter = mtp.drafter as? any CBv2MTPPrefixCheckpointDrafter,
                let assistant = drafter.restorePrefixCheckpoint(assistantCheckpoint)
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
            // Both tiers have authenticated these tokens. Replay before any suffix observation.
            if assistantCheckpoint.targetInputCount == position,
                request.promptTokens.count >= position
            {
                let prefix = request.promptTokens.prefix(position)
                if let observer = drafter as? any CBv2CheckpointHostHistoryRestoring {
                    observer.restoreHostHistory(prefix, requestState: assistant)
                } else {
                    drafter.observeCommittedHostTokens(
                        prefix, startingAt: 0, requestState: assistant)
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
        // An Exact Turn Continuation keeps what it finished: a cancelled one
        // publishes its staged grid boundaries, each a complete exact state,
        // with the prompt cut at the deepest of them.
        if !hasComplete, rec.request.isContinuation, case .cancelled = reason,
            let cache = hybridPrefixCache,
            let highest = cache.highestStagedPosition(requestID: rec.id),
            highest > 0, highest <= min(rec.numComputedTokens, rec.request.promptTokens.count),
            rec.request.permitsHybridCheckpoint(
                layerKinds: layerKinds, causalMedia: causalMediaCheckpoints)
        {
            var partial = CBv2DonationIntent(
                requestID: rec.id, tokens: Array(rec.request.promptTokens.prefix(highest)),
                cacheSalt: rec.request.checkpointCacheSalt,
                receiptID: rec.request.prefixCacheReceiptID)
            partial.allowsHybridPublication = true
            partial.allowsCompletePublication = false
            return partial
        }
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
        if normalFinish, hasComplete, let capture = completeCheckpointCapture,
            capture.terminalGeneratedEnabled, capture.hasTerminalCheckpoint(requestID: rec.id),
            rec.tokens.count > intent.tokens.count, rec.tokens.starts(with: intent.tokens)
        {
            // The provider needs the last sampled token after the deepest block.
            intent.confirmedTokens = rec.tokens
        }
        intent.allowsCompletePublication = hasComplete && normalFinish
        intent.allowsHybridPublication = allowsHybrid
        if allowsHybrid, CBv2Request.sharedMediaPrefixDefaultEnabled,
            rec.request.qualifiesForSharedMediaPrefixReuse,
            let first = rec.request.hybridMediaFirstTokenOffset, first > 0
        {
            intent.sharedMediaPrefix = .init(
                cacheSalt: rec.request.cacheSalt, through: first,
                mediaIdentity: rec.request.hybridPrefixIdentity)
        }
        return intent
    }
}
