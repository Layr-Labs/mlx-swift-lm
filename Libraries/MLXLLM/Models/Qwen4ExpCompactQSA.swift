import Foundation
import MLX
import MLXLMCommon

#if canImport(os)
import os
#endif

/// Native selected-page read profile. Sparse selection and Steel attention arithmetic
/// remain the existing implementation; only KV row materialization/addressing
/// changes. No alternate SDPA and no split-K reduction are used.
enum Qwen4ExpCompactQSA {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_PAGED_SELECTED"
    static let slotsPerQuery = 512 * 4 + 3

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        ["1", "true", "yes", "on"].contains(
            environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                ?? "1")
    }

    /// `DARKBLOOM_QWEN4_QSA_FUSED_GATHER`: the selected K/V rows are copied
    /// by one gather that computes each slot's token from the selected blocks
    /// itself (`CBv2Qwen4SelectedKVCache.qwen4UpdateAndGatherSelectedBlocks`)
    /// instead of `tokenIndices`' MLX ops plus a zero-filled destination. The
    /// same rows (the Steel kernels' slot rules), so the same attention bits.
    /// `qwen4_moe` only; on unless `0/false/no/off`. Read once.
    static let fusedGatherEnvFlag = "DARKBLOOM_QWEN4_QSA_FUSED_GATHER"
    static let fusedGatherEnabledInProcess: Bool = fusedGatherEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func fusedGatherEnabled(environment: [String: String]) -> Bool {
        let raw = environment[fusedGatherEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    static func fusedGatherApplies(
        modelType: String, enabled: Bool = fusedGatherEnabledInProcess
    ) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// `DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY`: a verify window of 2 ... 6 rows
    /// past the budget takes this path even when its `width * 2051` slots
    /// reach the context (`isSparsityWin` false, e.g. W >= 3 at 4.4K), instead
    /// of the gathered prefill path. Each row keeps a solo decode's selection
    /// and attention arithmetic (`Qwen4ExpCompactVerifyTests`). sd2 p4k5 MTP:
    /// 184.4 -> 194.5 tok/s, a 3-row round 12.6 -> 11.6 ms (lanes/DECODE.md
    /// qd_s4r). `qwen4_moe` only; on unless `0/false/no/off`. Read once.
    static let compactVerifyEnvFlag = "DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY"
    static let compactVerifyEnabledInProcess: Bool = compactVerifyEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func compactVerifyEnabled(environment: [String: String]) -> Bool {
        let raw = environment[compactVerifyEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    static func compactVerifyApplies(
        modelType: String, enabled: Bool = compactVerifyEnabledInProcess
    ) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    static func eligible(offset: Int, width: Int) -> Bool {
        (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).contains(width)
            && Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offset, compressRatio: 4, tokenBudget: 2048)
    }

    static func isSparsityWin(offset: Int, width: Int) -> Bool {
        eligible(offset: offset, width: width) && width * slotsPerQuery < offset + width
    }

    /// Historical geometry for eligibility checks. Dispatch also requires the 7/8 opt-in.
    static let tiledSuffixMaxQueryTokens = 64
    static let tiledSuffixMinOffset = Qwen4ExpGatheredQSA.verifyMinKeyTokensDefault

    /// Opt in to compact verify micro-batches for 7 or 8 tokens past the QSA budget.
    static let wideVerifyTiledEnvFlag = "DARKBLOOM_QWEN4_QSA_COMPACT_VERIFY_TILE78"
    static let longSuffixKey = "DARKBLOOM_QWEN4_QSA_COMPACT_LONG_SUFFIX"

    /// Keep the RC3 7/8 override separate from the historical warm-suffix threshold.
    static func longSuffixRequested(
        offset: Int, width: Int, modelType: String, gpu: String, architecture: String,
        environment: [String: String]
    ) -> Bool {
        guard environment[longSuffixKey] == "1", environment[wideVerifyTiledEnvFlag] == nil,
            Qwen4ExpProductionArms.qualifies(modelType: modelType, gpu: gpu),
            architecture == Qwen4ExpProductionArms.qualifiedArchitecture,
            offset <= Int.max - tiledSuffixMaxQueryTokens
        else { return false }
        return tiledSuffixEligible(offset: offset, width: width, environment: environment)
    }

    static func wideVerifyTiledEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[wideVerifyTiledEnvFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    /// Check the historical sparsity threshold or the explicit 7/8 override.
    static func tiledSuffixEligible(
        offset: Int, width: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        if width > Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens
            && width <= tiledSuffixMaxQueryTokens
            && offset >= tiledSuffixMinOffset
            && Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offset, compressRatio: 4, tokenBudget: 2048)
            && width * slotsPerQuery < offset + width
        {
            return true
        }
        guard width == 7 || width == 8 else { return false }
        guard wideVerifyTiledEnabled(environment: environment) else { return false }
        return Qwen4ExpGatheredQSA.decodeCrossesBudget(
            offset: offset, compressRatio: 4, tokenBudget: 2048)
    }

    /// Exact physical rows for Steel's fixed 2,051-slot loop, one packed bank
    /// per query. Preserve duplicate/order semantics; invalid tail slots are
    /// zero-filled, while the attention kernel still masks ABSOLUTE positions.
    static func tokenIndices(selected: MLXArray, offset: Int, keyTokens: Int) -> MLXArray {
        let width = selected.dim(1)
        precondition(
            selected.shape == [1, width, 512] && offset >= 0 && offset + width <= keyTokens)
        let positions = Qwen4ExpGatheredQSA.int32Range(offset, offset + width).reshaped([
            1, width, 1,
        ])
        let counts = floorDivide(positions + 1, 4)
        let expanded =
            (selected.asType(.int32).reshaped([1, width, 512, 1]) * Int32(4)
            + Qwen4ExpGatheredQSA.int32Range(4).reshaped([1, 1, 1, 4]))
            .reshaped([1, width, 2048])
        let validSlots =
            Qwen4ExpGatheredQSA.int32Range(2048).reshaped([1, 1, 2048])
            .< minimum(counts, MLXArray(Int32(512))) * Int32(4)
        let validBlocks =
            validSlots .&& (expanded .>= 0) .&& (expanded .< Int32(keyTokens))
            .&& (expanded .<= positions)
        let tail = counts * Int32(4) + Qwen4ExpGatheredQSA.int32Range(3).reshaped([1, 1, 3])
        let validTail = (tail .< Int32(keyTokens)) .&& (tail .<= positions)
        return concatenated(
            [
                MLX.where(validBlocks, expanded, MLXArray(Int32(-1))),
                MLX.where(validTail, tail, MLXArray(Int32(-1))),
            ], axis: -1
        ).reshaped([-1])
    }

    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        indexQueries: MLXArray, cache: any CBv2Qwen4SelectedKVCache,
        offset: Int, indexerHeadDim: Int,
        indexKeyNorm: (MLXArray) -> MLXArray,
        applyIndexRope: (MLXArray, MLXArray) -> MLXArray,
        fusedKey: Qwen4ExpPooledKeyKernel.Source? = nil,
        decodeSelector: Bool = false,
        selectorV2: Bool = false,
        modelType: String = "",
        fusedGather: Bool = false,
        decodeCore: Bool = false,
        decodeQK: Bool = false,
        incrementalDecode: Bool = false,
        compactVerify: Bool = false,
        pooledInPlace: Bool = false,
        selectorRefresh: Bool = false,
        overlayActive: Bool = false,
        overlayBatch: Bool = false,
        qsaGQA8Depad: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        attendImpl(
            queries: queries, keys: keys, values: values, indexQueries: indexQueries,
            cache: cache, offset: offset, indexerHeadDim: indexerHeadDim,
            indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope,
            fusedKey: fusedKey,
            decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
            fusedGather: fusedGather,
            decodeCore: decodeCore, decodeQK: decodeQK, incrementalDecode: incrementalDecode,
            compactVerify: compactVerify, pooledInPlace: pooledInPlace,
            selectorRefresh: selectorRefresh,
            overlayActive: overlayActive, overlayBatch: overlayBatch, qsaGQA8Depad: qsaGQA8Depad,
            gate: nil,
            environment: environment)?.output
    }

    /// `attend` with the QSA output gate offered to the native PV kernel
    /// (`DARKBLOOM_QWEN4_QSA_GATE_FUSED`). When `gated` is true the returned
    /// output already has the gate applied; otherwise the caller applies it.
    static func attendGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        indexQueries: MLXArray, cache: any CBv2Qwen4SelectedKVCache,
        offset: Int, indexerHeadDim: Int,
        indexKeyNorm: (MLXArray) -> MLXArray,
        applyIndexRope: (MLXArray, MLXArray) -> MLXArray,
        fusedKey: Qwen4ExpPooledKeyKernel.Source? = nil,
        decodeSelector: Bool = false,
        selectorV2: Bool = false,
        modelType: String = "",
        fusedGather: Bool = false,
        decodeCore: Bool = false,
        decodeQK: Bool = false,
        incrementalDecode: Bool = false,
        compactVerify: Bool = false,
        pooledInPlace: Bool = false,
        selectorRefresh: Bool = false,
        overlayActive: Bool = false,
        overlayBatch: Bool = false,
        qsaGQA8Depad: Bool = false,
        gate: MLXArray,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (output: MLXArray, gated: Bool)? {
        attendImpl(
            queries: queries, keys: keys, values: values, indexQueries: indexQueries,
            cache: cache, offset: offset, indexerHeadDim: indexerHeadDim,
            indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope,
            fusedKey: fusedKey,
            decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
            fusedGather: fusedGather,
            decodeCore: decodeCore, decodeQK: decodeQK, incrementalDecode: incrementalDecode,
            compactVerify: compactVerify, pooledInPlace: pooledInPlace,
            selectorRefresh: selectorRefresh,
            overlayActive: overlayActive, overlayBatch: overlayBatch, qsaGQA8Depad: qsaGQA8Depad,
            gate: gate,
            environment: environment)
    }

    private static func attendImpl(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        indexQueries: MLXArray, cache: any CBv2Qwen4SelectedKVCache,
        offset: Int, indexerHeadDim: Int,
        indexKeyNorm: (MLXArray) -> MLXArray,
        applyIndexRope: (MLXArray, MLXArray) -> MLXArray,
        fusedKey: Qwen4ExpPooledKeyKernel.Source? = nil,
        decodeSelector: Bool = false,
        selectorV2: Bool = false,
        modelType: String = "",
        fusedGather: Bool = false,
        decodeCore: Bool = false,
        decodeQK: Bool = false,
        incrementalDecode: Bool = false,
        compactVerify: Bool = false,
        pooledInPlace: Bool = false,
        selectorRefresh: Bool = false,
        overlayActive: Bool = false,
        overlayBatch: Bool = false,
        qsaGQA8Depad: Bool = false,
        gate: MLXArray?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (output: MLXArray, gated: Bool)? {
        let width = queries.dim(2)
        if width > Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
            let tile78 =
                (width == 7 || width == 8) && wideVerifyTiledEnabled(environment: environment)
            if !tile78 {
                guard environment[longSuffixKey] == "1", compactVerify,
                    Qwen4ExpBatchedSparseQSA.pending == nil,
                    Device.defaultDevice().deviceType == .gpu,
                    longSuffixRequested(
                        offset: offset, width: width, modelType: modelType,
                        gpu: Qwen4ExpInexactOptIn.gpuName,
                        architecture: GPU.deviceInfo().architecture,
                        environment: environment)
                else { return nil }
            }
            return attendTiledSuffix(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                cache: cache, offset: offset, indexerHeadDim: indexerHeadDim,
                indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope,
                decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
                fusedGather: fusedGather,
                decodeCore: decodeCore, decodeQK: decodeQK,
                incrementalDecode: incrementalDecode, overlayActive: overlayActive,
                qsaGQA8Depad: qsaGQA8Depad,
                environment: environment
            ).map { ($0, false) }
        }
        let keyTokens = offset + width
        guard enabled(environment: environment),
            isSparsityWin(offset: offset, width: width)
                || (compactVerify && eligible(offset: offset, width: width)),
            Qwen4ExpNativeSparseGQA.steelEnabled(), !Qwen4ExpGatheredQSA.decodeGatherEnabled(),
            Qwen4ExpNativeSparseGQA.canAttend(
                queries: queries, keys: keys, values: values, selectedWidth: 512),
            cache.qwen4CanGatherSelectedKV(keys: keys, values: values)
        else { return nil }
        let overlayEligible: Bool
        if overlayActive {
            overlayEligible = Qwen4ExpPooledIndex.overlayEligible(
                width: width, selectorV2: selectorV2, decodeSelector: decodeSelector,
                matchesScoreGeometry: Qwen4ExpNativeIndexer.matchesScoreGeometry(
                    queryHeads: indexQueries.dim(2), headDim: indexerHeadDim),
                scoresEnabled: Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
                steelEnabled: Qwen4ExpSteelIndexer.isEnabled(environment: environment),
                packedScoreEnabled: Qwen4ExpDecodeSelector.packedScoreEnabled(
                    environment: environment),
                batchedDeferralActive: Qwen4ExpBatchedSparseQSA.pending != nil,
                batchedOverlay: overlayBatch)
        } else {
            overlayEligible = false
        }
        let pooled = Qwen4ExpPooledIndex.reuseOrCompute(
            cache: cache, compressRatio: 4, logicalTokens: keyTokens,
            indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope, fusedKey: fusedKey,
            incrementalDecode: incrementalDecode, overlayEligible: overlayEligible,
            overlayActive: overlayActive, pooledInPlace: pooledInPlace)
        var rowOverlay: Qwen4ExpBatchedRowOverlay?
        if overlayBatch, overlayActive, overlayEligible,
            let ov = W7FDiagnostics.overlayArgs(
                W7FDiagnostics.key(cache), owner: cache as AnyObject)
        {
            rowOverlay = Qwen4ExpBatchedRowOverlay(
                overlay: ov.overlay, baseBlocks: ov.baseBlocks, count: ov.count)
        }
        let batchOverlay = overlayBatch ? rowOverlay : nil
        // An exact multirow decode or MTP verify row (`Qwen4ExpBatchedSparseQSA`,
        // A3B, width 1 ... 6) defers its attention to the step's batch; under
        // stage B (`Qwen4ExpBatchedSparseSelect`) its selection, write and
        // gather too.
        let deferral =
            (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).contains(width)
                && fusedGather && !decodeCore && !decodeQK
            ? Qwen4ExpBatchedSparseQSA.deferral(
                queries: queries, keys: keys, values: values, cache: cache,
                selection: Qwen4ExpBatchedSparseQSA.Selection(
                    decodeSelector: decodeSelector, indexQueries: indexQueries, pooled: pooled,
                    keyTokens: keyTokens, indexerHeadDim: indexerHeadDim,
                    overlay: batchOverlay),
                environment: environment)
            : nil
        if let deferral, deferral.selects {
            let placeholder = deferral.deferSelection(
                keys: keys, values: values, queries: queries, indexQueries: indexQueries,
                pooled: pooled, offset: offset, overlay: batchOverlay)
            if width == 1 {
                Qwen4ExpQSAInvocation.recordDecode()
            } else {
                Qwen4ExpQSAInvocation.recordVerify()
            }
            Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
            return (placeholder, false)
        }
        let diagOwner: AnyObject? =
            (width == 1 && (W7FDiagnostics.anyDiagnostic || overlayActive))
            ? (cache as AnyObject) : nil
        let diagKey: ObjectIdentifier? =
            diagOwner != nil ? W7FDiagnostics.key(cache) : nil
        let early =
            fusedGather && deferral == nil && diagKey == nil && gate == nil
            ? Qwen4ExpCacheAttention.early(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries) : nil
        let refreshActive = Qwen4ExpSelectorRefresh.refreshActive(
            selectorRefresh: selectorRefresh, decodeSelector: decodeSelector,
            deferred: deferral != nil)
        let selected: MLXArray
        if width == 1 {
            if let key = diagKey, let owner = diagOwner, W7FDiagnostics.skipSelector,
                let cached = W7FDiagnostics.cachedSelected(key, owner: owner)
            {
                selected = cached
            } else if refreshActive {
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: cache as AnyObject, key: ObjectIdentifier(cache as AnyObject),
                    width: width, offset: offset, keyTokens: keyTokens,
                    maxBlocks: keyTokens / 4, blockBudget: 512
                ) {
                    Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                        indexQueries: early?.indexQueries ?? indexQueries, pooledIndexKeys: pooled,
                        keyTokens: keyTokens, indexerHeadDim: indexerHeadDim,
                        maxBlocks: keyTokens / 4, blockBudget: 512,
                        decodeSelector: decodeSelector, selectorV2: selectorV2,
                        modelType: modelType, overlayActive: overlayActive,
                        diagKey: diagKey, diagOwner: diagOwner)
                }
                if result.fresh, let key = diagKey, let owner = diagOwner,
                    W7FDiagnostics.diagSelector
                {
                    W7FDiagnostics.storeSelected(key, owner: owner, result.selection)
                }
                selected = result.selection
            } else {
                let fresh = Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                    indexQueries: early?.indexQueries ?? indexQueries, pooledIndexKeys: pooled,
                    keyTokens: keyTokens,
                    indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4, blockBudget: 512,
                    decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
                    overlayActive: overlayActive, diagKey: diagKey, diagOwner: diagOwner)
                if let key = diagKey, let owner = diagOwner, W7FDiagnostics.diagSelector {
                    W7FDiagnostics.storeSelected(key, owner: owner, fresh)
                }
                selected = fresh
            }
        } else if refreshActive {
            selected =
                Qwen4ExpSelectorRefresh.select(
                    owner: cache as AnyObject, key: ObjectIdentifier(cache as AnyObject),
                    width: width, offset: offset, keyTokens: keyTokens,
                    maxBlocks: keyTokens / 4, blockBudget: 512
                ) {
                    Qwen4ExpGatheredQSA.verifySelectedBlocks(
                        indexQueries: early?.indexQueries ?? indexQueries, pooledIndexKeys: pooled,
                        keyTokens: keyTokens,
                        indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4,
                        blockBudget: 512, ratio: 4,
                        decodeSelector: decodeSelector, selectorV2: selectorV2,
                        modelType: modelType,
                        overlayActive: overlayBatch && overlayActive,
                        diagKey: overlayBatch && overlayActive ? W7FDiagnostics.key(cache) : nil,
                        diagOwner: overlayBatch && overlayActive ? (cache as AnyObject) : nil)
                }.selection
        } else {
            selected = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                indexQueries: early?.indexQueries ?? indexQueries, pooledIndexKeys: pooled,
                keyTokens: keyTokens,
                indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4, blockBudget: 512,
                ratio: 4,
                decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
                overlayActive: overlayBatch && overlayActive,
                diagKey: overlayBatch && overlayActive ? W7FDiagnostics.key(cache) : nil,
                diagOwner: overlayBatch && overlayActive ? (cache as AnyObject) : nil)
        }
        // Stage A: the same write and rows, gathered into the step's shared
        // batch; its attention runs with every deferred row's after the last.
        if let deferral {
            let placeholder = deferral.gatherAndDefer(
                keys: keys, values: values, queries: queries, selected: selected, offset: offset)
            if width == 1 {
                Qwen4ExpQSAInvocation.recordDecode()
            } else {
                Qwen4ExpQSAInvocation.recordVerify()
            }
            Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
            return (placeholder, false)
        }
        let gateForKernel: MLXArray? = {
            guard let gate, gate.ndim == 4, gate.dtype == queries.dtype,
                gate.shape == [1, width, queries.dim(1), queries.dim(3)],
                Qwen4ExpDecodePV.gateFusionReady(
                    gqa: queries.dim(1) / Qwen4ExpNativeSparseGQA.kvHeads, dtype: queries.dtype)
            else { return nil }
            return gate
        }()
        let compact: (keys: MLXArray, values: MLXArray)
        let gatherSelected: MLXArray =
            (diagKey != nil && W7FDiagnostics.gatherPin)
            ? MLXArray.zeros([1, width, 512], dtype: .int32) : selected.asType(.int32)
        let alone =
            fusedGather && diagKey == nil && gateForKernel == nil
            ? Qwen4ExpCacheAttention.attendAlone(
                queries: queries, rows: early?.rows, keys: early?.keys ?? keys,
                values: early?.values ?? values, selected: gatherSelected,
                cache: cache, offset: offset, depad: qsaGQA8Depad) : nil
        if case .attended(let output)? = alone {
            if width == 1 {
                Qwen4ExpQSAInvocation.recordDecode()
            } else {
                Qwen4ExpQSAInvocation.recordVerify()
            }
            Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
            return (output, false)
        }
        if case .copied(let keys, let values)? = alone {
            compact = (keys, values)
        } else if fusedGather, cache.qwen4CanGatherSelectedBlocks(keys: keys, values: values) {
            compact = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: gatherSelected,
                queryOffset: offset)
        } else {
            let indices = tokenIndices(selected: selected, offset: offset, keyTokens: keyTokens)
            compact = cache.qwen4UpdateAndGatherSelectedKV(
                keys: keys, values: values, tokenIndices: indices)
        }
        if diagKey != nil, W7FDiagnostics.skipAttend {
            let dep =
                (compact.keys.reshaped([-1])[0 ..< 1].sum()
                    + compact.values.reshaped([-1])[0 ..< 1].sum()) * Float(0)
            return (
                MLXArray.zeros(queries.shape, dtype: queries.dtype)
                    + dep.asType(queries.dtype), false
            )
        }
        // All optional checks preceded the write. A nil here is a programming
        // error, never permission to write/advance this row a second time.
        let partitions =
            width == 1
            ? Qwen4ExpGatheredQSA.decodeOutputPartitions()
            : Qwen4ExpGatheredQSA.verifyOutputPartitions(queryTokens: width)
        let attended: (output: MLXArray, gated: Bool)
        if let gateForKernel {
            guard
                let result = Qwen4ExpNativeSparseGQA.attendGated(
                    queries: queries, keys: compact.keys, values: compact.values,
                    selectedBlocks: selected, qOffset: offset, outputPartitions: partitions,
                    compactLogicalKeyTokens: keyTokens, decodeCore: decodeCore, decodeQK: decodeQK,
                    qsaGQA8Depad: qsaGQA8Depad, gate: gateForKernel)
            else {
                preconditionFailure("Qwen4 compact KV violated its prevalidated native geometry")
            }
            attended = result
        } else {
            guard
                let output = Qwen4ExpNativeSparseGQA.attend(
                    queries: queries, keys: compact.keys, values: compact.values,
                    selectedBlocks: selected, qOffset: offset, outputPartitions: partitions,
                    compactLogicalKeyTokens: keyTokens, decodeCore: decodeCore, decodeQK: decodeQK,
                    qsaGQA8Depad: qsaGQA8Depad)
            else {
                preconditionFailure("Qwen4 compact KV violated its prevalidated native geometry")
            }
            attended = (output, false)
        }
        if width == 1 {
            Qwen4ExpQSAInvocation.recordDecode()
        } else {
            Qwen4ExpQSAInvocation.recordVerify()
        }
        Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
        return attended
    }

    /// Split the opted-in verify window into compact tiles of at most six rows.
    // Internal for direct parity tests at historical widths; dispatch stays gated above.
    static func attendTiledSuffix(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        indexQueries: MLXArray, cache: any CBv2Qwen4SelectedKVCache,
        offset: Int, indexerHeadDim: Int,
        indexKeyNorm: (MLXArray) -> MLXArray,
        applyIndexRope: (MLXArray, MLXArray) -> MLXArray,
        decodeSelector: Bool,
        selectorV2: Bool,
        modelType: String,
        fusedGather: Bool,
        decodeCore: Bool,
        decodeQK: Bool,
        incrementalDecode: Bool,
        overlayActive: Bool = false,
        qsaGQA8Depad: Bool = false,
        environment: [String: String]
    ) -> MLXArray? {
        let width = queries.dim(2)
        let keyTokens = offset + width
        let tileMax = Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens
        guard enabled(environment: environment),
            tiledSuffixEligible(offset: offset, width: width, environment: environment),
            Qwen4ExpNativeSparseGQA.steelEnabled(), !Qwen4ExpGatheredQSA.decodeGatherEnabled(),
            queries.ndim == 4, queries.dim(0) == 1,
            keys.shape == values.shape, keys.ndim == 4, keys.dim(0) == 1, keys.dim(2) == width,
            indexQueries.ndim == 4, indexQueries.dim(0) == 1, indexQueries.dim(1) == width,
            Qwen4ExpNativeSparseGQA.canAttend(
                queries: queries, keys: keys, values: values, selectedWidth: 512)
        else { return nil }
        // Pre-validate both distinct tile widths (`tileMax` and any trailing
        // remainder) before writing any K/V row into the paged cache.
        let firstEnd = min(tileMax, width)
        let firstKeys = keys[0..., 0..., 0 ..< firstEnd, 0...]
        let firstValues = values[0..., 0..., 0 ..< firstEnd, 0...]
        guard cache.qwen4CanGatherSelectedKV(keys: firstKeys, values: firstValues)
        else { return nil }
        let useFusedGather =
            fusedGather && cache.qwen4CanGatherSelectedBlocks(keys: firstKeys, values: firstValues)
        let remainder = width % tileMax
        if remainder > 0 {
            let tailKeys = keys[0..., 0..., (width - remainder) ..< width, 0...]
            let tailValues = values[0..., 0..., (width - remainder) ..< width, 0...]
            guard cache.qwen4CanGatherSelectedKV(keys: tailKeys, values: tailValues)
            else { return nil }
            if useFusedGather {
                guard cache.qwen4CanGatherSelectedBlocks(keys: tailKeys, values: tailValues)
                else { return nil }
            }
        }
        if let paged = cache as? PagedLayerCache {
            paged.dropPrefillMirrorsOfBoundRows()
        }
        let pooled = Qwen4ExpPooledIndex.reuseOrCompute(
            cache: cache, compressRatio: 4, logicalTokens: keyTokens,
            indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope,
            promptRows: width, incrementalDecode: incrementalDecode,
            overlayActive: overlayActive)
        let selected = Qwen4ExpGatheredQSA.verifySelectedBlocks(
            indexQueries: indexQueries, pooledIndexKeys: pooled, keyTokens: keyTokens,
            indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4, blockBudget: 512,
            ratio: 4, decodeSelector: decodeSelector, selectorV2: selectorV2,
            modelType: modelType)
        let selectedInt32 = useFusedGather ? selected.asType(.int32) : selected

        var outputs: [MLXArray] = []
        outputs.reserveCapacity((width + tileMax - 1) / tileMax)
        var start = 0
        while start < width {
            let end = min(start + tileMax, width)
            let tileOffset = offset + start
            let tileKeyTokens = offset + end
            let tileQueries = queries[0..., 0..., start ..< end, 0...]
            let tileKeys = keys[0..., 0..., start ..< end, 0...]
            let tileValues = values[0..., 0..., start ..< end, 0...]
            let tileSelected = selected[0..., start ..< end, 0...]
            let compact: (keys: MLXArray, values: MLXArray)
            if useFusedGather {
                let tileSelectedInt32 = selectedInt32[0..., start ..< end, 0...]
                compact = cache.qwen4UpdateAndGatherSelectedBlocks(
                    keys: tileKeys, values: tileValues, selectedBlocks: tileSelectedInt32,
                    queryOffset: tileOffset)
            } else {
                let indices = tokenIndices(
                    selected: tileSelected, offset: tileOffset, keyTokens: tileKeyTokens)
                compact = cache.qwen4UpdateAndGatherSelectedKV(
                    keys: tileKeys, values: tileValues, tokenIndices: indices)
            }
            // All optional checks preceded the first write. A nil here is a
            // programming error, never permission to write/advance a second time.
            guard
                let tileOutput = Qwen4ExpNativeSparseGQA.attend(
                    queries: tileQueries, keys: compact.keys, values: compact.values,
                    selectedBlocks: tileSelected, qOffset: tileOffset,
                    outputPartitions: 1,
                    compactLogicalKeyTokens: tileKeyTokens,
                    decodeCore: decodeCore, decodeQK: decodeQK,
                    qsaGQA8Depad: qsaGQA8Depad)
            else {
                preconditionFailure("Qwen4 compact KV violated its prevalidated native geometry")
            }
            outputs.append(tileOutput)
            start = end
        }
        Qwen4ExpQSAInvocation.recordVerify()
        Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }
}

public enum Qwen4ExpSelectedKVInvocation {
    private static let lock = NSLock()
    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4SelectedKV")
    #else
    private static let logger = LinuxLogger(subsystem: "darkbloom", category: "Qwen4SelectedKV")
    #endif
    private static let diagnoseFirstPlan =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_QSA_PAGED_SELECTED_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var gatheredRows = 0
    nonisolated(unsafe) private static var logicalRows = 0

    static func record(width: Int, logicalTokens: Int) {
        let first = lock.withLock {
            calls += 1
            gatheredRows += width * Qwen4ExpCompactQSA.slotsPerQuery
            logicalRows += logicalTokens
            return calls == 1
        }
        if first && diagnoseFirstPlan {
            // Graph-path evidence, not a completed GPU dispatch counter.
            logger.info(
                "qwen4_selected_kv first_planned_call=1 width=\(width, privacy: .public) logical_tokens=\(logicalTokens, privacy: .public)"
            )
        }
    }

    public static func snapshot() -> (calls: Int, gatheredRows: Int, logicalRows: Int) {
        lock.withLock { (calls, gatheredRows, logicalRows) }
    }
}
