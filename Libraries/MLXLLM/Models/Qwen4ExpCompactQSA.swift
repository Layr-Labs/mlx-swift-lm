import Foundation
import MLX
import MLXLMCommon
import os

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
        decodeSelector: Bool = false,
        selectorV2: Bool = false,
        fusedGather: Bool = false,
        decodeCore: Bool = false,
        decodeQK: Bool = false,
        incrementalDecode: Bool = false,
        compactVerify: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        let width = queries.dim(2)
        let keyTokens = offset + width
        guard enabled(environment: environment),
            isSparsityWin(offset: offset, width: width)
                || (compactVerify && eligible(offset: offset, width: width)),
            Qwen4ExpNativeSparseGQA.steelEnabled(), !Qwen4ExpGatheredQSA.decodeGatherEnabled(),
            Qwen4ExpNativeSparseGQA.canAttend(
                queries: queries, keys: keys, values: values, selectedWidth: 512),
            cache.qwen4CanGatherSelectedKV(keys: keys, values: values)
        else { return nil }
        let pooled = Qwen4ExpPooledIndex.reuseOrCompute(
            cache: cache, compressRatio: 4, logicalTokens: keyTokens,
            indexKeyNorm: indexKeyNorm, applyIndexRope: applyIndexRope,
            incrementalDecode: incrementalDecode)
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
                    keyTokens: keyTokens, indexerHeadDim: indexerHeadDim),
                environment: environment)
            : nil
        if let deferral, deferral.selects {
            let placeholder = deferral.deferSelection(
                keys: keys, values: values, queries: queries, indexQueries: indexQueries,
                pooled: pooled, offset: offset)
            if width == 1 {
                Qwen4ExpQSAInvocation.recordDecode()
            } else {
                Qwen4ExpQSAInvocation.recordVerify()
            }
            Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
            return placeholder
        }
        let selected: MLXArray
        if width == 1 {
            selected = Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                indexQueries: indexQueries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4, blockBudget: 512,
                decodeSelector: decodeSelector, selectorV2: selectorV2)
        } else {
            selected = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                indexQueries: indexQueries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                indexerHeadDim: indexerHeadDim, maxBlocks: keyTokens / 4, blockBudget: 512,
                ratio: 4,
                decodeSelector: decodeSelector, selectorV2: selectorV2)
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
            return placeholder
        }
        let compact: (keys: MLXArray, values: MLXArray)
        if fusedGather, cache.qwen4CanGatherSelectedBlocks(keys: keys, values: values) {
            compact = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: selected.asType(.int32),
                queryOffset: offset)
        } else {
            let indices = tokenIndices(selected: selected, offset: offset, keyTokens: keyTokens)
            compact = cache.qwen4UpdateAndGatherSelectedKV(
                keys: keys, values: values, tokenIndices: indices)
        }
        // All optional checks preceded the write. A nil here is a programming
        // error, never permission to write/advance this row a second time.
        guard
            let output = Qwen4ExpNativeSparseGQA.attend(
                queries: queries, keys: compact.keys, values: compact.values,
                selectedBlocks: selected, qOffset: offset,
                outputPartitions: width == 1
                    ? Qwen4ExpGatheredQSA.decodeOutputPartitions()
                    : Qwen4ExpGatheredQSA.verifyOutputPartitions(queryTokens: width),
                compactLogicalKeyTokens: keyTokens, decodeCore: decodeCore, decodeQK: decodeQK)
        else {
            preconditionFailure("Qwen4 compact KV violated its prevalidated native geometry")
        }
        if width == 1 {
            Qwen4ExpQSAInvocation.recordDecode()
        } else {
            Qwen4ExpQSAInvocation.recordVerify()
        }
        Qwen4ExpSelectedKVInvocation.record(width: width, logicalTokens: keyTokens)
        return output
    }
}

public enum Qwen4ExpSelectedKVInvocation {
    private static let lock = NSLock()
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4SelectedKV")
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
