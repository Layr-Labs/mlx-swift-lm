import Foundation
import MLX
import MLXLMCommon

#if canImport(os)
import os
#endif

/// Native full-KV decode/verify profile. Independent QK tiles run in parallel;
/// FP32 scores feed the unchanged ordered online-softmax/PV recurrence. No split-K
/// reduction, selector change or lower precision. Full-KV mode consumes the
/// caller's existing materialized arrays; it never changes page ownership.
/// Compact and full-KV reads use the same ordered score/value implementation.
enum Qwen4ExpParallelQSA {
    static let flag = "DARKBLOOM_QWEN4_QSA_PARALLEL_SCORES"
    private static let scoreTile: Int? =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_DECODE_QK_DC32"].map {
            $0 == "1" ? 32 : 64
        }
    static let fullKVFlag = "DARKBLOOM_QWEN4_QSA_PARALLEL_FULL_KV"
    static let valuePartitionsFlag = "DARKBLOOM_QWEN4_QSA_PARALLEL_VALUE_PARTITIONS"
    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag, default: "1"] == "1"
    }

    static func fullKVEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool
    {
        environment[fullKVFlag, default: "1"] == "1"
    }

    static func valuePartitions(
        requested: Int?, fallback: Int, compactKV: Bool = true,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        let configured = environment[valuePartitionsFlag]
        if requested == nil && configured == nil {
            return 32
        }
        // Explicit caller/environment overrides keep their existing precedence
        // and invalid-value fallback. Both absent native defaults use32.
        let value = requested ?? Int(configured ?? "")
        return value.flatMap { [1, 2, 4, 8, 16, 32].contains($0) ? $0 : nil } ?? fallback
    }

    private static let scoreStore = """
            const int padded_tokens = n_tiles * BK;
            device float* dst = output
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(topk_off + sn);
            Stile.template store_safe<float, 1, 1>(
                dst, padded_tokens, short2(BK - sn, H_PAD - (tm + sm)));
        }
        """

    private static let scoreLoad = """
            const int padded_tokens = n_tiles * BK;
            const device float* src = score_bank
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(topk_off + sn);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TK; ++j) {
                Frag::load(Stile.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
            }
        """

    static func scoresSource(gqa: Int, depad: Bool = false) -> String {
        Qwen4ExpQSAGQA8Depad.steelPrefix(qkOnly: true, gqa: gqa, depad: depad)
            + qwen4SparseGQASteelDotSource + scoreStore + qwen4SparseGQASteelScratchClear()
    }

    static func valuesSource(gqa: Int, depad: Bool = false) -> String {
        Qwen4ExpQSAGQA8Depad.steelPrefix(qkOnly: false, gqa: gqa, depad: depad)
            + scoreLoad + qwen4SparseGQASteelValueSource
            + qwen4SparseGQASteelScratchClear(stagesQueries: false)
    }

    private static func makeScores(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        return MLXFast.metalKernel(
            name: qwen4SparseGQAKernelName(
                "qwen4_parallel_qk_scores" + (active ? "_depad" : ""), gqa: gqa),
            inputNames: ["queries", "keys", "values", "selected", "q_offset"],
            outputNames: ["output"],
            source: scoresSource(gqa: gqa, depad: active),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: true)
    }

    private static func makeValues(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        return MLXFast.metalKernel(
            name: qwen4SparseGQAKernelName(
                "qwen4_ordered_pv_from_scores" + (active ? "_depad" : ""), gqa: gqa),
            inputNames: ["queries", "keys", "values", "selected", "q_offset", "score_bank"],
            outputNames: ["output"],
            source: valuesSource(gqa: gqa, depad: active),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: true)
    }

    private static let scoresGQA12 = makeScores(gqa: 12)
    private static let valuesGQA12 = makeValues(gqa: 12)
    private static let scoresGQA8 = makeScores(gqa: 8)
    private static let valuesGQA8 = makeValues(gqa: 8)
    private static let scoresGQA8Depad = makeScores(gqa: 8, depad: true)
    private static let valuesGQA8Depad = makeValues(gqa: 8, depad: true)

    static func attend(
        inputs: [MLXArray], queryTokens: Int, outputPartitions: Int,
        valuePartitions requestedPartitions: Int?,
        compactKV: Bool,
        outputShape: [Int], dtype: DType, gqa: Int = 12,
        pipelinedValues: Bool = false, pipelinedScores: Bool = false,
        gate: MLXArray? = nil, depad: Bool = false
    ) -> (output: MLXArray, gated: Bool) {
        precondition(
            (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).contains(queryTokens)
                && [1, 2, 4].contains(outputPartitions) && qwen4SparseGQAGroups.contains(gqa))
        let headDim = outputShape.count == 4 ? outputShape[3] : 0
        let depadActive = Qwen4ExpQSAGQA8Depad.geometryActive(
            gqa: gqa, kvHeads: 2, headDim: headDim, depad: depad)
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depadActive)
        let warps = hPad / 8
        let scores = depadActive ? scoresGQA8Depad : (gqa == 8 ? scoresGQA8 : scoresGQA12)
        let values = depadActive ? valuesGQA8Depad : (gqa == 8 ? valuesGQA8 : valuesGQA12)
        let tuned =
            compactKV && dtype == .bfloat16 && !depadActive
            ? Qwen4ExpDecodePV.tunedConfig(
                gqa: gqa, queryTokens: queryTokens, depad: depadActive)
            : nil
        let allowTunedPartitions =
            requestedPartitions == nil && Qwen4ExpEnvironment.snapshot[valuePartitionsFlag] == nil
            && pipelinedValues
        let partitions =
            (allowTunedPartitions ? tuned?.valuePartitions : nil)
            ?? valuePartitions(
                requested: requestedPartitions, fallback: outputPartitions,
                compactKV: compactKV)
        let valueTile = min(64, 256 / partitions)
        let scoresDimChunk = scoreTile ?? tuned?.scoresDimChunk ?? 64
        let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
        let simdWidth = 32
        let kvHeads = 2
        let common: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("BK", 64),
            ("COMPACT_KV", compactKV), ("STRIDED_KV", false),
        ]
        // The same two launches with the values' work done once; not where the gate joins
        // the values, whose kernel expects today's bank.
        if pipelinedScores, pipelinedValues, compactKV, valueTile == 8, scoresDimChunk == 64,
            tuned?.useTilePosValues != true,
            gate == nil || !Qwen4ExpDecodePV.gateFusionReady(gqa: gqa, dtype: dtype),
            Qwen4ExpAttentionPlaces.activeAlone(
                gqa: gqa, partitions: partitions, depad: depadActive, dtype: dtype)
        {
            let output = Qwen4ExpAttentionPlaces.attendAlone(
                inputs: inputs, queryTokens: queryTokens, outputShape: outputShape, dtype: dtype)
            Qwen4ExpAttentionPlaces.record(alone: true, rows: queryTokens)
            Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
            return (output, false)
        }
        // `Qwen4ExpDecodePV.scoresSource`: the same scores, pipelined.
        let bank: MLXArray
        if pipelinedScores && compactKV {
            let scoreInputs = [inputs[0], inputs[1], inputs[3], inputs[4]]
            let scoreTemplate: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("BK", 64), ("DC", scoresDimChunk),
            ]
            let scoreGrid = (queryTokens * simdWidth, kvHeads * warps, keyTiles)
            let scoreThreadGroup = (simdWidth, warps, 1)
            let scoreOutputShapes = [[queryTokens, 2, hPad, keyTiles * 64]]
            let scoreOutputDTypes: [DType] = [.float32]
            if Qwen4ExpDecodePV.metalKernelCacheEnabled {
                bank =
                    MetalKernelRuntime.shared.apply(
                        Qwen4ExpDecodePV.cachedScoresKernel(gqa: gqa, depad: depadActive),
                        inputs: scoreInputs, template: scoreTemplate,
                        grid: scoreGrid, threadGroup: scoreThreadGroup,
                        outputShapes: scoreOutputShapes,
                        outputDTypes: scoreOutputDTypes)[0]
            } else {
                bank =
                    Qwen4ExpDecodePV.scoresKernel(gqa: gqa, depad: depadActive)(
                        scoreInputs, template: scoreTemplate,
                        grid: scoreGrid, threadGroup: scoreThreadGroup,
                        outputShapes: scoreOutputShapes,
                        outputDTypes: scoreOutputDTypes)[0]
            }
        } else {
            bank =
                scores(
                    inputs, template: common + [("DC", 64), ("OPARTS", 1)],
                    grid: (queryTokens * simdWidth, kvHeads * warps, keyTiles),
                    threadGroup: (simdWidth, warps, 1),
                    outputShapes: [[queryTokens, 2, hPad, keyTiles * 64]], outputDTypes: [.float32])[
                    0]
        }
        // Each partition owns disjoint output columns. Key-tile traversal,
        // softmax and every column's MMA sequence remain unchanged.
        if pipelinedValues,
            Qwen4ExpDecodePV.covers(
                valueTile: valueTile, partitions: partitions, compactKV: compactKV)
        {
            // `Qwen4ExpDecodePV`: the same values kernel, software-pipelined.
            let useTilePos = allowTunedPartitions && (tuned?.useTilePosValues ?? false)
            if !useTilePos, let gate, partitions == 32, valueTile == 8,
                gate.dtype == dtype, gate.ndim == 4,
                gate.shape == [1, queryTokens, outputShape[1], outputShape[3]],
                Qwen4ExpDecodePV.gateFusionReady(gqa: gqa, dtype: dtype),
                let gatedKernel = Qwen4ExpDecodePV.gatedValuesKernel(
                    gqa: gqa, depad: depadActive)
            {
                let output = gatedKernel(
                    [
                        inputs[0].contiguous(), inputs[2].contiguous(), inputs[3].contiguous(),
                        inputs[4].contiguous(), bank.contiguous(), gate,
                    ],
                    template: [
                        ("T", dtype), ("BK", 64), ("DC", valueTile), ("OPARTS", partitions),
                    ],
                    grid: (queryTokens * simdWidth, kvHeads * warps, partitions),
                    threadGroup: (simdWidth, warps, 1),
                    outputShapes: [outputShape], outputDTypes: [dtype])[0]
                Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
                return (output, true)
            }
            let valueInputs = [inputs[0], inputs[2], inputs[3], inputs[4], bank]
            let valueTemplate: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("BK", 64), ("DC", valueTile), ("OPARTS", partitions),
            ]
            let valueGrid = (queryTokens * simdWidth, kvHeads * warps, partitions)
            let valueThreadGroup = (simdWidth, warps, 1)
            let valueOutputShapes = [outputShape]
            let valueOutputDTypes: [DType] = [dtype]
            let output: MLXArray
            if !useTilePos, Qwen4ExpDecodePV.metalKernelCacheEnabled {
                output =
                    MetalKernelRuntime.shared.apply(
                        Qwen4ExpDecodePV.cachedValuesKernel(gqa: gqa, depad: depadActive),
                        inputs: valueInputs, template: valueTemplate,
                        grid: valueGrid, threadGroup: valueThreadGroup,
                        outputShapes: valueOutputShapes,
                        outputDTypes: valueOutputDTypes)[0]
            } else {
                let pvKernel =
                    useTilePos
                    ? Qwen4ExpDecodePV.valuesTilePosKernel(gqa: gqa, depad: depadActive)
                    : Qwen4ExpDecodePV.valuesKernel(gqa: gqa, depad: depadActive)
                output =
                    pvKernel(
                        [inputs[0], inputs[2], inputs[3], inputs[4], bank],
                        template: [
                            ("T", dtype), ("BK", 64), ("DC", valueTile), ("OPARTS", partitions),
                        ],
                        grid: (queryTokens * simdWidth, kvHeads * warps, partitions),
                        threadGroup: (simdWidth, warps, 1),
                        outputShapes: [outputShape], outputDTypes: [dtype])[0]
            }
            Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
            return (output, false)
        }
        let output = values(
            inputs + [bank], template: common + [("DC", valueTile), ("OPARTS", partitions)],
            grid: (queryTokens * simdWidth, kvHeads * warps, partitions),
            threadGroup: (simdWidth, warps, 1),
            outputShapes: [outputShape], outputDTypes: [dtype])[0]
        Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
        return (output, false)
    }
}

public enum Qwen4ExpParallelQSAInvocation {
    private static let lock = NSLock()
    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4ParallelQSA")
    #else
    private static let logger = LinuxLogger(subsystem: "darkbloom", category: "Qwen4ParallelQSA")
    #endif
    private static let diagnoseFirstPlan =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_QSA_PARALLEL_SCORES_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    static func record(width: Int, partitions: Int) {
        let first = lock.withLock {
            calls += 1
            return calls == 1
        }
        if first && diagnoseFirstPlan {
            // Graph-path evidence only; completed outputs are verified separately.
            logger.info(
                "qwen4_parallel_scores first_planned_call=1 width=\(width, privacy: .public) output_partitions=\(partitions, privacy: .public)"
            )
        }
    }
    public static func snapshot() -> Int { lock.withLock { calls } }
}
