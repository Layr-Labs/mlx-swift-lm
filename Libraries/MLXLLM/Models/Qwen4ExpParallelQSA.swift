import Foundation
import MLX
import MLXLMCommon
import os

/// Native full-KV decode/verify profile. Independent QK tiles run in parallel;
/// FP32 scores feed the unchanged ordered online-softmax/PV recurrence. No split-K
/// reduction, selector change or lower precision. Full-KV mode consumes the
/// caller's existing materialized arrays; it never changes page ownership.
/// Compact and full-KV reads use the same ordered score/value implementation.
enum Qwen4ExpParallelQSA {
    static let flag = "DARKBLOOM_QWEN4_QSA_PARALLEL_SCORES"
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

    static func scoresSource(gqa: Int) -> String {
        qwen4SparseGQASteelPrefix(qkOnly: true, gqa: gqa) + qwen4SparseGQASteelDotSource
            + scoreStore
    }

    static func valuesSource(gqa: Int) -> String {
        qwen4SparseGQASteelPrefix(gqa: gqa) + scoreLoad + qwen4SparseGQASteelValueSource
    }

    private static func makeScores(gqa: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: qwen4SparseGQAKernelName("qwen4_parallel_qk_scores", gqa: gqa),
            inputNames: ["queries", "keys", "values", "selected", "q_offset"],
            outputNames: ["output"],
            source: scoresSource(gqa: gqa),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: true)
    }

    private static func makeValues(gqa: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: qwen4SparseGQAKernelName("qwen4_ordered_pv_from_scores", gqa: gqa),
            inputNames: ["queries", "keys", "values", "selected", "q_offset", "score_bank"],
            outputNames: ["output"],
            source: valuesSource(gqa: gqa),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: true)
    }

    private static let scoresGQA12 = makeScores(gqa: 12)
    private static let valuesGQA12 = makeValues(gqa: 12)
    private static let scoresGQA8 = makeScores(gqa: 8)
    private static let valuesGQA8 = makeValues(gqa: 8)

    static func attend(
        inputs: [MLXArray], queryTokens: Int, outputPartitions: Int,
        valuePartitions requestedPartitions: Int?,
        compactKV: Bool,
        outputShape: [Int], dtype: DType, gqa: Int = 12,
        pipelinedValues: Bool = false, pipelinedScores: Bool = false
    ) -> MLXArray {
        precondition(
            (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).contains(queryTokens)
                && [1, 2, 4].contains(outputPartitions) && qwen4SparseGQAGroups.contains(gqa))
        let scores = gqa == 8 ? scoresGQA8 : scoresGQA12
        let values = gqa == 8 ? valuesGQA8 : valuesGQA12
        let partitions = valuePartitions(
            requested: requestedPartitions, fallback: outputPartitions,
            compactKV: compactKV)
        let valueTile = min(64, 256 / partitions)
        let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
        let simdWidth = 32
        let warps = 2
        let kvHeads = 2
        let common: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("BK", 64),
            ("COMPACT_KV", compactKV), ("STRIDED_KV", false),
        ]
        // `Qwen4ExpDecodePV.scoresSource`: the same scores, pipelined.
        let bank: MLXArray
        if pipelinedScores && compactKV {
            let scoreInputs = [inputs[0], inputs[1], inputs[3], inputs[4]]
            let scoreTemplate: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("BK", 64), ("DC", 64),
            ]
            let scoreGrid = (queryTokens * simdWidth, kvHeads * warps, keyTiles)
            let scoreThreadGroup = (simdWidth, warps, 1)
            let scoreOutputShapes = [[queryTokens, 2, 16, keyTiles * 64]]
            let scoreOutputDTypes: [DType] = [.float32]
            if Qwen4ExpDecodePV.metalKernelCacheEnabled {
                bank =
                    MetalKernelRuntime.shared.apply(
                        Qwen4ExpDecodePV.cachedScoresKernel(gqa: gqa),
                        inputs: scoreInputs, template: scoreTemplate,
                        grid: scoreGrid, threadGroup: scoreThreadGroup,
                        outputShapes: scoreOutputShapes,
                        outputDTypes: scoreOutputDTypes)[0]
            } else {
                bank =
                    Qwen4ExpDecodePV.scoresKernel(gqa: gqa)(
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
                    outputShapes: [[queryTokens, 2, 16, keyTiles * 64]], outputDTypes: [.float32])[
                    0]
        }
        // Each partition owns disjoint output columns. Key-tile traversal,
        // softmax and every column's MMA sequence remain unchanged.
        if pipelinedValues,
            Qwen4ExpDecodePV.covers(
                valueTile: valueTile, partitions: partitions, compactKV: compactKV)
        {
            // `Qwen4ExpDecodePV`: the same values kernel, software-pipelined.
            let valueInputs = [inputs[0], inputs[2], inputs[3], inputs[4], bank]
            let valueTemplate: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("BK", 64), ("DC", valueTile), ("OPARTS", partitions),
            ]
            let valueGrid = (queryTokens * simdWidth, kvHeads * warps, partitions)
            let valueThreadGroup = (simdWidth, warps, 1)
            let valueOutputShapes = [outputShape]
            let valueOutputDTypes: [DType] = [dtype]
            let output: MLXArray
            if Qwen4ExpDecodePV.metalKernelCacheEnabled {
                output =
                    MetalKernelRuntime.shared.apply(
                        Qwen4ExpDecodePV.cachedValuesKernel(gqa: gqa),
                        inputs: valueInputs, template: valueTemplate,
                        grid: valueGrid, threadGroup: valueThreadGroup,
                        outputShapes: valueOutputShapes,
                        outputDTypes: valueOutputDTypes)[0]
            } else {
                output =
                    Qwen4ExpDecodePV.valuesKernel(gqa: gqa)(
                        valueInputs, template: valueTemplate,
                        grid: valueGrid, threadGroup: valueThreadGroup,
                        outputShapes: valueOutputShapes,
                        outputDTypes: valueOutputDTypes)[0]
            }
            Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
            return output
        }
        let output = values(
            inputs + [bank], template: common + [("DC", valueTile), ("OPARTS", partitions)],
            grid: (queryTokens * simdWidth, kvHeads * warps, partitions),
            threadGroup: (simdWidth, warps, 1),
            outputShapes: [outputShape], outputDTypes: [dtype])[0]
        Qwen4ExpParallelQSAInvocation.record(width: queryTokens, partitions: partitions)
        return output
    }
}

public enum Qwen4ExpParallelQSAInvocation {
    private static let lock = NSLock()
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4ParallelQSA")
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
