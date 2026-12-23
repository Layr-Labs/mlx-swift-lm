// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// The `qwen4_moe` sparse-QSA block selector for narrow query windows (a
/// decode token, an MTP verify window or a batched row: at most eight query
/// rows) past the 2,048-key budget, in two launches instead of four.
///
/// - `scores`: the indexer score kernel (`Qwen4ExpNativeIndexer.scores`'
///   JIT kernel) for at most eight query rows. Four SIMD groups per
///   threadgroup (128 threads, 8.3 KB threadgroup memory) share one staging
///   of the 8-row query strip and stream 32-block pooled-key subtiles straight
///   from device memory, running the exact same 8 x 8 MMA chain over the same
///   operands (rows past the window are zero in both), the same head order,
///   and the same mask and scale, so every score has the same bits.
/// - `ascendingTopK`: 1,024-thread coalesced stride-1 3-pass 11-bit radix
///   (`shift = 21, 10, 0`, 2,048 bins in 8 KB TG mem) + coalesced gather +
///   in-TG bitonic sort emitting ascending int32 block IDs, preserving exact
///   `(key desc, index desc)` tie-breaking. For `N > 8,192` (>32K context),
///   2-stage multi-TG parallel Top-K (`P = min(32, (N + 2047) / 2048)` TGs
///   per row, runtime grid dimension) computes exact local top-512 pairs per
///   slice in Stage 1 and exact global top-512 ascending IDs in Stage 2.
///
/// Used only where today's path would take those two kernels (the JIT score
/// kernel: native scores on, the opt-in Steel scorer off; the native top-k
/// on). `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` (also `false/no/off`, read
/// once) keeps the four-launch selector.
enum Qwen4ExpDecodeSelector {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR"
    static let versionKey = "DARKBLOOM_QWEN4_QSA_SELECTOR_V2"
    /// Exact-`1` opt-in (default off): forward the resolved selector flags into
    /// verify and crossover/canonical-column selection. Off keeps the parent
    /// call sites' `false, false` exactly.
    static let forwardingKey = "DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD"

    static func forwardingEnabled(environment: [String: String]) -> Bool {
        environment[forwardingKey] == "1"
    }

    static let forwardingEnabledInProcess = forwardingEnabled(
        environment: Qwen4ExpEnvironment.snapshot)
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var forwardingOverride: Bool?
    static var isForwardingEnabled: Bool { forwardingOverride ?? forwardingEnabledInProcess }

    /// The flags the verify / crossover / canonical-column call sites forward:
    /// the parent arm (`forwarding` off) always takes `(false, false)`.
    static func forwardedFlags(
        decodeSelector: Bool, selectorV2: Bool, forwarding: Bool? = nil
    ) -> (decodeSelector: Bool, selectorV2: Bool) {
        guard forwarding ?? isForwardingEnabled else { return (false, false) }
        return (decodeSelector, selectorV2)
    }

    static func usesV2(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment: environment)
            && Qwen4CachePolicy.sparseEnabled(
                versionKey, modelType: modelType, gpu: gpu, environment: environment)
    }
    /// Widest query window the score strip holds (one 8-row MMA fragment).
    static let maxQueries = 8
    static let topK = 512
    /// Legacy narrow scorer & 256-thread top-k geometry (used by `Qwen4ExpBatchedSparseSelect`).
    static let scoreBlocksPerThreadgroup = 64
    static let scoreThreads = 64
    static let topKThreads = 256
    /// Wide 4-SIMD-group decode scorer (8.3 KB TG mem) & 1,024-thread radix top-k geometry.
    static let wideScoreSubtileBlocks = 32
    static let wideScoreSimdgroups = 4
    static let wideScoreThreads = 32 * wideScoreSimdgroups
    /// `DARKBLOOM_QWEN4_QSA_WIDE_BN` (8 or 16; unset/32 = parent kernel):
    /// keys per decode wide score subtile. Smaller subtiles give more warps
    /// at long context; the per-key MMA chain, ReLU sum, mask and scale are
    /// unchanged, so scores keep the same bits.
    static let wideBlocksEnvFlag = "DARKBLOOM_QWEN4_QSA_WIDE_BN"
    static func wideBlocks(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        plainStack: Bool = false,
        modelType: String? = nil
    ) -> Int {
        if let explicit = Qwen4ExpPlainLongCtxStack.explicitWideBlocks(environment: environment) {
            return explicit
        }
        if plainStack, let modelType,
            let stacked = Qwen4ExpPlainLongCtxStack.stackWideBlocksInProcess(
                modelType: modelType)
        {
            return stacked
        }
        return wideScoreSubtileBlocks
    }
    /// `DARKBLOOM_QWEN4_QSA_WIDE_GROUPS` (1, 2 or 4; unset/invalid/2 = parent):
    /// long-context wide score grid occupancy, expressed as how many times
    /// `wideScoreSimdgroups` the threadgroup grid divides `subtiles` by
    /// (`groups = ceil(subtiles / (split * SGS))`, never below 128 TGs).
    /// The parent rule is split 2. Subtiles write disjoint score columns, so
    /// changing only the grid keeps every score bit.
    static let wideGroupsEnvFlag = "DARKBLOOM_QWEN4_QSA_WIDE_GROUPS"
    static let wideScoreDefaultSplit = 2
    static func wideSplit(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        guard
            let raw = environment[wideGroupsEnvFlag]?.trimmingCharacters(
                in: .whitespacesAndNewlines),
            let value = Int(raw), [1, 2, 4].contains(value)
        else { return wideScoreDefaultSplit }
        return value
    }
    static func wideGroups(subtiles: Int, split: Int) -> Int {
        let groupsOne = (subtiles + wideScoreSimdgroups - 1) / wideScoreSimdgroups
        guard groupsOne > 128 else { return groupsOne }
        let divisor = split * wideScoreSimdgroups
        return max(128, (subtiles + divisor - 1) / divisor)
    }
    static let wideSplitInProcess: Int = wideSplit()
    static let wideTopKThreads = 1_024
    static let twoStageTopKThreshold = 8_192
    static let maxTopKPartitions = 32
    static let topKPartitionBlocks = 2_048

    /// `DARKBLOOM_QWEN4_QSA_PACKED_SCORE=1`: head-packed, threadgroup-staged
    /// variant of the wide decode/verify indexer score kernel. Packs heads
    /// into query rows (4 heads per query) and stages the 64-key tile with
    /// coalesced `uint4` loads; the same MMA chain, head ReLU sum order, mask
    /// and scale. Default OFF; scoped to `qwen4_moe` on M5 (the v2 selector
    /// path). Rollback: unset/0 keeps the parent wide kernel unchanged.
    static let packedScoreEnvFlag = "DARKBLOOM_QWEN4_QSA_PACKED_SCORE"
    static let packedScoreBlocksPerThreadgroup = 64
    static let packedScoreThreads = 64

    static func packedScoreEnabled(
        modelType: String? = nil,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[packedScoreEnvFlag]?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).lowercased()
        guard ["1", "true", "yes", "on"].contains(raw ?? "") else { return false }
        guard ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"].contains(gpu)
        else { return false }
        if let modelType { return modelType.hasPrefix("qwen4_moe") }
        return true
    }

    /// `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32|64` (also `1`/`true`/`yes`/`on`
    /// for 32; profiling aliases `W7F_SCORE_HEADPACK4=1` -> 32 and
    /// `W7F_SCORE_HEADPACK4_64=1` -> 64): head-packed score kernel for 1..8
    /// query rows (decode and MTP verify windows). Each pair of queries packs
    /// its four query heads into MMA rows 0..3 and 4..7, and `bn` pooled key
    /// rows are staged into threadgroup memory with coalesced `uint4` loads
    /// (8.7 KB for BN=32/SGS=4, 17.4 KB for BN=64/SGS=8). One 8x8 MMA chain
    /// per pair and d-step, the same head-order ReLU sum (0,1,2,3), mask and
    /// scale as the stock wide kernel preserve every score bit. Default OFF;
    /// unset/0/false/off returns nil and leaves the stock wide kernel path
    /// unchanged (an explicit clean-key off also overrides the aliases).
    /// Variants: 32 (4 SIMD groups / 128 threads) and 64 (8 SIMD groups / 256
    /// threads); other values count as OFF.
    static let headpackScoreEnvFlag = "DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE"
    static let w7fHeadpack4EnvFlag = "W7F_SCORE_HEADPACK4"
    static let w7fHeadpack64EnvFlag = "W7F_SCORE_HEADPACK4_64"

    static func headpackScoreVariant(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        func normalized(_ key: String) -> String? {
            environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        func flagOn(_ key: String) -> Bool {
            ["1", "true", "yes", "on"].contains(normalized(key) ?? "")
        }
        if let raw = normalized(headpackScoreEnvFlag), !raw.isEmpty {
            if raw == "64" { return 64 }
            if ["32", "1", "true", "yes", "on"].contains(raw) { return 32 }
            return nil
        }
        if flagOn(w7fHeadpack64EnvFlag) { return 64 }
        if flagOn(w7fHeadpack4EnvFlag) { return 32 }
        return nil
    }

    /// Parsed once from the process environment through the W16-02
    /// production gate: exact `32`/`64` on Apple M5 Ultra only; legacy words,
    /// aliases and other chips keep the parent wide kernel.
    static let headpackVariantInProcess: Int? = Qwen4ExpProductionGates.headpackVariant()

    static func topKPartitions(blocks: Int, maxPartitions: Int? = nil) -> Int {
        guard blocks > twoStageTopKThreshold else { return 1 }
        let cap = max(1, min(maxTopKPartitions, maxPartitions ?? maxTopKPartitions))
        return min(cap, (blocks + topKPartitionBlocks - 1) / topKPartitionBlocks)
    }

    static let lowTGEnvironmentKey = "DARKBLOOM_QWEN4_QSA_SELECTOR_LOW_TG"
    static let lowTGEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[lowTGEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let tuneLock = NSLock()
    /// Selected DK (`32` -> 7.5 KB, `64` -> 13.5 KB) per (dtype, isMultiRow), or nil for baseline (25.1 KB).
    private struct TuneKey: Hashable {
        let dtype: DType
        let multiRow: Bool
    }
    nonisolated(unsafe) private static var tunedDK: [TuneKey: Int] = [:]

    /// Load-time uint32 bit-exact verification and timing race for low-TG-memory
    /// narrow indexer score kernels (`DK = 64` 13.5 KB, `DK = 32` 7.5 KB vs
    /// baseline 25.1 KB). Kill: `DARKBLOOM_QWEN4_QSA_SELECTOR_LOW_TG=0`.
    static func preCheck(dtype: DType) {
        guard lowTGEnabledInProcess, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpNativeSparseGQA.matchesDtype(dtype),
            Qwen4ExpNativeIndexer.scoresEnabled(), !Qwen4ExpSteelIndexer.isEnabled()
        else { return }
        let already = tuneLock.withLock { tunedDK[TuneKey(dtype: dtype, multiRow: false)] != nil }
        guard !already else { return }

        let blocks = 2048
        let maskOffset = MLXArray([Int32(blocks * 4 - 4)])
        let tiles = (blocks + scoreBlocksPerThreadgroup - 1) / scoreBlocksPerThreadgroup

        for (multiRow, queryTokens) in [(false, 1), (true, 4)] {
            let probes = (0 ..< 3).map { p -> (q: MLXArray, k: MLXArray) in
                let seed = UInt64(0x5345_4C00 + queryTokens * 16 + p)
                let q = (MLXRandom.normal(
                    [1, Qwen4ExpNativeIndexer.indexerHeads, queryTokens, Qwen4ExpNativeIndexer.headDim],
                    key: MLXRandom.key(seed)) * Float(0.3)).asType(dtype)
                let k = (MLXRandom.normal(
                    [1, 1, blocks, Qwen4ExpNativeIndexer.headDim],
                    key: MLXRandom.key(seed + 1)) * Float(0.3)).asType(dtype)
                return (q, k)
            }
            func runScore(_ p: (q: MLXArray, k: MLXArray), dk: Int?) -> MLXArray {
                if let dk {
                    return narrowScoreLowTGKernel(
                        [p.q, p.k, maskOffset],
                        template: [("T", dtype), ("DK", dk)],
                        grid: (tiles * scoreThreads, 1, 1),
                        threadGroup: (scoreThreads, 1, 1),
                        outputShapes: [[1, queryTokens, blocks]],
                        outputDTypes: [.float32])[0]
                }
                return narrowScoreKernel(
                    [p.q, p.k, maskOffset],
                    template: [("T", dtype)],
                    grid: (tiles * scoreThreads, 1, 1),
                    threadGroup: (scoreThreads, 1, 1),
                    outputShapes: [[1, queryTokens, blocks]],
                    outputDTypes: [.float32])[0]
            }

            let selectedDK: Int = (try? withError { fault -> Int in
                var bestDK = 0
                for dk in [64, 32] {
                    var ok = true
                    for p in probes {
                        let refS = runScore(p, dk: nil)
                        let candS = runScore(p, dk: dk)
                        let same = all(refS.view(dtype: .uint32) .== candS.view(dtype: .uint32))
                        try fault.check()
                        try checkedEval(same)
                        if !same.item(Bool.self) {
                            ok = false
                            break
                        }
                    }
                    guard ok else { continue }
                    let incumbent = bestDK == 0 ? nil : Optional(bestDK)
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa narrow selector dk=\(dk) m=\(queryTokens)", outputs: 1
                    ) { alt, i in
                        [runScore(probes[i], dk: alt ? dk : incumbent)]
                    }
                    try fault.check()
                    if wins { bestDK = dk }
                }
                return bestDK
            }) ?? 0
            tuneLock.withLock {
                tunedDK[TuneKey(dtype: dtype, multiRow: multiRow)] = selectedDK
            }
        }
        let m1 = tuneLock.withLock { tunedDK[TuneKey(dtype: dtype, multiRow: false)] ?? 0 }
        let m4 = tuneLock.withLock { tunedDK[TuneKey(dtype: dtype, multiRow: true)] ?? 0 }
        FileHandle.standardError.write(
            Data("[qwen4-qsa-selector] dtype=\(dtype) selected dk m=1:\(m1) m>1:\(m4)\n".utf8))
    }

    /// `environmentKey` as this process started with it.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a target of `modelType` takes the narrow selector.
    static func applies(modelType: String, enabled: Bool = enabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// `Qwen4ExpNativeIndexer.scores` for `queries` `[1, M, 4, 128]` (M <= 8)
    /// and `pooledKeys` `[1, N, 128]`: fp32 `[1, M, N]`, the same bits. Nil
    /// where today's path would not take the JIT score kernel.
    static func scores(
        queries: MLXArray, pooledKeys: MLXArray, maskQOffset: Int,
        v2: Bool = false,
        modelType: String? = nil,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        overlay: MLXArray? = nil, overlayStart: Int = 0, totalBlocks: Int? = nil,
        headpackVariant resolvedHeadpack: Int? = headpackVariantInProcess,
        wideSplit resolvedWideSplit: Int = wideSplitInProcess,
        streamEnabled: Bool? = nil
    ) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
            !Qwen4ExpSteelIndexer.isEnabled(environment: environment)
        else { return nil }
        guard maskQOffset >= 0, queries.ndim == 4, queries.dim(0) == 1,
            queries.dim(2) == Qwen4ExpNativeIndexer.indexerHeads,
            queries.dim(3) == Qwen4ExpNativeIndexer.headDim,
            pooledKeys.ndim == 3, pooledKeys.dim(0) == 1,
            pooledKeys.dim(2) == Qwen4ExpNativeIndexer.headDim
        else { return nil }
        let queryTokens = queries.dim(1)
        let blocks = totalBlocks ?? pooledKeys.dim(1)
        guard (1 ... maxQueries).contains(queryTokens), blocks > 0 else { return nil }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(queries.dtype)
        guard Qwen4ExpNativeSparseGQA.matchesDtype(dtype),
            Qwen4ExpNativeSparseGQA.matchesDtype(
                Qwen4ExpNativeSparseGQA.activationType(pooledKeys.dtype))
        else { return nil }
        // The JIT path's operands exactly (`Qwen4ExpNativeIndexer.scores`).
        let q = queries.transposed(0, 2, 1, 3).asType(dtype)
        let k = pooledKeys.reshaped([1, 1, pooledKeys.dim(1), Qwen4ExpNativeIndexer.headDim])
            .asType(dtype)
        let offset = MLXArray([Int32(clamping: maskQOffset)])
        if overlay != nil {
            var batchedOverlay = false
            if queryTokens > 1 {
                let variant = Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                    modelType: modelType, gpu: gpu, environment: environment)
                batchedOverlay =
                    variant != nil && variant == resolvedHeadpack
                    && (resolvedHeadpack.map {
                        Qwen4ExpBatchedHeadpack.verified(
                            dtype: dtype, bindings: 1, variant: $0, overlays: true)
                    } ?? false)
            }
            guard (queryTokens == 1 || batchedOverlay), v2,
                !packedScoreEnabled(environment: environment),
                pooledKeys.dim(1) == overlayStart
            else { return nil }
        }
        if !v2 {
            let tiles = (blocks + scoreBlocksPerThreadgroup - 1) / scoreBlocksPerThreadgroup
            return narrowScoreKernel(
                [q, k, offset], template: [("T", dtype)],
                grid: (tiles * scoreThreads, 1, 1), threadGroup: (scoreThreads, 1, 1),
                outputShapes: [[1, queryTokens, blocks]], outputDTypes: [.float32])[0]
        }
        if packedScoreEnabled(environment: environment) {
            let tiles =
                (blocks + packedScoreBlocksPerThreadgroup - 1)
                / packedScoreBlocksPerThreadgroup
            return decodePackedScoreKernel(
                [q, k, offset],
                template: [("T", dtype)],
                grid: (tiles * packedScoreThreads, 1, 1),
                threadGroup: (packedScoreThreads, 1, 1),
                outputShapes: [[1, queryTokens, blocks]],
                outputDTypes: [.float32])[0]
        }
        let streamOn: Bool
        if let streamEnabled {
            streamOn = streamEnabled
        } else {
            streamOn = Qwen4ExpSelectorStream.applies(
                modelType: modelType, gpu: gpu, environment: environment)
        }
        if streamOn,
            Qwen4ExpSelectorStream.readySingle(
                dtype: dtype, overlay: overlay != nil, forced: streamEnabled == true)
        {
            if let overlay {
                let ov4 = overlay.asType(dtype).reshaped([1, 1, overlay.dim(1), 128])
                return Qwen4ExpSelectorStream.singleScores(
                    queries: q, pooled: k, overlay: ov4, overlayStart: overlayStart,
                    totalBlocks: blocks, maskQOffset: offset, queryTokens: queryTokens,
                    dtype: dtype)
            }
            return Qwen4ExpSelectorStream.singleScores(
                queries: q, pooled: k, overlay: nil, overlayStart: 0, totalBlocks: blocks,
                maskQOffset: offset, queryTokens: queryTokens, dtype: dtype)
        }
        if let overlay, queryTokens == 1 {
            let tiles = (blocks + 31) / 32
            let layout = MLXArray([
                Int32(clamping: overlayStart), Int32(clamping: overlay.dim(1)),
                Int32(clamping: blocks),
            ])
            let ov4 = overlay.asType(dtype).reshaped([1, 1, overlay.dim(1), 128])
            return decodeHeadpackOverlayKernel(
                [q, k, ov4, offset, layout], template: [("T", dtype)],
                grid: (tiles * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, blocks]], outputDTypes: [.float32])[0]
        }
        if let overlay, queryTokens > 1 {
            guard let variant = resolvedHeadpack,
                let selectedScores = Qwen4ExpBatchedHeadpack.scoresSingle(
                    queries: q, pooledKeys: pooledKeys, overlay: overlay,
                    maskQOffset: maskQOffset,
                    overlayStart: overlayStart, totalBlocks: blocks, variant: variant,
                    dtype: dtype)
            else { return nil }
            return selectedScores
        }
        if let variant = resolvedHeadpack, (1 ... 8).contains(queryTokens) {
            let threads = variant == 64 ? 256 : 128
            let tiles = (blocks + variant - 1) / variant
            let kernel = variant == 64 ? decodeHeadpack4WideKernel : decodeHeadpack4Kernel
            return kernel(
                [q, k, offset], template: [("T", dtype)],
                grid: (tiles * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[1, queryTokens, blocks]], outputDTypes: [.float32])[0]
        }
        if Qwen4ExpSelectTiles.active(dtype), Qwen4ExpSelectTiles.queryRows.contains(queryTokens) {
            return Qwen4ExpSelectTiles.scores(
                queries: q, pooled: k, maskOffset: offset, dtype: dtype)
        }
        let bn = wideBlocks(
            environment: environment, plainStack: v2 && queryTokens == 1, modelType: modelType)
        let subtiles = (blocks + bn - 1) / bn
        let split = [1, 2, 4].contains(resolvedWideSplit) ? resolvedWideSplit : wideScoreDefaultSplit
        let groups = wideGroups(subtiles: subtiles, split: split)
        return decodeWideScoreKernelFor(bn: bn)(
            [q, k, offset],
            template: [("T", dtype)],
            grid: (groups * wideScoreThreads, 1, 1),
            threadGroup: (wideScoreThreads, 1, 1),
            outputShapes: [[1, queryTokens, blocks]],
            outputDTypes: [.float32])[0]
    }

    /// `sorted(Qwen4ExpNativeIndexer.topKIndices(scores)!, axis: -1)
    /// .asType(.int32)`: fp32 `[1, M, N >= 512]` to int32 `[1, M, 512]`,
    /// each row ascending. Single-TG 1,024-thread 3-pass 11-bit radix for
    /// `N <= 8,192`; 2-stage multi-TG parallel Top-K (`P = min(32, ceil(N/2048))`,
    /// optionally capped by `maxPartitions` for caller-tuned row counts) for
    /// `N > 8,192`. Nil where today's path would not take the native top-k.
    static func ascendingTopK(
        _ scores: MLXArray, v2: Bool = false, maxPartitions: Int? = nil,
        modelType: String? = nil
    ) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.topKEnabled() else { return nil }
        guard scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32 else { return nil }
        let rows = scores.dim(1)
        let blocks = scores.dim(2)
        guard rows >= 1, blocks >= topK else { return nil }
        if !v2 {
            return ascendingTopKKernel(
                [scores], grid: (topKThreads * rows, 1, 1), threadGroup: (topKThreads, 1, 1),
                outputShapes: [[1, rows, topK]], outputDTypes: [.int32])[0]
        }
        let partitions: Int
        if W7FDiagnostics.topkSingle {
            partitions = 1
        } else if let override = W7FDiagnostics.topkPartsOverride {
            let cap = max(1, min(override, blocks / topK))
            partitions = min(cap, max(1, (blocks + topKPartitionBlocks - 1) / topKPartitionBlocks))
        } else {
            let cap: Int?
            if let maxPartitions {
                cap = maxPartitions
            } else if let modelType {
                cap = Qwen4ExpPlainLongCtxStack.topKPartitionCapInProcess(modelType: modelType)
            } else {
                cap = nil
            }
            partitions = topKPartitions(blocks: blocks, maxPartitions: cap)
        }
        if partitions == 1, Qwen4ExpSelectTiles.active(.bfloat16),
            Qwen4ExpSelectTiles.queryRows.contains(rows), Qwen4ExpSelectTiles.blocks.contains(blocks)
        {
            return Qwen4ExpSelectTiles.choice(scores)
        }
        if partitions == 1 {
            return wideAscendingTopKKernel(
                [scores],
                grid: (wideTopKThreads * rows, 1, 1),
                threadGroup: (wideTopKThreads, 1, 1),
                outputShapes: [[1, rows, topK]],
                outputDTypes: [.int32])[0]
        }
        let stage1 = twoStageTopKStage1Kernel(
            [scores],
            grid: (partitions * wideTopKThreads, rows, 1),
            threadGroup: (wideTopKThreads, 1, 1),
            outputShapes: [[1, rows, partitions * topK], [1, rows, partitions * topK]],
            outputDTypes: [.uint32, .uint32])
        return qwen4TwoStageTopKStage2Kernel(
            [stage1[0], stage1[1]],
            grid: (wideTopKThreads * rows, 1, 1),
            threadGroup: (wideTopKThreads, 1, 1),
            outputShapes: [[1, rows, topK]],
            outputDTypes: [.int32])[0]
    }
}

/// Legacy 64-thread narrow score kernel source, kept for the batched sparse
/// rows' score kernel (`Qwen4ExpBatchedSparseSelect`).
let qwen4NarrowScoreSource = """
        constexpr int BN = 64;
        constexpr int H = 4;
        constexpr int D = 128;
        constexpr int LDA = H * D + 8;
        constexpr int LDB = D + 8;
        constexpr float kInvSqrtD = 0.08838834764831845f;
        const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile_n = threadgroup_position_in_grid.x;
        const int M = int(queries_shape[2]);
        const int N = int(pooled_shape[2]);
        const int tiles_n = (N + BN - 1) / BN;
        if (int(tile_n) >= tiles_n || int(tid) >= 64) {
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        const int c_col = int(tile_n) * BN;
        const int sg_n = int(sg) * 32;
        const int mask_off = int(mask_q_offset[0]);
        const ulong q_h = ulong(queries_strides[1]);
        const ulong q_m = ulong(queries_strides[2]);
        const ulong q_d = ulong(queries_strides[3]);
        const ulong k_n = ulong(pooled_strides[2]);
        const ulong k_d = ulong(pooled_strides[3]);

        // Query rows 0 ..< M of every head (rows M ..< 8 zero, as the JIT
        // kernel's padded rows) and the tile's 64 pooled keys, all of D.
        alignas(16) threadgroup T As[8 * LDA];
        alignas(16) threadgroup T Bs[BN * LDB];
        for (int i = int(tid); i < 8 * H * D; i += 64) {
            const int r = i / (H * D);
            const int c = i - r * (H * D);
            const int h = c / D;
            const int d = c - h * D;
            As[r * LDA + c] = r < M
                ? queries[ulong(h) * q_h + ulong(r) * q_m + ulong(d) * q_d]
                : T(0);
        }
        if (c_col + BN <= N && k_d == 1) {
            for (int i = int(tid); i < BN * (D / 8); i += 64) {
                const int r = i / (D / 8);
                const int d8 = i - r * (D / 8);
                *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                    *((const device uint4*)(pooled + ulong(c_col + r) * k_n) + d8);
            }
        } else {
            for (int i = int(tid); i < BN * D; i += 64) {
                const int r = i / D;
                const int d = i - r * D;
                const int gn = c_col + r;
                Bs[r * LDB + d] = gn < N ? pooled[ulong(gn) * k_n + ulong(d) * k_d] : T(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        using Frag = QsaBaseMMAFrag<float>;
        QsaMMATile<float, 1, 4> Acc;
        Acc.clear();
        const short2 coord = Frag::get_coord(ushort(lane));

        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            QsaMMATile<float, 1, 4> Ctile;
            Ctile.clear();
            // The JIT kernel's chunk order: d0 += 16, then kk = 0, 8.
            STEEL_PRAGMA_UNROLL
            for (int d = 0; d < D; d += 8) {
                QsaMMATile<float, 1, 1> Atile;
                QsaMMATile<float, 1, 4> Btile;
                Atile.template load<T, 1, 1, LDA, 1>(
                    &As[coord.y * LDA + h * D + d + coord.x]);
                Btile.template load<T, 1, 1, 1, LDB>(
                    &Bs[(sg_n + coord.x) * LDB + d + coord.y]);
                qsa_tile_matmad<float, 1, 4, 1>(Ctile, Atile, Btile, Ctile);
            }
            STEEL_PRAGMA_UNROLL
            for (int t = 0; t < 8; ++t) {
                Acc.elems()[t] += metal::max(Ctile.elems()[t], 0.0f);
            }
        }

        const short sm = coord.y;
        const short sn = coord.x;
        const int row = sm;
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            const thread auto& frag = Acc.frag_at(0, j);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < 2; ++e) {
                const int col = c_col + sg_n + j * 8 + sn + e;
                const bool masked = col >= (mask_off + row + 1) / 4;
                if (row < M && col < N) {
                    scores[size_t(row) * size_t(N) + size_t(col)] =
                        masked ? kSentinel : frag[e] * kInvSqrtD;
                }
            }
        }
        threadgroup_clear(tid, 64, As, Bs);
    """

/// Legacy 256-thread ascending top-k kernel source, kept for the batched
/// sparse rows' top-k kernel (`Qwen4ExpBatchedSparseSelect`).
let qwen4AscendingTopKSource = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 256;
        constexpr uint kSimdgroups = THREADS / 32;

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        alignas(16) threadgroup atomic_uint hist[256];
        alignas(16) threadgroup uint state[2];
        alignas(16) threadgroup uint partial_a[kSimdgroups];
        alignas(16) threadgroup uint partial_b[kSimdgroups];

        if (tid == 0) {
            state[0] = 0;
            state[1] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const uint logical_tid = THREADS - 1 - tid;
        const uint segment = (K + THREADS - 1) / THREADS;
        const uint start = logical_tid * segment;
        const uint stop = metal::min(start + segment, K);
        const uint count = start < K ? stop - start : 0u;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);

        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix = state[0];
            const uint greater_before = state[1];
            // Integer counts: any visiting order gives the same histogram.
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const bool prefix_match = shift == 24 ||
                    (key >> uint(shift + 8)) == (prefix >> uint(shift + 8));
                if (prefix_match) {
                    atomic_fetch_add_explicit(
                        &hist[(key >> uint(shift)) & 255u],
                        1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // The top-k kernel's walk from byte 255 down as a suffix scan:
            // thread t owns byte 255 - t; `above` counts the higher bytes.
            const uint byte = 255u - tid;
            const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
            uint above = metal::simd_prefix_exclusive_sum(bucket);
            if (lane == 31) {
                partial_a[simd] = above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0; s < simd; ++s) {
                above += partial_a[s];
            }
            if (greater_before + above < uint(TOPK)
                && greater_before + above + bucket >= uint(TOPK))
            {
                state[0] = prefix | (byte << uint(shift));
                state[1] = greater_before + above;
            } else if (tid == uint(THREADS) - 1u
                && greater_before + above + bucket < uint(TOPK))
            {
                // No byte reached TOPK: the walk ends at byte 0 with every
                // bucket counted (as the top-k kernel's loop does).
                state[1] = greater_before + above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint threshold = state[0];
        const uint greater_total = state[1];
        uint local_greater = 0;
        uint local_ties = 0;
        for (uint step = 0; step < count; ++step) {
            const uint index = stop - 1 - step;
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            local_greater += key > threshold ? 1u : 0u;
            local_ties += key == threshold ? 1u : 0u;
        }

        uint pre_greater = metal::simd_prefix_exclusive_sum(local_greater);
        uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
        if (lane == 31) {
            partial_a[simd] = pre_greater + local_greater;
            partial_b[simd] = pre_ties + local_ties;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const uint group_greater = lane < kSimdgroups ? partial_a[lane] : 0u;
            const uint group_ties = lane < kSimdgroups ? partial_b[lane] : 0u;
            const uint group_pre_greater =
                metal::simd_prefix_exclusive_sum(group_greater);
            const uint group_pre_ties =
                metal::simd_prefix_exclusive_sum(group_ties);
            if (lane < kSimdgroups) {
                partial_a[lane] = group_pre_greater;
                partial_b[lane] = group_pre_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre_greater += partial_a[simd];
        pre_ties += partial_b[simd];

        const uint tie_budget = uint(TOPK) - greater_total;
        const uint selected_ties = pre_ties >= tie_budget
            ? 0u
            : metal::min(local_ties, tie_budget - pre_ties);
        const uint local_selected = local_greater + selected_ties;

        uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
        if (lane == 31) {
            partial_a[simd] = pre_selected + local_selected;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const uint group_selected = lane < kSimdgroups ? partial_a[lane] : 0u;
            const uint group_pre_selected =
                metal::simd_prefix_exclusive_sum(group_selected);
            if (lane < kSimdgroups) {
                partial_a[lane] = group_pre_selected;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Positions run in strictly descending block order; slot
        // TOPK - 1 - position is the ascending order.
        uint output_pos = partial_a[simd] + pre_selected;
        uint ties_seen = pre_ties;
        device int* row_out = indices + size_t(row) * size_t(TOPK);
        for (uint step = 0; step < count; ++step) {
            const uint index = stop - 1 - step;
            const uint key = qwen4_ordered_key_32(row_scores[index]);
            bool selected = key > threshold;
            if (key == threshold) {
                selected = ties_seen < tie_budget;
                ties_seen++;
            }
            if (selected) {
                row_out[uint(TOPK) - 1u - output_pos] = int(index);
                output_pos++;
            }
        }
        threadgroup_clear(tid, THREADS, hist, state, partial_a, partial_b);
    """

private let narrowScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_narrow",
    inputNames: ["queries", "pooled", "mask_q_offset"], outputNames: ["scores"],
    source: qwen4NarrowScoreSource, header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

private let ascendingTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending",
    inputNames: ["scores"], outputNames: ["indices"],
    source: qwen4AscendingTopKSource, header: qwen4IndexerScoreHeader, ensureRowContiguous: true)

/// Wide 4-SIMD-group (128-thread, 8.3 KB TG mem) 8x8 MMA scorer for 1...8
/// query rows: exact same MMA chain, head-order ReLU sum, mask and scale as
/// `qwen4NarrowScoreSource` and `Qwen4ExpWideSelect.scoreSource`.
/// Parametric source for the wide decode score kernel: `bn` keys per
/// simdgroup subtile (8, 16 or 32) and `tiles = bn / 8` 8-column MMA tiles.
/// The MMA chain over d, head-order ReLU sum, mask and scale are unchanged,
/// so every score has the same bits for any `bn`.
func decodeWideScoreSource(bn: Int) -> String {
    let tiles = bn / 8
    return """
            constexpr int BN = \(bn);
            constexpr int SGS = 4;
            constexpr int J = \(tiles);
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = H * D + 8;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tg_n = threadgroup_position_in_grid.x;
            const uint tgs_n = threadgroups_per_grid.x;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int mask_off = int(mask_q_offset[0]);
            const int subtiles = (N + BN - 1) / BN;
            if (int(tg_n) * SGS >= subtiles || int(tid) >= 32 * SGS) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            // Row-contiguous [1, 1, N, 128] (ensureRowContiguous).
            const ulong k_n = ulong(D);

            alignas(16) threadgroup T As[8 * LDA];
            for (int i = int(tid); i < 8 * H * D; i += 32 * SGS) {
                const int r = i / (H * D);
                const int c = i - r * (H * D);
                const int h = c / D;
                const int d = c - h * D;
                As[r * LDA + c] = r < M
                    ? queries[ulong(h) * q_h + ulong(r) * q_m + ulong(d) * q_d]
                    : T(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const short sm = coord.y;
            const short sn = coord.x;
            const int row = sm;
            for (int st = int(tg_n) * SGS + int(sg); st < subtiles; st += int(tgs_n) * SGS) {
                const int c_col = st * BN;
                QsaMMATile<float, 1, J> C0;
                QsaMMATile<float, 1, J> C1;
                QsaMMATile<float, 1, J> C2;
                QsaMMATile<float, 1, J> C3;
                C0.clear();
                C1.clear();
                C2.clear();
                C3.clear();
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < D; d += 8) {
                    QsaMMATile<float, 1, J> Btile;
                    STEEL_PRAGMA_UNROLL
                    for (int j = 0; j < J; ++j) {
                        STEEL_PRAGMA_UNROLL
                        for (int e = 0; e < 2; ++e) {
                            const int gn = c_col + j * 8 + int(sn) + e;
                            Btile.frag_at(0, j)[e] = gn < N
                                ? static_cast<float>(pooled[ulong(gn) * k_n + ulong(d + int(sm))])
                                : 0.0f;
                        }
                    }
                    QsaMMATile<float, 1, 1> Atile;
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 0 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C0, Atile, Btile, C0);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 1 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C1, Atile, Btile, C1);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 2 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C2, Atile, Btile, C2);
                    Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + 3 * D + d + sn]);
                    qsa_tile_matmad<float, 1, J, 1>(C3, Atile, Btile, C3);
                }
                QsaMMATile<float, 1, J> Acc;
                Acc.clear();
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C0.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C1.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C2.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 2 * J; ++t) {
                    Acc.elems()[t] += metal::max(C3.elems()[t], 0.0f);
                }
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < J; ++j) {
                    const thread auto& frag = Acc.frag_at(0, j);
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < 2; ++e) {
                        const int col = c_col + j * 8 + int(sn) + e;
                        const bool masked = col >= (mask_off + row + 1) / 4;
                        if (row < M && col < N) {
                            scores[size_t(row) * size_t(N) + size_t(col)] =
                                masked ? kSentinel : frag[e] * kInvSqrtD;
                        }
                    }
                }
            }
        threadgroup_clear(tid, 32 * SGS, As);
    """
}

private let decodeWideScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_wide",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: decodeWideScoreSource(bn: 32),
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

private let decodeWideScoreBNLock = NSLock()
nonisolated(unsafe) private var decodeWideScoreBNKernels: [Int: MLXFast.MLXFastKernel] = [:]

/// `decodeWideScoreKernel` with `bn`-key subtiles (`DARKBLOOM_QWEN4_QSA_WIDE_BN`
/// 8 or 16; default/unset/32 is the parent 32-key kernel). Smaller subtiles
/// produce more independent warps at long context, hiding the strided pooled
/// loads' latency with identical per-key arithmetic.
private func decodeWideScoreKernelFor(bn: Int) -> MLXFast.MLXFastKernel {
    if bn == 32 { return decodeWideScoreKernel }
    return decodeWideScoreBNLock.withLock {
        if let cached = decodeWideScoreBNKernels[bn] { return cached }
        let kernel = MLXFast.metalKernel(
            name: "darkbloom_qwen4_qsa_indexer_score_decode_wide_bn\(bn)",
            inputNames: ["queries", "pooled", "mask_q_offset"],
            outputNames: ["scores"],
            source: decodeWideScoreSource(bn: bn),
            header: qwen4IndexerScoreHeader,
            ensureRowContiguous: true)
        decodeWideScoreBNKernels[bn] = kernel
        return kernel
    }
}

/// Head-packed, threadgroup-staged decode/verify score kernel
/// (`DARKBLOOM_QWEN4_QSA_PACKED_SCORE=1`). One threadgroup covers 64 keys:
/// keys are staged into threadgroup memory with coalesced `uint4` loads; two
/// 32-key warp tiles run the parent 8x8 MMA chain with query/head rows packed
/// four heads per query (rows 0..3 query 2p heads 0..3, rows 4..7 query 2p+1).
/// The per-head ReLU sum is applied in the parent order (head 0,1,2,3), then
/// the same mask and scale, so every score has the same bits.
private let decodePackedScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_packed",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: """
            constexpr int BN = 64;
            constexpr int SGS = 2;
            constexpr int THREADS = 32 * SGS;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = D + 8;
            constexpr int LDB = D + 8;
            constexpr int MAX_PAIRS = 4;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tile_n = threadgroup_position_in_grid.x;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int mask_off = int(mask_q_offset[0]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= THREADS) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(pooled_strides[2]);
            const ulong k_d = ulong(pooled_strides[3]);

            const int c_col = int(tile_n) * BN;
            const int pairs = (M + 1) / 2;

            // Packed query/head rows: pair p, local rows 0..3 are query 2p's
            // four heads, local rows 4..7 query 2p+1's four heads.
            alignas(16) threadgroup T As[MAX_PAIRS * 8 * LDA];
            for (int i = int(tid); i < pairs * 8 * D; i += THREADS) {
                const int rowall = i / D;
                const int d = i - rowall * D;
                const int p = rowall / 8;
                const int r = rowall - p * 8;
                const int qrow = p * 2 + (r >= 4 ? 1 : 0);
                const int h = r & 3;
                As[rowall * LDA + d] = qrow < M
                    ? queries[ulong(h) * q_h + ulong(qrow) * q_m + ulong(d) * q_d]
                    : T(0);
            }
            alignas(16) threadgroup T Bs[BN * LDB];
            if (c_col + BN <= N && k_d == 1) {
                for (int i = int(tid); i < BN * (D / 8); i += THREADS) {
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)(pooled + ulong(c_col + r) * k_n) + d8);
                }
            } else {
                for (int i = int(tid); i < BN * D; i += THREADS) {
                    const int r = i / D;
                    const int d = i - r * D;
                    const int gn = c_col + r;
                    Bs[r * LDB + d] = gn < N
                        ? pooled[ulong(gn) * k_n + ulong(d) * k_d]
                        : T(0);
                }
            }
            alignas(16) threadgroup float red[SGS * 8 * 32];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int sg_n = int(sg) * 32;
            const int col_base = c_col + sg_n;

            for (int p = 0; p < pairs; ++p) {
                QsaMMATile<float, 1, 4> C;
                C.clear();
                for (int d = 0; d < D; d += 8) {
                    QsaMMATile<float, 1, 1> Atile;
                    Atile.template load<T, 1, 1, LDA, 1>(
                        &As[(p * 8 + sm) * LDA + d + sn]);
                    QsaMMATile<float, 1, 4> Btile;
                    Btile.template load<T, 1, 1, 1, LDB>(
                        &Bs[(sg_n + sn) * LDB + d + sm]);
                    qsa_tile_matmad<float, 1, 4, 1>(C, Atile, Btile, C);
                }
                threadgroup float* scratch = &red[int(sg) * (8 * 32)];
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const thread auto& frag = C.frag_at(0, j);
                    STEEL_PRAGMA_UNROLL
                    for (int e = 0; e < 2; ++e) {
                        scratch[sm * 32 + j * 8 + sn + e] = frag[e];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int col = col_base + int(lane);
                const int q0 = p * 2;
                const int q1 = p * 2 + 1;
                if (col < N) {
                    if (q0 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[0 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[1 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[2 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[3 * 32 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q0 + 1) / 4;
                        scores[size_t(q0) * size_t(N) + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                    if (q1 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[4 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[5 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[6 * 32 + int(lane)], 0.0f);
                        acc += metal::max(scratch[7 * 32 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q1 + 1) / 4;
                        scores[size_t(q1) * size_t(N) + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        \(KernelScratch.clear("As[pairs * 8 * LDA] Bs red", barrier: false))
        """,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// Head-packed decode/verify score kernel (`DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE`
/// =32 BN=32 SGS=4, =64 BN=64 SGS=8; W7F aliases): each threadgroup stages the
/// `bn` pooled key rows with coalesced uint4 loads into threadgroup memory and
/// processes pairs of query rows (`(M+1)/2` pairs, M <= 8). Rows 0..3 carry
/// query 2p's four heads and rows 4..7 carry query 2p+1's (zeros past M); one
/// 8-row/8-key MMA chain per pair and d-step. Head-order ReLU sum, mask and
/// scale match the parent wide kernel, so every score keeps the same bits.
private func decodeHeadpackSource(bn: Int, sgs: Int) -> String {
    """
            constexpr int BN = \(bn);
            constexpr int SGS = \(sgs);
            constexpr int THREADS = 32 * SGS;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = D + 8;
            constexpr int LDB = D + 8;
            constexpr int MAX_PAIRS = 4;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tile_n = threadgroup_position_in_grid.x;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int mask_off = int(mask_q_offset[0]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= THREADS) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(pooled_strides[2]);
            const ulong k_d = ulong(pooled_strides[3]);
            const int c_col = int(tile_n) * BN;
            const int pairs = (M + 1) / 2;

            alignas(16) threadgroup T As[MAX_PAIRS * 8 * LDA];
            for (int i = int(tid); i < pairs * 8 * D; i += THREADS) {
                const int rowall = i / D;
                const int d = i - rowall * D;
                const int p = rowall / 8;
                const int r = rowall - p * 8;
                const int qrow = p * 2 + (r >= 4 ? 1 : 0);
                const int h = r & 3;
                As[rowall * LDA + d] = qrow < M
                    ? queries[ulong(h) * q_h + ulong(qrow) * q_m + ulong(d) * q_d]
                    : T(0);
            }
            alignas(16) threadgroup T Bs[BN * LDB];
            if (c_col + BN <= N && k_d == 1 && k_n == ulong(D)) {
                for (int i = int(tid); i < BN * (D / 8); i += THREADS) {
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)(pooled + ulong(c_col + r) * k_n) + d8);
                }
            } else {
                for (int i = int(tid); i < BN * D; i += THREADS) {
                    const int r = i / D;
                    const int d = i - r * D;
                    const int gn = c_col + r;
                    Bs[r * LDB + d] = gn < N
                        ? pooled[ulong(gn) * k_n + ulong(d) * k_d]
                        : T(0);
                }
            }
            alignas(16) threadgroup float red[SGS * 8 * 8];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int col_base = c_col + int(sg) * 8;
            for (int p = 0; p < pairs; ++p) {
                QsaMMATile<float, 1, 1> C;
                C.clear();
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < D; d += 8) {
                    QsaMMATile<float, 1, 1> Atile;
                    Atile.template load<T, 1, 1, LDA, 1>(
                        &As[(p * 8 + sm) * LDA + d + sn]);
                    QsaMMATile<float, 1, 1> Btile;
                    Btile.template load<T, 1, 1, 1, LDB>(
                        &Bs[(int(sg) * 8 + sn) * LDB + d + sm]);
                    qsa_tile_matmad<float, 1, 1, 1>(C, Atile, Btile, C);
                }
                threadgroup float* scratch = &red[int(sg) * (8 * 8)];
                const thread auto& frag = C.frag_at(0, 0);
                STEEL_PRAGMA_UNROLL
                for (int e = 0; e < 2; ++e) {
                    scratch[sm * 8 + sn + e] = frag[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(lane) < 8) {
                    const int col = col_base + int(lane);
                    const int q0 = p * 2;
                    const int q1 = p * 2 + 1;
                    if (col < N && q0 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[0 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[1 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[2 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[3 * 8 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q0 + 1) / 4;
                        scores[size_t(q0) * size_t(N) + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                    if (col < N && q1 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[4 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[5 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[6 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[7 * 8 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q1 + 1) / 4;
                        scores[size_t(q1) * size_t(N) + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        \(KernelScratch.clear("As[pairs * 8 * LDA] Bs red", barrier: false))
        """
}

private let decodeHeadpack4Kernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_headpack4",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: decodeHeadpackSource(bn: 32, sgs: 4),
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: false
)

private let decodeHeadpack4WideKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_headpack4_64",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: decodeHeadpackSource(bn: 64, sgs: 8),
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: false
)


private let decodeHeadpackOverlayKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_decode_headpack4_overlay",
    inputNames: ["queries", "pooled", "overlay", "mask_q_offset", "layout"],
    outputNames: ["scores"],
    source: """
            constexpr int BN = 32;
            constexpr int SGS = 4;
            constexpr int THREADS = 32 * SGS;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = D + 8;
            constexpr int LDB = D + 8;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tile_n = threadgroup_position_in_grid.x;
            const int recent_start = int(layout[0]);
            const int N = int(layout[2]);
            const int mask_off = int(mask_q_offset[0]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= THREADS) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(pooled_strides[2]);
            const ulong k_d = ulong(pooled_strides[3]);
            const ulong o_n = ulong(overlay_strides[2]);
            const ulong o_d = ulong(overlay_strides[3]);
            const int c_col = int(tile_n) * BN;

            alignas(16) threadgroup T As[8 * LDA];
            for (int i = int(tid); i < 8 * D; i += THREADS) {
                const int r = i / D;
                const int d = i - r * D;
                As[r * LDA + d] = r < H
                    ? queries[ulong(r) * q_h + ulong(d) * q_d]
                    : T(0);
            }
            alignas(16) threadgroup T Bs[BN * LDB];
            if (c_col + BN <= N && k_d == 1 && o_d == 1 && k_n == ulong(D) && o_n == ulong(D)) {
                for (int i = int(tid); i < BN * (D / 8); i += THREADS) {
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    const int gn = c_col + r;
                    const device T* src = gn < recent_start
                        ? pooled + ulong(gn) * k_n
                        : overlay + ulong(gn - recent_start) * o_n;
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)src + d8);
                }
            } else {
                for (int i = int(tid); i < BN * D; i += THREADS) {
                    const int r = i / D;
                    const int d = i - r * D;
                    const int gn = c_col + r;
                    T v = T(0);
                    if (gn < N) {
                        v = gn < recent_start
                            ? pooled[ulong(gn) * k_n + ulong(d) * k_d]
                            : overlay[ulong(gn - recent_start) * o_n + ulong(d) * o_d];
                    }
                    Bs[r * LDB + d] = v;
                }
            }
            alignas(16) threadgroup float red[SGS * 8 * 8];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int col_base = c_col + int(sg) * 8;
            QsaMMATile<float, 1, 1> C;
            C.clear();
            STEEL_PRAGMA_UNROLL
            for (int d = 0; d < D; d += 8) {
                QsaMMATile<float, 1, 1> Atile;
                Atile.template load<T, 1, 1, LDA, 1>(&As[sm * LDA + d + sn]);
                QsaMMATile<float, 1, 1> Btile;
                Btile.template load<T, 1, 1, 1, LDB>(
                    &Bs[(int(sg) * 8 + sn) * LDB + d + sm]);
                qsa_tile_matmad<float, 1, 1, 1>(C, Atile, Btile, C);
            }
            threadgroup float* scratch = &red[int(sg) * (8 * 8)];
            const thread auto& frag = C.frag_at(0, 0);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < 2; ++e) {
                scratch[sm * 8 + sn + e] = frag[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(lane) < 8) {
                const int col = col_base + int(lane);
                if (col < N) {
                    float acc = 0.0f;
                    acc += metal::max(scratch[0 * 8 + int(lane)], 0.0f);
                    acc += metal::max(scratch[1 * 8 + int(lane)], 0.0f);
                    acc += metal::max(scratch[2 * 8 + int(lane)], 0.0f);
                    acc += metal::max(scratch[3 * 8 + int(lane)], 0.0f);
                    const bool masked = col >= (mask_off + 1) / 4;
                    scores[size_t(col)] = masked ? kSentinel : acc * kInvSqrtD;
                }
            }
            threadgroup_clear(tid, THREADS, As, Bs, red);
        """,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: false
)

/// Threadgroup scans, radix bin selection, and 512-element ascending bitonic
/// sort helpers for 1,024-thread decode & wide-select Top-K kernels.
let qwen4TopK1024Header = """

        // Exclusive prefix of `value` over 1,024 threads (32 SIMD groups).
        inline uint qsa_exclusive_scan_1024(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b) {
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint g = partial_a[lane];
                partial_b[lane] = metal::simd_prefix_exclusive_sum(g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Inclusive prefix of `value` over 1,024 threads, also writing grand total.
        inline uint qsa_inclusive_scan_1024(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b,
            threadgroup uint& total_out) {
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint g = partial_a[lane];
                const uint g_pre = metal::simd_prefix_exclusive_sum(g);
                partial_b[lane] = g_pre;
                if (lane == 31u) {
                    total_out = g_pre + g;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + value + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Highest bin (of `bins` in {1024, 2048}) containing the `target_k`-th
        // largest key given `above` keys in strictly higher buckets:
        // state[0] = bin, state[1] = keys strictly above it, state[2] = bin count.
        inline void qsa_find_bin_1024(
            threadgroup atomic_uint* hist, int bins, uint above, uint target_k,
            uint tid, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b, threadgroup uint* state) {
            const int per = bins / 1024;
            const int hi = bins - 1 - int(tid) * per;
            uint mine = 0u;
            for (int i = 0; i < per; ++i) {
                mine += atomic_load_explicit(&hist[hi - i], memory_order_relaxed);
            }
            const uint before = qsa_exclusive_scan_1024(mine, lane, simd, partial_a, partial_b) + above;
            if (before < target_k && before + mine >= target_k) {
                uint greater = before;
                for (int i = 0; i < per; ++i) {
                    const int b = hi - i;
                    const uint bucket = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (greater + bucket >= target_k) {
                        state[0] = uint(b);
                        state[1] = greater;
                        state[2] = bucket;
                        break;
                    }
                    greater += bucket;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // In-place ascending bitonic sort of 512 uint indices using 1,024 threads.
        inline void qsa_bitonic_sort_512_1024(threadgroup uint* sel_idx, uint tid) {
            for (uint k = 2u; k <= 512u; k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    if (tid < 256u) {
                        const uint i = ((tid & ~(j - 1u)) << 1) | (tid & (j - 1u));
                        const uint ixj = i | j;
                        const bool asc = (i & k) == 0u;
                        const uint a = sel_idx[i];
                        const uint b = sel_idx[ixj];
                        if ((a > b) == asc) {
                            sel_idx[i] = b;
                            sel_idx[ixj] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    """

/// Single-TG 1,024-thread 3-pass 11-bit coalesced radix Top-512 + in-TG
/// ascending bitonic sort (`N <= 8,192` cached in registers for 1 DRAM read;
/// also handles arbitrary `N >= 512`). Shared with `Qwen4ExpWideSelect`.
let qwen4WideAscendingTopKSource = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 1024;
        constexpr int BINS = 2048;
        constexpr int LOW_BINS = 1024;
        constexpr uint kSimdgroups = THREADS / 32;
        constexpr uint MAX_REG = 8u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.x;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        alignas(16) threadgroup atomic_uint hist[BINS];
        alignas(16) threadgroup uint sel_idx[TOPK];
        alignas(16) threadgroup uint partial_a[kSimdgroups];
        alignas(16) threadgroup uint partial_b[kSimdgroups];
        alignas(16) threadgroup uint state[4];
        threadgroup atomic_uint out_count;

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);

        uint reg_keys[MAX_REG];
        const bool use_reg = (K <= uint(THREADS) * MAX_REG);
        uint reg_n = 0u;

        // Pass 1: top 11 bits (shift = 21, 2048 bins), stride-1 coalesced.
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                reg_keys[reg_n++] = key;
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint d1 = state[0];
        const uint above1 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: middle 11 bits (shift = 10, 2048 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint prefix22 = (d1 << 11) | state[0];
        const uint above2 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: low 10 bits (shift = 0, 1024 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        if (tid == 0u) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint threshold = (prefix22 << 10) | state[0];
        const uint greater_total = state[1];
        const uint eq_total = state[2];
        const uint tie_budget = uint(TOPK) - greater_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 4: coalesced gather with exact (key desc, index desc) tie-breaking.
        if (eq_total <= tie_budget) {
            if (use_reg) {
                for (uint j = 0u; j < reg_n; ++j) {
                    if (reg_keys[j] >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = j * uint(THREADS) + tid;
                    }
                }
            } else {
                for (uint index = tid; index < K; index += uint(THREADS)) {
                    if (qwen4_ordered_key_32(row_scores[index]) >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = index;
                    }
                }
            }
        } else {
            uint tie_remaining = tie_budget;
            const int num_chunks = int((K + uint(THREADS) - 1u) / uint(THREADS));
            for (int c = num_chunks - 1; c >= 0; --c) {
                const uint index = uint(c) * uint(THREADS) + tid;
                const bool valid = index < K;
                const uint key = valid
                    ? (use_reg ? reg_keys[c & 7] : qwen4_ordered_key_32(row_scores[index]))
                    : 0u;
                if (valid && key > threshold) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    sel_idx[slot] = index;
                }
                if (tie_remaining > 0u) {
                    const bool is_eq = valid && (key == threshold);
                    const uint pre_inc = qsa_inclusive_scan_1024(
                        is_eq ? 1u : 0u, lane, simd, partial_a, partial_b, state[3]);
                    const uint chunk_eq = state[3];
                    if (is_eq && (chunk_eq - pre_inc) < tie_remaining) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = index;
                    }
                    tie_remaining = chunk_eq >= tie_remaining ? 0u : (tie_remaining - chunk_eq);
                    if (tie_remaining == 0u && greater_total == 0u) {
                        break;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qsa_bitonic_sort_512_1024(sel_idx, tid);
        device int* row_out = indices + size_t(row) * size_t(TOPK);
        if (tid < uint(TOPK)) {
            row_out[tid] = int(sel_idx[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_zero_arrays(tid, THREADS, hist, sel_idx, partial_a, partial_b, state);
    """

/// Stage 1 of 2-stage multi-TG Top-512 (`N > 8,192`): `P` threadgroups per
/// row (`P = threadgroups_per_grid.x`, runtime grid dim) each compute exact
/// local top-512 `(ordered_key, index)` pairs under `(key desc, index desc)`.
/// Slices with `<= 512` elements (possible on short ragged rows in batched
/// wide select) copy directly and mark padding slots `idx = 0xFFFFFFFFu`.
/// Shared with `Qwen4ExpWideSelect`.
let qwen4TwoStageTopKStage1Source = """
        constexpr int TOPK = 512;
        constexpr int THREADS = 1024;
        constexpr int BINS = 2048;
        constexpr int LOW_BINS = 1024;
        constexpr uint kSimdgroups = THREADS / 32;
        constexpr uint MAX_REG = 4u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint p = threadgroup_position_in_grid.x;
        const uint P = threadgroups_per_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint rows = uint(scores_shape[1]);
        const uint K = uint(scores_shape[2]);
        if (row >= rows || p >= P || tid >= uint(THREADS) || K < uint(TOPK)) {
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        const uint slice_start = uint((ulong(p) * ulong(K)) / ulong(P));
        const uint slice_stop = uint((ulong(p + 1u) * ulong(K)) / ulong(P));
        const uint slice_count = slice_stop - slice_start;
        const device float* row_scores =
            scores + size_t(row) * size_t(scores_strides[1]);
        const size_t out_base = (size_t(row) * size_t(P) + size_t(p)) * size_t(TOPK);
        device uint* out_keys = stage1_keys + out_base;
        device uint* out_idx = stage1_indices + out_base;

        if (slice_count <= uint(TOPK)) {
            if (tid < uint(TOPK)) {
                if (tid < slice_count) {
                    const uint idx = slice_start + tid;
                    out_keys[tid] = qwen4_ordered_key_32(row_scores[idx]);
                    out_idx[tid] = idx;
                } else {
                    out_keys[tid] = 0u;
                    out_idx[tid] = 0xFFFFFFFFu;
                }
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        alignas(16) threadgroup atomic_uint hist[BINS];
        alignas(16) threadgroup uint partial_a[kSimdgroups];
        alignas(16) threadgroup uint partial_b[kSimdgroups];
        alignas(16) threadgroup uint state[4];
        threadgroup atomic_uint out_count;

        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        uint reg_keys[MAX_REG];
        const bool use_reg = (slice_count <= uint(THREADS) * MAX_REG);
        uint reg_n = 0u;

        // Pass 1: top 11 bits (shift = 21, 2048 bins), stride-1 coalesced.
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                reg_keys[reg_n++] = key;
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint d1 = state[0];
        const uint above1 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: middle 11 bits (shift = 10, 2048 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint prefix22 = (d1 << 11) | state[0];
        const uint above2 = state[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: low 10 bits (shift = 0, 1024 bins).
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        if (tid == 0u) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_reg) {
            for (uint j = 0u; j < reg_n; ++j) {
                const uint key = reg_keys[j];
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        } else {
            for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                if ((key >> 10) == prefix22) {
                    atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
        const uint threshold = (prefix22 << 10) | state[0];
        const uint greater_total = state[1];
        const uint eq_total = state[2];
        const uint tie_budget = uint(TOPK) - greater_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 4: emit slice's exact local top-512 (key, original_index) pairs.
        if (eq_total <= tie_budget) {
            if (use_reg) {
                for (uint j = 0u; j < reg_n; ++j) {
                    const uint key = reg_keys[j];
                    if (key >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + j * uint(THREADS) + tid;
                    }
                }
            } else {
                for (uint off = tid; off < slice_count; off += uint(THREADS)) {
                    const uint key = qwen4_ordered_key_32(row_scores[slice_start + off]);
                    if (key >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + off;
                    }
                }
            }
        } else {
            uint tie_remaining = tie_budget;
            const int num_chunks = int((slice_count + uint(THREADS) - 1u) / uint(THREADS));
            for (int c = num_chunks - 1; c >= 0; --c) {
                const uint off = uint(c) * uint(THREADS) + tid;
                const bool valid = off < slice_count;
                const uint key = valid
                    ? (use_reg ? reg_keys[c & 3] : qwen4_ordered_key_32(row_scores[slice_start + off]))
                    : 0u;
                if (valid && key > threshold) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    out_keys[slot] = key;
                    out_idx[slot] = slice_start + off;
                }
                if (tie_remaining > 0u) {
                    const bool is_eq = valid && (key == threshold);
                    const uint pre_inc = qsa_inclusive_scan_1024(
                        is_eq ? 1u : 0u, lane, simd, partial_a, partial_b, state[3]);
                    const uint chunk_eq = state[3];
                    if (is_eq && (chunk_eq - pre_inc) < tie_remaining) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        out_keys[slot] = key;
                        out_idx[slot] = slice_start + off;
                    }
                    tie_remaining = chunk_eq >= tie_remaining ? 0u : (tie_remaining - chunk_eq);
                    if (tie_remaining == 0u && greater_total == 0u) {
                        break;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            atomic_store_explicit(&out_count, 0, memory_order_relaxed);
        }
        threadgroup_zero_arrays(tid, THREADS, hist, partial_a, partial_b, state);
    """

/// Stage 2 of 2-stage multi-TG Top-512: 1 TG of 1,024 threads per row reduces
/// `P * 512 <= 16,384` L2-hot `(ordered_key, index)` pairs to the exact global
/// top-512 under `(key desc, index desc)` and bitonic-sorts indices ascending.
/// Shared by `Qwen4ExpDecodeSelector` and `Qwen4ExpWideSelect`.
let qwen4TwoStageTopKStage2Source = """
            constexpr int TOPK = 512;
            constexpr int THREADS = 1024;
            constexpr int BINS = 2048;
            constexpr int LOW_BINS = 1024;
            constexpr uint kSimdgroups = THREADS / 32;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(stage1_keys_shape[1]);
            const uint M = uint(stage1_keys_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || M < uint(TOPK)) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            alignas(16) threadgroup atomic_uint hist[BINS];
            alignas(16) threadgroup uint sel_idx[TOPK];
            alignas(16) threadgroup uint partial_a[kSimdgroups];
            alignas(16) threadgroup uint partial_b[kSimdgroups];
            alignas(16) threadgroup uint state[4];
            threadgroup atomic_uint out_count;

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const device uint* row_keys =
                stage1_keys + size_t(row) * size_t(stage1_keys_strides[1]);
            const device uint* row_idx =
                stage1_indices + size_t(row) * size_t(stage1_indices_strides[1]);

            // Score radix Pass 1: top 11 bits (shift = 21).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    atomic_fetch_add_explicit(&hist[row_keys[pos] >> 21], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, BINS, 0u, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Score radix Pass 2: middle 11 bits (shift = 10).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    const uint key = row_keys[pos];
                    if ((key >> 21) == d1) {
                        atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, BINS, above1, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint prefix22 = (d1 << 11) | state[0];
            const uint above2 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Score radix Pass 3: low 10 bits (shift = 0).
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            if (tid == 0u) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                if (row_idx[pos] != 0xFFFFFFFFu) {
                    const uint key = row_keys[pos];
                    if ((key >> 10) == prefix22) {
                        atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin_1024(hist, LOW_BINS, above2, uint(TOPK), tid, lane, simd, partial_a, partial_b, state);
            const uint threshold = (prefix22 << 10) | state[0];
            const uint greater_total = state[1];
            const uint eq_total = state[2];
            const uint tie_budget = uint(TOPK) - greater_total;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (eq_total <= tie_budget) {
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] >= threshold) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = idx;
                    }
                }
            } else {
                // Exact (key desc, index desc) tie split: find the tie_budget-th
                // largest original index among entries with key == threshold via
                // 3-pass 11-bit radix on the distinct original indices.
                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold) {
                        atomic_fetch_add_explicit(&hist[idx >> 21], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, BINS, 0u, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint id1 = state[0];
                const uint iabove1 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + uint(THREADS)], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold && (idx >> 21) == id1) {
                        atomic_fetch_add_explicit(&hist[(idx >> 10) & 0x7FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, BINS, iabove1, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint iprefix22 = (id1 << 11) | state[0];
                const uint iabove2 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu && row_keys[pos] == threshold && (idx >> 10) == iprefix22) {
                        atomic_fetch_add_explicit(&hist[idx & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_find_bin_1024(hist, LOW_BINS, iabove2, tie_budget, tid, lane, simd, partial_a, partial_b, state);
                const uint idx_threshold = (iprefix22 << 10) | state[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pos = tid; pos < M; pos += uint(THREADS)) {
                    const uint idx = row_idx[pos];
                    if (idx != 0xFFFFFFFFu) {
                        const uint key = row_keys[pos];
                        if (key > threshold || (key == threshold && idx >= idx_threshold)) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = idx;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            qsa_bitonic_sort_512_1024(sel_idx, tid);
            device int* row_out = indices + size_t(row) * size_t(TOPK);
            if (tid < uint(TOPK)) {
                row_out[tid] = int(sel_idx[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
            }
            threadgroup_zero_arrays(tid, THREADS, hist, sel_idx, partial_a, partial_b, state);
        """

let qwen4TwoStageTopKStage2Kernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_stage2",
    inputNames: ["stage1_keys", "stage1_indices"],
    outputNames: ["indices"],
    source: qwen4TwoStageTopKStage2Source,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)

private let wideAscendingTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_wide",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: qwen4WideAscendingTopKSource,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)

private let twoStageTopKStage1Kernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_ascending_stage1",
    inputNames: ["scores"],
    outputNames: ["stage1_keys", "stage1_indices"],
    source: qwen4TwoStageTopKStage1Source,
    header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
    ensureRowContiguous: true
)

let qwen4NarrowScoreLowTGSource = """
        constexpr int BN = 64;
        constexpr int H = 4;
        constexpr int D = 128;
        constexpr int LDA = DK + 8;
        constexpr int LDB = DK + 8;
        constexpr float kInvSqrtD = 0.08838834764831845f;
        const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile_n = threadgroup_position_in_grid.x;
        const int M = int(queries_shape[2]);
        const int N = int(pooled_shape[2]);
        const int tiles_n = (N + BN - 1) / BN;
        if (int(tile_n) >= tiles_n || int(tid) >= 64) {
            // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
        }

        const int c_col = int(tile_n) * BN;
        const int sg_n = int(sg) * 32;
        const int mask_off = int(mask_q_offset[0]);
        const ulong q_h = ulong(queries_strides[1]);
        const ulong q_m = ulong(queries_strides[2]);
        const ulong q_d = ulong(queries_strides[3]);
        const ulong k_n = ulong(pooled_strides[2]);
        const ulong k_d = ulong(pooled_strides[3]);

        alignas(16) threadgroup T Bs[BN * LDB];
        alignas(16) threadgroup T As[H * 8 * LDA];

        using Frag = QsaBaseMMAFrag<float>;
        QsaMMATile<float, 1, 4> Ctile[H];
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            Ctile[h].clear();
        }
        const short2 coord = Frag::get_coord(ushort(lane));

        for (int d0 = 0; d0 < D; d0 += DK) {
            for (int i = int(tid); i < H * 8 * DK; i += 64) {
                const int h = i / (8 * DK);
                const int rem = i - h * (8 * DK);
                const int r = rem / DK;
                const int d = rem - r * DK;
                As[(h * 8 + r) * LDA + d] = r < M
                    ? queries[ulong(h) * q_h + ulong(r) * q_m + ulong(d0 + d) * q_d]
                    : T(0);
            }
            if (c_col + BN <= N && k_d == 1) {
                for (int i = int(tid); i < BN * (DK / 8); i += 64) {
                    const int r = i / (DK / 8);
                    const int d8 = i - r * (DK / 8);
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)(pooled + ulong(c_col + r) * k_n + ulong(d0)) + d8);
                }
            } else {
                for (int i = int(tid); i < BN * DK; i += 64) {
                    const int r = i / DK;
                    const int d = i - r * DK;
                    const int gn = c_col + r;
                    Bs[r * LDB + d] = gn < N
                        ? pooled[ulong(gn) * k_n + ulong(d0 + d) * k_d]
                        : T(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < H; ++h) {
                STEEL_PRAGMA_UNROLL
                for (int d = 0; d < DK; d += 8) {
                    QsaMMATile<float, 1, 1> Atile;
                    QsaMMATile<float, 1, 4> Btile;
                    Atile.template load<T, 1, 1, LDA, 1>(
                        &As[(h * 8 + coord.y) * LDA + d + coord.x]);
                    Btile.template load<T, 1, 1, 1, LDB>(
                        &Bs[(sg_n + coord.x) * LDB + d + coord.y]);
                    qsa_tile_matmad<float, 1, 4, 1>(Ctile[h], Atile, Btile, Ctile[h]);
                }
            }
            if (d0 + DK < D) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        QsaMMATile<float, 1, 4> Acc;
        Acc.clear();
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < H; ++h) {
            STEEL_PRAGMA_UNROLL
            for (int t = 0; t < 8; ++t) {
                Acc.elems()[t] += metal::max(Ctile[h].elems()[t], 0.0f);
            }
        }

        const short sm = coord.y;
        const short sn = coord.x;
        const int row = sm;
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            const thread auto& frag = Acc.frag_at(0, j);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < 2; ++e) {
                const int col = c_col + sg_n + j * 8 + sn + e;
                const bool masked = col >= (mask_off + row + 1) / 4;
                if (row < M && col < N) {
                    scores[size_t(row) * size_t(N) + size_t(col)] =
                        masked ? kSentinel : frag[e] * kInvSqrtD;
                }
            }
        }
        threadgroup_clear(tid, 64, Bs, As);
    """

private let narrowScoreLowTGKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_narrow_low_tg",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: qwen4NarrowScoreLowTGSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

// Adapt the existing 64-key single-request kernel without changing its
// arithmetic. This entry point is used only by the narrow three-row route.
extension Qwen4ExpDecodeSelector {
    static func score3Source() -> String? {
        var code = decodeHeadpackSource(bn: 64, sgs: 8)
        let setup = """
            const uint r3 = threadgroup_position_in_grid.y;
            const device T* pooled = pooled0;
            if (r3 == 1u) pooled = pooled1;
            if (r3 == 2u) pooled = pooled2;
            const int N = int(row_params[1u + 2u * r3]);
            const size_t stride3 = size_t(row_params[0]);
            queries += size_t(r3) * size_t(queries_strides[0]);
            scores += size_t(r3) * size_t(M) * stride3;
            """
        let edits = [
            ("constexpr int MAX_PAIRS = 4;", "constexpr int MAX_PAIRS = 1;"),
            ("const int N = int(pooled_shape[2]);", setup),
            ("int(mask_q_offset[0])", "int(row_params[2u + 2u * r3])"),
            ("ulong(pooled_strides[2])", "ulong(D)"),
            ("ulong(pooled_strides[3])", "1ul"),
            ("size_t(q0) * size_t(N)", "size_t(q0) * stride3"),
            ("size_t(q1) * size_t(N)", "size_t(q1) * stride3"),
        ]
        for (old, new) in edits {
            guard code.components(separatedBy: old).count == 2 else { return nil }
            code = code.replacingOccurrences(of: old, with: new)
        }
        return code
    }
}
