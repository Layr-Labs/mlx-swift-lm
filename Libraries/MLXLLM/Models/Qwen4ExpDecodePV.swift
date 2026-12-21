// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// The `qwen4_moe` sparse-QSA decode core (compact selected KV, at most six
/// query rows) of one request's calls (`coreApplies`), the same arithmetic in
/// less latency:
///
/// - The selected block ids go to the score and value kernels as `int32`
///   (both read them as `uint(selected[...])`), so no `uint32` cast launch.
/// - The ordered PV kernel (`Qwen4ExpParallelQSA`'s values kernel) walks its
///   33 key tiles with the next tile's value rows and scores loaded while the
///   current tile's softmax and MMA run, the value tile double-buffered (one
///   barrier per tile instead of three), and every tile's slot positions
///   computed once up front. Each output column still sees the same scores,
///   the same scale, mask, online max / exp2 / sum, rescale and MMA sequence
///   over the same key tiles in the same order, so the same bits.
///
/// Only the partitioned layout with one value chunk per partition (`DC *
/// OPARTS == 256`, the default 32 partitions) takes the pipelined kernel.
/// `DARKBLOOM_QWEN4_QSA_DECODE_CORE=0` (also `false/no/off`, read once)
/// keeps the uint32 cast and the original values kernel.
enum Qwen4ExpDecodePV {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_CORE"

    /// `environmentKey` as this process started with it.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a target of `modelType` takes the pipelined decode core.
    static func applies(modelType: String, enabled: Bool = enabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// Whether a compact window takes the pipelined core (`enabled`: the
    /// model's `applies` / `qkApplies`): one request's calls only (a decode
    /// token or that request's MTP verify window). A batched decode's rows
    /// (`batchedRow`) keep the earlier kernels: sd2 BATCH selgate2 at 4.4K
    /// read c8 -2.0% plain / -1.7% MTP with them, c5 neutral. Same bits
    /// either way.
    static func coreApplies(_ enabled: Bool, batchedRow: Bool) -> Bool {
        enabled && !batchedRow
    }

    /// `DARKBLOOM_QWEN4_QSA_GATE_FUSED`: fuse the QSA output gate
    /// `x * sigmoid(gate)` into the pipelined PV values kernel
    /// (`qwen4_ordered_pv_pipelined_gated_gqa8`) instead of writing the attention
    /// output and applying the compiled `sigmoidGate` launch after it. Default
    /// OFF; unset/empty/`0`/`false`/`no`/`off` keeps the stock values kernel and
    /// the separate gate launch. Only used after the load-time bit-exact check
    /// against the stock values kernel and `Qwen35DecodeFusions.sigmoidGate`.
    static let gateEnvKey = "DARKBLOOM_QWEN4_QSA_GATE_FUSED"
    static func gateFusionEnabled(environment: [String: String]) -> Bool {
        let raw = environment[gateEnvKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "yes", "on", "force"].contains(raw)
    }
    static let gateFusionEnabledInProcess: Bool = gateFusionEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    nonisolated(unsafe) private static var gateVerified = false
    static func gateFusionReady(gqa: Int, dtype: DType) -> Bool {
        gateFusionReady(
            gqa: gqa, dtype: dtype, enabled: gateFusionEnabledInProcess, verified: gateVerified)
    }

    static func gateFusionReady(
        gqa: Int, dtype: DType, enabled: Bool, verified: Bool
    ) -> Bool {
        enabled && verified && gqa == 8 && dtype == .bfloat16
    }

    /// Whether the pipelined values kernel serves this layout.
    static func covers(valueTile: Int, partitions: Int, compactKV: Bool) -> Bool {
        compactKV && valueTile % 8 == 0 && valueTile * partitions == 256
    }

    /// `DARKBLOOM_QWEN4_QSA_DECODE_QK`: the QK score kernel of the same
    /// windows, software-pipelined (`scoresSource`). Read once.
    static let qkEnvironmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_QK"
    static let qkEnabledInProcess: Bool = qkEnabled(environment: Qwen4ExpEnvironment.snapshot)

    static func qkEnabled(environment: [String: String]) -> Bool {
        let raw = environment[qkEnvironmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    static func qkApplies(modelType: String, enabled: Bool = qkEnabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// `DARKBLOOM_QWEN4_QSA_PV_TUNE=1`: load-time QK/PV tile & partition tuning.
    /// Off by default: spariev measured copied text 0.5 to 1 % slower with it (c4994b68).
    static let tuneEnvironmentKey = "DARKBLOOM_QWEN4_QSA_PV_TUNE"
    static let tuneEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[tuneEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()

    struct TunedConfig: Sendable {
        let scoresDimChunk: Int
        let valuePartitions: Int
        let useTilePosValues: Bool
    }

    private struct TuneKey: Hashable {
        let gqa: Int
        let queryTokens: Int
        let depad: Bool
    }

    private struct KernelKey: Hashable {
        let gqa: Int
        let depad: Bool
    }
    /// `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE`: use the shared Metal kernel and
    /// launch cache. Default off; only `qwen4_moe` pipelines reach these
    /// kernels. Read once.
    static let metalKernelCacheEnabled: Bool =
        Qwen4MetalKernelCache.requestedOnQualifiedGPUInProcess

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tilePosKernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var scoreKernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tunedConfigs: [TuneKey: TunedConfig] = [:]
    nonisolated(unsafe) private static var gateKernels: [KernelKey: MLXFast.MLXFastKernel] = [:]

    static func tunedConfig(gqa: Int, queryTokens: Int, depad: Bool = false) -> TunedConfig? {
        guard tuneEnabledInProcess else { return nil }
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        return kernelLock.withLock {
            tunedConfigs[TuneKey(gqa: gqa, queryTokens: queryTokens, depad: active)]
        }
    }

    static func valuesTilePosKernel(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let key = KernelKey(gqa: gqa, depad: active)
        return kernelLock.withLock {
            if let cached = tilePosKernels[key] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_tilepos_gqa\(gqa)" + (active ? "_depad" : ""),
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesTilePosSource(gqa: gqa, depad: active),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            tilePosKernels[key] = kernel
            return kernel
        }
    }

    /// Load-time uint16 bit-exact verification and per-width race for QSA
    /// decode/verify QK (`DC = 32` <= 12.8 KB vs `DC = 64` 22.8 KB) and PV
    /// (`OPARTS in [8, 16, 32]` with triple-buffered per-tile `selected_pos`
    /// <= 10.75 KB vs baseline 32-partition `valuesKernel`).
    static func preCheck(gqa: Int, dtype: DType, depad: Bool = false) {
        guard tuneEnabledInProcess, Device.defaultDevice().deviceType == .gpu,
            dtype == .bfloat16, qwen4SparseGQAGroups.contains(gqa)
        else { return }
        let depadActive = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depadActive)
        let warps = hPad / 8
        let alreadyChecked = kernelLock.withLock {
            tunedConfigs[TuneKey(gqa: gqa, queryTokens: 1, depad: depadActive)] != nil
        }
        guard !alreadyChecked else { return }

        let heads = gqa * 2
        let kL = 4096
        let slotsPerQuery = Qwen4ExpCompactQSA.slotsPerQuery
        let keyTiles = (slotsPerQuery + 63) / 64
        let scoresKernelRef = scoresKernel(gqa: gqa, depad: depadActive)
        let baseValuesKernel = valuesKernel(gqa: gqa, depad: depadActive)
        let tilePosValues = valuesTilePosKernel(gqa: gqa, depad: depadActive)

        for qL in 1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
            let offset = MLXArray([Int32(kL - qL), Int32(kL)])
            var probes: [(q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray)] = []
            for p in 0 ..< 3 {
                let seed = UInt64(0x5153_4100 + qL * 16 + p)
                let q = (MLXRandom.normal([1, heads, qL, 256], key: MLXRandom.key(seed))
                    * Float(0.3)).asType(dtype)
                let k = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 1))
                    * Float(0.3)).asType(dtype)
                let v = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 2))
                    * Float(0.3)).asType(dtype)
                let maxBlocks = kL / 4
                let sel = MLXRandom.randInt(
                    0 ..< maxBlocks, [1, 1, qL, 512], key: MLXRandom.key(seed + 3)
                ).asType(.int32)
                probes.append((q, k, v, sel))
            }

            func runScores(_ p: (q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray), dc: Int)
                -> MLXArray
            {
                scoresKernelRef(
                    [p.q, p.k, p.sel, offset],
                    template: [("T", dtype), ("BK", 64), ("DC", dc)],
                    grid: (qL * 32, 2 * warps, keyTiles), threadGroup: (32, warps, 1),
                    outputShapes: [[qL, 2, hPad, keyTiles * 64]], outputDTypes: [.float32])[0]
            }

            func runValues(
                _ p: (q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray),
                bank: MLXArray, partitions: Int, tilePos: Bool
            ) -> MLXArray {
                let kernel = tilePos ? tilePosValues : baseValuesKernel
                return kernel(
                    [p.q, p.v, p.sel, offset, bank],
                    template: [("T", dtype), ("BK", 64), ("DC", 256 / partitions), ("OPARTS", partitions)],
                    grid: (qL * 32, 2 * warps, partitions), threadGroup: (32, warps, 1),
                    outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]
            }

            let chosen: TunedConfig? = try? withError { fault -> TunedConfig? in
                // 1. Verify QK DC=32 bit-exact vs DC=64, then race per qL.
                var dc32Ok = true
                for p in probes {
                    let refS = runScores(p, dc: 64)
                    let candS = runScores(p, dc: 32)
                    let same = all(refS.view(dtype: .uint32) .== candS.view(dtype: .uint32))
                    try fault.check()
                    try checkedEval(same)
                    if !same.item(Bool.self) {
                        dc32Ok = false
                        break
                    }
                }
                var bestDC = 64
                if dc32Ok {
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode qk dc=32 vs dc=64 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        [runScores(probes[i], dc: alt ? 32 : 64)]
                    }
                    try fault.check()
                    if wins { bestDC = 32 }
                }

                // 2. Verify tilePos values kernel across OPARTS = 32, 16, 8 bit-exact vs baseline 32.
                let baseBanks = probes.map { runScores($0, dc: bestDC) }
                try checkedEval(baseBanks)
                var validOparts: [Int] = []
                for op in [32, 16, 8] {
                    var opOk = true
                    for (idx, p) in probes.enumerated() {
                        let refV = runValues(p, bank: baseBanks[idx], partitions: 32, tilePos: false)
                        let candV = runValues(p, bank: baseBanks[idx], partitions: op, tilePos: true)
                        let same = all(refV.view(dtype: .uint16) .== candV.view(dtype: .uint16))
                        try fault.check()
                        try checkedEval(same)
                        if !same.item(Bool.self) {
                            opOk = false
                            break
                        }
                    }
                    if opOk { validOparts.append(op) }
                }

                var bestOparts = 32
                var useTilePos = false
                if validOparts.contains(32) {
                    let tilePos32Wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode pv tilepos oparts=32 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        [runValues(probes[i], bank: baseBanks[i], partitions: 32, tilePos: alt)]
                    }
                    try fault.check()
                    if tilePos32Wins { useTilePos = true }
                }
                for op in validOparts where op != 32 {
                    let curOparts = bestOparts
                    let curTilePos = useTilePos
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode pv oparts=\(op) qL=\(qL)", outputs: 1
                    ) { alt, i in
                        if alt {
                            return [runValues(probes[i], bank: baseBanks[i], partitions: op, tilePos: true)]
                        }
                        return [runValues(
                            probes[i], bank: baseBanks[i], partitions: curOparts, tilePos: curTilePos)]
                    }
                    try fault.check()
                    if wins {
                        bestOparts = op
                        useTilePos = true
                    }
                }
                return TunedConfig(
                    scoresDimChunk: bestDC, valuePartitions: bestOparts, useTilePosValues: useTilePos)
            }
            if let chosen {
                kernelLock.withLock {
                    tunedConfigs[
                        TuneKey(gqa: gqa, queryTokens: qL, depad: depadActive)] = chosen
                }
            }
        }
        let summary = (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).map { qL in
            let cfg = tunedConfig(gqa: gqa, queryTokens: qL, depad: depadActive)
            return "qL=\(qL):(qkDC=\(cfg?.scoresDimChunk ?? 64),op=\(cfg?.valuePartitions ?? 32),tp=\(cfg?.useTilePosValues ?? false))"
        }.joined(separator: " ")
        FileHandle.standardError.write(Data("[qwen4-qsa-pv-tune] gqa=\(gqa) \(summary)\n".utf8))
    }

    /// Load-time uint16 bit-exact check of the gated PV kernel against the
    /// stock pipelined values kernel followed by the compiled sigmoid gate.
    /// Runs only when `DARKBLOOM_QWEN4_QSA_GATE_FUSED` is opted in; a mismatch
    /// keeps the stock path.
    @discardableResult
    static func preCheckGate(gqa: Int = 8, dtype: DType = .bfloat16, depad: Bool = false) -> Bool {
        gateVerified = false
        let depadActive = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        guard gateFusionEnabledInProcess, Device.defaultDevice().deviceType == .gpu,
            gqa == 8, dtype == .bfloat16,
            let gated = gatedValuesKernel(gqa: gqa, depad: depadActive)
        else { return false }
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depadActive)
        let warps = hPad / 8
        let ok = (try? withError { fault -> Bool in
            let heads = gqa * 2
            let kL = 4099
            let slots = Qwen4ExpCompactQSA.slotsPerQuery
            let keyTiles = (slots + 63) / 64
            let stockK = valuesKernel(gqa: gqa, depad: depadActive)
            let bankK = scoresKernel(gqa: gqa, depad: depadActive)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for qL in 1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
                let offset = MLXArray([Int32(kL - qL), Int32(kL)])
                let seed = UInt64(0x51A7_E000 + qL * 16)
                let q = (MLXRandom.normal([1, heads, qL, 256], key: MLXRandom.key(seed))
                    * Float(0.3)).asType(dtype)
                let v = (MLXRandom.normal([1, 2, qL * slots, 256], key: MLXRandom.key(seed + 1))
                    * Float(0.3)).asType(dtype)
                let sel = MLXRandom.randInt(
                    0 ..< (kL / 4), [1, 1, qL, 512], key: MLXRandom.key(seed + 2)
                ).asType(.int32)
                let gateBase = (MLXRandom.normal(
                    [1, qL, heads, 512], key: MLXRandom.key(seed + 3)) * Float(1.5))
                    .asType(dtype)
                let gate = gateBase[0..., 0..., 0..., 0..<256]
                let bank = bankK(
                    [q, v, sel, offset],
                    template: [("T", dtype), ("BK", 64), ("DC", 64)],
                    grid: (qL * 32, 2 * warps, keyTiles), threadGroup: (32, warps, 1),
                    outputShapes: [[qL, 2, hPad, keyTiles * 64]], outputDTypes: [.float32])[0]
                let stock = stockK(
                    [q, v, sel, offset, bank],
                    template: [("T", dtype), ("BK", 64), ("DC", 8), ("OPARTS", 32)],
                    grid: (qL * 32, 2 * warps, 32), threadGroup: (32, warps, 1),
                    outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]
                let fused = gated(
                    [q, v, sel, offset, bank, gate],
                    template: [("T", dtype), ("BK", 64), ("DC", 8), ("OPARTS", 32)],
                    grid: (qL * 32, 2 * warps, 32), threadGroup: (32, warps, 1),
                    outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]
                let ref = Qwen35DecodeFusions.sigmoidGate(stock.transposed(0, 2, 1, 3), gate)
                let cand = fused.transposed(0, 2, 1, 3)
                try fault.check()
                guard ref.shape == cand.shape, ref.dtype == cand.dtype else { return false }
                let same = all(ref.view(dtype: .uint16) .== cand.view(dtype: .uint16))
                try fault.check()
                try checkedEval(same)
                if !same.item(Bool.self) { return false }
            }
            return true
        }) ?? false
        gateVerified = ok
        FileHandle.standardError.write(Data(
            ("[qwen4-qsa-gate-fused] load-time self-check: "
                + "\(ok ? "ok (active)" : "mismatched or unavailable (off)")\n").utf8))
        return ok
    }

    static func scoresKernel(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let key = KernelKey(gqa: gqa, depad: active)
        return kernelLock.withLock {
            if let cached = scoreKernels[key] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)" + (active ? "_depad" : ""),
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: scoresSource(gqa: gqa, depad: active),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            scoreKernels[key] = kernel
            return kernel
        }
    }

    static func scoresIdentity(gqa: Int, depad: Bool = false) -> MetalKernelIdentity {
        MetalKernelIdentity(
            name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)" + (depad ? "_depad" : ""),
            inputNames: ["queries", "keys", "selected", "q_offset"],
            outputNames: ["output"],
            source: scoresSource(gqa: gqa, depad: depad),
            header: qwen4SparseGQASteelHeader,
            ensureRowContiguous: true,
            deviceKey: Qwen4ExpInexactOptIn.gpuName)
    }

    private static let scoreIdentities: [KernelKey: MetalKernelIdentity] = [
        KernelKey(gqa: 8, depad: false): scoresIdentity(gqa: 8),
        KernelKey(gqa: 8, depad: true): scoresIdentity(gqa: 8, depad: true),
        KernelKey(gqa: 12, depad: false): scoresIdentity(gqa: 12),
    ]

    static func cachedScoresKernel(gqa: Int, depad: Bool) -> MetalKernelRuntime.Handle {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let identity = scoreIdentities[KernelKey(gqa: gqa, depad: active)]
            ?? scoresIdentity(gqa: gqa, depad: active)
        return MetalKernelRuntime.shared.kernel(identity: identity) {
            scoresKernel(gqa: gqa, depad: active)
        }
    }

    /// `Qwen4ExpParallelQSA.scoresSource(gqa:)` (the QK-only Steel prefix +
    /// dot + score store) for COMPACT_KV and !STRIDED_KV, software-pipelined:
    /// each 64-wide dimension chunk's query and key words are loaded while
    /// the previous chunk's MMA runs, into double-buffered tiles (one barrier
    /// per chunk instead of two). Keys are staged key-major (one 16-byte
    /// store per lane, as the prefill key-major kernel does); every fragment
    /// register receives the same element, so each score is the same MMA
    /// chain over the same chunks in the same order.
    static func scoresSource(gqa: Int, depad: Bool = false) -> String {
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depad)
        let warps = hPad / 8
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(n_tiles)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(warps);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDQ = DC + pad;
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int tgp_size = WM * 32;
            constexpr int Q_ELEMS = H_PAD * (DC / 8);
            constexpr int QPT = (Q_ELEMS + tgp_size - 1) / tgp_size;
            constexpr int K_ELEMS = BK * (DC / 8);
            constexpr int KPT = (K_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            alignas(16) threadgroup T Qs[2][H_PAD * LDQ];
            alignas(16) threadgroup T Ks[2][BK * LDV];
            alignas(16) threadgroup int selected_pos[BK];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, 1> Qtile;
            QsaMMATile<float, 1, TK> Ktile;
            QsaMMATile<float, TQ, TK> Stile;

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Qs_offset = (tm + sm) * LDQ + sn;

            const int query_head_base = kv_head * GQA;
            const device T* q_base = queries
                + size_t(query_head_base) * size_t(queries_strides[1])
                + size_t(q_pos) * size_t(queries_strides[2]);
            const device T* k_base = keys + int64_t(kv_head) * keys_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int ktile = int(tid.z);
            const int topk_off = ktile * BK;

            for (int k = lane; k < BK; k += tgp_size) {
                const int slot = topk_off + k;
                int k_pos = -1;
                if (slot < kTopk * kCompressRatio) {
                    const int block_slot = slot / kCompressRatio;
                    if (block_slot < valid_blocks) {
                        const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                        const ulong candidate = ulong(raw_block) * 4ul
                            + ulong(slot % kCompressRatio);
                        if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                            k_pos = int(candidate);
                        }
                    }
                } else if (slot < selected_tokens) {
                    const int candidate = complete_blocks * 4
                        + (slot - kTopk * kCompressRatio);
                    if (candidate < int(kL) && candidate <= q_abs) {
                        k_pos = candidate;
                    }
                }
                selected_pos[k] = k_pos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint4 qw[QPT];
            uint4 kw[KPT];
            Stile.clear();
            for (int dchunk = -1; dchunk < D_CHUNKS; ++dchunk) {
                const int buf = dchunk & 1;
                if (dchunk >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < QPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < Q_ELEMS) {
                            const int h = elem / (DC / 8);
                            const int d8 = elem - h * (DC / 8);
                            *((threadgroup uint4*)(Qs[buf] + h * LDQ) + d8) = qw[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < KPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < K_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(Ks[buf] + k * LDV) + d8) = kw[i];
                        }
                    }
                }
                if (dchunk + 1 < D_CHUNKS) {
                    const int nbase = (dchunk + 1) * DC;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < QPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < Q_ELEMS) {
                            const int h = elem / (DC / 8);
                            const int d8 = elem - h * (DC / 8);
                            if (h < GQA) {
                                word = *((const device uint4*)(q_base
                                    + size_t(h) * size_t(queries_strides[1])
                                    + nbase) + d8);
                            }
                        }
                        qw[i] = word;
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < KPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < K_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[k] >= 0) {
                                const size_t physical_row =
                                    size_t(q_pos) * size_t(selected_tokens) + size_t(topk_off + k);
                                word = *((const device uint4*)(k_base
                                    + physical_row * size_t(keys_strides[2])
                                    + nbase) + d8);
                            }
                        }
                        kw[i] = word;
                    }
                }
                if (dchunk < 0) {
                    continue;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                STEEL_PRAGMA_UNROLL
                for (short dd = 0; dd < TDC; ++dd) {
                    simdgroup_barrier(mem_flags::mem_none);
                    Qtile.template load<T, 1, 1, LDQ, 1>(&Qs[buf][Qs_offset + dd * kFragSize]);
                    Ktile.template load<T, 1, 1, 1, LDV>(&Ks[buf][sn * LDV + sm + dd * kFragSize]);
                    simdgroup_barrier(mem_flags::mem_none);
                    qsa_tile_matmad<float, TQ, TK, 1>(Stile, Qtile, Ktile, Stile);
                }
            }

            const int padded_tokens = n_tiles * BK;
            device float* dst = output
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(topk_off + sn);
            Stile.template store_safe<float, 1, 1>(
                dst, padded_tokens, short2(BK - sn, H_PAD - (tm + sm)));
            threadgroup_clear(uint(lane), uint(tgp_size), Qs, Ks, selected_pos);
        """
    }

    static func valuesKernel(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let key = KernelKey(gqa: gqa, depad: active)
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gqa\(gqa)" + (active ? "_depad" : ""),
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa, depad: active),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            kernels[key] = kernel
            return kernel
        }
    }

    static func valuesIdentity(gqa: Int, depad: Bool = false) -> MetalKernelIdentity {
        MetalKernelIdentity(
            name: "qwen4_ordered_pv_pipelined_gqa\(gqa)" + (depad ? "_depad" : ""),
            inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
            outputNames: ["output"],
            source: valuesSource(gqa: gqa, depad: depad),
            header: qwen4SparseGQASteelHeader,
            ensureRowContiguous: true,
            deviceKey: Qwen4ExpInexactOptIn.gpuName)
    }

    private static let valueIdentities: [KernelKey: MetalKernelIdentity] = [
        KernelKey(gqa: 8, depad: false): valuesIdentity(gqa: 8),
        KernelKey(gqa: 8, depad: true): valuesIdentity(gqa: 8, depad: true),
        KernelKey(gqa: 12, depad: false): valuesIdentity(gqa: 12),
    ]

    static func cachedValuesKernel(gqa: Int, depad: Bool) -> MetalKernelRuntime.Handle {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let identity = valueIdentities[KernelKey(gqa: gqa, depad: active)]
            ?? valuesIdentity(gqa: gqa, depad: active)
        return MetalKernelRuntime.shared.kernel(identity: identity) {
            valuesKernel(gqa: gqa, depad: active)
        }
    }

    /// `qwen4SparseGQASteelPrefix(gqa:) + scoreLoad +
    /// qwen4SparseGQASteelValueSource` for COMPACT_KV, !STRIDED_KV and
    /// O_CHUNKS == 1, software-pipelined.
    static func gatedValuesKernel(gqa: Int, depad: Bool = false) -> MLXFast.MLXFastKernel? {
        let active = Qwen4ExpQSAGQA8Depad.enabled(gqa: gqa, depad: depad)
        let key = KernelKey(gqa: gqa, depad: active)
        return kernelLock.withLock {
            if let cached = gateKernels[key] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gated_gqa\(gqa)" + (active ? "_depad" : ""),
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank", "gate"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa, gated: true, depad: active),
                header: qwen4SparseGQASteelHeader + "\n" + qwen4QsaGateHeader,
                ensureRowContiguous: false)
            if gateKernels.count < 8 { gateKernels[key] = kernel }
            return kernel
        }
    }

    static func valuesSource(gqa: Int, gated: Bool = false, depad: Bool = false) -> String {
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depad)
        let warps = hPad / 8
        let store =
            gated
            ? """
                const int gate_head = query_head_base + int(tm + sm);
                const size_t gate_base = size_t(q_pos) * size_t(gate_strides[1])
                    + size_t(gate_head) * size_t(gate_strides[2]);
                STEEL_PRAGMA_UNROLL
                for (short gj = 0; gj < decltype(Otile)::kTileCols; ++gj) {
                    STEEL_PRAGMA_UNROLL
                    for (short ge = 0; ge < 2; ++ge) {
                        const int dim = int(tid.z) * DC + int(gj) * 8 + int(sn) + int(ge);
                        if (dim < D) {
                            const size_t gidx =
                                gate_base + size_t(dim) * size_t(gate_strides[3]);
                            const T gated = static_cast<T>(Otile.frag_at(0, gj)[ge])
                                * qwen4QsaGateSigmoid<T>(gate[gidx]);
                            out[size_t(gj) * 8 + size_t(ge)] = gated;
                        }
                    }
                }
                """
            : "Otile.template store_safe<T, 1, 1>(out, o_ld, short2(O_CHUNKS * DC - sn, rows_left));"
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(warps);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int O_CHUNKS = D_CHUNKS / OPARTS;
            static_assert(O_CHUNKS == 1, "pipelined PV covers one value chunk per partition");
            constexpr int tgp_size = WM * 32;
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            constexpr int padded_tokens = n_tiles * BK;
            constexpr int V_ELEMS = BK * (DC / 8);
            constexpr int VPT = (V_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            alignas(16) threadgroup int selected_pos[padded_tokens];
            alignas(16) threadgroup T KVs[2][BK * LDV];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, TK> Stile;
            QsaMMATile<float, TQ, TK> Snext;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, TQ, O_CHUNKS * TDC> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Vs_offset = sm * LDV + sn;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int dbase = int(tid.z) * DC;
            const device float* score_row = score_bank
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(sn);

            // Every tile's slot positions (the prefix's per-tile staging).
            for (int slot = lane; slot < padded_tokens; slot += tgp_size) {
                int k_pos = -1;
                if (slot < kTopk * kCompressRatio) {
                    const int block_slot = slot / kCompressRatio;
                    if (block_slot < valid_blocks) {
                        const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                        const ulong candidate = ulong(raw_block) * 4ul
                            + ulong(slot % kCompressRatio);
                        if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                            k_pos = int(candidate);
                        }
                    }
                } else if (slot < selected_tokens) {
                    const int candidate = complete_blocks * 4
                        + (slot - kTopk * kCompressRatio);
                    if (candidate < int(kL) && candidate <= q_abs) {
                        k_pos = candidate;
                    }
                }
                selected_pos[slot] = k_pos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Iteration ktile stages tile ktile's value words (loaded one
            // iteration earlier) and scores, then loads tile ktile + 1 before
            // the barrier, so those loads overlap this tile's softmax and MMA.
            uint4 vnext[VPT];
            for (int ktile = -1; ktile < n_tiles; ++ktile) {
                const int buf = ktile & 1;
                const int topk_off = ktile * BK;
                if (ktile >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf] + k * LDV) + d8) = vnext[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                }
                if (ktile + 1 < n_tiles) {
                    const int next_off = topk_off + BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[next_off + k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(next_off + k);
                                word = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnext[i] = word;
                    }
                    const device float* src = score_row + size_t(next_off);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                    }
                }
                if (ktile < 0) {
                    continue;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                    Stile.elems()[i] *= scale;
                }
                {
                    constexpr float neg_inf = float(-INFINITY);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                        const short col_pos = sn + j * 8;
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 2; ++e) {
                            if (selected_pos[topk_off + col_pos + e] < 0) {
                                Stile.frag_at(0, j)[e] = neg_inf;
                            }
                        }
                    }
                }

                float new_max[1];
                float factor[1];
                new_max[0] = max_score[0];
                Stile.template row_reduce<QsaMaxOp>(new_max);
                Stile.template row_bin_op<QsaExpSubOp>(new_max);
                factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
                max_score[0] = new_max[0];
                float sum_score_tmp[1] = {0};
                Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
                sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
                Otile.template row_bin_op<QsaMulOp>(factor);

                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TDC; ++id) {
                    STEEL_PRAGMA_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        const short kk = ik * kFragSize;
                        const short dd = id * kFragSize;
                        Vtile.template load<T, 1, 1, LDV, 1>(
                            &KVs[buf][Vs_offset + kk * LDV + dd]);
                        Frag::mma(
                            Otile.frag_at(0, id),
                            Stile.frag_at(0, ik),
                            Vtile.frag_at(0, 0),
                            Otile.frag_at(0, id));
                    }
                }
            }

            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + tm + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(tid.z) * size_t(O_CHUNKS * DC)
                + size_t(sn);
            const short rows_left = short(GQA - (tm + sm));
            if (rows_left > 0) {
                \(store)
            }
            threadgroup_clear(uint(lane), uint(tgp_size), selected_pos, KVs);
        """
    }

    /// Pipelined values kernel with triple-buffered per-tile `selected_pos[3][BK]`
    /// (768 B instead of 8,448 B), allowing `OPARTS = 8` (`DC = 32`, 10.75 KB) and
    /// `OPARTS = 16` (`DC = 16`, 6.75 KB) under 16 KB threadgroup memory.
    static func valuesTilePosSource(gqa: Int, depad: Bool = false) -> String {
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: depad)
        let warps = hPad / 8
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(warps);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int O_CHUNKS = D_CHUNKS / OPARTS;
            static_assert(O_CHUNKS == 1, "pipelined PV covers one value chunk per partition");
            constexpr int tgp_size = WM * 32;
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            constexpr int padded_tokens = n_tiles * BK;
            constexpr int V_ELEMS = BK * (DC / 8);
            constexpr int VPT = (V_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            alignas(16) threadgroup int selected_pos[3][BK];
            alignas(16) threadgroup T KVs[2][BK * LDV];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, TK> Stile;
            QsaMMATile<float, TQ, TK> Snext;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, TQ, O_CHUNKS * TDC> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Vs_offset = sm * LDV + sn;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int dbase = int(tid.z) * DC;
            const device float* score_row = score_bank
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(sn);

            uint4 vnext[VPT];
            for (int ktile = -1; ktile < n_tiles; ++ktile) {
                const int buf = ktile & 1;
                const int next_buf = (ktile + 1) % 3;
                const int pos_buf = (ktile + 3) % 3;
                const int topk_off = ktile * BK;
                if (ktile >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf] + k * LDV) + d8) = vnext[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                }
                if (ktile + 1 < n_tiles) {
                    for (int k = lane; k < BK; k += tgp_size) {
                        const int slot = topk_off + BK + k;
                        int k_pos = -1;
                        if (slot < kTopk * kCompressRatio) {
                            const int block_slot = slot / kCompressRatio;
                            if (block_slot < valid_blocks) {
                                const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                                const ulong candidate = ulong(raw_block) * 4ul
                                    + ulong(slot % kCompressRatio);
                                if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                                    k_pos = int(candidate);
                                }
                            }
                        } else if (slot < selected_tokens) {
                            const int candidate = complete_blocks * 4
                                + (slot - kTopk * kCompressRatio);
                            if (candidate < int(kL) && candidate <= q_abs) {
                                k_pos = candidate;
                            }
                        }
                        selected_pos[next_buf][k] = k_pos;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ktile + 1 < n_tiles) {
                    const int next_off = topk_off + BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[next_buf][k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(next_off + k);
                                word = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnext[i] = word;
                    }
                    const device float* src = score_row + size_t(next_off);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                    }
                }
                if (ktile < 0) {
                    continue;
                }

                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                    Stile.elems()[i] *= scale;
                }
                {
                    constexpr float neg_inf = float(-INFINITY);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                        const short col_pos = sn + j * 8;
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 2; ++e) {
                            if (selected_pos[pos_buf][col_pos + e] < 0) {
                                Stile.frag_at(0, j)[e] = neg_inf;
                            }
                        }
                    }
                }

                float new_max[1];
                float factor[1];
                new_max[0] = max_score[0];
                Stile.template row_reduce<QsaMaxOp>(new_max);
                Stile.template row_bin_op<QsaExpSubOp>(new_max);
                factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
                max_score[0] = new_max[0];
                float sum_score_tmp[1] = {0};
                Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
                sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
                Otile.template row_bin_op<QsaMulOp>(factor);

                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TDC; ++id) {
                    STEEL_PRAGMA_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        const short kk = ik * kFragSize;
                        const short dd = id * kFragSize;
                        Vtile.template load<T, 1, 1, LDV, 1>(
                            &KVs[buf][Vs_offset + kk * LDV + dd]);
                        Frag::mma(
                            Otile.frag_at(0, id),
                            Stile.frag_at(0, ik),
                            Vtile.frag_at(0, 0),
                            Otile.frag_at(0, id));
                    }
                }
            }

            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + tm + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(tid.z) * size_t(O_CHUNKS * DC)
                + size_t(sn);
            const short rows_left = short(GQA - (tm + sm));
            if (rows_left > 0) {
                Otile.template store_safe<T, 1, 1>(out, o_ld, short2(O_CHUNKS * DC - sn, rows_left));
            }
            threadgroup_clear(uint(lane), uint(tgp_size), selected_pos, KVs);
        """
    }
}

/// `qwen4_qsa_gate_sigmoid`: the exact unary sigmoid op MLX compiles for
/// `mx.sigmoid` (`unary_ops.h` `Sigmoid`), in the activation dtype, for the
/// gated PV kernel's store epilogue (`DARKBLOOM_QWEN4_QSA_GATE_FUSED`).
let qwen4QsaGateHeader = """

    template <typename T>
    inline T qwen4QsaGateSigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }
    """
