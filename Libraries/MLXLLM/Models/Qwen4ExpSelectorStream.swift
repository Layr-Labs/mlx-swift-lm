// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Streaming, double-buffered selector score kernels (`DARKBLOOM_QWEN4_QSA_SCORE_STREAM`,
/// default OFF): the exact same scores as the staged headpack/overlay/wide
/// kernels, with the pooled-key scan of each layer over a grid-stride
/// threadgroup loop and one subtile prefetched into registers while the
/// current subtile's MMA chain runs from threadgroup memory.
///
/// The scan reads every pooled block once per query window (N blocks × 128
/// bf16 per QSA layer); the parent staged kernels launch one threadgroup per
/// 32-block subtile with a single load/barrier/compute cycle and no overlap
/// between the next subtile's global loads and the current MMA. Here each
/// threadgroup takes a strided sequence of subtiles, stores its prefetched
/// `uint4` words into an alternate threadgroup buffer, prefetches the next
/// subtile, and then runs the unchanged MMA chain and head-order ReLU sum.
/// Every score keeps the parent's bits (the arithmetic is byte-identical and
/// each kind self-checks at load); the output feeds the unchanged ascending
/// top-k. On by default nowhere: exact `qwen4_moe` / `qwen4_moe_text` on
/// Apple M5 Ultra with the decode selector, selector V2, native score kernel
/// on, packed score/Steel off, and an explicit on word only; the switch off
/// leaves every parent kernel, precheck and state untouched.
///
/// Widths covered: plain B1 compact decode (base and base+overlay score
/// branches), MTP verify windows `1...8` where the decode selector runs (including
/// `width > 6` tiled suffixes and widths refresh2 leaves on the parent), and
/// batched stage B rows (`Qwen4ExpWideSelect`, any binding class 1/2/4/8,
/// widths 1...8). The M=1...8 single-row kernel and the batched kernel take
/// the same operands as the parent kernels; the per-kind self-check compares
/// fp32 score bits (and the batched top-512 blocks) against the parent path
/// with the switch forced off, and an unchecked or mismatched kind keeps the
/// parent path.
enum Qwen4ExpSelectorStream {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_SCORE_STREAM"
    static let scoreThreads = 128
    static let scoreBlocksPerThreadgroup = 32
    /// Total score threadgroups per call cap; a grid-stride threadgroup takes
    /// the remaining subtiles (at 300K blocks one threadgroup streams 4-5
    /// subtiles for B=1, keeping the prefetch loop amortized).
    static let maxScoreThreadgroups = 512
    static let minBatchedThreadgroupsPerRow = 64

    /// Tests only: the switch for models built in this scope (nil: the
    /// environment's).
    @TaskLocal static var enabledOverride: Bool?

    private static func normalized(_ raw: String?) -> String? {
        raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    static func onWord(_ raw: String?) -> Bool {
        ["1", "true", "yes", "on"].contains(normalized(raw) ?? "")
    }

    /// Whether `modelType` on `gpu` in `environment` takes the streaming score
    /// kernels: exact `qwen4_moe` / `qwen4_moe_text` on Apple M5 Ultra, decode
    /// selector on, selector V2 on, native score kernel on, Steel and packed
    /// score off, and the explicit on-word switch. Every other model, chip,
    /// value or unset returns false and runs the parent path byte for byte.
    static func applies(
        modelType: String?, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard enabledOverride ?? onWord(environment[environmentKey]) else { return false }
        guard let modelType,
            Qwen4ExpProductionArms.qualifies(modelType: modelType, gpu: gpu),
            Qwen4ExpDecodeSelector.enabled(environment: environment),
            Qwen4ExpDecodeSelector.usesV2(
                modelType: modelType, gpu: gpu, environment: environment),
            Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
            !Qwen4ExpSteelIndexer.isEnabled(environment: environment),
            !Qwen4ExpDecodeSelector.packedScoreEnabled(
                modelType: modelType, gpu: gpu, environment: environment)
        else { return false }
        return true
    }

    /// Process-snapshot gate for the batched wide path (`Qwen4ExpWideSelect`),
    /// whose production call site already enforces the exact model/chip wide
    /// gate; all other prerequisites are parsed once.
    private static let requestedInProcess: Bool = {
        let environment = Qwen4ExpEnvironment.snapshot
        guard onWord(environment[environmentKey]),
            Qwen4ExpDecodeSelector.enabled(environment: environment),
            Qwen4ExpDecodeSelector.usesV2(
                modelType: "qwen4_moe", environment: environment),
            Qwen4ExpNativeIndexer.scoresEnabled(environment: environment),
            !Qwen4ExpSteelIndexer.isEnabled(environment: environment),
            !Qwen4ExpDecodeSelector.packedScoreEnabled(
                modelType: "qwen4_moe", environment: environment)
        else { return false }
        return true
    }()

    static let gpuInProcess: Bool =
        Qwen4ExpInexactOptIn.gpuName == Qwen4ExpProductionArms.qualifiedGPU

    static func enabledInProcess() -> Bool {
        if let enabledOverride { return enabledOverride }
        return requestedInProcess && gpuInProcess
    }

    // MARK: Kernels

    private static let computeBody = """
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
                        &Bs[buf][(int(sg) * 8 + sn) * LDB + d + sm]);
                    qsa_tile_matmad<float, 1, 1, 1>(C, Atile, Btile, C);
                }
                threadgroup float* scratch =
                    &red[(p & 1) * (SGS * 8 * 8) + int(sg) * (8 * 8)];
                const thread auto& frag = C.frag_at(0, 0);
                STEEL_PRAGMA_UNROLL
                for (int e = 0; e < 2; ++e) {
                    scratch[sm * 8 + sn + e] = frag[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(lane) < 8) {
                    const int col = c_col + int(sg) * 8 + int(lane);
                    const int q0 = p * 2;
                    const int q1 = p * 2 + 1;
                    if (col < N && q0 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[0 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[1 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[2 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[3 * 8 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q0 + 1) / 4;
                        scores[size_t(q0) * out_stride + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                    if (col < N && q1 < M) {
                        float acc = 0.0f;
                        acc += metal::max(scratch[4 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[5 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[6 * 8 + int(lane)], 0.0f);
                        acc += metal::max(scratch[7 * 8 + int(lane)], 0.0f);
                        const bool masked = col >= (mask_off + q1 + 1) / 4;
                        scores[size_t(q1) * out_stride + size_t(col)] =
                            masked ? kSentinel : acc * kInvSqrtD;
                    }
                }
            }
    """

    private static let kernelConstants = """
            constexpr int BN = 32;
            constexpr int SGS = 4;
            constexpr int THREADS = 32 * SGS;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int LDA = D + 8;
            constexpr int LDB = D + 8;
            constexpr int PER_THREAD = (BN * (D / 8) + THREADS - 1) / THREADS;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tg_n = threadgroup_position_in_grid.x;
            const uint tgs_n = threadgroups_per_grid.x;
    """

    private static let asFill = """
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
    """

    /// Single-row `1...8` query window source; `overlay` adds the base+overlay
    /// key source (`layout` = overlayStart, overlayCount, totalBlocks) and
    /// covers only `M == 1`. The `As`/`Bs`/MMA/mask/scale arithmetic is the
    /// parent headpack/overlay chain verbatim.
    static func singleSource(overlay: Bool) -> String {
        let maxPairs = overlay ? 1 : 4
        let setup =
            overlay
            ? """
            const int N = int(layout[2]);
            const int recent_start = int(layout[0]);
            const ulong o_n = ulong(D);
            """
            : """
            const int N = int(pooled_shape[2]);
            """
        let loadWord =
            overlay
            ? """
                    uint4 word = uint4(0);
                    if (gn < N) {
                        const device T* src = gn < recent_start
                            ? pooled + ulong(gn) * k_n
                            : overlay + ulong(gn - recent_start) * o_n;
                        word = *((const device uint4*)src + d8);
                    }
            """
            : """
                    uint4 word = uint4(0);
                    if (gn < N) {
                        word = *((const device uint4*)(pooled + ulong(gn) * k_n) + d8);
                    }
            """
        return """
            \(kernelConstants)
            constexpr int MAX_PAIRS = \(maxPairs);
            const int M = int(queries_shape[2]);
            \(setup)
            const int mask_off = int(mask_q_offset[0]);
            const size_t out_stride = size_t(N);
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(D);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tg_n) >= tiles_n || int(tid) >= THREADS) {
                return;
            }
            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int pairs = (M + 1) / 2;
            \(asFill)
            alignas(16) threadgroup T Bs[2][BN * LDB];
            alignas(16) threadgroup float red[2 * SGS * 8 * 8];
            uint4 pf[PER_THREAD];
            STEEL_PRAGMA_UNROLL
            for (int c = 0; c < PER_THREAD; ++c) {
                const int i = int(tid) + c * THREADS;
                const int r = i / (D / 8);
                const int d8 = i - r * (D / 8);
                const int gn = int(tg_n) * BN + r;
                \(loadWord)
                pf[c] = word;
            }
            int buf = 0;
            for (uint tile = tg_n; tile < uint(tiles_n); tile += tgs_n, buf ^= 1) {
                STEEL_PRAGMA_UNROLL
                for (int c = 0; c < PER_THREAD; ++c) {
                    const int i = int(tid) + c * THREADS;
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *(((threadgroup uint4*)&Bs[buf][r * LDB]) + d8) = pf[c];
                }
                const uint next = tile + tgs_n;
                if (next < uint(tiles_n)) {
                    const int c_col_next = int(next) * BN;
                    STEEL_PRAGMA_UNROLL
                    for (int c = 0; c < PER_THREAD; ++c) {
                        const int i = int(tid) + c * THREADS;
                        const int r = i / (D / 8);
                        const int d8 = i - r * (D / 8);
                        const int gn = c_col_next + r;
                        \(loadWord)
                        pf[c] = word;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int c_col = int(tile) * BN;
                \(computeBody)
            }
    \(KernelScratch.clear("As Bs red"))
    """
    }

    /// Batched stage B wide-select source: threadgroup y is the batch row,
    /// bindings select its pooled view, and `row_params` carries out stride,
    /// each row's block count and mask offset (the parent wide kernel's
    /// operands). The arithmetic is the parent wide headpack-equivalent chain
    /// (same MMA chain, head-order ReLU sum, mask, scale and output layout).
    static func batchedSource(bindings: Int) -> String {
        let selects = (1 ..< bindings).map {
            "if (batch_row == \($0)u) pooled = pooled\($0);"
        }.joined(separator: "\n            ")
        return """
            \(kernelConstants)
            constexpr int MAX_PAIRS = 4;
            const uint batch_row = threadgroup_position_in_grid.y;
            const device T* pooled = pooled0;
            \(selects)
            queries += size_t(batch_row) * size_t(queries_strides[0]);
            const int M = int(queries_shape[2]);
            const size_t out_stride = size_t(row_params[0]);
            scores += size_t(batch_row) * size_t(M) * out_stride;
            const int N = int(row_params[1u + 2u * batch_row]);
            const int mask_off = int(row_params[2u + 2u * batch_row]);
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(D);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tg_n) >= tiles_n || int(tid) >= THREADS) {
                return;
            }
            using Frag = QsaBaseMMAFrag<float>;
            const short2 coord = Frag::get_coord(ushort(lane));
            const int sm = int(coord.y);
            const int sn = int(coord.x);
            const int pairs = (M + 1) / 2;
            \(asFill)
            alignas(16) threadgroup T Bs[2][BN * LDB];
            alignas(16) threadgroup float red[2 * SGS * 8 * 8];
            uint4 pf[PER_THREAD];
            STEEL_PRAGMA_UNROLL
            for (int c = 0; c < PER_THREAD; ++c) {
                const int i = int(tid) + c * THREADS;
                const int r = i / (D / 8);
                const int d8 = i - r * (D / 8);
                const int gn = int(tg_n) * BN + r;
                uint4 word = uint4(0);
                if (gn < N) {
                    word = *((const device uint4*)(pooled + ulong(gn) * k_n) + d8);
                }
                pf[c] = word;
            }
            int buf = 0;
            for (uint tile = tg_n; tile < uint(tiles_n); tile += tgs_n, buf ^= 1) {
                STEEL_PRAGMA_UNROLL
                for (int c = 0; c < PER_THREAD; ++c) {
                    const int i = int(tid) + c * THREADS;
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *(((threadgroup uint4*)&Bs[buf][r * LDB]) + d8) = pf[c];
                }
                const uint next = tile + tgs_n;
                if (next < uint(tiles_n)) {
                    const int c_col_next = int(next) * BN;
                    STEEL_PRAGMA_UNROLL
                    for (int c = 0; c < PER_THREAD; ++c) {
                        const int i = int(tid) + c * THREADS;
                        const int r = i / (D / 8);
                        const int d8 = i - r * (D / 8);
                        const int gn = c_col_next + r;
                        uint4 word = uint4(0);
                        if (gn < N) {
                            word = *((const device uint4*)(pooled + ulong(gn) * k_n) + d8);
                        }
                        pf[c] = word;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int c_col = int(tile) * BN;
                \(computeBody)
            }
    \(KernelScratch.clear("As Bs red"))
    """
    }

    private struct KernelKey: Hashable {
        let overlay: Bool
        let bindings: Int
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [KernelKey: MLXFast.MLXFastKernel] = [:]

    private static func streamKernel(overlay: Bool, bindings: Int) -> MLXFast.MLXFastKernel {
        let key = KernelKey(overlay: overlay, bindings: bindings)
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            // Each kernel's name and source are written at its own call, so the
            // kernel-variant scan reads them.
            let kernel: MLXFast.MLXFastKernel
            if bindings > 0 {
                kernel = MLXFast.metalKernel(
                    name: "darkbloom_qwen4_qsa_indexer_score_stream_batched\(bindings)",
                    inputNames: ["queries"] + (0 ..< bindings).map { "pooled\($0)" }
                        + ["row_params"],
                    outputNames: ["scores"], source: batchedSource(bindings: bindings),
                    header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            } else if overlay {
                kernel = MLXFast.metalKernel(
                    name: "darkbloom_qwen4_qsa_indexer_score_stream_overlay",
                    inputNames: ["queries", "pooled", "overlay", "mask_q_offset", "layout"],
                    outputNames: ["scores"], source: singleSource(overlay: true),
                    header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            } else {
                kernel = MLXFast.metalKernel(
                    name: "darkbloom_qwen4_qsa_indexer_score_stream_single",
                    inputNames: ["queries", "pooled", "mask_q_offset"],
                    outputNames: ["scores"], source: singleSource(overlay: false),
                    header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            }
            kernels[key] = kernel
            return kernel
        }
    }

    /// Launch the streaming single-row kernel: `queries` `[1, 4, M, 128]`
    /// (`M = 1...8`; overlay `M == 1`), `pooled` `[1, 1, baseN, 128]` and
    /// optional `overlay` `[1, 1, overlayN, 128]`, all activation dtype,
    /// row-contiguous (`ensureRowContiguous`). Returns fp32 `[1, M, totalBlocks]`.
    static func singleScores(
        queries: MLXArray, pooled: MLXArray, overlay: MLXArray?, overlayStart: Int,
        totalBlocks: Int, maskQOffset: MLXArray, queryTokens: Int, dtype: DType
    ) -> MLXArray {
        Qwen4ExpSelectorStreamInvocation.record(single: true)
        let tiles =
            (totalBlocks + scoreBlocksPerThreadgroup - 1) / scoreBlocksPerThreadgroup
        let groups = min(tiles, maxScoreThreadgroups)
        let kernel = streamKernel(overlay: overlay != nil, bindings: 0)
        if let overlay {
            let layout = MLXArray([
                Int32(clamping: overlayStart), Int32(clamping: overlay.dim(2)),
                Int32(clamping: totalBlocks),
            ])
            return kernel(
                [queries, pooled, overlay, maskQOffset, layout],
                template: [("T", dtype)],
                grid: (groups * scoreThreads, 1, 1),
                threadGroup: (scoreThreads, 1, 1),
                outputShapes: [[1, queryTokens, totalBlocks]],
                outputDTypes: [.float32])[0]
        }
        return kernel(
            [queries, pooled, maskQOffset],
            template: [("T", dtype)],
            grid: (groups * scoreThreads, 1, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, queryTokens, totalBlocks]],
            outputDTypes: [.float32])[0]
    }

    /// Launch the streaming batched score kernel for stage B's operands.
    /// Output is fp32 `[1, rows * queryTokens, maxBlocks]`, the parent wide
    /// layout; top-k stays unchanged in `Qwen4ExpWideSelect.selectedBlocks`.
    static func batchedScores(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands
    ) -> MLXArray {
        Qwen4ExpSelectorStreamInvocation.record(batched: true)
        let tiles =
            (operands.maxBlocks + scoreBlocksPerThreadgroup - 1)
            / scoreBlocksPerThreadgroup
        let perRow = max(
            minBatchedThreadgroupsPerRow,
            maxScoreThreadgroups / max(1, operands.rows))
        let groups = min(tiles, perRow)
        return streamKernel(overlay: false, bindings: operands.bindings)(
            [operands.queries] + operands.keys + [operands.params],
            template: [("T", operands.dtype)],
            grid: (groups * scoreThreads, operands.rows, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, operands.totalQueries, operands.maxBlocks]],
            outputDTypes: [.float32])[0]
    }

    // MARK: Self-check

    private enum SingleKind: Hashable {
        case base(String)
        case overlay(String)
    }

    private enum BatchedKind: Hashable {
        case bindings(String, Int)
    }

    private static let verdictLock = NSLock()
    nonisolated(unsafe) private static var singleVerdicts: [SingleKind: Bool] = [:]
    nonisolated(unsafe) private static var batchedVerdicts: [BatchedKind: Bool] = [:]

    static func verifiedSingle(dtype: DType, overlay: Bool) -> Bool {
        let name = String(describing: dtype)
        let kind: SingleKind = overlay ? .overlay(name) : .base(name)
        return verdictLock.withLock { singleVerdicts[kind] == true }
    }

    static func verifiedBatched(dtype: DType, bindings: Int) -> Bool {
        let kind = BatchedKind.bindings(String(describing: dtype), bindings)
        return verdictLock.withLock { batchedVerdicts[kind] == true }
    }

    static func resetVerdictsForTesting() {
        verdictLock.withLock {
            singleVerdicts = [:]
            batchedVerdicts = [:]
        }
    }

    /// Whether a dispatch may take the streaming single-row kernel: forced
    /// (self-check/tests) or the kind has a passing load-time verdict.
    static func readySingle(dtype: DType, overlay: Bool, forced: Bool) -> Bool {
        if forced { return true }
        return verifiedSingle(dtype: dtype, overlay: overlay)
    }

    private static func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape else { return false }
        eval(a, b)
        return a.asArray(Float.self).map(\.bitPattern)
            == b.asArray(Float.self).map(\.bitPattern)
    }

    private static let selfCheckEnvironment = [
        Qwen4ExpNativeIndexer.scoreEnvFlag: "1",
        "DARKBLOOM_QWEN4_QSA_INDEXER_STEEL": "0",
    ]

    private static func checkSingleBase(
        dtype: DType, blocks: Int, queryTokens: Int, seed: UInt64
    ) -> Bool {
        let queries = MLXRandom.normal(
            [1, queryTokens, 4, 128], key: MLXRandom.key(seed)
        ).asType(dtype)
        let pooled = MLXRandom.normal(
            [1, blocks, 128], key: MLXRandom.key(seed + 1)
        ).asType(dtype)
        let maskQOffset = blocks * 4 - queryTokens
        guard
            let reference = Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: maskQOffset, v2: true,
                modelType: "qwen4_moe", environment: Self.selfCheckEnvironment,
                headpackVariant: 32, streamEnabled: false),
            let wideReference = Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: maskQOffset, v2: true,
                modelType: "qwen4_moe", environment: Self.selfCheckEnvironment,
                headpackVariant: nil, streamEnabled: false),
            let candidate = Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: maskQOffset, v2: true,
                modelType: "qwen4_moe", environment: Self.selfCheckEnvironment,
                headpackVariant: 32, streamEnabled: true)
        else { return false }
        return sameBits(candidate, reference) && sameBits(candidate, wideReference)
    }

    private static func checkSingleOverlay(
        dtype: DType, baseBlocks: Int, overlayBlocks: Int, seed: UInt64
    ) -> Bool {
        let queries = MLXRandom.normal(
            [1, 1, 4, 128], key: MLXRandom.key(seed)
        ).asType(dtype)
        let pooled = MLXRandom.normal(
            [1, baseBlocks, 128], key: MLXRandom.key(seed + 1)
        ).asType(dtype)
        let overlay = MLXRandom.normal(
            [1, overlayBlocks, 128], key: MLXRandom.key(seed + 2)
        ).asType(dtype)
        let totalBlocks = baseBlocks + overlayBlocks
        let maskQOffset = totalBlocks * 4 - 1
        guard
            let reference = Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: maskQOffset, v2: true,
                modelType: "qwen4_moe", environment: Self.selfCheckEnvironment,
                overlay: overlay, overlayStart: baseBlocks, totalBlocks: totalBlocks,
                headpackVariant: 32, streamEnabled: false),
            let candidate = Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: maskQOffset, v2: true,
                modelType: "qwen4_moe", environment: Self.selfCheckEnvironment,
                overlay: overlay, overlayStart: baseBlocks, totalBlocks: totalBlocks,
                headpackVariant: 32, streamEnabled: true)
        else { return false }
        return sameBits(candidate, reference)
    }

    private static func checkBatched(
        dtype: DType, bindings: Int, rows: Int, queryTokens: Int, counts: [Int], seed: UInt64
    ) -> Bool {
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        var offsets: [Int] = []
        queries.reserveCapacity(rows)
        pooled.reserveCapacity(rows)
        offsets.reserveCapacity(rows)
        for row in 0 ..< rows {
            let count = counts[row % counts.count]
            let key = seed + UInt64(row) * 3
            queries.append(
                MLXRandom.normal(
                    [1, queryTokens, 4, 128], key: MLXRandom.key(key)
                ).asType(dtype))
            pooled.append(
                MLXRandom.normal(
                    [1, count, 128], key: MLXRandom.key(key + 1)
                ).asType(dtype))
            offsets.append(count * 4 - queryTokens + row % 4)
        }
        let reference = Qwen4ExpWideSelect.select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets,
            subtilesPerSimdgroup: Qwen4ExpWideSelect.defaultSubtilesPerSimdgroup,
            streamEnabled: false)
        let candidate = Qwen4ExpWideSelect.select(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets,
            subtilesPerSimdgroup: Qwen4ExpWideSelect.defaultSubtilesPerSimdgroup,
            streamEnabled: true)
        eval(reference.scores, reference.selected, candidate.scores, candidate.selected)
        for row in 0 ..< rows {
            let count = counts[row % counts.count]
            for q in 0 ..< queryTokens {
                let r = row * queryTokens + q
                let referenceScores = reference.scores[0, r ..< r + 1, 0 ..< count]
                    .asArray(Float.self).map(\.bitPattern)
                let candidateScores = candidate.scores[0, r ..< r + 1, 0 ..< count]
                    .asArray(Float.self).map(\.bitPattern)
                guard referenceScores == candidateScores else { return false }
                let referenceSelected = reference.selected[0, r ..< r + 1]
                    .asArray(Int32.self)
                let candidateSelected = candidate.selected[0, r ..< r + 1]
                    .asArray(Int32.self)
                guard referenceSelected == candidateSelected else { return false }
            }
        }
        return true
    }

    /// Load-time self-check of every kind at `dtypes`: single-row base
    /// (`queryTokens` 1, 2, 4, 7, 8; block counts with 1-block and two-stage
    /// top-k tails), single-row base+overlay (`M == 1`) and each batched
    /// binding class 1/2/4/8 (stage B's row counts, widths 1 and 4). Returns
    /// (kinds checked, failed); nothing on another GPU. Mismatched kinds stay
    /// on the parent path.
    static func preCheck(dtypes: [DType], verify: Bool = false) -> (checked: Int, failed: Int) {
        guard Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        let singleBlocks = [513, 2_049, 9_217]
        let singleQueries = [1, 2, 4, 7, 8]
        let overlayCases = [(513, 31), (1_024, 256)]
        let counts = [513, 1_537, 700, 2_049, 4_100, 1_024, 2_047, 600]
        var checked = 0
        var failed = 0
        for dtype in dtypes {
            let name = String(describing: dtype)
            let baseKind = SingleKind.base(name)
            checked += 1
            if !verify, let known = verdictLock.withLock({ singleVerdicts[baseKind] }) {
                if !known { failed += 1 }
            } else {
                var same = true
                for queryTokens in singleQueries {
                    for blocks in singleBlocks {
                        if !checkSingleBase(
                            dtype: dtype, blocks: blocks, queryTokens: queryTokens,
                            seed: 211 + UInt64(queryTokens * 100 + blocks % 97))
                        {
                            same = false
                        }
                    }
                }
                verdictLock.withLock { singleVerdicts[baseKind] = same }
                if !same { failed += 1 }
            }
            let overlayKind = SingleKind.overlay(name)
            checked += 1
            if !verify, let known = verdictLock.withLock({ singleVerdicts[overlayKind] }) {
                if !known { failed += 1 }
            } else {
                var same = true
                for (index, pair) in overlayCases.enumerated() {
                    if !checkSingleOverlay(
                        dtype: dtype, baseBlocks: pair.0, overlayBlocks: pair.1,
                        seed: 251 + UInt64(index))
                    {
                        same = false
                    }
                }
                verdictLock.withLock { singleVerdicts[overlayKind] = same }
                if !same { failed += 1 }
            }
            for bindings in Qwen4ExpBatchedSparseSelect.bindingClasses {
                let kind = BatchedKind.bindings(name, bindings)
                checked += 1
                if !verify, let known = verdictLock.withLock({ batchedVerdicts[kind] }) {
                    if !known { failed += 1 }
                    continue
                }
                var same = true
                for rows in Qwen4ExpBatchedSparseSelect.checkRows(bindings: bindings) {
                    if !checkBatched(
                        dtype: dtype, bindings: bindings, rows: rows, queryTokens: 1,
                        counts: counts, seed: 301 + UInt64(bindings * 10 + rows))
                    {
                        same = false
                    }
                }
                if !checkBatched(
                    dtype: dtype, bindings: bindings, rows: bindings, queryTokens: 4,
                    counts: counts, seed: 401 + UInt64(bindings))
                {
                    same = false
                }
                verdictLock.withLock { batchedVerdicts[kind] = same }
                if !same { failed += 1 }
            }
        }
        return (checked, failed)
    }
}

/// Streaming score kernel launches (tests/diagnostics).
enum Qwen4ExpSelectorStreamInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var singleCalls = 0
    nonisolated(unsafe) private static var batchedCalls = 0

    static func record(single: Bool = false, batched: Bool = false) {
        lock.withLock {
            if single { singleCalls += 1 }
            if batched { batchedCalls += 1 }
        }
    }

    static func snapshot() -> (single: Int, batched: Int) {
        lock.withLock { (singleCalls, batchedCalls) }
    }

    static func reset() {
        lock.withLock {
            singleCalls = 0
            batchedCalls = 0
        }
    }
}
