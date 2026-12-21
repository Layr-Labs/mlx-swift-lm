// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// One row's pooled-overlay view for the batched selection (`DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH`):
/// the base pooled bank holds blocks `0 ..< baseBlocks`; `overlay` holds
/// blocks `baseBlocks ..< baseBlocks + count` in its first `count` rows.
struct Qwen4ExpBatchedRowOverlay {
    let overlay: MLXArray
    let baseBlocks: Int
    let count: Int
}

/// Batched coalesced head-packed selection for the multirow sparse rows
/// (`Qwen4ExpBatchedSparseSelect`), opt-in default OFF.
///
/// Stage B's wide kernels (`Qwen4ExpWideSelect`) load each pooled key with a
/// scalar strided read per query head; the one-row head-packed kernel
/// (`DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE`) stages a tile of pooled keys into
/// threadgroup memory with coalesced `uint4` loads and reuses it across all
/// query heads, but only served a single batch row. Here the head-packed
/// kernel gets threadgroup y as the batch row, per-row base pooled and
/// overlay bindings, each row's block count/mask offset/base block in small
/// arrays, and the score output row stride of the batched layout. The MMA
/// chain, head-order ReLU sum, mask and scale are the head-packed kernel's
/// unchanged: every score has the parent wide kernel's bits on the same
/// bytes, and the wide top-k (`Qwen4ExpWideSelect.selectedBlocks`) reads the
/// same `[1, rows * L, maxBlocks]` fp32 scores. Each kind (dtype, binding
/// class, headpack variant, overlay rows) checks itself against the parent
/// wide select at load; an unchecked or mismatched kind keeps the parent
/// wide/narrow selection (the exact merged-key fallback).
///
/// `DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK` (default OFF, `1`/`true`/`yes`/`on`)
/// requires stage B's wide selection, exact `qwen4_moe`/`qwen4_moe_text` on
/// Apple M5 Ultra, the reviewed `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE` value
/// (`32` or `64`), and rows > 1. The paired overlay-M>1 arm
/// `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH` additionally requires the
/// reviewed W12E pair (`QSA_HEADPACK_SCORE=32` with `QSA_POOLED_OVERLAY=1`)
/// and the batched headpack arm; without the pair, overlay rows run the
/// parent base-bank path.
enum Qwen4ExpBatchedHeadpack {
    static func compatible(_ env: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard onWord(env[environmentKey]), Device.defaultDevice().deviceType == .gpu,
            GPU.deviceInfo().architecture == "applegpu_g17d" else { return false }
        return ["QSA_BLOCK_BITMAP", "QSA_B3_K_FIRST", "B3_LONG_TOPK", "B3_ADAPTIVE_TOPK",
                "B3_BLOCK_GATHER", "QSA_SCORE_STREAM"].allSatisfy { env["DARKBLOOM_QWEN4_" + $0] == nil }
    }

    static let environmentKey = "DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK"
    static let overlayBatchKey = "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH"

    private static func normalized(_ raw: String?) -> String? {
        raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    static func onWord(_ raw: String?) -> Bool {
        ["1", "true", "yes", "on"].contains(normalized(raw) ?? "")
    }

    /// Reviewed headpack variant for batched rows (`32` or `64`), or nil when
    /// the switch is off or the exact model/chip/selector scope is not met.
    static func variant(
        modelType: String?,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard let modelType, Qwen4ExpProductionArms.qualifiedModelTypes.contains(modelType),
            gpu == Qwen4ExpProductionArms.qualifiedGPU,
            Qwen4ExpDecodeSelector.enabled(environment: environment),
            !["0", "false", "no", "off"].contains(
                normalized(environment[Qwen4ExpDecodeSelector.versionKey]) ?? ""),
            onWord(environment[environmentKey])
        else { return nil }
        return Qwen4ExpProductionArms.headpackVariant(
            environment: environment, modelType: modelType, gpu: gpu)
    }

    /// Variant for the paired pooled-overlay M>1 arm, or nil when any arm
    /// prerequisite is missing. Exact `32` only (the W12E overlay pair).
    static func overlayBatchVariant(
        modelType: String?,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard let base = variant(modelType: modelType, gpu: gpu, environment: environment),
            onWord(environment[overlayBatchKey]),
            Qwen4ExpProductionArms.w12eOverlayActive(
                environment: environment, modelType: modelType, gpu: gpu),
            base == 32
        else { return nil }
        return 32
    }

    // MARK: Kernels

    static func scoresSource(bn: Int, sgs: Int, bindings: Int) -> String {
        let source = """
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
            const uint batch_row = threadgroup_position_in_grid.y;
            const device T* pooled = pooled0;
            const device T* overlay = overlay0;
        SELECT_ROW_BINDINGS
            queries += size_t(batch_row) * size_t(queries_strides[0]);
            const int M = int(queries_shape[2]);
            const size_t out_stride = size_t(row_params[0]);
            scores += size_t(batch_row) * size_t(M) * out_stride;
            const int N = int(row_params[1u + 2u * batch_row]);
            const int mask_off = int(row_params[2u + 2u * batch_row]);
            const int recent_start = int(row_bases[batch_row]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= THREADS) {
                return;
            }

            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(D);
            const ulong o_n = ulong(D);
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
            if (c_col + BN <= N && c_col + BN <= recent_start) {
                for (int i = int(tid); i < BN * (D / 8); i += THREADS) {
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)(pooled + ulong(c_col + r) * k_n) + d8);
                }
            } else if (c_col + BN <= N && c_col >= recent_start) {
                for (int i = int(tid); i < BN * (D / 8); i += THREADS) {
                    const int r = i / (D / 8);
                    const int d8 = i - r * (D / 8);
                    *((threadgroup uint4*)(Bs + r * LDB) + d8) =
                        *((const device uint4*)(overlay + ulong(c_col - recent_start + r) * o_n) + d8);
                }
            } else {
                for (int i = int(tid); i < BN * D; i += THREADS) {
                    const int r = i / D;
                    const int d = i - r * D;
                    const int gn = c_col + r;
                    T v = T(0);
                    if (gn < N) {
                        v = gn < recent_start
                            ? pooled[ulong(gn) * k_n + ulong(d)]
                            : overlay[ulong(gn - recent_start) * o_n + ulong(d)];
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        \(KernelScratch.clear("As[pairs * 8 * LDA] Bs red", barrier: false))
        """
        let anchor = "SELECT_ROW_BINDINGS"
        precondition(
            source.components(separatedBy: anchor).count == 2,
            "Qwen4 batched headpack: the source moved")
        let selects = (1 ..< bindings).map {
            """
                    if (batch_row == \($0)u) pooled = pooled\($0);
                    if (batch_row == \($0)u) overlay = overlay\($0);
            """
        }.joined(separator: "\n")
        return source.replacingOccurrences(of: anchor, with: selects)
    }

    private struct KernelKey: Hashable {
        let bindings: Int
        let variant: Int
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [KernelKey: MLXFast.MLXFastKernel] = [:]

    private static func scoreKernel(bindings: Int, variant: Int) -> MLXFast.MLXFastKernel {
        let key = KernelKey(bindings: bindings, variant: variant)
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let bn = variant == 64 ? 64 : 32
            let sgs = variant == 64 ? 8 : 4
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_indexer_score_decode_headpack_rows_b\(bindings)_bn\(bn)",
                inputNames: ["queries"]
                    + (0 ..< bindings).map { "pooled\($0)" }
                    + (0 ..< bindings).map { "overlay\($0)" }
                    + ["row_params", "row_bases"],
                outputNames: ["scores"],
                source: scoresSource(bn: bn, sgs: sgs, bindings: bindings),
                header: qwen4IndexerScoreHeader, ensureRowContiguous: true)
            kernels[key] = kernel
            return kernel
        }
    }

    /// Every row's coalesced head-packed scores `[1, rows * L, maxBlocks]` fp32
    /// and its 512 blocks `[1, rows * L, 512]` int32 ascending, from stage B's
    /// operands, on the reviewed headpack `variant` (`32` or `64`).
    static func select(
        _ operands: Qwen4ExpBatchedSparseSelect.Operands, variant: Int
    ) -> (scores: MLXArray, selected: MLXArray) {
        let bn = variant == 64 ? 64 : 32
        let threads = 32 * (variant == 64 ? 8 : 4)
        let tiles = (operands.maxBlocks + bn - 1) / bn
        let overlays = operands.overlays ?? operands.keys
        let rowBases: MLXArray
        if let bases = operands.rowBases {
            rowBases = MLXArray(bases.map { Int32($0) })
        } else {
            rowBases = MLXArray(operands.blocks.map { Int32($0) })
        }
        let scores = scoreKernel(bindings: operands.bindings, variant: variant)(
            [operands.queries] + operands.keys + overlays
                + [operands.params, rowBases],
            template: [("T", operands.dtype)],
            grid: (tiles * threads, operands.rows, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, operands.totalQueries, operands.maxBlocks]],
            outputDTypes: [.float32])[0]
        let selected = Qwen4ExpWideSelect.selectedBlocks(
            scores: scores, rowBlocks: operands.rowBlocks, totalRows: operands.totalQueries,
            maxBlocks: operands.maxBlocks)
        return (scores, selected)
    }

    /// One-row overlay score helper for `Qwen4ExpDecodeSelector.scores`
    /// (`queryTokens` 2 ... 8): the same batched kernel with one row.
    static func scoresSingle(
        queries: MLXArray, pooledKeys: MLXArray, overlay: MLXArray,
        maskQOffset: Int, overlayStart: Int, totalBlocks: Int, variant: Int, dtype: DType
    ) -> MLXArray? {
        guard queries.ndim == 4, queries.dim(0) == 1, queries.dim(1) == 4,
            queries.dim(3) == 128,
            (1 ... Qwen4ExpDecodeSelector.maxQueries).contains(queries.dim(2)),
            pooledKeys.ndim == 3, pooledKeys.dim(0) == 1,
            pooledKeys.dim(1) == overlayStart, pooledKeys.dim(2) == 128,
            overlay.ndim == 3, overlay.dim(0) == 1, overlay.dim(2) == 128,
            overlayStart >= 0, totalBlocks > overlayStart,
            totalBlocks <= overlayStart + overlay.dim(1)
        else { return nil }
        let queryTokens = queries.dim(2)
        let q = queries.asType(dtype)
        let k = pooledKeys.reshaped([1, 1, pooledKeys.dim(1), 128]).asType(dtype)
        let ov = overlay.reshaped([1, 1, overlay.dim(1), 128]).asType(dtype)
        let params = MLXArray([
            Int32(totalBlocks), Int32(totalBlocks), Int32(clamping: maskQOffset),
        ])
        let bases = MLXArray([Int32(overlayStart)])
        let bn = variant == 64 ? 64 : 32
        let threads = 32 * (variant == 64 ? 8 : 4)
        let tiles = (totalBlocks + bn - 1) / bn
        return scoreKernel(bindings: 1, variant: variant)(
            [q, k, ov, params, bases],
            template: [("T", dtype)],
            grid: (tiles * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1, queryTokens, totalBlocks]], outputDTypes: [.float32])[0]
    }

    // MARK: Self-check

    struct Kind: Hashable, Sendable {
        let dtype: String
        let bindings: Int
        let variant: Int
        let overlays: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    static func resetVerdictsForTesting() { lock.withLock { verdicts = [:] } }

    static func verified(
        dtype: DType, bindings: Int, variant: Int, overlays: Bool
    ) -> Bool {
        verdict(
            Kind(
                dtype: String(describing: dtype), bindings: bindings, variant: variant,
                overlays: overlays)) == true
    }

    /// The batched headpack against the parent wide select (`Qwen4ExpWideSelect`
    /// over the merged base+overlay key bank for overlay rows), bit for bit
    /// (each row's scores and blocks), on the given rows.
    static func check(
        dtype: DType, variant: Int, blocks: [Int], queryTokens: Int = 1,
        overlays: Bool, seed: UInt64
    ) -> Bool {
        precondition((1 ... Qwen4ExpDecodeSelector.maxQueries).contains(queryTokens))
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        var offsets: [Int] = []
        var rowOverlays: [Qwen4ExpBatchedRowOverlay?] = []
        for (row, count) in blocks.enumerated() {
            let key = seed + UInt64(row) * 3
            queries.append(
                MLXRandom.normal(
                    [1, queryTokens, Qwen4ExpBatchedSparseSelect.heads, 128],
                    key: MLXRandom.key(key)
                ).asType(dtype))
            if overlays, count > 1, row % 2 == 0 {
                let base = max(1, count - min(count - 1, 17 + row * 31))
                let overlayCount = count - base
                let basePooled = MLXRandom.normal(
                    [1, base, 128], key: MLXRandom.key(key + 1)
                ).asType(dtype)
                let overlayBank = MLXRandom.normal(
                    [1, overlayCount, 128], key: MLXRandom.key(key + 2)
                ).asType(dtype)
                pooled.append(basePooled)
                rowOverlays.append(
                    Qwen4ExpBatchedRowOverlay(
                        overlay: overlayBank, baseBlocks: base, count: overlayCount))
            } else {
                pooled.append(
                    MLXRandom.normal([1, count, 128], key: MLXRandom.key(key + 1)).asType(dtype))
                rowOverlays.append(nil)
            }
            offsets.append(count * 4 - queryTokens + row % 4)
        }
        let operands = Qwen4ExpBatchedSparseSelect.operands(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets,
            overlays: overlays ? rowOverlays : nil)
        let batched = select(operands, variant: variant)
        var references: [(scores: MLXArray, selected: MLXArray)] = []
        for row in blocks.indices {
            let mergedKeys: MLXArray
            if let ov = rowOverlays[row] {
                mergedKeys = concatenated(
                    [pooled[row], ov.overlay[0..., 0 ..< ov.count, 0...]], axis: 1)
            } else {
                mergedKeys = pooled[row]
            }
            let reference = Qwen4ExpWideSelect.select(
                indexQueries: [queries[row]], pooled: [mergedKeys],
                maskQOffsets: [offsets[row]])
            references.append((reference.scores, reference.selected))
        }
        eval(batched.scores, batched.selected)
        for reference in references { eval(reference.scores, reference.selected) }
        for (row, count) in blocks.enumerated() {
            let base = row * queryTokens
            let scores = batched.scores[0, base ..< base + queryTokens, 0 ..< count]
            let selected = batched.selected[0, base ..< base + queryTokens]
            guard
                scores.asArray(Float.self).map(\.bitPattern)
                    == references[row].scores.asArray(Float.self).map(\.bitPattern),
                selected.asArray(Int32.self) == references[row].selected.asArray(Int32.self)
            else { return false }
        }
        return true
    }

    /// Load-time self-check of every binding class at `dtypes` for `variant`.
    /// Returns (kinds checked, failed); nothing on another GPU.
    static func preCheck(
        dtypes: [DType], variant: Int, verify: Bool = false, overlays: Bool = false
    ) -> (checked: Int, failed: Int) {
        guard Qwen4ExpBatchedSparseQSA.architectureVerified,
            Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        let counts = [513, 1_537, 700, 2_049, 4_100, 1_024, 2_047, 600]
        var checked = 0
        var failed = 0
        let kinds = overlays ? [false, true] : [false]
        for dtype in dtypes {
            for bindings in Qwen4ExpBatchedSparseSelect.bindingClasses {
                for overlayKind in kinds {
                    let kind = Kind(
                        dtype: String(describing: dtype), bindings: bindings, variant: variant,
                        overlays: overlayKind)
                    checked += 1
                    if !verify, let known = verdict(kind) {
                        if !known { failed += 1 }
                        continue
                    }
                    let seedBase =
                        UInt64(bindings * 100 + variant * 10 + (overlayKind ? 5 : 0))
                    let same =
                        Qwen4ExpBatchedSparseSelect.checkRows(bindings: bindings).allSatisfy {
                            rows in
                            check(
                                dtype: dtype, variant: variant,
                                blocks: Array(counts.prefix(rows)),
                                overlays: overlayKind, seed: 19 + seedBase + UInt64(rows))
                        }
                        && (!verify
                            || check(
                                dtype: dtype, variant: variant,
                                blocks: Array(counts.prefix(bindings)), queryTokens: 4,
                                overlays: overlayKind, seed: 211 + seedBase))
                    lock.withLock { verdicts[kind] = same }
                    if !same { failed += 1 }
                }
            }
        }
        return (checked, failed)
    }
}

/// Batched headpack selection calls (tests).
enum Qwen4ExpBatchedHeadpackInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
    static func resetForTesting() { lock.withLock { calls = 0 } }
}
