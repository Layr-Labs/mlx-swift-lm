// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion #3244 `qwen4_qsa_indexer_scores` + `qwen4_qsa_topk_indices`.
// Default scores path is the first JIT MMA port. Fusion's Steel
// GEMMKernel + BlockLoader (`Qwen4ExpQSAIndexerSteel.swift`) is opt-in
// (`DARKBLOOM_QWEN4_QSA_INDEXER_STEEL=1`) — official 128K unique-salt
// missed vs JIT. Top-k is Fusion's FP32 radix selector with
// highest-index cutoff ties (`mx.argpartition(..., kth=-512)[..., -512:]`).
//
// Kill: DARKBLOOM_QWEN4_QSA_INDEXER=0 (scores) and/or
// DARKBLOOM_QWEN4_QSA_TOPK=0. Shape / dtype misses return nil so gathered
// QSA keeps the portable GEMM + argPartition path.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpIndexerScoreInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var steel = 0
    nonisolated(unsafe) private static var jit = 0

    struct Snapshot: Sendable, Equatable {
        var steel: Int
        var jit: Int
    }

    static func reset() {
        lock.lock()
        steel = 0
        jit = 0
        lock.unlock()
    }

    static func snapshot() -> Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return Snapshot(steel: steel, jit: jit)
    }

    static func recordSteel() {
        lock.lock()
        steel += 1
        lock.unlock()
    }

    static func recordJIT() {
        lock.lock()
        jit += 1
        lock.unlock()
    }
}

enum Qwen4ExpNativeIndexer: Sendable {
    static let scoreEnvFlag = "DARKBLOOM_QWEN4_QSA_INDEXER"
    static let steelEnvFlag = Qwen4ExpSteelIndexer.envFlag
    static let topKEnvFlag = "DARKBLOOM_QWEN4_QSA_TOPK"
    static let indexerHeads = 4
    static let headDim = 128
    static let topK = 512
    static let maskRatio = 4
    static let tileM = 64
    static let tileN = 64
    static let scoreThreads = 128
    static let topKThreads = 256

    private static let scoreLock = NSLock()
    nonisolated(unsafe) private static var scoreDisabled = false
    nonisolated(unsafe) private static var scoreProven = false
    private static let topKLock = NSLock()
    nonisolated(unsafe) private static var topKDisabled = false
    nonisolated(unsafe) private static var topKProven = false

    static func scoresEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment[scoreEnvFlag])
    }

    static func topKEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment[topKEnvFlag])
    }

    /// The score kernel stages each 64-block pooled-key tile once for the
    /// four index heads (the canonical kernel reloads it per head) and the
    /// query tile 64 dimensions deep (16 before): a quarter of the key loads
    /// and of the barriers. Each score is the same chain of 8-wide MMAs over
    /// the dimensions per head in order, then the same ReLU sum, scale and
    /// mask, so the bits are the same. Kill:
    /// DARKBLOOM_QWEN4_QSA_INDEXER_STAGED=0.
    static let stagedScoreEnvFlag = "DARKBLOOM_QWEN4_QSA_INDEXER_STAGED"

    static func stagedScoresEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment[stagedScoreEnvFlag])
    }

    /// The top-512 kernel finds the same 32-bit threshold in two 11-bit
    /// passes and one 10-bit pass with coalesced stride-1 reads, caches the
    /// threshold bucket in threadgroup memory (3 DRAM reads on the common
    /// path, falling back to a coalesced reverse-chunk gather on tie splits
    /// or bucket overflow), and bitonic-sorts the 512 selected block IDs
    /// ascending in threadgroup memory. The selected set and highest-index
    /// tie rule match `qwen4IndexerTopKKernel` bit for bit (both emit
    /// ascending uint32 block IDs). Kill: DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0.
    static let compactTopKEnvFlag = "DARKBLOOM_QWEN4_QSA_TOPK_COMPACT"

    static func compactTopKEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment[compactTopKEnvFlag])
    }

    static func matchesScoreGeometry(queryHeads: Int, headDim: Int) -> Bool {
        queryHeads == indexerHeads && headDim == Self.headDim
    }

    /// Fusion `qwen4_qsa_indexer_scores`: q `[1,M,4,128]` → transposed
    /// `[1,4,M,128]`, pooled k `[1,N,128]` → `[1,1,N,128]`, fp16/bf16,
    /// mask_ratio=4. Writes fp32 `[1,M,N]`.
    static func scores(
        queries: MLXArray, pooledKeys: MLXArray, maskQOffset: Int,
        compressRatio: Int = 4, inexactPrefill: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        guard scoresEnabled(environment: environment), !isScoreDisabled else { return nil }
        guard maskQOffset >= 0, queries.ndim == 4, queries.dim(0) == 1,
            queries.dim(2) == indexerHeads, queries.dim(3) == headDim,
            pooledKeys.ndim == 3, pooledKeys.dim(0) == 1,
            pooledKeys.dim(2) == headDim
        else { return nil }
        let queryTokens = queries.dim(1)
        let blocks = pooledKeys.dim(1)
        guard queryTokens > 0, blocks > 0 else { return nil }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(queries.dtype)
        guard Qwen4ExpNativeSparseGQA.matchesDtype(dtype),
            Qwen4ExpNativeSparseGQA.matchesDtype(
                Qwen4ExpNativeSparseGQA.activationType(pooledKeys.dtype))
        else { return nil }

        let q = queries.transposed(0, 2, 1, 3).asType(dtype)
        let k = pooledKeys.reshaped([1, 1, blocks, headDim]).asType(dtype)
        let offset = MLXArray([Int32(clamping: maskQOffset)])
        if inexactPrefill,
            let nax = Qwen4ExpQSAIndexerNax.scores(
                queries: q, pooled: k, maskQOffset: offset, compressRatio: compressRatio,
                environment: environment)
        {
            return nax
        }
        if let steel = Qwen4ExpSteelIndexer.scores(
            queries: q, pooled: k, maskQOffset: offset,
            queryTokens: queryTokens, blocks: blocks, dtype: dtype,
            environment: environment)
        {
            if !isScoreProven {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(steel)
                markScoreProven()
            }
            Qwen4ExpIndexerScoreInvocation.recordSteel()
            return steel
        }
        let tilesN = (blocks + tileN - 1) / tileN
        let tilesM = (queryTokens + tileM - 1) / tileM
        let kernel =
            stagedScoresEnabled(environment: environment)
            ? qwen4IndexerScoreStagedKernel : qwen4IndexerScoreKernel
        let output = kernel(
            [q, k, offset],
            template: [("T", dtype)],
            grid: (tilesN * scoreThreads, tilesM, 1),
            threadGroup: (scoreThreads, 1, 1),
            outputShapes: [[1, queryTokens, blocks]],
            outputDTypes: [.float32])[0]
        if !isScoreProven {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(output)
            markScoreProven()
        }
        Qwen4ExpIndexerScoreInvocation.recordJIT()
        return output
    }

    /// Same scores as `scores`, plus the per-row top-11-bit score-key
    /// histogram when `DARKBLOOM_QWEN4_QSA_SCORE_HIST` is set and the NAX
    /// prefill score kernel serves the call. The histogram is only filled
    /// for `blocks > 512`; all other cases return the parent scores with a
    /// nil histogram. Default OFF: without the flag this behaves as
    /// `scores` and adds no GPU work.
    static func scoresWithHistogram(
        queries: MLXArray, pooledKeys: MLXArray, maskQOffset: Int,
        compressRatio: Int = 4, inexactPrefill: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (scores: MLXArray, histogram: MLXArray?)? {
        guard scoresEnabled(environment: environment), !isScoreDisabled,
            maskQOffset >= 0, queries.ndim == 4, queries.dim(0) == 1,
            queries.dim(2) == indexerHeads, queries.dim(3) == headDim,
            pooledKeys.ndim == 3, pooledKeys.dim(0) == 1,
            pooledKeys.dim(2) == headDim
        else { return nil }
        let queryTokens = queries.dim(1)
        let blocks = pooledKeys.dim(1)
        guard queryTokens > 0, blocks > 0 else { return nil }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(queries.dtype)
        guard Qwen4ExpNativeSparseGQA.matchesDtype(dtype),
            Qwen4ExpNativeSparseGQA.matchesDtype(
                Qwen4ExpNativeSparseGQA.activationType(pooledKeys.dtype))
        else { return nil }
        guard inexactPrefill, Qwen4ExpQSAIndexerNax.scoreHistEnabled(environment: environment),
            blocks > topK
        else {
            guard
                let parent = scores(
                    queries: queries, pooledKeys: pooledKeys, maskQOffset: maskQOffset,
                    compressRatio: compressRatio, inexactPrefill: inexactPrefill,
                    environment: environment)
            else { return nil }
            return (scores: parent, histogram: nil)
        }
        let q = queries.transposed(0, 2, 1, 3).asType(dtype)
        let k = pooledKeys.reshaped([1, 1, blocks, headDim]).asType(dtype)
        let offset = MLXArray([Int32(clamping: maskQOffset)])
        if let fused = Qwen4ExpQSAIndexerNax.scoresWithHistogram(
            queries: q, pooled: k, maskQOffset: offset, compressRatio: compressRatio,
            environment: environment)
        {
            return fused
        }
        guard
            let parent = scores(
                queries: queries, pooledKeys: pooledKeys, maskQOffset: maskQOffset,
                compressRatio: compressRatio, inexactPrefill: inexactPrefill,
                environment: environment)
        else { return nil }
        return (scores: parent, histogram: nil)
    }

    /// `topKIndices` for a caller selecting `k` blocks: the kernel's 512
    /// columns where `k` is 512 (A3B's and Flash-Next's 2,048-token budget at
    /// ratio 4), nil otherwise, so a smaller budget takes the generic top-k
    /// instead of 512 columns.
    static func topKIndices(
        _ scores: MLXArray, k: Int, v2: Bool = false, histogram: MLXArray? = nil
    ) -> MLXArray? {
        k == topK ? topKIndices(scores, v2: v2, histogram: histogram) : nil
    }

    /// Fusion `qwen4_qsa_topk_indices`: fp32 `[1,M,N>=512]` → uint32 `[1,M,512]`.
    /// `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=1` sends legacy-order rows to
    /// `Qwen4ExpTopKCompactDesc.kernel` (same bits and descending order).
    static func topKIndices(
        _ scores: MLXArray, v2: Bool = false, histogram: MLXArray? = nil
    ) -> MLXArray? {
        let environment = Qwen4ExpEnvironment.snapshot
        guard topKEnabled(environment: environment), !isTopKDisabled else { return nil }
        guard scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32
        else { return nil }
        let rows = scores.dim(1)
        let cols = scores.dim(2)
        guard rows >= 1, cols >= topK else { return nil }
        if v2, let twoPass = Qwen4ExpPrefillTopKTwoPass.topKIndices(
            scores, histogram: histogram)
        {
            if !isTopKProven {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(twoPass)
                markTopKProven()
            }
            return twoPass
        }
        if v2, let wide = Qwen4ExpPrefillTopKWide.topKIndices(scores) {
            if !isTopKProven {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(wide)
                markTopKProven()
            }
            return wide
        }
        let compact = compactTopKEnabled(environment: environment)
        let kernel: MLXFast.MLXFastKernel
        let threads: Int
        if Qwen4ExpTopKCompactDesc.applies(
            columns: cols, v2: v2, compact: compact, environment: environment)
        {
            Qwen4ExpTopKCompactDescInvocation.record()
            kernel = Qwen4ExpTopKCompactDesc.kernel
            threads = Qwen4ExpTopKCompactDesc.threads
        } else if v2 {
            kernel = compact ? qwen4IndexerTopKCompactKernel : qwen4IndexerTopKKernel
            threads = topKThreads
        } else {
            kernel = compact ? qwen4LegacyTopKCompactKernel : qwen4LegacyTopKKernel
            threads = topKThreads
        }
        let output = kernel(
            [scores],
            grid: (threads * rows, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, rows, topK]],
            outputDTypes: [.uint32])[0]
        if !isTopKProven {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(output)
            markTopKProven()
        }
        return output
    }

    private static func enabled(_ raw: String?) -> Bool {
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if value == "0" || value == "false" || value == "no" || value == "off" {
            return false
        }
        return true
    }

    private static var isScoreDisabled: Bool {
        scoreLock.lock()
        defer { scoreLock.unlock() }
        return scoreDisabled
    }

    private static var isScoreProven: Bool {
        scoreLock.lock()
        defer { scoreLock.unlock() }
        return scoreProven
    }

    private static func markScoreProven() {
        scoreLock.lock()
        scoreProven = true
        scoreLock.unlock()
    }

    private static var isTopKDisabled: Bool {
        topKLock.lock()
        defer { topKLock.unlock() }
        return topKDisabled
    }

    private static var isTopKProven: Bool {
        topKLock.lock()
        defer { topKLock.unlock() }
        return topKProven
    }

    private static func markTopKProven() {
        topKLock.lock()
        topKProven = true
        topKLock.unlock()
    }
}

/// MMA helpers shared with Steel s64 (load converts T → fp32 accumulate).
/// Also `Qwen4ExpDecodeSelector`'s kernels (the same helpers, the same bits).
let qwen4IndexerScoreHeader = ThreadgroupScratch.metalSource + """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        #define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
        #define STEEL_CONST static constant constexpr const

        template <typename Acc>
        struct QsaBaseMMAFrag {
            STEEL_CONST int kFragRows = 8;
            STEEL_CONST int kFragCols = 8;
            STEEL_CONST int kElemsPerFrag = 2;
            STEEL_CONST int kElemRows = 1;
            STEEL_CONST int kElemCols = 2;
            typedef metal::simdgroup_matrix<Acc, 8, 8> mat_type;
            typedef metal::vec<Acc, 2> frag_type;

            METAL_FUNC static short2 get_coord(ushort simd_lane_id) {
                const short qid = simd_lane_id / 4;
                const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
                const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
                return short2{fn, fm};
            }

            template <typename SrcPtrType>
            METAL_FUNC static void load(
                thread frag_type& dst, SrcPtrType src, int str_x, int str_y
            ) {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < kElemRows; i++) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < kElemCols; j++) {
                        dst[i * kElemCols + j] =
                            static_cast<Acc>(src[i * str_x + j * str_y]);
                    }
                }
            }

            METAL_FUNC static void mma(
                thread frag_type& D,
                thread frag_type& A,
                thread frag_type& B,
                thread frag_type& C
            ) {
                mat_type D_mat;
                mat_type A_mat;
                mat_type B_mat;
                mat_type C_mat;
                A_mat.thread_elements()[0] = A[0];
                A_mat.thread_elements()[1] = A[1];
                B_mat.thread_elements()[0] = B[0];
                B_mat.thread_elements()[1] = B[1];
                C_mat.thread_elements()[0] = C[0];
                C_mat.thread_elements()[1] = C[1];
                simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
                D[0] = D_mat.thread_elements()[0];
                D[1] = D_mat.thread_elements()[1];
            }
        };

        template <typename Acc, int kTileRows_, int kTileCols_>
        struct QsaMMATile {
            using Frag = QsaBaseMMAFrag<Acc>;
            using frag_type = typename Frag::frag_type;
            STEEL_CONST int kFragRows = 8;
            STEEL_CONST int kFragCols = 8;
            STEEL_CONST int kTileRows = kTileRows_;
            STEEL_CONST int kTileCols = kTileCols_;
            STEEL_CONST int kNumFrags = kTileRows_ * kTileCols_;
            STEEL_CONST int kElemsPerTile = kNumFrags * 2;
            frag_type val_frags[kNumFrags];

            METAL_FUNC void clear() thread {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < kNumFrags; ++i) {
                    val_frags[i] = frag_type(0);
                }
            }

            METAL_FUNC thread frag_type& frag_at(short i, short j) thread {
                return val_frags[i * kTileCols + j];
            }

            METAL_FUNC thread Acc* elems() thread {
                return reinterpret_cast<thread Acc*>(val_frags);
            }

            template <typename U, int w_x, int w_y, int str_x, int str_y>
            METAL_FUNC void load(const threadgroup U* src) thread {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < kTileRows; ++i) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < kTileCols; ++j) {
                        Frag::load(
                            frag_at(i, j),
                            &(src[(i * kFragRows) * w_x * str_x
                                + (j * kFragCols) * w_y * str_y]),
                            str_x,
                            str_y);
                    }
                }
            }
        };

        template <typename Acc, int M, int N, int K>
        METAL_FUNC void qsa_tile_matmad(
            thread QsaMMATile<Acc, M, N>& D,
            thread QsaMMATile<Acc, M, K>& A,
            thread QsaMMATile<Acc, K, N>& B,
            thread QsaMMATile<Acc, M, N>& C
        ) {
            STEEL_PRAGMA_UNROLL
            for (short m = 0; m < M; ++m) {
                STEEL_PRAGMA_UNROLL
                for (short n = 0; n < N; ++n) {
                    short n_serp = (m % 2) ? (N - 1 - n) : n;
                    STEEL_PRAGMA_UNROLL
                    for (short k = 0; k < K; ++k) {
                        QsaBaseMMAFrag<Acc>::mma(
                            D.frag_at(m, n_serp),
                            A.frag_at(m, k),
                            B.frag_at(k, n_serp),
                            C.frag_at(m, n_serp));
                    }
                }
            }
        }

        METAL_FUNC uint qwen4_ordered_key_32(float x) {
            uint bits = as_type<uint>(x);
            if ((bits & 0x7fffffffu) == 0u) {
                bits = 0u;
            }
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }
    """

let qwen4IndexerScoreSource = """
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 16;
            constexpr int LDA = 24;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int WM = 2;
            constexpr int WN = 2;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tile_n = threadgroup_position_in_grid.x;
            const uint tile_m = threadgroup_position_in_grid.y;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= 128) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            const int c_row = int(tile_m) * BM;
            const int c_col = int(tile_n) * BN;
            const int sg_m = int(sg / WN) * 32;
            const int sg_n = int(sg % WN) * 32;
            const bool interior = (c_row + BM <= M) && (c_col + BN <= N);
            const int mask_off = int(mask_q_offset[0]);
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(pooled_strides[2]);
            const ulong k_d = ulong(pooled_strides[3]);

            alignas(16) threadgroup T As[BM * LDA];
            alignas(16) threadgroup T Bs[BN * LDA];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, 4, 4> Acc;
            Acc.clear();
            const short2 coord = Frag::get_coord(ushort(lane));

            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < H; ++h) {
                QsaMMATile<float, 4, 4> Ctile;
                Ctile.clear();
                const device T* q_head = queries + ulong(h) * q_h;
                for (int d0 = 0; d0 < D; d0 += BK) {
                    if (interior && q_d == 1 && k_d == 1) {
                        const int r = int(tid) >> 1;
                        const int c = (int(tid) & 1) * 8;
                        const device T* q_src = q_head
                            + ulong(c_row + r) * q_m + ulong(d0 + c);
                        const device T* k_src = pooled
                            + ulong(c_col + r) * k_n + ulong(d0 + c);
                        *((threadgroup uint4*)(As + r * LDA + c)) =
                            *((const device uint4*)q_src);
                        *((threadgroup uint4*)(Bs + r * LDA + c)) =
                            *((const device uint4*)k_src);
                    } else {
                        for (int i = int(tid); i < BM * BK; i += 128) {
                            const int r = i / BK;
                            const int c = i - r * BK;
                            const int gr = c_row + r;
                            const int gc = d0 + c;
                            const int gn = c_col + r;
                            As[r * LDA + c] = (gr < M && gc < D)
                                ? q_head[ulong(gr) * q_m + ulong(gc) * q_d]
                                : T(0);
                            Bs[r * LDA + c] = (gn < N && gc < D)
                                ? pooled[ulong(gn) * k_n + ulong(gc) * k_d]
                                : T(0);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    STEEL_PRAGMA_UNROLL
                    for (int kk = 0; kk < BK; kk += 8) {
                        QsaMMATile<float, 4, 1> Atile;
                        QsaMMATile<float, 1, 4> Btile;
                        Atile.template load<T, 1, 1, LDA, 1>(
                            &As[(sg_m + coord.y) * LDA + kk + coord.x]);
                        Btile.template load<T, 1, 1, 1, LDA>(
                            &Bs[(sg_n + coord.x) * LDA + kk + coord.y]);
                        qsa_tile_matmad<float, 4, 4, 1>(Ctile, Atile, Btile, Ctile);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 32; ++t) {
                    Acc.elems()[t] += metal::max(Ctile.elems()[t], 0.0f);
                }
            }

            const short sm = coord.y;
            const short sn = coord.x;
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int row = c_row + sg_m + i * 8 + sm;
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const thread auto& frag = Acc.frag_at(i, j);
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
            }
            threadgroup_zero_arrays(tid, 128, As, Bs);
        """

private let qwen4IndexerScoreKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: qwen4IndexerScoreSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// `qwen4IndexerScoreKernel` with the pooled-key tile staged once for all
/// four heads and the query tile 64 dimensions deep (`stagedScoresEnabled`).
let qwen4IndexerScoreStagedSource = """
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int H = 4;
            constexpr int D = 128;
            constexpr int AK = 64;
            constexpr int LDA = AK + 8;
            constexpr int LDB = D + 8;
            constexpr int WN = 2;
            constexpr float kInvSqrtD = 0.08838834764831845f;
            const float kSentinel = as_type<float>(uint(0xFF7FFFFF));

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tile_n = threadgroup_position_in_grid.x;
            const uint tile_m = threadgroup_position_in_grid.y;
            const int M = int(queries_shape[2]);
            const int N = int(pooled_shape[2]);
            const int tiles_n = (N + BN - 1) / BN;
            if (int(tile_n) >= tiles_n || int(tid) >= 128) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            const int c_row = int(tile_m) * BM;
            const int c_col = int(tile_n) * BN;
            const int sg_m = int(sg / WN) * 32;
            const int sg_n = int(sg % WN) * 32;
            const bool rows_full = c_row + BM <= M;
            const bool cols_full = c_col + BN <= N;
            const int mask_off = int(mask_q_offset[0]);
            const ulong q_h = ulong(queries_strides[1]);
            const ulong q_m = ulong(queries_strides[2]);
            const ulong q_d = ulong(queries_strides[3]);
            const ulong k_n = ulong(pooled_strides[2]);
            const ulong k_d = ulong(pooled_strides[3]);

            alignas(16) threadgroup T As[BM * LDA];
            alignas(16) threadgroup T Bs[BN * LDB];

            // The pooled-key tile, all 128 dimensions, once for the four heads.
            if (cols_full && k_d == 1) {
                for (int p = int(tid); p < BN * (D / 8); p += 128) {
                    const int r = p / (D / 8);
                    const int c = (p - r * (D / 8)) * 8;
                    *((threadgroup uint4*)(Bs + r * LDB + c)) =
                        *((const device uint4*)(pooled + ulong(c_col + r) * k_n + ulong(c)));
                }
            } else {
                for (int p = int(tid); p < BN * D; p += 128) {
                    const int r = p / D;
                    const int c = p - r * D;
                    const int gn = c_col + r;
                    Bs[r * LDB + c] = gn < N ? pooled[ulong(gn) * k_n + ulong(c) * k_d] : T(0);
                }
            }

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, 4, 4> Acc;
            Acc.clear();
            const short2 coord = Frag::get_coord(ushort(lane));

            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < H; ++h) {
                QsaMMATile<float, 4, 4> Ctile;
                Ctile.clear();
                const device T* q_head = queries + ulong(h) * q_h;
                for (int d0 = 0; d0 < D; d0 += AK) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (rows_full && q_d == 1) {
                        for (int p = int(tid); p < BM * (AK / 8); p += 128) {
                            const int r = p / (AK / 8);
                            const int c = (p - r * (AK / 8)) * 8;
                            *((threadgroup uint4*)(As + r * LDA + c)) =
                                *((const device uint4*)(q_head + ulong(c_row + r) * q_m
                                    + ulong(d0 + c)));
                        }
                    } else {
                        for (int p = int(tid); p < BM * AK; p += 128) {
                            const int r = p / AK;
                            const int c = p - r * AK;
                            const int gr = c_row + r;
                            As[r * LDA + c] = gr < M
                                ? q_head[ulong(gr) * q_m + ulong(d0 + c) * q_d] : T(0);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    STEEL_PRAGMA_UNROLL
                    for (int kk = 0; kk < AK; kk += 8) {
                        QsaMMATile<float, 4, 1> Atile;
                        QsaMMATile<float, 1, 4> Btile;
                        Atile.template load<T, 1, 1, LDA, 1>(
                            &As[(sg_m + coord.y) * LDA + kk + coord.x]);
                        Btile.template load<T, 1, 1, 1, LDB>(
                            &Bs[(sg_n + coord.x) * LDB + d0 + kk + coord.y]);
                        qsa_tile_matmad<float, 4, 4, 1>(Ctile, Atile, Btile, Ctile);
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 32; ++t) {
                    Acc.elems()[t] += metal::max(Ctile.elems()[t], 0.0f);
                }
            }

            const short sm = coord.y;
            const short sn = coord.x;
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int row = c_row + sg_m + i * 8 + sm;
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const thread auto& frag = Acc.frag_at(i, j);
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
            }
            threadgroup_clear(tid, 128, As, Bs);
        """

private let qwen4IndexerScoreStagedKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_indexer_score_staged",
    inputNames: ["queries", "pooled", "mask_q_offset"],
    outputNames: ["scores"],
    source: qwen4IndexerScoreStagedSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// Coalesced stride-1 3-pass 11-bit radix top-512 source, shared by
/// `qwen4IndexerTopKCompactKernel` (ascending block IDs) and the opt-in
/// legacy-order `Qwen4ExpTopKCompactDesc.kernel` (descending block IDs).
enum Qwen4ExpIndexerTopKSources {
    static let compactV2 = """
            constexpr int TOPK = 512;
            constexpr int THREADS = 256;
            constexpr uint kSimdgroups = THREADS / 32;
            constexpr int BINS = 2048;
            constexpr int LOW_BINS = 1024;
            constexpr int CAP = 768;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(scores_shape[1]);
            const uint K = uint(scores_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            // 8 KB hist + 2 KB sel_idx + 4.5 KB candidate cache = ~14.6 KB (< 16 KB: 2 TGs/core).
            alignas(16) threadgroup atomic_uint hist[BINS];
            alignas(16) threadgroup uint sel_idx[TOPK];
            alignas(16) threadgroup uint cand_idx[CAP];
            alignas(16) threadgroup ushort cand_low[CAP];
            alignas(16) threadgroup uint state[4];
            alignas(16) threadgroup uint partial_a[kSimdgroups];
            alignas(16) threadgroup uint partial_b[kSimdgroups];
            threadgroup atomic_uint out_count;
            threadgroup atomic_uint cand_count;

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const device float* row_scores =
                scores + size_t(row) * size_t(scores_strides[1]);

            // Pass 1: top 11 bits (shift = 21, 2048 bins), stride-1 coalesced.
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, BINS, 0u, tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: middle 11 bits (shift = 10, 2048 bins), stride-1 coalesced.
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, BINS, above1, tid, lane, simd, partial_a, partial_b, state);
            const uint prefix22 = (d1 << 11) | state[0];
            const uint above2 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 3: low 10 bits (shift = 0, 1024 bins), stride-1 coalesced.
            // Keys with (key >> 10) > prefix22 are guaranteed winners (< 512 total)
            // and written into sel_idx immediately; keys matching prefix22 are
            // cached in cand_low/cand_idx so the common path needs no 4th read.
            for (int b = int(tid); b < LOW_BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            if (tid == 0u) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const uint top = key >> 10;
                if (top > prefix22) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    if (slot < uint(TOPK)) {
                        sel_idx[slot] = index;
                    }
                } else if (top == prefix22) {
                    const uint lo = key & 0x3FFu;
                    atomic_fetch_add_explicit(&hist[lo], 1, memory_order_relaxed);
                    const uint cslot = atomic_fetch_add_explicit(&cand_count, 1, memory_order_relaxed);
                    if (cslot < uint(CAP)) {
                        cand_low[cslot] = ushort(lo);
                        cand_idx[cslot] = index;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, LOW_BINS, above2, tid, lane, simd, partial_a, partial_b, state);
            const uint low = state[0];
            const uint greater_total = state[1];
            const uint eq_total = state[2];
            const uint threshold = (prefix22 << 10) | low;
            const uint tie_budget = uint(TOPK) - greater_total;
            const uint candidates = atomic_load_explicit(&cand_count, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (candidates <= uint(CAP) && eq_total <= tie_budget) {
                // Fast path: no tie split and every prefix22 candidate is in TG mem.
                for (uint c = tid; c < candidates; c += uint(THREADS)) {
                    if (uint(cand_low[c]) >= low) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = cand_idx[c];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Tie split at cutoff or candidate overflow: exact coalesced gather.
                if (tid == 0u) {
                    atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (eq_total <= tie_budget) {
                    for (uint index = tid; index < K; index += uint(THREADS)) {
                        if (qwen4_ordered_key_32(row_scores[index]) >= threshold) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = index;
                        }
                    }
                } else {
                    // Exact (key desc, index desc) tie-breaking via reverse-chunk coalesced walk.
                    uint tie_remaining = tie_budget;
                    const int num_chunks = int((K + uint(THREADS) - 1u) / uint(THREADS));
                    for (int c = num_chunks - 1; c >= 0; --c) {
                        const uint index = uint(c) * uint(THREADS) + tid;
                        const bool valid = index < K;
                        const uint key = valid ? qwen4_ordered_key_32(row_scores[index]) : 0u;
                        if (valid && key > threshold) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = index;
                        }
                        if (tie_remaining > 0u) {
                            const bool is_eq = valid && (key == threshold);
                            const uint pre_inc = qsa_inclusive_scan_256(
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
            }

            // In-TG bitonic sort of the 512 selected block IDs ascending (256 threads).
            for (uint k = 2u; k <= uint(TOPK); k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    const uint i = ((tid & ~(j - 1u)) << 1) | (tid & (j - 1u));
                    const uint ixj = i | j;
                    const bool asc = (i & k) == 0u;
                    const uint a = sel_idx[i];
                    const uint b = sel_idx[ixj];
                    if ((a > b) == asc) {
                        sel_idx[i] = b;
                        sel_idx[ixj] = a;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            device uint* row_out = indices + size_t(row) * size_t(TOPK);
            row_out[tid] = sel_idx[tid];
            row_out[tid + uint(THREADS)] = sel_idx[tid + uint(THREADS)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            threadgroup_zero_arrays(tid, THREADS, hist, sel_idx, cand_idx, cand_low, state, partial_a, partial_b);
        """

    static let compactV2Header = qwen4IndexerScoreHeader + qwen4TopKCompactHeader
}

/// `qwen4IndexerTopKKernel` with coalesced stride-1 3-pass 11-bit radix
/// (`shift = 21, 10, 0`) and in-threadgroup ascending bitonic sort
/// (`compactTopKEnabled`): the exact same threshold, `(key desc, index desc)`
/// tie rule, selected set, and ascending uint32 output order.
private let qwen4IndexerTopKCompactKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_indices_compact_v2",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: Qwen4ExpIndexerTopKSources.compactV2,
    header: Qwen4ExpIndexerTopKSources.compactV2Header,
    ensureRowContiguous: true
)

/// Threadgroup scans of the compact top-512 kernel (256 threads).
private let qwen4TopKCompactHeader = """

        // Exclusive prefix of `value` over the 256 threads in tid order.
        inline uint qsa_exclusive_scan(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b) {
            constexpr uint kSimdgroups = 8;
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const uint group = lane < kSimdgroups ? partial_a[lane] : 0u;
                const uint group_pre = metal::simd_prefix_exclusive_sum(group);
                if (lane < kSimdgroups) {
                    partial_b[lane] = group_pre;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Inclusive prefix of `value` over the 256 threads, also writing the grand total.
        inline uint qsa_inclusive_scan_256(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b,
            threadgroup uint& total_out) {
            constexpr uint kSimdgroups = 8;
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint group = lane < kSimdgroups ? partial_a[lane] : 0u;
                const uint group_pre = metal::simd_prefix_exclusive_sum(group);
                if (lane < kSimdgroups) {
                    partial_b[lane] = group_pre;
                }
                if (lane == kSimdgroups - 1u) {
                    total_out = group_pre + group;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + value + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // The bin (of `bins`, highest first) holding the 512th largest key, given
        // `above` keys in higher buckets: state[0] = bin, state[1] = keys above it,
        // state[2] = count in that bin.
        inline void qsa_find_bin(
            threadgroup atomic_uint* hist, int bins, uint above,
            uint tid, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b, threadgroup uint* state) {
            constexpr uint kTopK = 512;
            const int per = bins / 256;
            const int hi = bins - 1 - int(tid) * per;
            uint mine = 0;
            for (int b = hi; b > hi - per; --b) {
                mine += atomic_load_explicit(&hist[b], memory_order_relaxed);
            }
            const uint before = qsa_exclusive_scan(mine, lane, simd, partial_a, partial_b) + above;
            if (before < kTopK && before + mine >= kTopK) {
                uint greater = before;
                for (int b = hi; b > hi - per; --b) {
                    const uint bucket = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (greater + bucket >= kTopK) {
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
    """

let qwen4IndexerTopKSource = """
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

            const uint logical_tid = THREADS - 1 - tid;
            const uint segment = (K + THREADS - 1) / THREADS;
            const uint start = logical_tid * segment;
            const uint stop = metal::min(start + segment, K);
            const uint count = start < K ? stop - start : 0u;
            const device float* row_scores =
                scores + size_t(row) * size_t(scores_strides[1]);

            for (int shift = 24; shift >= 0; shift -= 8) {
                if (tid < 256) {
                    atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint prefix = state[0];
                for (uint step = 0; step < count; ++step) {
                    const uint index = stop - 1 - step;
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

                if (tid == 0) {
                    uint greater = state[1];
                    uint selected_byte = 0;
                    for (int byte = 255; byte >= 0; --byte) {
                        const uint bucket = atomic_load_explicit(
                            &hist[byte], memory_order_relaxed);
                        if (greater + bucket >= uint(TOPK)) {
                            selected_byte = uint(byte);
                            break;
                        }
                        greater += bucket;
                    }
                    state[0] |= selected_byte << uint(shift);
                    state[1] = greater;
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

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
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

            uint output_pos = partial_a[simd] + pre_selected;
            uint ties_seen = pre_ties;
            device uint* row_out = indices + size_t(row) * size_t(TOPK);
            for (uint step = 0; step < count; ++step) {
                const uint index = stop - 1 - step;
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                bool selected = key > threshold;
                if (key == threshold) {
                    selected = ties_seen < tie_budget;
                    ties_seen++;
                }
                if (selected) {
                    // Positions run in strictly descending block order; slot
                    // TOPK - 1 - output_pos emits ascending block IDs directly.
                    row_out[uint(TOPK) - 1u - output_pos] = index;
                    output_pos++;
                }
            }
            threadgroup_clear(tid, THREADS, hist, state, partial_a, partial_b);
        """

private let qwen4IndexerTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_indices_v2",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: qwen4IndexerTopKSource,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)

/// Default-OFF lab arm: compact 3-pass prefill Top-512 with 512 or 1,024
/// threads per row (`DARKBLOOM_QWEN4_QSA_TOPK_WIDE=512|1024`). The same
/// 11/11/10-bit threshold, highest-index tie rule, selected set and ascending
/// output order as the 256-thread compact kernel; only thread count and
/// per-row occupancy change. Enabled only for rows >= 32 so decode/verify
/// rows keep the parent kernel. Unset or any other value keeps the parent.
enum Qwen4ExpPrefillTopKWide {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_TOPK_WIDE"
    static let minimumRows = 32

    static func requestedThreads(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard let raw = environment[environmentKey]?.trimmingCharacters(
            in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return nil }
        switch raw {
        case "512", "1", "true", "yes", "on": return 512
        case "1024": return 1024
        default: return nil
        }
    }

    static func topKIndices(
        _ scores: MLXArray, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        guard Qwen4ExpNativeIndexer.compactTopKEnabled(environment: environment),
            let threads = requestedThreads(environment: environment),
            scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32
        else { return nil }
        let rows = scores.dim(1)
        let blocks = scores.dim(2)
        guard rows >= minimumRows, blocks >= 512 else { return nil }
        let kernel = threads == 512 ? kernel512 : kernel1024
        return kernel(
            [scores],
            grid: (threads * rows, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, rows, 512]],
            outputDTypes: [.uint32])[0]
    }

    private static let kernel512 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_compact_wide512",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source(threads: 512),
        header: qwen4IndexerScoreHeader + header(threads: 512),
        ensureRowContiguous: true)

    private static let kernel1024 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_compact_wide1024",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source(threads: 1024),
        header: qwen4IndexerScoreHeader + header(threads: 1024),
        ensureRowContiguous: true)

    private static func source(threads: Int) -> String {
        """
            constexpr int TOPK = 512;
            constexpr int THREADS = \(threads);
            constexpr uint kSimdgroups = THREADS / 32;
            constexpr int BINS = 2048;
            constexpr int LOW_BINS = 1024;
            constexpr int CAP = 768;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(scores_shape[1]);
            const uint K = uint(scores_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }

            // Same ~15 KB TG memory as the 256-thread compact kernel; 512-thread
            // variant allows two TGs/core (1024 threads) where the parent fits one.
            alignas(16) threadgroup atomic_uint hist[BINS];
            alignas(16) threadgroup uint sel_idx[TOPK];
            alignas(16) threadgroup uint cand_idx[CAP];
            alignas(16) threadgroup ushort cand_low[CAP];
            alignas(16) threadgroup uint state[4];
            alignas(16) threadgroup uint partial_a[kSimdgroups];
            alignas(16) threadgroup uint partial_b[kSimdgroups];
            alignas(16) threadgroup atomic_uint out_count;
            alignas(16) threadgroup atomic_uint cand_count;

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const device float* row_scores =
                scores + size_t(row) * size_t(scores_strides[1]);

            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_wide_find_bin(hist, BINS, 0u, tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                if ((key >> 21) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_wide_find_bin(hist, BINS, above1, tid, lane, simd, partial_a, partial_b, state);
            const uint prefix22 = (d1 << 11) | state[0];
            const uint above2 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int b = int(tid); b < LOW_BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            if (tid == 0u) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const uint top = key >> 10;
                if (top > prefix22) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    if (slot < uint(TOPK)) {
                        sel_idx[slot] = index;
                    }
                } else if (top == prefix22) {
                    const uint lo = key & 0x3FFu;
                    atomic_fetch_add_explicit(&hist[lo], 1, memory_order_relaxed);
                    const uint cslot = atomic_fetch_add_explicit(&cand_count, 1, memory_order_relaxed);
                    if (cslot < uint(CAP)) {
                        cand_low[cslot] = ushort(lo);
                        cand_idx[cslot] = index;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_wide_find_bin(hist, LOW_BINS, above2, tid, lane, simd, partial_a, partial_b, state);
            const uint low = state[0];
            const uint greater_total = state[1];
            const uint eq_total = state[2];
            const uint threshold = (prefix22 << 10) | low;
            const uint tie_budget = uint(TOPK) - greater_total;
            const uint candidates = atomic_load_explicit(&cand_count, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (candidates <= uint(CAP) && eq_total <= tie_budget) {
                for (uint c = tid; c < candidates; c += uint(THREADS)) {
                    if (uint(cand_low[c]) >= low) {
                        const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                        sel_idx[slot] = cand_idx[c];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (tid == 0u) {
                    atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (eq_total <= tie_budget) {
                    for (uint index = tid; index < K; index += uint(THREADS)) {
                        if (qwen4_ordered_key_32(row_scores[index]) >= threshold) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = index;
                        }
                    }
                } else {
                    uint tie_remaining = tie_budget;
                    const int num_chunks = int((K + uint(THREADS) - 1u) / uint(THREADS));
                    for (int c = num_chunks - 1; c >= 0; --c) {
                        const uint index = uint(c) * uint(THREADS) + tid;
                        const bool valid = index < K;
                        const uint key = valid ? qwen4_ordered_key_32(row_scores[index]) : 0u;
                        if (valid && key > threshold) {
                            const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            sel_idx[slot] = index;
                        }
                        if (tie_remaining > 0u) {
                            const bool is_eq = valid && (key == threshold);
                            const uint pre_inc = qsa_wide_inclusive_scan(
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
            }

            for (uint k = 2u; k <= uint(TOPK); k <<= 1) {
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

            if (tid < uint(TOPK)) {
                device uint* row_out = indices + size_t(row) * size_t(TOPK);
                row_out[tid] = sel_idx[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            threadgroup_zero_arrays(tid, THREADS, hist, sel_idx, cand_idx, cand_low, state, partial_a, partial_b);
        """
    }

    private static func header(threads: Int) -> String {
        let simdgroups = threads / 32
        return """

        inline uint qsa_wide_exclusive_scan(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b) {
            constexpr uint kSimdgroups = \(simdgroups);
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint group = lane < kSimdgroups ? partial_a[lane] : 0u;
                const uint group_pre = metal::simd_prefix_exclusive_sum(group);
                if (lane < kSimdgroups) {
                    partial_b[lane] = group_pre;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        inline uint qsa_wide_inclusive_scan(
            uint value, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b,
            threadgroup uint& total_out) {
            constexpr uint kSimdgroups = \(simdgroups);
            uint pre = metal::simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                partial_a[simd] = pre + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint group = lane < kSimdgroups ? partial_a[lane] : 0u;
                const uint group_pre = metal::simd_prefix_exclusive_sum(group);
                if (lane < kSimdgroups) {
                    partial_b[lane] = group_pre;
                }
                if (lane == kSimdgroups - 1u) {
                    total_out = group_pre + group;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = pre + value + partial_b[simd];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        inline void qsa_wide_find_bin(
            threadgroup atomic_uint* hist, int bins, uint above,
            uint tid, uint lane, uint simd,
            threadgroup uint* partial_a, threadgroup uint* partial_b, threadgroup uint* state) {
            constexpr uint kTopK = 512;
            constexpr int kThreads = \(threads);
            const int per = bins / kThreads;
            const int hi = bins - 1 - int(tid) * per;
            uint mine = 0u;
            for (int i = 0; i < per; ++i) {
                mine += atomic_load_explicit(&hist[hi - i], memory_order_relaxed);
            }
            const uint before = qsa_wide_exclusive_scan(mine, lane, simd, partial_a, partial_b) + above;
            if (before < kTopK && before + mine >= kTopK) {
                uint greater = before;
                for (int i = 0; i < per; ++i) {
                    const int b = hi - i;
                    const uint bucket = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (greater + bucket >= kTopK) {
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
        """
    }
}
