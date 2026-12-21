// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 A3B (GQA 8) sparse-attention prefill tiles with the selected values
// staged key-major into threadgroup memory in 32-dimension chunks before the
// P . V loop (`Qwen4ExpQSASparseSplit` default V reads). Default off:
// `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE` = an on word. On the aligned fast
// path the staged words are 16-byte loads; the strided/slow path uses packed
// 2-byte-aligned raw loads. Every value fragment is the same element converted
// to float and multiplied in the same key order; the per-tile softmax and
// output are the same computation (GPU parity tests included). With the switch
// off `attend` returns nil before any check or kernel lookup and the parent
// split kernel runs unchanged.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpQSASparseSplitVStage {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_VSTAGE"
    /// One of the eight-word (16-byte) vectors of a staged value chunk.
    static let valueChunkDimensions = 32

    static func enabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static var isEnabled: Bool {
        enabled(environment: Qwen4ExpEnvironment.snapshot)
    }

    /// Inputs as `Qwen4ExpQSASparseSplit.attend` takes them. nil where off or
    /// where the geometry is outside the GQA 8 D=256 prefill contract.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, blocks: MLXArray, offset: MLXArray
    ) -> MLXArray? {
        guard isEnabled, !Qwen4ExpQSASparseSplit.w4OptIn, Qwen4ExpQSASparseSplit.isEnabled else { return nil }
        guard queries.ndim == 4, queries.dim(0) == 1, queries.dim(1) == 16,
            queries.dim(2) > Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens,
            keys.ndim == 4, values.ndim == 4, keys.dim(0) == 1, values.dim(0) == 1,
            keys.dim(1) == 2, values.dim(1) == 2, keys.dim(2) > 0,
            keys.shape == values.shape,
            queries.dim(3) == 256, keys.dim(3) == 256, values.dim(3) == 256,
            queries.dtype == keys.dtype, keys.dtype == values.dtype,
            [.bfloat16, .float16].contains(queries.dtype),
            blocks.ndim == 4, blocks.dim(0) == 1, blocks.dim(1) == 1,
            blocks.dim(2) == queries.dim(2), blocks.dim(3) == 512,
            blocks.dtype == .int32 || blocks.dtype == .uint32,
            offset.ndim == 1, offset.dim(0) == 1, offset.dtype == .int32
        else { return nil }
        let q = queries
        let qL = q.dim(2)
        let mode = Qwen4ExpQSASparseSplit.keyMode
        Qwen4ExpQSASparseSplitVStageInvocation.record(keyMode: mode)
        return kernels[mode](
            [q, keys, values, blocks, offset],
            template: [("T", q.dtype), ("BK", 64)],
            grid: (qL * 32, 2 * 2, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[1, q.dim(1), qL, 256]],
            outputDTypes: [q.dtype])[0]
    }

    private static let kernels = [0, 1].map { mode in
        MLXFast.metalKernel(
            name: "darkbloom_qwen4_qsa_sparse_split_gqa8_vstage_k\(mode)",
            inputNames: ["queries", "keys", "values", "selected", "q_offset"],
            outputNames: ["output"],
            source: source(keyMode: mode),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: false)
    }

    static func source(keyMode: Int) -> String {
        prelude(keyMode: keyMode)
            + "    if (q_pairs && v_pairs && k_words && v_words) {\n"
            + tileLoop(keyMode: keyMode, fast: true)
            + "    } else {\n"
            + tileLoop(keyMode: keyMode, fast: false)
            + "    }\n"
            + epilogue
    }

    private static func prelude(keyMode: Int) -> String {
        """
            constexpr int KMODE = \(keyMode);
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(keys_shape[2]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= 1u) {
                return;
            }
            constexpr int GQA = 8;
            constexpr int D = 256;
            constexpr short kFragSize = 8;
            constexpr int TK = BK / kFragSize;         // 8 key fragments a tile
            constexpr int TKH = TK / 2;                // 4 a simdgroup
            constexpr int DSTEPS = D / kFragSize;      // 32 dimension steps
            constexpr int OFR = D / 2 / kFragSize;     // 16 output fragments a simdgroup
            constexpr short LDS = BK + 4;
            constexpr short KC = 64;                   // staged K chunk (dimensions)
            constexpr short LDKS = KC + 16 / sizeof(T);
            constexpr int VC = \(valueChunkDimensions); // staged V chunk (dimensions)
            constexpr short LDVS = VC + 16 / sizeof(T);
            constexpr int IDS = VC / 8;                 // 4 output fragments a chunk
            constexpr int VWORDS = VC / 8;              // 4 uint4 words a key row

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int g = int(simd_group_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            alignas(16) threadgroup float Ss[GQA * LDS];
            alignas(16) threadgroup int selected_pos[BK];
            alignas(16) threadgroup T Ks[KMODE == 1 ? 8 : 2 * (BK / 2) * LDKS];
            alignas(16) threadgroup T Vs[2 * BK * LDVS];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, 1, 1> Qtile;
            QsaMMATile<float, 1, TKH> Khalf;
            QsaMMATile<float, 1, TKH> Shalf;
            QsaMMATile<float, 1, TK> Stile;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, 1, OFR> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            // Row sm of the group, dimensions sn, sn + 1 (+ 8 a step).
            const int64_t qs3 = queries_strides[3];
            const int64_t ks3 = keys_strides[3];
            const int64_t vs3 = values_strides[3];
            const device T* q_row = queries
                + int64_t(query_head_base + sm) * queries_strides[1]
                + int64_t(q_pos) * queries_strides[2] + int64_t(sn) * qs3;
            const device T* k_base = keys + int64_t(kv_head) * keys_strides[1];
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const int64_t k_row = keys_strides[2];
            const int64_t v_row = values_strides[2];
            const bool q_pairs = qs3 == 1 && (reinterpret_cast<ulong>(q_row) & 3ul) == 0;
            const bool v_pairs = vs3 == 1 && (reinterpret_cast<ulong>(v_base) & 3ul) == 0
                && (v_row & 1) == 0;
            const bool k_words = ks3 == 1 && (reinterpret_cast<ulong>(k_base) & 15ul) == 0
                && (k_row & 7) == 0;
            const bool v_words = vs3 == 1 && (reinterpret_cast<ulong>(v_base) & 15ul) == 0
                && (v_row & 7) == 0;
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);

            const int q_abs = int(q_offset[0]) + q_pos;
            constexpr int kCompressRatio = 4;
            constexpr int kTopk = 512;
            const int selected_tokens = kTopk * kCompressRatio + 3;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int n_tiles = (selected_tokens + BK - 1) / BK;

        """
    }

    private static func loadQ(_ d: String, fast: Bool) -> String {
        fast
            ? """
                {
                    const vec<T, 2> q2 = *(const device vec<T, 2>*)(q_row + (\(d)));
                    Qtile.frag_at(0, 0)[0] = static_cast<float>(q2[0]);
                    Qtile.frag_at(0, 0)[1] = static_cast<float>(q2[1]);
                }
            """
            : """
                Qtile.frag_at(0, 0)[0] = static_cast<float>(q_row[(\(d)) * qs3]);
                Qtile.frag_at(0, 0)[1] = static_cast<float>(q_row[((\(d)) + 1) * qs3]);
            """
    }

    private static func keyWord(_ p: String, _ d: String, fast: Bool) -> String {
        fast
            ? "*((const device uint4*)(k_base + int64_t(\(p)) * k_row + (\(d))))"
            : "qsa_load_raw_kv_bits(k_base, int64_t(\(p)) * k_row + int64_t(\(d)) * ks3, ks3)"
    }

    private static func valueWord(_ p: String, _ d: String, fast: Bool) -> String {
        fast
            ? "*((const device uint4*)(v_base + int64_t(\(p)) * v_row + (\(d))))"
            : "qsa_load_raw_kv_bits(v_base, int64_t(\(p)) * v_row + int64_t(\(d)) * vs3, vs3)"
    }

    private static func tileLoop(keyMode: Int, fast: Bool) -> String {
        let scores =
            keyMode == 1
            ? """
                    // Lane (sm, sn): K^T elements (dimension sm, keys sn, sn + 1).
                    int kp[TKH][2];
                    for (short j = 0; j < TKH; ++j) {
                        for (short e = 0; e < 2; ++e) {
                            kp[j][e] = selected_pos[32 * g + 8 * j + sn + e];
                        }
                    }
                    for (short dd = 0; dd < DSTEPS; ++dd) {
            \(loadQ("dd * 8", fast: fast))
                        for (short j = 0; j < TKH; ++j) {
                            for (short e = 0; e < 2; ++e) {
                                const int p = kp[j][e];
                                Khalf.frag_at(0, j)[e] = p >= 0
                                    ? static_cast<float>(k_base[int64_t(p) * k_row
                                        + int64_t(dd * 8 + sm) * \(fast ? "1" : "ks3")])
                                    : 0.0f;
                            }
                        }
                        qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                    }
            """
            : """
                    // This simdgroup's 32 keys staged key-major 64 dimensions at a
                    // time; the next chunk's words (8 a lane) load into registers
                    // while this chunk multiplies.
                    threadgroup T* Kmine = Ks + g * (BK / 2) * LDKS;
                    uint4 kreg[8];
                    int kpos[8];
                    for (short i = 0; i < 8; ++i) {
                        kpos[i] = selected_pos[32 * g + (int(simd_lane_id) + 32 * i) / (KC / 8)];
                    }
                    for (short i = 0; i < 8; ++i) {
                        const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                        kreg[i] = kpos[i] >= 0
                            ? \(keyWord("kpos[i]", "d8 * 8", fast: fast))
                            : uint4(0);
                    }
                    for (short dchunk = 0; dchunk < D / KC; ++dchunk) {
                        for (short i = 0; i < 8; ++i) {
                            const int elem = int(simd_lane_id) + 32 * i;
                            *((threadgroup uint4*)(Kmine + (elem / (KC / 8)) * LDKS)
                                + elem % (KC / 8)) = kreg[i];
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (dchunk + 1 < D / KC) {
                            for (short i = 0; i < 8; ++i) {
                                const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                                kreg[i] = kpos[i] >= 0
                                    ? \(keyWord("kpos[i]", "(dchunk + 1) * KC + d8 * 8", fast: fast))
                                    : uint4(0);
                            }
                        }
                        for (short dd = 0; dd < KC / kFragSize; ++dd) {
                            const short d = dchunk * KC + dd * kFragSize;
            \(loadQ("d", fast: fast))
                            Khalf.template load<T, 1, 1, 1, LDKS>(
                                &Kmine[sn * LDKS + sm + dd * kFragSize]);
                            qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
            """
        let values =
            """
                    // Values for this simdgroup's 128 output dimensions are staged key-
                    // major 32 dimensions at a time (4 uint4 words a lane), then read as
                    // fragments for the unchanged key-order P . V recurrence.
                    threadgroup T* Vmine = Vs + g * (BK * LDVS);
                    for (short idc = 0; idc < OFR / IDS; ++idc) {
                        for (short i = 0; i < 8; ++i) {
                            const int elem = int(simd_lane_id) + 32 * i;
                            const int k = elem / VWORDS;
                            const int d8 = elem - k * VWORDS;
                            const int p = selected_pos[k];
                            const uint4 word = p >= 0
                                ? \(valueWord("p", "128 * g + idc * VC + d8 * 8", fast: fast))
                                : uint4(0);
                            *((threadgroup uint4*)(Vmine + k * LDVS) + d8) = word;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (short id = 0; id < IDS; ++id) {
                            for (short ik = 0; ik < TK; ++ik) {
                                const threadgroup T* vsrc =
                                    Vmine + (int(ik) * 8 + int(sm)) * LDVS
                                        + int(id) * 8 + int(sn);
                                Vtile.frag_at(0, 0)[0] = static_cast<float>(vsrc[0]);
                                Vtile.frag_at(0, 0)[1] = static_cast<float>(vsrc[1]);
                                Frag::mma(
                                    Otile.frag_at(0, idc * IDS + id),
                                    Stile.frag_at(0, ik),
                                    Vtile.frag_at(0, 0),
                                    Otile.frag_at(0, idc * IDS + id));
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
            """
        return """
                for (int ktile = 0; ktile < n_tiles; ++ktile) {
                    const int topk_off = ktile * BK;
                    for (int k = lane; k < BK; k += 64) {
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

                    // Scores of this simdgroup's 32 keys.
                    Shalf.clear();
                    {
            \(scores)
                    }
                    for (short j = 0; j < TKH; ++j) {
                        Ss[sm * LDS + 32 * g + 8 * j + sn] = Shalf.frag_at(0, j)[0];
                        Ss[sm * LDS + 32 * g + 8 * j + sn + 1] = Shalf.frag_at(0, j)[1];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (short j = 0; j < TK; ++j) {
                        Stile.frag_at(0, j)[0] = Ss[sm * LDS + 8 * j + sn];
                        Stile.frag_at(0, j)[1] = Ss[sm * LDS + 8 * j + sn + 1];
                    }

                    // The Steel online softmax on the whole tile.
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
                                if (selected_pos[col_pos + e] < 0) {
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

            \(values)
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

            """
    }

    private static let epilogue = """
            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(128 * g)
                + size_t(sn);
            Otile.template store_safe<T, 1, 1>(out, o_ld, short2(128 - sn, GQA - sm));
        \(KernelScratch.clear("Ss selected_pos Ks Vs", barrier: false))
        """
}

/// Dispatch counts of `Qwen4ExpQSASparseSplitVStage` by K strategy (tests).
enum Qwen4ExpQSASparseSplitVStageInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = [0, 0]

    static func record(keyMode: Int) { lock.withLock { counts[keyMode] += 1 } }
    static func reset() { lock.withLock { counts = [0, 0] } }
    static func snapshot() -> (staged: Int, direct: Int) {
        lock.withLock { (counts[0], counts[1]) }
    }
}
