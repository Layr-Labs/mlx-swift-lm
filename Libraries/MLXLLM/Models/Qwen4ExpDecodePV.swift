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

    /// `DARKBLOOM_QWEN4_METAL_KERNEL_CACHE`: use the shared Metal kernel and
    /// launch cache. Default off; only `qwen4_moe` pipelines reach these
    /// kernels. Read once.
    static let metalKernelCacheEnabled: Bool =
        Qwen4MetalKernelCache.requestedOnQualifiedGPUInProcess

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var scoreKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func scoresKernel(gqa: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = scoreKernels[gqa] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: scoresSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            scoreKernels[gqa] = kernel
            return kernel
        }
    }

    private static func scoresIdentity(gqa: Int) -> MetalKernelIdentity {
        MetalKernelIdentity(
            name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)",
            inputNames: ["queries", "keys", "selected", "q_offset"],
            outputNames: ["output"],
            source: scoresSource(gqa: gqa),
            header: qwen4SparseGQASteelHeader,
            ensureRowContiguous: true,
            deviceKey: Qwen4ExpInexactOptIn.gpuName)
    }

    private static let scoreIdentities: [Int: MetalKernelIdentity] = [
        8: scoresIdentity(gqa: 8),
        12: scoresIdentity(gqa: 12),
    ]

    static func cachedScoresKernel(gqa: Int) -> MetalKernelRuntime.Handle {
        let identity = scoreIdentities[gqa] ?? scoresIdentity(gqa: gqa)
        return MetalKernelRuntime.shared.kernel(identity: identity) {
            MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: scoresSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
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
    static func scoresSource(gqa: Int) -> String {
        """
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
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(n_tiles)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = 16;
            constexpr int D = 256;
            constexpr int WM = 2;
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

            threadgroup T Qs[2][H_PAD * LDQ];
            threadgroup T Ks[2][BK * LDV];
            threadgroup int selected_pos[BK];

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
        """
    }

    static func valuesKernel(gqa: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = kernels[gqa] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gqa\(gqa)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            kernels[gqa] = kernel
            return kernel
        }
    }

    private static func valuesIdentity(gqa: Int) -> MetalKernelIdentity {
        MetalKernelIdentity(
            name: "qwen4_ordered_pv_pipelined_gqa\(gqa)",
            inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
            outputNames: ["output"],
            source: valuesSource(gqa: gqa),
            header: qwen4SparseGQASteelHeader,
            ensureRowContiguous: true,
            deviceKey: Qwen4ExpInexactOptIn.gpuName)
    }

    private static let valueIdentities: [Int: MetalKernelIdentity] = [
        8: valuesIdentity(gqa: 8),
        12: valuesIdentity(gqa: 12),
    ]

    static func cachedValuesKernel(gqa: Int) -> MetalKernelRuntime.Handle {
        let identity = valueIdentities[gqa] ?? valuesIdentity(gqa: gqa)
        return MetalKernelRuntime.shared.kernel(identity: identity) {
            MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gqa\(gqa)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
        }
    }

    /// `qwen4SparseGQASteelPrefix(gqa:) + scoreLoad +
    /// qwen4SparseGQASteelValueSource` for COMPACT_KV, !STRIDED_KV and
    /// O_CHUNKS == 1, software-pipelined.
    static func valuesSource(gqa: Int) -> String {
        """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = 16;
            constexpr int D = 256;
            constexpr int WM = 2;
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

            threadgroup int selected_pos[padded_tokens];
            threadgroup T KVs[2][BK * LDV];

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
                Otile.template store_safe<T, 1, 1>(out, o_ld, short2(O_CHUNKS * DC - sn, rows_left));
            }
        """
    }
}
