// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Default-OFF lab arm: prefill Top-512 with two score-matrix reads instead of
// three (`DARKBLOOM_QWEN4_QSA_TOPK_TWO_PASS=512|1024`). Pass 1 finds the top
// 11-bit threshold bucket; pass 2 selects the keys above that bucket and
// caches every key in the bucket in threadgroup memory (CAP=2048), then finds
// the next 11 bits and the final 10 bits over the cached candidates without
// reading the score matrix again. The same 11/11/10-bit threshold, highest-
// index tie rule, selected set and ascending output order as the parent
// 3-pass compact kernel; a bucket that overflows CAP falls back to the full
// 3-pass scans. With a precomputed top-11-bit histogram from the score kernel
// (`QSA_SCORE_HIST`) pass 1 is skipped and the kernel reads the score matrix
// once. Enabled only for prefill rows >= 32 and blocks >= 512; unset or any
// other value keeps the parent path.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillTopKTwoPass {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_TOPK_TWO_PASS"
    static let minimumRows = 32
    static let bins = 2048
    static let capacity = 2048

    static func requestedThreads(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard let value = environment[environmentKey] else { return nil }
        let raw = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch raw {
        case "512": return 512
        case "1024", "1", "true", "yes", "on": return 1024
        default: return nil
        }
    }

    static func topKIndices(
        _ scores: MLXArray, histogram: MLXArray? = nil,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        guard scores.ndim == 3, scores.dim(0) == 1, scores.dtype == .float32
        else { return nil }
        let rows = scores.dim(1)
        let blocks = scores.dim(2)
        guard rows >= minimumRows, blocks >= 512 else { return nil }
        guard let threads = requestedThreads(environment: environment),
            Qwen4ExpNativeIndexer.compactTopKEnabled(environment: environment)
        else { return nil }
        if let histogram {
            guard histogram.ndim == 3, histogram.dim(0) == 1, histogram.dim(1) == rows,
                histogram.dim(2) == bins, histogram.dtype == .uint32
            else { return nil }
            let kernel = threads == 512 ? histKernel512 : histKernel1024
            return kernel(
                [scores, histogram],
                grid: (threads * rows, 1, 1),
                threadGroup: (threads, 1, 1),
                outputShapes: [[1, rows, 512]],
                outputDTypes: [.uint32])[0]
        }
        let kernel = threads == 512 ? kernel512 : kernel1024
        return kernel(
            [scores],
            grid: (threads * rows, 1, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, rows, 512]],
            outputDTypes: [.uint32])[0]
    }

    private static let kernel512 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_twopass512",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source(threads: 512, histogram: false),
        header: qwen4IndexerScoreHeader + header(threads: 512),
        ensureRowContiguous: true)

    private static let kernel1024 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_twopass1024",
        inputNames: ["scores"],
        outputNames: ["indices"],
        source: source(threads: 1024, histogram: false),
        header: qwen4IndexerScoreHeader + header(threads: 1024),
        ensureRowContiguous: true)

    private static let histKernel512 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_twopass_hist512",
        inputNames: ["scores", "hist_in"],
        outputNames: ["indices"],
        source: source(threads: 512, histogram: true),
        header: qwen4IndexerScoreHeader + header(threads: 512),
        ensureRowContiguous: true)

    private static let histKernel1024 = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_topk_indices_twopass_hist1024",
        inputNames: ["scores", "hist_in"],
        outputNames: ["indices"],
        source: source(threads: 1024, histogram: true),
        header: qwen4IndexerScoreHeader + header(threads: 1024),
        ensureRowContiguous: true)

    private static func source(threads: Int, histogram: Bool) -> String {
        let histLoad = histogram ? """
            const device uint* row_hist = hist_in + size_t(row) * size_t(hist_in_strides[1]);
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], row_hist[b], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            """ : """
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                atomic_fetch_add_explicit(&hist[key >> 21], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            """
        return """
            constexpr int TOPK = 512;
            constexpr int THREADS = \(threads);
            constexpr uint kSimdgroups = THREADS / 32;
            constexpr int BINS = 2048;
            constexpr int LOW_BINS = 1024;
            constexpr int CAP = 2048;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(scores_shape[1]);
            const uint K = uint(scores_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
                return;
            }

            alignas(16) threadgroup atomic_uint hist[BINS];
            alignas(16) threadgroup uint sel_idx[TOPK];
            alignas(16) threadgroup uint cand_key[CAP];
            alignas(16) threadgroup uint cand_idx[CAP];
            alignas(16) threadgroup uint state[4];
            alignas(16) threadgroup uint partial_a[kSimdgroups];
            alignas(16) threadgroup uint partial_b[kSimdgroups];
            alignas(16) threadgroup atomic_uint out_count;
            alignas(16) threadgroup atomic_uint cand_count;

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const device float* row_scores =
                scores + size_t(row) * size_t(scores_strides[1]);

            if (tid == 0u) {
                atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            \(histLoad)
            qsa_twopass_find_bin(hist, BINS, 0u, tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint index = tid; index < K; index += uint(THREADS)) {
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const uint top = key >> 21;
                if (top > d1) {
                    const uint slot = atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                    if (slot < uint(TOPK)) {
                        sel_idx[slot] = index;
                    }
                } else if (top == d1) {
                    const uint cslot = atomic_fetch_add_explicit(&cand_count, 1, memory_order_relaxed);
                    if (cslot < uint(CAP)) {
                        cand_key[cslot] = key;
                        cand_idx[cslot] = index;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint candidates = atomic_load_explicit(&cand_count, memory_order_relaxed);

            if (candidates <= uint(CAP)) {
                for (int b = int(tid); b < BINS; b += THREADS) {
                    atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = tid; c < candidates; c += uint(THREADS)) {
                    const uint mid = (cand_key[c] >> 10) & 0x7FFu;
                    atomic_fetch_add_explicit(&hist[mid], 1, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_twopass_find_bin(
                    hist, BINS, above1, tid, lane, simd, partial_a, partial_b, state);
                const uint prefix22 = (d1 << 11) | state[0];
                const uint above2 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int b = int(tid); b < LOW_BINS; b += THREADS) {
                    atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = tid; c < candidates; c += uint(THREADS)) {
                    const uint key = cand_key[c];
                    if ((key >> 10) == prefix22) {
                        atomic_fetch_add_explicit(
                            &hist[key & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_twopass_find_bin(
                    hist, LOW_BINS, above2, tid, lane, simd, partial_a, partial_b, state);
                const uint low = state[0];
                const uint greater_total = state[1];
                const uint eq_total = state[2];
                const uint threshold = (prefix22 << 10) | low;
                const uint tie_budget = uint(TOPK) - greater_total;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (eq_total <= tie_budget) {
                    for (uint c = tid; c < candidates; c += uint(THREADS)) {
                        if (cand_key[c] >= threshold) {
                            const uint slot =
                                atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            if (slot < uint(TOPK)) {
                                sel_idx[slot] = cand_idx[c];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    for (uint c = tid; c < candidates; c += uint(THREADS)) {
                        const uint key = cand_key[c];
                        if (key > threshold) {
                            const uint slot =
                                atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            if (slot < uint(TOPK)) {
                                sel_idx[slot] = cand_idx[c];
                            }
                        } else if (key == threshold) {
                            uint rank = 0u;
                            const uint index = cand_idx[c];
                            for (uint d = 0; d < candidates; ++d) {
                                if (cand_key[d] == threshold && cand_idx[d] > index) {
                                    rank += 1u;
                                }
                            }
                            if (rank < tie_budget) {
                                const uint slot =
                                    atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                                if (slot < uint(TOPK)) {
                                    sel_idx[slot] = index;
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (int b = int(tid); b < BINS; b += THREADS) {
                    atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint index = tid; index < K; index += uint(THREADS)) {
                    const uint key = qwen4_ordered_key_32(row_scores[index]);
                    if ((key >> 21) == d1) {
                        atomic_fetch_add_explicit(
                            &hist[(key >> 10) & 0x7FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_twopass_find_bin(
                    hist, BINS, above1, tid, lane, simd, partial_a, partial_b, state);
                const uint prefix22 = (d1 << 11) | state[0];
                const uint above2 = state[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int b = int(tid); b < LOW_BINS; b += THREADS) {
                    atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint index = tid; index < K; index += uint(THREADS)) {
                    const uint key = qwen4_ordered_key_32(row_scores[index]);
                    if ((key >> 10) == prefix22) {
                        atomic_fetch_add_explicit(
                            &hist[key & 0x3FFu], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_twopass_find_bin(
                    hist, LOW_BINS, above2, tid, lane, simd, partial_a, partial_b, state);
                const uint low = state[0];
                const uint greater_total = state[1];
                const uint eq_total = state[2];
                const uint threshold = (prefix22 << 10) | low;
                const uint tie_budget = uint(TOPK) - greater_total;
                if (tid == 0u) {
                    atomic_store_explicit(&out_count, 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (eq_total <= tie_budget) {
                    for (uint index = tid; index < K; index += uint(THREADS)) {
                        if (qwen4_ordered_key_32(row_scores[index]) >= threshold) {
                            const uint slot =
                                atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            if (slot < uint(TOPK)) {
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
                        const uint key = valid ? qwen4_ordered_key_32(row_scores[index]) : 0u;
                        if (valid && key > threshold) {
                            const uint slot =
                                atomic_fetch_add_explicit(&out_count, 1, memory_order_relaxed);
                            if (slot < uint(TOPK)) {
                                sel_idx[slot] = index;
                            }
                        }
                        if (tie_remaining > 0u) {
                            const bool is_eq = valid && (key == threshold);
                            const uint pre_inc = qsa_twopass_inclusive_scan(
                                is_eq ? 1u : 0u, lane, simd, partial_a, partial_b, state[3]);
                            const uint chunk_eq = state[3];
                            if (is_eq && (chunk_eq - pre_inc) < tie_remaining) {
                                const uint slot = atomic_fetch_add_explicit(
                                    &out_count, 1, memory_order_relaxed);
                                if (slot < uint(TOPK)) {
                                    sel_idx[slot] = index;
                                }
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
        \(KernelScratch.clear("hist sel_idx cand_key cand_idx state partial_a partial_b out_count cand_count"))
        """
    }

    private static func header(threads: Int) -> String {
        let simdgroups = threads / 32
        return """

        inline uint qsa_twopass_exclusive_scan(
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

        inline uint qsa_twopass_inclusive_scan(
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

        inline void qsa_twopass_find_bin(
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
            const uint before = qsa_twopass_exclusive_scan(mine, lane, simd, partial_a, partial_b) + above;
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
