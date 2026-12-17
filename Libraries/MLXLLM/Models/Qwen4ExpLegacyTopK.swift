// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Parent selector kernels. Callers sort their output before gathering.

import MLX

/// `qwen4IndexerTopKKernel` with four reads of the score row
/// (`compactTopKEnabled`): the same threshold, set and output order.
let qwen4LegacyTopKCompactKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_indices_compact",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: """
            constexpr int TOPK = 512;
            constexpr int THREADS = 256;
            constexpr uint kSimdgroups = THREADS / 32;
            constexpr int BINS = 4096;
            constexpr int CAP = 1536;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(scores_shape[1]);
            const uint K = uint(scores_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
                return;
            }

            threadgroup atomic_uint hist[BINS];
            threadgroup uint state[4];
            threadgroup uint partial_a[kSimdgroups];
            threadgroup uint partial_b[kSimdgroups];
            threadgroup atomic_uint cand_count;
            threadgroup uint cand_low[CAP];
            threadgroup uint cand_idx[CAP];
            threadgroup atomic_uint seg_greater[THREADS];
            threadgroup atomic_uint seg_ties[THREADS];

            const uint lane = tid & 31u;
            const uint simd = tid >> 5;
            const uint logical_tid = THREADS - 1 - tid;
            const uint segment = (K + THREADS - 1) / THREADS;
            const uint start = logical_tid * segment;
            const uint stop = metal::min(start + segment, K);
            const uint count = start < K ? stop - start : 0u;
            const device float* row_scores =
                scores + size_t(row) * size_t(scores_strides[1]);

            // Pass 1: the top 12 bits.
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 0; step < count; ++step) {
                const uint key = qwen4_ordered_key_32(row_scores[stop - 1 - step]);
                atomic_fetch_add_explicit(&hist[key >> 20], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, BINS, 0u, tid, lane, simd, partial_a, partial_b, state);
            const uint d1 = state[0];
            const uint above1 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: the next 12 bits of the keys in that bucket.
            for (int b = int(tid); b < BINS; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 0; step < count; ++step) {
                const uint key = qwen4_ordered_key_32(row_scores[stop - 1 - step]);
                if ((key >> 20) == d1) {
                    atomic_fetch_add_explicit(&hist[(key >> 8) & 0xFFFu], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, BINS, above1, tid, lane, simd, partial_a, partial_b, state);
            const uint prefix24 = (d1 << 12) | state[0];
            const uint above2 = state[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 3: the low byte of the keys sharing the top 24 bits, which
            // are kept (low byte and index) when they fit; keys above that
            // bucket are greater than the threshold whatever its low byte.
            for (int b = int(tid); b < 256; b += THREADS) {
                atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
            }
            atomic_store_explicit(&seg_greater[tid], 0, memory_order_relaxed);
            atomic_store_explicit(&seg_ties[tid], 0, memory_order_relaxed);
            if (tid == 0) {
                atomic_store_explicit(&cand_count, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint local_above = 0;
            for (uint step = 0; step < count; ++step) {
                const uint index = stop - 1 - step;
                const uint key = qwen4_ordered_key_32(row_scores[index]);
                const uint top = key >> 8;
                if (top > prefix24) {
                    local_above += 1;
                } else if (top == prefix24) {
                    atomic_fetch_add_explicit(&hist[key & 0xFFu], 1, memory_order_relaxed);
                    const uint slot = atomic_fetch_add_explicit(&cand_count, 1, memory_order_relaxed);
                    if (slot < uint(CAP)) {
                        cand_low[slot] = key & 0xFFu;
                        cand_idx[slot] = index;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin(hist, 256, above2, tid, lane, simd, partial_a, partial_b, state);
            const uint threshold = (prefix24 << 8) | state[0];
            const uint greater_total = state[1];
            const uint low = state[0];
            const uint candidates = atomic_load_explicit(&cand_count, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint local_greater = 0;
            uint local_ties = 0;
            if (candidates <= uint(CAP)) {
                for (uint c = tid; c < candidates; c += THREADS) {
                    const uint owner = uint(THREADS - 1) - cand_idx[c] / segment;
                    if (cand_low[c] > low) {
                        atomic_fetch_add_explicit(&seg_greater[owner], 1, memory_order_relaxed);
                    } else if (cand_low[c] == low) {
                        atomic_fetch_add_explicit(&seg_ties[owner], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                local_greater = local_above
                    + atomic_load_explicit(&seg_greater[tid], memory_order_relaxed);
                local_ties = atomic_load_explicit(&seg_ties[tid], memory_order_relaxed);
            } else {
                for (uint step = 0; step < count; ++step) {
                    const uint key = qwen4_ordered_key_32(row_scores[stop - 1 - step]);
                    local_greater += key > threshold ? 1u : 0u;
                    local_ties += key == threshold ? 1u : 0u;
                }
            }

            // Output: the canonical kernel's counts, tie rule and order.
            uint pre_ties = qsa_exclusive_scan(local_ties, lane, simd, partial_a, partial_b);
            const uint tie_budget = uint(TOPK) - greater_total;
            const uint selected_ties = pre_ties >= tie_budget
                ? 0u
                : metal::min(local_ties, tie_budget - pre_ties);
            const uint local_selected = local_greater + selected_ties;
            uint output_pos = qsa_exclusive_scan(local_selected, lane, simd, partial_a, partial_b);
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
                    row_out[output_pos++] = index;
                }
            }
        """,
    header: qwen4IndexerScoreHeader + qwen4TopKCompactHeader,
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

        // The bin (of `bins`, highest first) holding the 512th largest key, given
        // `above` keys in higher buckets: state[0] = bin, state[1] = keys above it.
        // Thread t sums bins bins-1-16t down (bins / 256 each), in order.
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
                        break;
                    }
                    greater += bucket;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """

let qwen4LegacyTopKKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_qsa_topk_indices",
    inputNames: ["scores"],
    outputNames: ["indices"],
    source: """
            constexpr int TOPK = 512;
            constexpr int THREADS = 256;
            constexpr uint kSimdgroups = THREADS / 32;

            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.x;
            const uint rows = uint(scores_shape[1]);
            const uint K = uint(scores_shape[2]);
            if (row >= rows || tid >= uint(THREADS) || K < uint(TOPK)) {
                return;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint state[2];
            threadgroup uint partial_a[kSimdgroups];
            threadgroup uint partial_b[kSimdgroups];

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
                    row_out[output_pos++] = index;
                }
            }
        """,
    header: qwen4IndexerScoreHeader,
    ensureRowContiguous: true
)
