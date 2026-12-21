// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

// Metal source for `Inkling2PagedAttention`. Storage follows the engine's paged
// contract (`pagedattention.metal`): `[pages, kvHeads, 16, headDim]` slabs,
// int32 page tables padded with the poison page, ring tables resolved as
// `table[(pos / 16) % tableLength]`, and a write-fence chain for ordering.
//
// Every path runs ONE per-query arithmetic, so a query's output bits depend
// only on its own query, bias, sink and attended keys:
//   - keys are split into absolute 128-token partitions and 16-key tiles
//     (one page), scored with 8x8 simdgroup matrices whose rows are
//     (query, head) pairs;
//   - inside a partition, tiles update one online softmax in position order;
//   - finished partitions merge in increasing order (`merge_partition_scalars`);
//   - the sink joins last (`sink_factors`).
// The split kernel (decode, verification) stores partition states and merges
// them in a second pass; the sequential kernel (prefill) merges them in
// registers. Both are bit-identical for every query, whatever the batch, the
// number of query rows, or the chunking.

import Foundation
import MLXLMCommon

enum Inkling2PagedAttentionMetal {

    static let header = #"""
        \#(ThreadgroupScratch.metalSource)
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        namespace ink2 {

        constant constexpr float kLog2e = 1.4426950408889634f;

        typedef simdgroup_matrix<float, 8, 8> frag;

        // Row of (row b, head h, query i) in the caller's query-side tensors:
        // head-major `[B, H, L, ...]` or token-major `[B, L, H, ...]`.
        template <bool TM>
        inline uint io_row(int b, int h, int i, int H, int L) {
            return TM ? (uint)((b * L + i) * H + h) : (uint)((b * H + h) * L + i);
        }

        inline int lowest_key(int qpos, int base, int window) {
            return window > 0 ? max(base, qpos - window + 1) : base;
        }

        // Page storage: the engine's fixed slabs (`[pages, KVH, S, D]` keys and
        // values) or its segments (`[2, pages, KVH, S, D]` each: keys, then values
        // `voff` elements later). A table entry is a page id (slabs) or
        // `binding << 24 | local page` (segments). Both return kv head 0 of the page.
        template <typename T>
        struct SlabPages {
            const device T* k;
            const device T* v;
            size_t page_elements;
            bool holds(int) const { return true; }
            const device T* key_page(int entry) const { return k + (size_t)entry * page_elements; }
            const device T* value_page(int entry) const { return v + (size_t)entry * page_elements; }
        };

        template <typename T, int N>
        struct SegmentPages {
            const device T* segs[N];
            const device int64_t* voff;
            size_t page_elements;
            bool holds(int) const { return true; }
            // The binding's pointer by a chain of selects on constant indices:
            // a dynamic index into the pointer array would go through memory.
            const device T* segment(int k) const {
                const device T* p = segs[0];
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < N; i++) p = k == i ? segs[i] : p;
                return p;
            }
            const device T* key_page(int entry) const {
                return segment(min(entry >> 24, N - 1)) + (size_t)(entry & 0xFFFFFF) * page_elements;
            }
            const device T* value_page(int entry) const {
                const int k = min(entry >> 24, N - 1);
                return segment(k) + (size_t)(entry & 0xFFFFFF) * page_elements
                    + (N == 2 ? ((entry >> 24) == 0 ? voff[0] : voff[1]) : voff[k]);
            }
        };

        // The segments one bucket of a call binds: table entries are the
        // pool's page ids, and binding k holds ids `[first, first + count)`
        // (`ranges[2k]`, `ranges[2k + 1]`). An id outside every binding reads
        // binding 0's poison page and is never written.
        template <typename T, int N>
        struct RangedSegmentPages {
            const device T* segs[N];
            const device int64_t* voff;
            const device int32_t* ranges;
            size_t page_elements;
            int2 locate(int entry) const {
                _Pragma("clang loop unroll(full)")
                for (int k = 0; k < N; k++) {
                    const uint local = uint(entry - ranges[2 * k]);
                    if (local < uint(ranges[2 * k + 1])) return int2(k, int(local));
                }
                return int2(0, -1);
            }
            bool holds(int entry) const { return locate(entry).y >= 0; }
            // As SegmentPages::segment: selects, not a dynamic array index.
            const device T* segment(int k) const {
                const device T* p = segs[0];
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < N; i++) p = k == i ? segs[i] : p;
                return p;
            }
            const device T* key_page(int entry) const {
                const int2 at = locate(entry);
                return segment(at.x) + (size_t)max(at.y, 0) * page_elements;
            }
            const device T* value_page(int entry) const {
                const int2 at = locate(entry);
                return segment(at.x) + (size_t)max(at.y, 0) * page_elements + voff[at.x];
            }
        };

        // Table entry of the page starting at `pg0`, read only when some of
        // its positions come from the slabs ([base, qstart)): a lazily grown
        // table holds exactly the pages of written positions.
        inline int page_of(
            const device int32_t* table, int pg0, int S, int tlen, int qstart, int base)
        {
            return (pg0 < qstart && pg0 + S > base) ? table[(pg0 / S) % tlen] : 0;
        }

        // Lane layout of an 8x8 simdgroup matrix: each lane holds row `y`,
        // columns `x` and `x + 1` (the layout MLX's steel kernels use).
        inline short2 frag_coord(uint lane) {
            const short qid = lane / 4;
            const short row = (qid & 4) + ((lane / 2) % 4);
            const short col = (qid & 2) * 2 + (lane % 2) * 2;
            return short2(col, row);
        }

        inline void set_frag(thread frag& f, float a, float b) {
            f.thread_elements()[0] = a;
            f.thread_elements()[1] = b;
        }

        // The one partition merge (split merge pass and sequential registers).
        inline void merge_partition_scalars(
            thread float& m, thread float& l, float mp, float lp, thread float& a, thread float& b)
        {
            const float mn = max(m, mp);
            a = exp2(m - mn);
            b = exp2(mp - mn);
            l = fma(lp, b, l * a);
            m = mn;
        }

        inline float merge_value(float o, float op, float a, float b) {
            return fma(op, b, o * a);
        }

        // A partition's state is its two half-partitions' states merged in
        // order: (m, l, o) running = first half, (m1, l1, o1) incoming = second.
        // A half without keys for the row is the identity (m = -FLT_MAX, l = 0).
        template <int NF>
        inline void merge_half(
            thread float& m, thread float& l, thread simdgroup_matrix<float, 8, 8>* o,
            float m1, float l1, thread const float* o1)
        {
            float a;
            float w;
            merge_partition_scalars(m, l, m1, l1, a, w);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                o[c].thread_elements()[0] = merge_value(o[c].thread_elements()[0], o1[c * 2], a, w);
                o[c].thread_elements()[1] = merge_value(o[c].thread_elements()[1], o1[c * 2 + 1], a, w);
            }
        }

        // Sink: one extra natural-log logit with a zero value. Returns the
        // factor every accumulated value is multiplied by.
        inline float2 sink_factors(float m, float l, float sink) {
            const float s = sink * kLog2e;
            const float mn = max(m, s);
            const float a = exp2(m - mn);
            const float den = fma(l, a, exp2(s - mn));
            return float2(a, 1.0f / den);
        }

        inline float finish_value(float o, float2 f) {
            return (o * f.x) * f.y;
        }

        template <typename X>
        inline X elem_type_val(const device X*) { return X(0); }

        // One block of 8 attention rows in one simdgroup. Rows are
        // (query, head) pairs of one kv head, query-major; this lane owns
        // row `fm` and columns `fn`, `fn + 1` of every fragment.
        // `o` lives outside `Block`; split/fused kernels stream K/V/Q directly from L1
        // and the sequential kernel stages them in TG memory (`StagedQueries`).
        template <typename RT = float>
        struct Block {
            vec<RT, 2> r[2];              // raw relative states (scaled by log2(e) on read)
            float m;                      // this lane's row: running max (log2 domain)
            float l;                      // and running sum
            int qpos;                     // this lane's row position (-1 when the row is absent)
            int lo;                       // lowest key this lane's row attends
            int qpos_first;               // block-uniform: first row's position
            int qpos_last;                // block-uniform: last present row's position
            int lo_first;                 // block-uniform: lowest key of the first row
        };

        template <int NF>
        inline void reset_accum(thread float& m, thread float& l, thread frag* o) {
            m = -FLT_MAX;
            l = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) o[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Fill a block's rows. `pair0` is the block's first (query, head) pair
        // index within the query group starting at query `i0`; `pairs` is the
        // number of pairs in the group.
        template <int GQA, int DREL, int REL, int BIAS, bool TM, typename RT>
        inline void load_block(
            thread Block<RT>& blk, const device RT* rel,
            int b, int kvh, int QH, int L, int i0, int pair0, int pairs,
            int qstart, int base, int window, uint lane)
        {
            const short2 fc = frag_coord(lane);
            const int pair = pair0 + fc.y;
            const bool present = pair < pairs && i0 + pair / GQA < L;
            const int i = i0 + pair / GQA;
            const int h = kvh * GQA + pair % GQA;
            const uint row = present ? io_row<TM>(b, h, i, QH, L) : 0u;
            blk.qpos = present ? qstart + i : -1;
            blk.lo = present ? lowest_key(qstart + i, base, window) : 0;
            const int last_pair = min(pair0 + 7, pairs - 1);
            const int i_first = i0 + pair0 / GQA;
            const int i_last = min(L - 1, i0 + last_pair / GQA);
            blk.qpos_first = qstart + i_first;
            blk.qpos_last = qstart + i_last;
            blk.lo_first = lowest_key(qstart + i_first, base, window);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 2; c++) {
                const int t = c * 8 + fc.x;
                blk.r[c] = (BIAS == 1 && present)
                    ? vec<RT, 2>(
                        t < DREL ? rel[(size_t)row * DREL + t] : RT(0),
                        t + 1 < DREL ? rel[(size_t)row * DREL + t + 1] : RT(0))
                    : vec<RT, 2>(RT(0));
            }
        }

        // One page of K/V staged in threadgroup memory in the slab dtype: keys
        // transposed (`kt[dim * KS + key]`), values row-major (`v[key * RS + dim]`).
        template <typename T, int KS, int RS>
        struct StagedRows {
            threadgroup const T* kt;
            threadgroup const T* v;
            // Keys `j`, `j + 1` at dimension `dim`.
            float2 key2(int j, int dim) const {
                return float2(*reinterpret_cast<threadgroup const vec<T, 2>*>(kt + dim * KS + j));
            }
            // Dimensions `dim`, `dim + 1` of key `j`.
            float2 value2(int j, int dim) const {
                return float2(*reinterpret_cast<threadgroup const vec<T, 2>*>(v + j * RS + dim));
            }
        };

        // Compact block state for split/fused kernels (no staging or extra bounds).
        template <typename RT = float>
        struct SplitBlock {
            vec<RT, 2> r[2];
            float m, l;
            int qpos, lo, qpos_first;
            bool same_qpos;
        };

        // Shared zero-scratch relative bias + causal/window mask + online softmax.
        template <int REL, int DREL, int BIAS, int QPT, typename Blk, typename PT>
        inline void bias_softmax(
            thread Blk& blk, bool same_qpos, thread frag* s, int kp0,
            const device PT* proj, uint lane, thread frag* pf, thread float& corr)
        {
            const short2 fc = frag_coord(lane);
            const int dbase = blk.qpos_first - kp0 - 15;
            if (BIAS == 1 && dbase < REL) {
                if (QPT == 1 || same_qpos) {
                    frag a[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f), make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
                    _Pragma("clang loop unroll(full)")
                    for (int kc = 0; kc < 2; kc++) {
                        const bool live = (DREL == 16) || (kc * 8 + fc.y < DREL);
                        const device PT* pr = proj + (DREL == 16 ? (kc * 8 + fc.y) : min(kc * 8 + fc.y, DREL - 1)) * REL;
                        frag rf; set_frag(rf, float(blk.r[kc][0]) * kLog2e, float(blk.r[kc][1]) * kLog2e);
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < 2; t++) {
                            const int d0 = blk.qpos_first - (kp0 + t * 8 + fc.x), d1 = d0 - 1;
                            frag pfr;
                            set_frag(pfr, (live && uint(d0) < uint(REL)) ? float(pr[d0]) : 0.0f,
                                          (live && uint(d1) < uint(REL)) ? float(pr[d1]) : 0.0f);
                            simdgroup_multiply_accumulate(a[t], rf, pfr, a[t]);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < 2; t++) _Pragma("clang loop unroll(full)") for (int e = 0; e < 2; e++) {
                        const int d = blk.qpos - (kp0 + t * 8 + fc.x + e);
                        if (uint(d) < uint(REL)) s[t].thread_elements()[e] += a[t].thread_elements()[e];
                    }
                } else if (QPT != 1) {
                    frag a[3]; _Pragma("clang loop unroll(full)") for (int u = 0; u < 3; u++) a[u] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    _Pragma("clang loop unroll(full)")
                    for (int kc = 0; kc < 2; kc++) {
                        const bool live = (DREL == 16) || (kc * 8 + fc.y < DREL);
                        const device PT* pr = proj + (DREL == 16 ? (kc * 8 + fc.y) : min(kc * 8 + fc.y, DREL - 1)) * REL;
                        frag rf; set_frag(rf, float(blk.r[kc][0]) * kLog2e, float(blk.r[kc][1]) * kLog2e);
                        _Pragma("clang loop unroll(full)")
                        for (int u = 0; u < 3; u++) {
                            const int d = dbase + u * 8 + fc.x;
                            frag pfr;
                            set_frag(pfr, (live && uint(d) < uint(REL)) ? float(pr[d]) : 0.0f,
                                          (live && uint(d + 1) < uint(REL)) ? float(pr[d + 1]) : 0.0f);
                            simdgroup_multiply_accumulate(a[u], rf, pfr, a[u]);
                        }
                    }
                    const ushort rb = ushort(lane & ~9u);
                    const float2 v0(a[0].thread_elements()[0], a[0].thread_elements()[1]);
                    const float2 v1(a[1].thread_elements()[0], a[1].thread_elements()[1]);
                    const float2 v2(a[2].thread_elements()[0], a[2].thread_elements()[1]);
                    const int qoff = blk.qpos - blk.qpos_first;
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < 2; t++) _Pragma("clang loop unroll(full)") for (int e = 0; e < 2; e++) {
                        const int d = blk.qpos - (kp0 + t * 8 + fc.x + e);
                        const int idx = clamp(qoff + 15 - (t * 8 + fc.x + e), 0, 23);
                        const ushort sl = rb | ushort((idx & 2) >> 1) | ushort((idx & 4) << 1);
                        const float2 pA = simd_shuffle(t == 0 ? v1 : v0, sl), pB = simd_shuffle(t == 0 ? v2 : v1, sl);
                        const float2 pk = ((idx >> 3) == (t == 0 ? 1 : 0)) ? pA : pB;
                        if (uint(d) < uint(REL)) s[t].thread_elements()[e] += (idx & 1) ? pk.y : pk.x;
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 2; t++) _Pragma("clang loop unroll(full)") for (int e = 0; e < 2; e++) {
                const int k = kp0 + t * 8 + fc.x + e;
                s[t].thread_elements()[e] = (blk.qpos >= 0 && k >= blk.lo && k <= blk.qpos) ? s[t].thread_elements()[e] : -INFINITY;
            }
            float tmax = max(max(s[0].thread_elements()[0], s[0].thread_elements()[1]), max(s[1].thread_elements()[0], s[1].thread_elements()[1]));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            const float mn = max(blk.m, tmax);
            corr = exp2(blk.m - mn);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 2; t++) set_frag(pf[t], exp2(s[t].thread_elements()[0] - mn), exp2(s[t].thread_elements()[1] - mn));
            float ps = (pf[0].thread_elements()[0] + pf[0].thread_elements()[1]) + (pf[1].thread_elements()[0] + pf[1].thread_elements()[1]);
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(8));
            blk.l = fma(blk.l, corr, ps);
            blk.m = mn;
        }

        // Direct L1-cached tile update (split/fused): no TG staging or per-page barriers.
        template <int NF, int REL, int DREL, int BIAS, int QPT, int D, typename T, typename PT, typename RT>
        inline void direct_cached_tile(
            thread SplitBlock<RT>& blk, thread frag* o,
            const device T* kpage, const device T* vpage,
            const device T* qptr, float sc_l2e, int kp0, const device PT* proj, uint lane)
        {
            const short2 fc = frag_coord(lane);
            frag s[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f), make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
            const device T* kp0_ptr = kpage + (size_t)fc.x * D + fc.y;
            const device T* kp1_ptr = kp0_ptr + 8 * D;
            constexpr int QK_U = NF >= 8 ? 8 : NF;
            #pragma clang loop unroll(disable)
            for (int c0 = 0; c0 < NF; c0 += QK_U) {
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < QK_U; ci++) {
                    const int c = c0 + ci;
                    const vec<T, 2> qv = *reinterpret_cast<const device vec<T, 2>*>(qptr + c * 8);
                    frag qc, kt0, kt1;
                    set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                    set_frag(kt0, float(kp0_ptr[c * 8]), float(kp0_ptr[c * 8 + D]));
                    simdgroup_multiply_accumulate(s[0], qc, kt0, s[0]);
                    set_frag(kt1, float(kp1_ptr[c * 8]), float(kp1_ptr[c * 8 + D]));
                    simdgroup_multiply_accumulate(s[1], qc, kt1, s[1]);
                }
            }
            frag pf[2]; float corr;
            bias_softmax<REL, DREL, BIAS, QPT>(blk, blk.same_qpos, s, kp0, proj, lane, pf, corr);
            const device T* vp0 = vpage + (size_t)fc.y * D + fc.x;
            const device T* vp1 = vp0 + 8 * D;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                o[c].thread_elements()[0] *= corr; o[c].thread_elements()[1] *= corr;
                const float2 v0 = float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + c * 8));
                frag vf0; set_frag(vf0, v0.x, v0.y); simdgroup_multiply_accumulate(o[c], pf[0], vf0, o[c]);
            }
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const float2 v1 = float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + c * 8));
                frag vf1; set_frag(vf1, v1.x, v1.y); simdgroup_multiply_accumulate(o[c], pf[1], vf1, o[c]);
            }
        }

        // Boundary tile update for pages straddling `base` or `[qstart, qstart + L)`.
        template <int NF, int REL, int DREL, int BIAS, int QPT, int D, typename T, typename PT, typename RT>
        inline void direct_boundary_tile(
            thread SplitBlock<RT>& blk, thread frag* o,
            const device T* kpage, const device T* vpage,
            const device T* kn, const device T* vn, int dense_stride,
            const device T* qptr, float sc_l2e,
            int kp0, int qstart, int base, int L, const device PT* proj, uint lane)
        {
            const short2 fc = frag_coord(lane);
            frag s[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f), make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
            const int p00 = kp0 + fc.x, p01 = p00 + 1, p10 = p00 + 8, p11 = p10 + 1;
            const bool ok00 = p00 >= base && p00 < qstart + L, ok01 = p01 >= base && p01 < qstart + L;
            const bool ok10 = p10 >= base && p10 < qstart + L, ok11 = p11 >= base && p11 < qstart + L;
            const device T* k00 = p00 >= qstart ? (kn + (size_t)(p00 - qstart) * dense_stride + fc.y) : (kpage + (size_t)fc.x * D + fc.y);
            const device T* k01 = p01 >= qstart ? (kn + (size_t)(p01 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 1) * D + fc.y);
            const device T* k10 = p10 >= qstart ? (kn + (size_t)(p10 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 8) * D + fc.y);
            const device T* k11 = p11 >= qstart ? (kn + (size_t)(p11 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 9) * D + fc.y);
            #pragma clang loop unroll(disable)
            for (int c = 0; c < NF; c++) {
                const vec<T, 2> qv = *reinterpret_cast<const device vec<T, 2>*>(qptr + c * 8);
                frag qc, kt0, kt1;
                set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                set_frag(kt0, ok00 ? float(k00[c * 8]) : 0.0f, ok01 ? float(k01[c * 8]) : 0.0f);
                simdgroup_multiply_accumulate(s[0], qc, kt0, s[0]);
                set_frag(kt1, ok10 ? float(k10[c * 8]) : 0.0f, ok11 ? float(k11[c * 8]) : 0.0f);
                simdgroup_multiply_accumulate(s[1], qc, kt1, s[1]);
            }
            frag pf[2]; float corr;
            bias_softmax<REL, DREL, BIAS, QPT>(blk, blk.same_qpos, s, kp0, proj, lane, pf, corr);
            const int pv0 = kp0 + fc.y, pv1 = pv0 + 8;
            const bool vok0 = pv0 >= base && pv0 < qstart + L, vok1 = pv1 >= base && pv1 < qstart + L;
            const device T* vp0 = pv0 >= qstart ? (vn + (size_t)(pv0 - qstart) * dense_stride + fc.x) : (vpage + (size_t)fc.y * D + fc.x);
            const device T* vp1 = pv1 >= qstart ? (vn + (size_t)(pv1 - qstart) * dense_stride + fc.x) : (vpage + (size_t)(fc.y + 8) * D + fc.x);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                o[c].thread_elements()[0] *= corr; o[c].thread_elements()[1] *= corr;
                const float2 v0 = vok0 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + c * 8)) : float2(0.0f);
                frag vf0; set_frag(vf0, v0.x, v0.y); simdgroup_multiply_accumulate(o[c], pf[0], vf0, o[c]);
            }
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const float2 v1 = vok1 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + c * 8)) : float2(0.0f);
                frag vf1; set_frag(vf1, v1.x, v1.y); simdgroup_multiply_accumulate(o[c], pf[1], vf1, o[c]);
            }
        }

        template <typename T, int S, int D, int KS, int RS, int STEP>
        inline void stage_page(
            int pg0, int qstart, int base, int L,
            const device T* kpage, const device T* vpage,
            const device T* kn, const device T* vn, int dense_stride,
            threadgroup T* ks, threadgroup T* vs, int first)
        {
            constexpr int N = S * D / 4;
            constexpr int ITERS = (N + STEP - 1) / STEP;
            vec<T, 4> kv[ITERS], vv[ITERS];
            const bool all_cached = pg0 >= base && pg0 + S <= qstart;
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = first + it * STEP;
                kv[it] = vec<T, 4>(0);
                vv[it] = vec<T, 4>(0);
                if (N % STEP != 0 && idx >= N) continue;
                if (all_cached) {
                    kv[it] = reinterpret_cast<const device vec<T, 4>*>(kpage)[idx];
                    vv[it] = reinterpret_cast<const device vec<T, 4>*>(vpage)[idx];
                } else {
                    const int t = idx / (D / 4), col = (idx % (D / 4)) * 4, pos = pg0 + t;
                    if (pos >= base && pos < qstart + L) {
                        if (pos >= qstart) {
                            const size_t off = (size_t)(pos - qstart) * dense_stride + col;
                            kv[it] = *reinterpret_cast<const device vec<T, 4>*>(kn + off);
                            vv[it] = *reinterpret_cast<const device vec<T, 4>*>(vn + off);
                        } else {
                            kv[it] = *reinterpret_cast<const device vec<T, 4>*>(kpage + t * D + col);
                            vv[it] = *reinterpret_cast<const device vec<T, 4>*>(vpage + t * D + col);
                        }
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = first + it * STEP;
                if (N % STEP != 0 && idx >= N) continue;
                const int t = idx / (D / 4), col = (idx % (D / 4)) * 4;
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) ks[(col + e) * KS + t] = kv[it][e];
                *reinterpret_cast<threadgroup vec<T, 4>*>(vs + t * RS + col) = vv[it];
            }
        }

        // Scaled query fragments read from a threadgroup copy (sequential kernel).
        template <typename T>
        struct StagedQueries {
            threadgroup const T* row;  // this lane's row
            short col;
            float scale_log2e;
            frag get(int c) const {
                frag f;
                set_frag(
                    f, float(row[c * 8 + col]) * scale_log2e,
                    float(row[c * 8 + col + 1]) * scale_log2e);
                return f;
            }
        };

        // Phase 1 (sequential): QK^T + shared bias_softmax -> `pf`, `corr`.
        template <int NF, int REL, int DREL, int BIAS, typename Rows, typename PT, typename Queries, typename RT>
        inline void tile_scores_softmax(
            thread Block<RT>& blk, thread const Rows& rows, int kp0,
            const device PT* proj, uint lane, thread const Queries& queries,
            thread frag* pf, thread float& corr)
        {
            const short2 fc = frag_coord(lane);
            frag s[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f), make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const frag qc = queries.get(c);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    frag kt; const float2 kk = rows.key2(t * 8 + fc.x, c * 8 + fc.y);
                    set_frag(kt, kk.x, kk.y); simdgroup_multiply_accumulate(s[t], qc, kt, s[t]);
                }
            }
            bias_softmax<REL, DREL, BIAS, 0>(blk, blk.qpos_first == blk.qpos_last, s, kp0, proj, lane, pf, corr);
        }

        template <int NF, typename Rows>
        inline void tile_pv(thread frag* o, thread const Rows& rows, thread const frag* pf, float corr, uint lane) {
            const short2 fc = frag_coord(lane);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                o[c].thread_elements()[0] *= corr; o[c].thread_elements()[1] *= corr;
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    frag vf; const float2 vv = rows.value2(t * 8 + fc.y, c * 8 + fc.x);
                    set_frag(vf, vv.x, vv.y); simdgroup_multiply_accumulate(o[c], pf[t], vf, o[c]);
                }
            }
        }

        template <int NF, int REL, int DREL, int BIAS, typename Rows, typename PT, typename Queries,
                  typename RT>
        inline void tile_update(thread Block<RT>& blk, thread frag* o, thread const Rows& rows, int kp0, const device PT* proj, uint lane, thread const Queries& queries) {
            frag pf[2]; float corr;
            tile_scores_softmax<NF, REL, DREL, BIAS>(blk, rows, kp0, proj, lane, queries, pf, corr);
            tile_pv<NF>(o, rows, pf, corr, lane);
        }

        // Fused 128-bit vectorized write of queries [i0, i1] into their page slots.
        template <typename T, int S, int D, int TGT, bool TM, typename Pages>
        inline void write_new_tokens(
            int b, int kvh, int KVH, int L, int i0, int i1,
            const device T* knew, const device T* vnew, const device int32_t* table, int tlen,
            int qstart, thread const Pages& pages, uint tid)
        {
            constexpr int V = sizeof(T) == 2 ? 8 : 4;
            constexpr int DV = D / V;
            const int total = (i1 - i0 + 1) * DV;
            const int p0 = (qstart + i0) / S;
            const int p1 = (qstart + i1) / S;
            if (p0 == p1) {
                const int entry = table[p0 % tlen];
                if (!pages.holds(entry)) return;
                device T* kp = const_cast<device T*>(pages.key_page(entry)) + (size_t)kvh * S * D;
                device T* vp = const_cast<device T*>(pages.value_page(entry)) + (size_t)kvh * S * D;
                const int slot0 = (qstart + i0) % S;
                for (int idx = (int)tid; idx < total; idx += TGT) {
                    const int di = idx / DV;
                    const int e = (idx % DV) * V;
                    const size_t dst = (size_t)(slot0 + di) * D + e;
                    const size_t src = (size_t)io_row<TM>(b, kvh, i0 + di, KVH, L) * D + e;
                    *reinterpret_cast<device uint4*>(kp + dst) =
                        *reinterpret_cast<const device uint4*>(knew + src);
                    *reinterpret_cast<device uint4*>(vp + dst) =
                        *reinterpret_cast<const device uint4*>(vnew + src);
                }
                return;
            }
            for (int idx = (int)tid; idx < total; idx += TGT) {
                const int i = i0 + idx / DV;
                const int e = (idx % DV) * V;
                const int pos = qstart + i;
                const int entry = table[(pos / S) % tlen];
                if (!pages.holds(entry)) continue;
                const int slot = pos % S;
                const size_t dst = ((size_t)kvh * S + slot) * D + e;
                const size_t src = (size_t)io_row<TM>(b, kvh, i, KVH, L) * D + e;
                *reinterpret_cast<device uint4*>(const_cast<device T*>(pages.key_page(entry)) + dst) =
                    *reinterpret_cast<const device uint4*>(knew + src);
                *reinterpret_cast<device uint4*>(const_cast<device T*>(pages.value_page(entry)) + dst) =
                    *reinterpret_cast<const device uint4*>(vnew + src);
            }
        }

        // 4x4 uint in-warp transpose across the 4 `fc.x` (`sub = (b3<<1)|b0`) lanes sharing `fc.y`.
        // Maps contiguous 32-element `uint4` loads (`q_row + (c0 + sub)*8`) to `ci = 0..3`.
        inline uint4 transpose_q4(uint4 q, uint lane) {
            const bool p0 = (lane & 1u) != 0u;
            const bool p1 = (lane & 8u) != 0u;
            const uint s0 = simd_shuffle_xor(p0 ? q.x : q.y, ushort(1));
            const uint s1 = simd_shuffle_xor(p0 ? q.z : q.w, ushort(1));
            const uint a0 = p0 ? s0 : q.x;
            const uint a1 = p0 ? q.y : s0;
            const uint a2 = p0 ? s1 : q.z;
            const uint a3 = p0 ? q.w : s1;
            const uint t0 = simd_shuffle_xor(p1 ? a0 : a2, ushort(8));
            const uint t1 = simd_shuffle_xor(p1 ? a1 : a3, ushort(8));
            return uint4(p1 ? t0 : a0, p1 ? t1 : a1, p1 ? a2 : t0, p1 ? a3 : t1);
        }

        // 8x8 16-bit in-warp transpose across the 8 `fc.y` (`b4,b2,b1`) lanes sharing `fc.x` (`sub`).
        // Maps contiguous `uint4` loads of `K[fc.x + (fc.y & 1), (c0 + (fc.y >> 1))*8 .. +7]`
        // to `out[ci] = pack2(K[fc.x, (c0+ci)*8 + fc.y], K[fc.x+1, (c0+ci)*8 + fc.y])` for `ci = 0..3`.
        inline uint4 transpose_k4(uint4 k, uint lane) {
            const bool p1 = (lane & 2u) != 0u;
            const uint send0 = p1 ? ((k.x & 0xFFFFu) | (k.y << 16)) : ((k.x >> 16) | (k.y & 0xFFFF0000u));
            const uint send1 = p1 ? ((k.z & 0xFFFFu) | (k.w << 16)) : ((k.z >> 16) | (k.w & 0xFFFF0000u));
            const uint r0 = simd_shuffle_xor(send0, ushort(2));
            const uint r1 = simd_shuffle_xor(send1, ushort(2));
            const uint a0 = p1 ? ((r0 & 0xFFFFu) | (k.x & 0xFFFF0000u)) : ((k.x & 0xFFFFu) | (r0 << 16));
            const uint a1 = p1 ? ((r0 >> 16) | (k.y & 0xFFFF0000u)) : ((k.y & 0xFFFFu) | (r0 & 0xFFFF0000u));
            const uint a2 = p1 ? ((r1 & 0xFFFFu) | (k.z & 0xFFFF0000u)) : ((k.z & 0xFFFFu) | (r1 << 16));
            const uint a3 = p1 ? ((r1 >> 16) | (k.w & 0xFFFF0000u)) : ((k.w & 0xFFFFu) | (r1 & 0xFFFF0000u));
            const bool p2 = (lane & 4u) != 0u;
            const uint u0 = simd_shuffle_xor(p2 ? a0 : a1, ushort(4));
            const uint u1 = simd_shuffle_xor(p2 ? a2 : a3, ushort(4));
            const uint b0 = p2 ? u0 : a0, b1 = p2 ? a1 : u0;
            const uint b2 = p2 ? u1 : a2, b3 = p2 ? a3 : u1;
            const bool p4 = (lane & 16u) != 0u;
            const uint v0 = simd_shuffle_xor(p4 ? b0 : b2, ushort(16));
            const uint v1 = simd_shuffle_xor(p4 ? b1 : b3, ushort(16));
            return uint4(p4 ? v0 : b0, p4 ? v1 : b1, p4 ? b2 : v0, p4 ? b3 : v1);
        }

        // Single-page QK^T + relative position bias + causal/window mask + row max
        // for 8-simdgroup split-phase kernels (QPT <= 2, QPT * GQA <= 8).
        // Zero live output-accumulator registers; 0-ULP bit-identical to bias_softmax.
        template <int NF, int REL, int DREL, int BIAS, int D, int GQA, int QK_U, bool U4_KQ = false, typename T, typename PT>
        inline float page_qk_bias_tmax(
            thread frag& s0, thread frag& s1, int kp0, bool is_fast, int kstr,
            const device T* kpage, const device T* kn, int dense_stride,
            const device T* qptr, float sc_l2e,
            int q0, bool has_second, int qpos, int lo, int qstart, int base, int L,
            const device T* rel_ptr, bool present, const device PT* proj, uint lane,
            int sib_skip_k = -1, int sib_self_k = -1, bool sib_lane = true)
        {
            const short2 fc = frag_coord(lane);
            s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (is_fast) {
                if constexpr (U4_KQ && sizeof(T) == 2 && (NF % 4 == 0)) {
                    const device T* q_row = qptr - fc.x;
                    const int sub = fc.x >> 1;
                    const device T* kp0_row = kpage + (size_t)(fc.x + (fc.y & 1)) * kstr + (fc.y >> 1) * 8;
                    const device T* kp1_row = kp0_row + (size_t)8 * kstr;
                    #pragma clang loop unroll(disable)
                    for (int c0 = 0; c0 < NF; c0 += 4) {
                        const uint4 q4_raw = *reinterpret_cast<const device uint4*>(q_row + (c0 + sub) * 8);
                        const uint4 k0_raw = *reinterpret_cast<const device uint4*>(kp0_row + c0 * 8);
                        const uint4 k1_raw = *reinterpret_cast<const device uint4*>(kp1_row + c0 * 8);
                        const uint4 qt = transpose_q4(q4_raw, lane);
                        const uint4 k0t = transpose_k4(k0_raw, lane);
                        const uint4 k1t = transpose_k4(k1_raw, lane);
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < 4; ci++) {
                            const vec<T, 2> qv = as_type<vec<T, 2>>(qt[ci]);
                            const vec<T, 2> kv0 = as_type<vec<T, 2>>(k0t[ci]);
                            const vec<T, 2> kv1 = as_type<vec<T, 2>>(k1t[ci]);
                            frag qc, kt0, kt1;
                            set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                            set_frag(kt0, float(kv0[0]), float(kv0[1]));
                            simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                            set_frag(kt1, float(kv1[0]), float(kv1[1]));
                            simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                        }
                    }
                } else {
                    const device T* kp0_ptr = kpage + (size_t)fc.x * kstr + fc.y;
                    const device T* kp1_ptr = kp0_ptr + (size_t)8 * kstr;
                    constexpr int U = (NF >= QK_U && NF % QK_U == 0) ? QK_U : NF;
                    #pragma clang loop unroll(disable)
                    for (int c0 = 0; c0 < NF; c0 += U) {
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < U; ci++) {
                            const int c = c0 + ci;
                            const vec<T, 2> qv = *reinterpret_cast<const device vec<T, 2>*>(qptr + c * 8);
                            frag qc, kt0, kt1;
                            set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                            set_frag(kt0, float(kp0_ptr[c * 8]), float(kp0_ptr[c * 8 + kstr]));
                            simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                            set_frag(kt1, float(kp1_ptr[c * 8]), float(kp1_ptr[c * 8 + kstr]));
                            simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                        }
                    }
                }
            } else {
                const int p00 = kp0 + fc.x, p01 = p00 + 1, p10 = p00 + 8, p11 = p10 + 1;
                const bool ok00 = p00 >= base && p00 < qstart + L, ok01 = p01 >= base && p01 < qstart + L;
                const bool ok10 = p10 >= base && p10 < qstart + L, ok11 = p11 >= base && p11 < qstart + L;
                const device T* k00 = p00 >= qstart ? (kn + (size_t)(p00 - qstart) * dense_stride + fc.y) : (kpage + (size_t)fc.x * D + fc.y);
                const device T* k01 = p01 >= qstart ? (kn + (size_t)(p01 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 1) * D + fc.y);
                const device T* k10 = p10 >= qstart ? (kn + (size_t)(p10 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 8) * D + fc.y);
                const device T* k11 = p11 >= qstart ? (kn + (size_t)(p11 - qstart) * dense_stride + fc.y) : (kpage + (size_t)(fc.x + 9) * D + fc.y);
                #pragma clang loop unroll(disable)
                for (int c = 0; c < NF; c++) {
                    const vec<T, 2> qv = *reinterpret_cast<const device vec<T, 2>*>(qptr + c * 8);
                    frag qc, kt0, kt1;
                    set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                    set_frag(kt0, ok00 ? float(k00[c * 8]) : 0.0f, ok01 ? float(k01[c * 8]) : 0.0f);
                    simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                    set_frag(kt1, ok10 ? float(k10[c * 8]) : 0.0f, ok11 ? float(k11[c * 8]) : 0.0f);
                    simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                }
            }
            const int dbase = q0 - kp0 - 15;
            const bool has_self = (sib_self_k >= kp0 && sib_self_k < kp0 + 16);
            if (BIAS == 1 && (dbase < REL || has_self)) {
                frag a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                frag a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                frag a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const bool all_in = !has_self && (dbase >= 0 && dbase + 15 + (has_second ? 1 : 0) < REL);
                const int d_extra = q0 - kp0 + 1;
                constexpr int NKC = (DREL + 7) / 8;
                _Pragma("clang loop unroll(full)")
                for (int kc = 0; kc < NKC; kc++) {
                    const int rt = kc * 8 + fc.x;
                    float r0 = 0.0f, r1 = 0.0f;
                    if (DREL == 16) {
                        const vec<T, 2> rv = present ? *reinterpret_cast<const device vec<T, 2>*>(rel_ptr + rt) : vec<T, 2>(T(0));
                        r0 = float(rv[0]) * kLog2e;
                        r1 = float(rv[1]) * kLog2e;
                    } else if (present) {
                        r0 = (rt < DREL) ? float(rel_ptr[rt]) * kLog2e : 0.0f;
                        r1 = (rt + 1 < DREL) ? float(rel_ptr[rt + 1]) * kLog2e : 0.0f;
                    }
                    frag rf; set_frag(rf, r0, r1);
                    const int kr = kc * 8 + fc.y;
                    const bool live = (DREL == 16) || (kr < DREL);
                    const device PT* pr = proj + ((DREL == 16) ? kr : min(kr, DREL - 1)) * REL;
                    if (all_in) {
                        const int d0a = q0 - (kp0 + fc.x);
                        const int d0b = d0a - 8;
                        frag pfr0, pfr1;
                        set_frag(pfr0, live ? float(pr[d0a]) : 0.0f, live ? float(pr[d0a - 1]) : 0.0f);
                        simdgroup_multiply_accumulate(a0, rf, pfr0, a0);
                        set_frag(pfr1, live ? float(pr[d0b]) : 0.0f, live ? float(pr[d0b - 1]) : 0.0f);
                        simdgroup_multiply_accumulate(a1, rf, pfr1, a1);
                        if (has_second) {
                            frag pfr2;
                            set_frag(pfr2, (live && fc.x == 0) ? float(pr[d_extra]) : 0.0f, 0.0f);
                            simdgroup_multiply_accumulate(a2, rf, pfr2, a2);
                        }
                    } else {
                        int d0a = q0 - (kp0 + fc.x), d1a = d0a - 1;
                        int d0b = d0a - 8, d1b = d0b - 1;
                        if (has_self) {
                            const int kx = kp0 + fc.x;
                            if (kx == sib_self_k) d0a = 0;
                            if (kx + 1 == sib_self_k) d1a = 0;
                            if (kx + 8 == sib_self_k) d0b = 0;
                            if (kx + 9 == sib_self_k) d1b = 0;
                        }
                        frag pfr0, pfr1;
                        set_frag(pfr0, (live && uint(d0a) < uint(REL)) ? float(pr[d0a]) : 0.0f,
                                       (live && uint(d1a) < uint(REL)) ? float(pr[d1a]) : 0.0f);
                        simdgroup_multiply_accumulate(a0, rf, pfr0, a0);
                        set_frag(pfr1, (live && uint(d0b) < uint(REL)) ? float(pr[d0b]) : 0.0f,
                                       (live && uint(d1b) < uint(REL)) ? float(pr[d1b]) : 0.0f);
                        simdgroup_multiply_accumulate(a1, rf, pfr1, a1);
                        if (has_second) {
                            frag pfr2;
                            set_frag(pfr2, (live && fc.x == 0 && uint(d_extra) < uint(REL)) ? float(pr[d_extra]) : 0.0f, 0.0f);
                            simdgroup_multiply_accumulate(a2, rf, pfr2, a2);
                        }
                    }
                }
                float b00 = a0.thread_elements()[0], b01 = a0.thread_elements()[1];
                float b10 = a1.thread_elements()[0], b11 = a1.thread_elements()[1];
                if (has_second) {
                    const ushort prev_lane = ushort((fc.x == 0 || fc.x == 4) ? (lane ^ 9u) : (lane ^ 1u));
                    const float sh0 = simd_shuffle(b01, prev_lane);
                    const float sh1 = simd_shuffle(b11, prev_lane);
                    if (fc.y >= GQA) {
                        const float nb00 = (fc.x == 0) ? a2.thread_elements()[0] : sh0;
                        const float nb01 = b00;
                        const float nb10 = (fc.x == 0) ? sh0 : sh1;
                        const float nb11 = b10;
                        b00 = nb00; b01 = nb01; b10 = nb10; b11 = nb11;
                    }
                }
                if (__builtin_expect(!has_self, 1)) {
                    const int d00 = qpos - (kp0 + fc.x);
                    if (uint(d00) < uint(REL)) s0.thread_elements()[0] += b00;
                    if (uint(d00 - 1) < uint(REL)) s0.thread_elements()[1] += b01;
                    if (uint(d00 - 8) < uint(REL)) s1.thread_elements()[0] += b10;
                    if (uint(d00 - 9) < uint(REL)) s1.thread_elements()[1] += b11;
                } else {
                    const int k00 = kp0 + fc.x;
                    const int d00 = (k00 == sib_self_k) ? 0 : (qpos - k00);
                    const int d01 = (k00 + 1 == sib_self_k) ? 0 : (qpos - (k00 + 1));
                    const int d10 = (k00 + 8 == sib_self_k) ? 0 : (qpos - (k00 + 8));
                    const int d11 = (k00 + 9 == sib_self_k) ? 0 : (qpos - (k00 + 9));
                    if (uint(d00) < uint(REL)) s0.thread_elements()[0] += b00;
                    if (uint(d01) < uint(REL)) s0.thread_elements()[1] += b01;
                    if (uint(d10) < uint(REL)) s1.thread_elements()[0] += b10;
                    if (uint(d11) < uint(REL)) s1.thread_elements()[1] += b11;
                }
            }
            const int k00 = kp0 + fc.x;
            if (__builtin_expect(sib_skip_k < 0 || kp0 + 16 <= sib_skip_k, 1)) {
                s0.thread_elements()[0] = (qpos >= 0 && k00 >= lo && k00 <= qpos) ? s0.thread_elements()[0] : -INFINITY;
                s0.thread_elements()[1] = (qpos >= 0 && k00 + 1 >= lo && k00 + 1 <= qpos) ? s0.thread_elements()[1] : -INFINITY;
                s1.thread_elements()[0] = (qpos >= 0 && k00 + 8 >= lo && k00 + 8 <= qpos) ? s1.thread_elements()[0] : -INFINITY;
                s1.thread_elements()[1] = (qpos >= 0 && k00 + 9 >= lo && k00 + 9 <= qpos) ? s1.thread_elements()[1] : -INFINITY;
            } else {
                // Only the sibling query's lanes skip the rejected key and see their own key.
                const int m_skip = sib_lane ? sib_skip_k : -1, m_self = sib_lane ? sib_self_k : -1;
                s0.thread_elements()[0] = (qpos >= 0 && k00 >= lo && ((k00 <= qpos && k00 != m_skip) || k00 == m_self)) ? s0.thread_elements()[0] : -INFINITY;
                s0.thread_elements()[1] = (qpos >= 0 && k00 + 1 >= lo && ((k00 + 1 <= qpos && k00 + 1 != m_skip) || k00 + 1 == m_self)) ? s0.thread_elements()[1] : -INFINITY;
                s1.thread_elements()[0] = (qpos >= 0 && k00 + 8 >= lo && ((k00 + 8 <= qpos && k00 + 8 != m_skip) || k00 + 8 == m_self)) ? s1.thread_elements()[0] : -INFINITY;
                s1.thread_elements()[1] = (qpos >= 0 && k00 + 9 >= lo && ((k00 + 9 <= qpos && k00 + 9 != m_skip) || k00 + 9 == m_self)) ? s1.thread_elements()[1] : -INFINITY;
            }
            float tmax = max(max(s0.thread_elements()[0], s0.thread_elements()[1]), max(s1.thread_elements()[0], s1.thread_elements()[1]));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            return tmax;
        }

        } // namespace ink2

        """#

    /// Split kernel (decode and verification). One threadgroup per
    /// (row, kv head, query group of QPT queries, partition); each simdgroup
    /// holds 8 of the group's (query, head) pairs. The split pass publishes each
    /// partition's state for the merge pass.
    static let splitBody = splitCore + "\n" + splitEpilogue

    /// The split kernel with the merge in the same dispatch: each threadgroup
    /// publishes its partition's state to the plan's workspace and counts in;
    /// the last threadgroup of a (row, kv head, query group) to arrive merges
    /// the group's partitions exactly as the merge pass does. No threadgroup
    /// waits for another. Up to `FUSED_PARTS` partitions per query.
    static let fusedBody = splitCore + "\n" + fusedEpilogue

    /// The split kernel up to its partition state.
    static let splitCore = #"""
            constexpr int NF = D / 8;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const int L = TM ? q_shape[1] : q_shape[2];
            const int QH = TM ? q_shape[2] : q_shape[1];
            const int KVH = TM ? knew_shape[2] : knew_shape[1];
            PAGES_DECL
            const int NQG = (L + QPT - 1) / QPT;
            const int kvh = threadgroup_position_in_grid.x / NQG;
            const int qg = threadgroup_position_in_grid.x % NQG;
            ITEM_DECL
            const int maxp = tables_shape[1];
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                && thread_position_in_grid.z == 0) {
                fence[0] = wfence[0] + 1;
            }
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0];
            const int base = info[1];
            const int tlen = info[2];
            const int window = info[3];
            const int i0 = qg * QPT;
            const int i1 = min(L, i0 + QPT) - 1;
            if (HAS_WRITE && z == 0) {
                ink2::write_new_tokens<T, S, D, 32 * NB * PSUB, TM>(
                    b, kvh, KVH, L, i0, i1, knew, vnew, tables + (size_t)b * maxp, tlen, qstart,
                    pages, tid);
            }
            // PSUB == 2: simdgroups NB .. 2 NB - 1 take the second half of the
            // partition for blocks 0 .. NB - 1; PSUB == 1: one simdgroup per block
            // takes both halves in order. Same bits either way.
            const int bi = (int)sg % NB;
            const int half_index = PSUB == 2 ? (int)sg / NB : 0;
            const int pairs = (i1 - i0 + 1) * GQA;
            const int pair0 = bi * 8;
            // A fused launch's threadgroups all count in, so none returns early:
            // simdgroups without rows or keys in the partition stay inactive.
            bool active = pair0 < pairs;
            const int p = ink2::lowest_key(qstart, base, window) / PTOK + z;
            using RelT = decltype(ink2::elem_type_val(rel));
            ink2::SplitBlock<RelT> blk;
            ink2::frag blk_o[NF];
            const short2 fc = ink2::frag_coord(lane);
            int klo = 1;
            int khi = 0;
            if (active) {
                const int pair = pair0 + fc.y;
                const bool present = pair < pairs && i0 + pair / GQA < L;
                const int i = i0 + pair / GQA;
                const int h = kvh * GQA + pair % GQA;
                const uint row = present ? ink2::io_row<TM>(b, h, i, QH, L) : 0u;
                blk.qpos = present ? qstart + i : -1;
                blk.lo = present ? ink2::lowest_key(qstart + i, base, window) : 0;
                const int last_pair = min(pair0 + 7, pairs - 1);
                const int i_first = i0 + pair0 / GQA;
                const int i_last = min(L - 1, i0 + last_pair / GQA);
                blk.qpos_first = qstart + i_first;
                blk.same_qpos = (i_first == i_last);
                const int lo_first = ink2::lowest_key(qstart + i_first, base, window);
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 2; c++) {
                    const int t = c * 8 + fc.x;
                    blk.r[c] = (BIAS == 1 && present)
                        ? vec<RelT, 2>(
                            t < DREL ? rel[(size_t)row * DREL + t] : RelT(0),
                            t + 1 < DREL ? rel[(size_t)row * DREL + t + 1] : RelT(0))
                        : vec<RelT, 2>(RelT(0));
                }
                klo = max(p * PTOK, lo_first);
                khi = min((p + 1) * PTOK - 1, qstart + i_last);
            }
            active = active && klo <= khi;
            if (active) ink2::reset_accum<NF>(blk.m, blk.l, blk_o);
            const int qpair = pair0 + fc.y;
            const bool qpres = active && qpair < pairs && i0 + qpair / GQA < L;
            const device T* qptr = qpres
                ? q + (size_t)ink2::io_row<TM>(b, kvh * GQA + qpair % GQA, i0 + qpair / GQA, QH, L) * D + fc.x
                : q + fc.x;
            const float sc_l2e = as_type<float>(info[4]);
            constexpr int HALF = PTOK / 2;
            // Direct L1-cached K/V reads eliminate staging buffers and per-page
            // barriers: TG memory holds only the half-partition handoff (4.35 KB
            // for NB=1, 8.70 KB for NB=2, also aliased by fused arrival flag).
            constexpr int HOLD = (NF * 2 + 2) * 32;
            threadgroup float xfer_buf[NB * HOLD];
            const device int32_t* table = tables + (size_t)b * maxp;
            const size_t head = (size_t)kvh * S * D;
            for (int h = half_index; h < (PSUB == 2 ? half_index + 1 : 2); h++) {
                if (PSUB == 1 && h == 1 && active) {
                    threadgroup float* hslot = xfer_buf + bi * HOLD;
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        hslot[(c * 2) * 32 + lane] = blk_o[c].thread_elements()[0];
                        hslot[(c * 2 + 1) * 32 + lane] = blk_o[c].thread_elements()[1];
                    }
                    hslot[(NF * 2) * 32 + lane] = blk.m;
                    hslot[(NF * 2 + 1) * 32 + lane] = blk.l;
                    ink2::reset_accum<NF>(blk.m, blk.l, blk_o);
                }
                const int hlo = max(klo, p * PTOK + h * HALF);
                const int hhi = min(khi, p * PTOK + (h + 1) * HALF - 1);
                if (active && hlo <= hhi) {
                    const int kp_beg = (hlo / S) * S;
                    const int kp_end = (hhi / S) * S;
                    const int fast_beg = max(kp_beg, ((base + S - 1) / S) * S);
                    const int fast_end = min(kp_end, (qstart / S - 1) * S);
                    // Leading partial page straddling `base` (at most 1 page since hlo >= base).
                    if (kp_beg < fast_beg) {
                        const int page = ink2::page_of(table, kp_beg, S, tlen, qstart, base);
                        const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                        const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                        ink2::direct_boundary_tile<NF, REL, DREL, BIAS, QPT, D>(
                            blk, blk_o, pages.key_page(page) + head, pages.value_page(page) + head,
                            kn, vn, TM ? KVH * D : D, qptr, sc_l2e, kp_beg, qstart, base, L, proj, lane);
                    }
                    // Interior fully-cached pages: unpredicated L1-cached K/V streams.
                    for (int kp0 = fast_beg; kp0 <= fast_end; kp0 += S) {
                        const int page = table[(kp0 / S) % tlen];
                        ink2::direct_cached_tile<NF, REL, DREL, BIAS, QPT, D>(
                            blk, blk_o, pages.key_page(page) + head, pages.value_page(page) + head,
                            qptr, sc_l2e, kp0, proj, lane);
                    }
                    // Trailing boundary pages straddling `qstart` or reading new K/V.
                    const int trail_beg = max(fast_beg, fast_end + S);
                    if (trail_beg <= kp_end) {
                        const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                        const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                        for (int kp0 = trail_beg; kp0 <= kp_end; kp0 += S) {
                            const int page = ink2::page_of(table, kp0, S, tlen, qstart, base);
                            ink2::direct_boundary_tile<NF, REL, DREL, BIAS, QPT, D>(
                                blk, blk_o, pages.key_page(page) + head, pages.value_page(page) + head,
                                kn, vn, TM ? KVH * D : D, qptr, sc_l2e, kp0, qstart, base, L, proj, lane);
                        }
                    }
                }
            }
            const int e_bi = (int)sg % NB;
            const int e_half = PSUB == 2 ? (int)sg / NB : 0;
            const int e_pair0 = e_bi * 8;
            threadgroup float* xfer = xfer_buf + e_bi * HOLD;
            if (PSUB == 1) {
                if (active) {
                    // Second half (in blk) into the first (in xfer): first half runs.
                    float m0 = xfer[(NF * 2) * 32 + lane];
                    float l0 = xfer[(NF * 2 + 1) * 32 + lane];
                    float ma, mw;
                    ink2::merge_partition_scalars(m0, l0, blk.m, blk.l, ma, mw);
                    blk.m = m0;
                    blk.l = l0;
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        blk_o[c].thread_elements()[0] = ink2::merge_value(
                            xfer[(c * 2) * 32 + lane], blk_o[c].thread_elements()[0], ma, mw);
                        blk_o[c].thread_elements()[1] = ink2::merge_value(
                            xfer[(c * 2 + 1) * 32 + lane], blk_o[c].thread_elements()[1], ma, mw);
                    }
                }
            } else {
                // Single-barrier handoff from second-half simdgroup to first-half.
                if (e_half == 1 && active) {
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        xfer[(c * 2) * 32 + lane] = blk_o[c].thread_elements()[0];
                        xfer[(c * 2 + 1) * 32 + lane] = blk_o[c].thread_elements()[1];
                    }
                    xfer[(NF * 2) * 32 + lane] = blk.m;
                    xfer[(NF * 2 + 1) * 32 + lane] = blk.l;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (e_half == 0 && active) {
                    float ma, mw;
                    ink2::merge_partition_scalars(
                        blk.m, blk.l, xfer[(NF * 2) * 32 + lane],
                        xfer[(NF * 2 + 1) * 32 + lane], ma, mw);
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        blk_o[c].thread_elements()[0] = ink2::merge_value(
                            blk_o[c].thread_elements()[0], xfer[(c * 2) * 32 + lane], ma, mw);
                        blk_o[c].thread_elements()[1] = ink2::merge_value(
                            blk_o[c].thread_elements()[1], xfer[(c * 2 + 1) * 32 + lane], ma, mw);
                    }
                }
                // Only the first-half simdgroup publishes.
                active = active && e_half == 0;
            }
            const device int32_t* e_info = rowinfo + b * 8;
            const int e_qstart = e_info[0];
            const int e_base = e_info[1];
            const int e_window = e_info[3];
            const int pfirst = ink2::lowest_key(e_qstart, e_base, e_window) / PTOK;
            const int ep = pfirst + z;
            // This lane's row meets the partition: it publishes the state.
            const bool publish =
                active && blk.qpos >= 0 && blk.lo <= (ep + 1) * PTOK - 1 && blk.qpos >= ep * PTOK;
        """#

    static let splitEpilogue = #"""
            if (publish) {
                const int pair = e_pair0 + fc.y;
                const int e_L = TM ? q_shape[1] : q_shape[2];
                const int e_QH = TM ? q_shape[2] : q_shape[1];
                const int e_NQG = (e_L + QPT - 1) / QPT;
                const int e_kvh = threadgroup_position_in_grid.x / e_NQG;
                const int e_i0 = (threadgroup_position_in_grid.x % e_NQG) * QPT;
                const int i = e_i0 + pair / GQA;
                const int h = e_kvh * GQA + pair % GQA;
                // Every slot's D values first, then every slot's m and l.
                const size_t slot = ((size_t)(b * e_QH + h) * e_L + i) * maxparts + z;
                const size_t slots = (size_t)nrows * e_QH * e_L * maxparts;
                device float* dst = partials + slot * D;
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < NF; c++) {
                    *reinterpret_cast<device float2*>(dst + c * 8 + fc.x) =
                        float2(blk_o[c].thread_elements()[0], blk_o[c].thread_elements()[1]);
                }
                if (fc.x == 0) {
                    *reinterpret_cast<device float2*>(partials + slots * D + slot * 2) =
                        float2(blk.m, blk.l);
                }
            }
            // Every thread reaches this point. Element stores keep the
            // threadgroupBytes model exact.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(xfer_buf, NB * HOLD, tid, 32 * NB * PSUB);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """#

    static let fusedEpilogue = #"""
            // Global split workspace inside `work` (total size `total_groups * (QPT*GQA) * maxparts * (D+2)`):
            // all D-vectors first (256B-aligned), then all (m, l) pairs (8B-aligned); coherent(device) float2/float4 IO.
            (void)maxparts; (void)nrows;
            const int e_b = threadgroup_position_in_grid.y, e_z = threadgroup_position_in_grid.z;
            const int e_maxparts = threadgroups_per_grid.z;
            const int total_groups = (int)threadgroups_per_grid.y * (int)threadgroups_per_grid.x;
            const int gid = e_b * (int)threadgroups_per_grid.x + (int)threadgroup_position_in_grid.x;
            const size_t grp_slots = (size_t)(QPT * GQA) * e_maxparts;
            device coherent(device) float* wcoh = reinterpret_cast<device coherent(device) float*>(work);
            device coherent(device) float* vbase = wcoh + (size_t)gid * grp_slots * D;
            device coherent(device) float* mlbase = wcoh + (size_t)total_groups * grp_slots * D + (size_t)gid * grp_slots * 2;
            if (publish) {
                const size_t sidx = (size_t)(e_pair0 + fc.y) * e_maxparts + e_z;
                device coherent(device) float* dst = vbase + sidx * D;
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < NF; c++) {
                    *reinterpret_cast<device coherent(device) float2*>(dst + c * 8 + fc.x) =
                        float2(blk_o[c].thread_elements()[0], blk_o[c].thread_elements()[1]);
                }
                if (fc.x == 0) *reinterpret_cast<device coherent(device) float2*>(mlbase + sidx * 2) = float2(blk.m, blk.l);
            }
            threadgroup uint* arrival = reinterpret_cast<threadgroup uint*>(xfer_buf);
            device atomic_uint* counter = reinterpret_cast<device atomic_uint*>(counters) + gid;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                arrival[0] = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool last = arrival[0] == uint(e_maxparts - 1);
            // Every thread reaches this point. Element stores keep the
            // threadgroupBytes model exact.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(xfer_buf, NB * HOLD, tid, 32 * NB * PSUB);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The whole threadgroup returns here, after its threadgroup memory is zeroed.
            if (!last) return;
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
            // Parallel merge: TPP=16 for single-query (1 wave, 2x threads active, half V4), TPP=8 otherwise.
            constexpr int TPP = (QPT == 1 && (32 * NB * PSUB) >= GQA * 16) ? 16 : 8;
            constexpr int EPT = D / TPP, V4 = EPT / 4, SUBS = (32 * NB * PSUB) / TPP, MCHUNK = 2;
            constexpr int ML_PER_LANE = (FUSED_PARTS + TPP - 1) / TPP;
            static_assert(ML_PER_LANE <= 2, "fused8Body parallel merge assumes ML_PER_LANE <= 2");
            const int sub_id = (int)tid / TPP, sub_lane = (int)tid % TPP;
            const ushort sg_base = ushort((int)lane & ~(TPP - 1));
            const int e_L = TM ? q_shape[1] : q_shape[2], e_QH = TM ? q_shape[2] : q_shape[1];
            const int e_NQG = (e_L + QPT - 1) / QPT;
            const int e_kvh = threadgroup_position_in_grid.x / e_NQG;
            const int e_i0 = (threadgroup_position_in_grid.x % e_NQG) * QPT;
            const int e_pairs = (min(e_L, e_i0 + QPT) - e_i0) * GQA;
            for (int pair = sub_id; pair < e_pairs; pair += SUBS) {
                const int i = e_i0 + pair / GQA, h = e_kvh * GQA + pair % GQA;
                const int qpos = e_qstart + i, lo = ink2::lowest_key(qpos, e_base, e_window);
                const int pbeg = lo / PTOK - pfirst, np = qpos / PTOK - lo / PTOK + 1;
                const size_t s0 = (size_t)pair * e_maxparts + pbeg;
                const float sink_val = float(sinks[ink2::io_row<TM>(e_b, h, i, e_QH, e_L)]);
                float pm[ML_PER_LANE], pl[ML_PER_LANE];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < ML_PER_LANE; u++) {
                    const int pidx = u * TPP + sub_lane;
                    if (pidx < np) {
                        const float2 ml = *reinterpret_cast<const device coherent(device) float2*>(mlbase + (s0 + (size_t)pidx) * 2);
                        pm[u] = ml.x; pl[u] = ml.y;
                    } else { pm[u] = -FLT_MAX; pl[u] = 0.0f; }
                }
                float m = -FLT_MAX, l = 0.0f;
                float4 o[V4]; _Pragma("clang loop unroll(full)") for (int v = 0; v < V4; v++) o[v] = float4(0.0f);
                const int limit = min(np, FUSED_PARTS);
                for (int k0 = 0; k0 < limit; k0 += MCHUNK) {
                    float4 pv[MCHUNK][V4];
                    _Pragma("clang loop unroll(full)")
                    for (int k = 0; k < MCHUNK; k++) {
                        const device coherent(device) float4* psrc =
                            reinterpret_cast<const device coherent(device) float4*>(vbase + (s0 + (size_t)(k0 + k)) * D) + sub_lane;
                        _Pragma("clang loop unroll(full)")
                        for (int v = 0; v < V4; v++) pv[k][v] = (k0 + k < limit) ? psrc[v * TPP] : float4(0.0f);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int k = 0; k < MCHUNK; k++) {
                        const int ki = k0 + k;
                        if (ki < limit) {
                            const ushort src_lane = sg_base + ushort(ki & (TPP - 1));
                            const float mp = (ML_PER_LANE == 1 || ki < TPP) ? simd_shuffle(pm[0], src_lane) : simd_shuffle(pm[1], src_lane);
                            const float lp = (ML_PER_LANE == 1 || ki < TPP) ? simd_shuffle(pl[0], src_lane) : simd_shuffle(pl[1], src_lane);
                            float a, w;
                            ink2::merge_partition_scalars(m, l, mp, lp, a, w);
                            _Pragma("clang loop unroll(full)")
                            for (int v = 0; v < V4; v++) o[v] = fma(pv[k][v], w, o[v] * a);
                        }
                    }
                }
                const float2 f = ink2::sink_factors(m, l, sink_val);
                device vec<T, 4>* orow = reinterpret_cast<device vec<T, 4>*>(out + ((size_t)(e_b * e_L + i) * e_QH + h) * D) + sub_lane;
                _Pragma("clang loop unroll(full)")
                for (int v = 0; v < V4; v++) {
                    orow[v * TPP] = vec<T, 4>(
                        T(ink2::finish_value(o[v].x, f)), T(ink2::finish_value(o[v].y, f)),
                        T(ink2::finish_value(o[v].z, f)), T(ink2::finish_value(o[v].w, f)));
                }
            }
        """#

    /// Merge pass of the split kernel: one simdgroup per (query, head, row).
    static let mergeBody = #"""
            constexpr int EPT = D / 32;
            const uint lane = thread_index_in_simdgroup;
            const int QH = partials_shape[1];
            const int L = partials_shape[2];
            const int maxparts = partials_shape[3];
            const int h = threadgroup_position_in_grid.x;
            const int i = threadgroup_position_in_grid.y;
            const int b = threadgroup_position_in_grid.z;
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0];
            const int base = info[1];
            const int window = info[3];
            const int qpos = qstart + i;
            // The sibling's window starts at its logical position, but its own
            // key is written at its physical position.
            // The sibling is the last row (2 of 3 or 3 of 4) at logical slot qstart + 1 (flag 1,
            // root fork) or qstart + 2 (flag 2, depth-1 fork, L == 4).
            const bool sib_row = SIBLING_TILE && (L == 3 || L == 4) && i == L - 1 && info[7] != 0;
            const int logical_qpos = sib_row ? qstart + min(int(info[7]), L - 2) : qpos;
            const int lo = ink2::lowest_key(logical_qpos, base, window);
            const int pfirst = ink2::lowest_key(qstart, base, window) / PTOK;
            float m = -FLT_MAX;
            float l = 0.0f;
            vec<float, EPT> o = vec<float, EPT>(0.0f);
            // Partitions in increasing order. Vectorized loads run ahead of the merge chain:
            // lane k holds the m and l of the chunk's partition k, and each group
            // of 8 partitions' values is in registers before its merges.
            const size_t slots = (size_t)partials_shape[0] * QH * L * maxparts;
            const size_t first = ((size_t)(b * QH + h) * L + i) * maxparts + (lo / PTOK - pfirst);
            const device float* src = partials + first * D;
            const device float* meta = partials + slots * D + first * 2;
            const int np = qpos / PTOK - lo / PTOK + 1;
            for (int c0 = 0; c0 < np; c0 += 32) {
                const int n = min(32, np - c0);
                float pm = -FLT_MAX;
                float pl = 0.0f;
                if ((int)lane < n) {
                    const float2 ml = *reinterpret_cast<const device float2*>(meta + (size_t)(c0 + lane) * 2);
                    pm = ml.x;
                    pl = ml.y;
                }
                for (int k0 = 0; k0 < n; k0 += 8) {
                    vec<float, EPT> pv[8];
                    _Pragma("clang loop unroll(full)")
                    for (int k = 0; k < 8; k++) {
                        pv[k] = k0 + k < n
                            ? *reinterpret_cast<const device vec<float, EPT>*>(
                                src + (size_t)(c0 + k0 + k) * D + lane * EPT)
                            : vec<float, EPT>(0.0f);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int k = 0; k < 8; k++) {
                        if (k0 + k < n) {
                            float a;
                            float w;
                            ink2::merge_partition_scalars(
                                m, l, simd_shuffle(pm, ushort(k0 + k)), simd_shuffle(pl, ushort(k0 + k)),
                                a, w);
                            o = fma(pv[k], w, o * a);
                        }
                    }
                }
            }
            const float2 f = ink2::sink_factors(m, l, float(sinks[ink2::io_row<TM>(b, h, i, QH, L)]));
            vec<T, EPT> ov;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < EPT; e++) ov[e] = T(ink2::finish_value(o[e], f));
            *reinterpret_cast<device vec<T, EPT>*>(
                out + ((size_t)(b * L + i) * QH + h) * D + lane * EPT) = ov;
        """#

    /// Neural-accelerator helpers of the prefill kernel (MetalPerformancePrimitives
    /// `matmul2d` 16 x 32 x 16 on cooperative tensors, the fragment layout MLX's
    /// NAX kernels use).
    static let prefillHeader = #"""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        namespace na {
        using namespace metal;
        constant constexpr float kLog2e = 1.4426950408889634f;

        // 16x16 fragment layout of matmul2d's cooperative tensors (MLX NAXFrag):
        // lane holds rows fm, fm + 8 and columns fn .. fn + 3; element i = row (i >> 2) * 8, col i % 4.
        inline short2 coord(uint lane) {
            const short qid = lane >> 2;
            const short fm = (qid & 4) | ((lane >> 1) & 3);
            const short fn = ((qid & 2) | (lane & 1)) * 4;
            return short2(fn, fm);
        }

        // C(16x32) += A(16x16) * B(16x32), B given as two 16x16 fragments (TB: B is supplied transposed).
        template <typename CT, typename AT, typename BT, bool TB>
        __attribute__((always_inline)) inline void mma(thread vec<CT, 8>& c0, thread vec<CT, 8>& c1, thread const vec<AT, 8>& a,
                        thread const vec<BT, 8>& b0, thread const vec<BT, 8>& b1) {
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16, 32, 16, false, TB, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
            auto ta = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
            auto tb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
            auto tc = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, CT>();
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
            op.run(ta, tb, tc);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
        }

        // Vectorized 4-element load from relative projection table `proj[DREL, REL]`.
        template <typename T, int REL, int DREL, bool ALIGN4>
        inline vec<T, 4> load_proj4(const device T* proj, int t, int d) {
            if (ALIGN4) {
                return (t < DREL && uint(d) < uint(REL))
                    ? *reinterpret_cast<const device vec<T, 4>*>(proj + t * REL + d)
                    : vec<T, 4>(T(0));
            }
            if (t < DREL && d >= 0 && d + 3 < REL && ((d & 3) == 0)) {
                return *reinterpret_cast<const device vec<T, 4>*>(proj + t * REL + d);
            }
            vec<T, 4> v;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 4; e++) {
                v[e] = (t < DREL && uint(d + e) < uint(REL)) ? proj[t * REL + d + e] : T(0);
            }
            return v;
        }
        }  // namespace na

        """#

    /// Prefill kernel on the M5 neural accelerators. One threadgroup per (row,
    /// kv head, tile of QPT queries); each simdgroup holds 16 (query, head) rows.
    /// Its own arithmetic: every row keeps one online softmax over absolute
    /// 32-key tiles (Q K^T and P V on the accelerators, FP32 accumulation, the
    /// relative bias by R x proj on the accelerators), so a query's bits depend
    /// only on its own inputs and position: chunk- and batch-invariant, not
    /// bit-equal to the decode/verify kernels.
    ///
    /// `ringBias` (dense r8, one sequence, `QPT == 16`, `GQA == 3`, `REL == 1024`): the eight relative
    /// distances shared by consecutive key tiles live in a 16 x 40 float ring per row; each tile computes
    /// only its own 32 new distances (same MMA, same FP32 products), so the bias bits are unchanged.
    static func prefillSource(combineValueStages: Bool, ringBias: Bool = false) -> String {
        let rbLayout =
            ringBias
            ? #"""
                static_assert(DENSE_PREFILL && PREFILL_REG8 && S_IN_REG && NS == 1 && BIAS == 1);
                static_assert(QPT == 16 && GQA == 3 && BK == 32 && D == 128 && DREL == 16 && REL == 1024);
                threadgroup float4 rb[16 * 10];
                threadgroup float* scratch = reinterpret_cast<threadgroup float*>(rb);
                const int rbBase = qfirst & ~3;
                const int own0 = fc.y * 10 + 9 - fc.x / 4;
                const int own1 = own0 + 80;
            """#
            : #"""
                // The first bias product also covers the leading distances of the next key tile.
                // Keep the overlap in the same SIMD group's scratch, with no change to the MMA order.
                constexpr bool CARRY_BIAS = DENSE_PREFILL && PREFILL_REG8 && NS == 1
                    && GQA == 3 && D == 128 && QPT == 16 && DREL == 16 && REL % 4 == 0;
                constexpr int BIAS_STRIDE = CARRY_BIAS ? 40 : 32;
                threadgroup float scratch_all[NS * 16 * BIAS_STRIDE];
                threadgroup float* scratch = scratch_all + sg * (16 * BIAS_STRIDE);
            """#
        let rbStep =
            ringBias
            ? #"""
                    {
                        if (k0 == 0) {
                            vec<float, 8> hi = 0.0f, unused = 0.0f;
                            vec<T, 8> p0, p1 = vec<T, 8>(T(0));
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < 2; r++) {
                                const int t = fc.y + r * 8;
                                const vec<T, 4> v0 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, rbBase + fc.x);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) p0[r * 4 + e] = v0[e];
                            }
                            na::mma<float, T, T, false>(hi, unused, rf_hoisted, p0, p1);
                            if (fc.x < 8) {
                                rb[own0 - 8] = float4(hi[3], hi[2], hi[1], hi[0]);
                                rb[own1 - 8] = float4(hi[7], hi[6], hi[5], hi[4]);
                            }
                        } else if (fc.x < 8) {
                            // Each lane transfers its own old low words before replacing them.
                            rb[own0 - 8] = rb[own0];
                            rb[own1 - 8] = rb[own1];
                        }
                        vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                        if (dbase + 32 > 0) {
                            vec<T, 8> p0, p1;
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < 2; r++) {
                                const int t = fc.y + r * 8;
                                const vec<T, 4> v0 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, dbase + fc.x);
                                const vec<T, 4> v1 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, dbase + 16 + fc.x);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) { p0[r * 4 + e] = v0[e]; p1[r * 4 + e] = v1[e]; }
                            }
                            na::mma<float, T, T, false>(a0, a1, rf_hoisted, p0, p1);
                        }
                        rb[own0] = float4(a0[3], a0[2], a0[1], a0[0]);
                        rb[own1] = float4(a0[7], a0[6], a0[5], a0[4]);
                        rb[own0 - 4] = float4(a1[3], a1[2], a1[1], a1[0]);
                        rb[own1 - 4] = float4(a1[7], a1[6], a1[5], a1[4]);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
            """#
            : #"""
                    auto bias_col = [&](int j) {
                        if constexpr (!CARRY_BIAS) return j;
                        return j < 8 ? j ^ (k0 & 32) : j >= 32 ? j ^ (k0 & 32) : j;
                    };
                    if (do_bias) {
                        if constexpr (!S_IN_REG) {
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }
                        const vec<T, 8> rf = rf_hoisted;
                        if (dbase + 32 > 0) {
                            vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                            vec<T, 8> p0, p1;
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < 2; r++) {
                                const int t = fc.y + r * 8;
                                const vec<T, 4> v0 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, dbase + fc.x);
                                const vec<T, 4> v1 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, dbase + 16 + fc.x);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) { p0[r * 4 + e] = v0[e]; p1[r * 4 + e] = v1[e]; }
                            }
                            na::mma<float, T, T, false>(a0, a1, rf, p0, p1);
                            const int d0 = dbase + fc.x;
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) {
                                const int kr0_0 = qpos0 - (d0 + e) - k0;
                                const int kr0_1 = qpos1 - (d0 + e) - k0;
                                if constexpr (CARRY_BIAS) {
                                    // Each row writes 32 consecutive keys starting 1...8 places into the tile.
                                    scratch[fc.y * BIAS_STRIDE + bias_col(kr0_0)] = a0[e];
                                    scratch[fc.y * BIAS_STRIDE + bias_col(kr0_0 - 16)] = a1[e];
                                    scratch[(fc.y + 8) * BIAS_STRIDE + bias_col(kr0_1)] = a0[4 + e];
                                    scratch[(fc.y + 8) * BIAS_STRIDE + bias_col(kr0_1 - 16)] = a1[4 + e];
                                } else {
                                    if (uint(kr0_0) < 32u) scratch[fc.y * 32 + kr0_0] = a0[e];
                                    if (uint(kr0_0 - 16) < 32u) scratch[fc.y * 32 + (kr0_0 - 16)] = a1[e];
                                    if (uint(kr0_1) < 32u) scratch[(fc.y + 8) * 32 + kr0_1] = a0[4 + e];
                                    if (uint(kr0_1 - 16) < 32u) scratch[(fc.y + 8) * 32 + (kr0_1 - 16)] = a1[4 + e];
                                }
                            }
                        }
                        if (dspan >= 32 && dbase + 32 < REL && (!CARRY_BIAS || k0 == k_beg)) {
                            vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                            vec<T, 8> p0, p1 = vec<T, 8>(T(0));
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < 2; r++) {
                                const int t = fc.y + r * 8;
                                const vec<T, 4> v0 = na::load_proj4<T, REL, DREL, ALIGN4>(proj, t, dbase + 32 + fc.x);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) p0[r * 4 + e] = v0[e];
                            }
                            na::mma<float, T, T, false>(a0, a1, rf, p0, p1);
                            const int d0 = dbase + 32 + fc.x;
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) {
                                const int kr0_0 = qpos0 - (d0 + e) - k0;
                                if (uint(kr0_0) < 32u) scratch[fc.y * BIAS_STRIDE + kr0_0] = a0[e];
                                const int kr0_1 = qpos1 - (d0 + e) - k0;
                                if (uint(kr0_1) < 32u) scratch[(fc.y + 8) * BIAS_STRIDE + kr0_1] = a0[4 + e];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
            """#
        let rbRead =
            ringBias
            ? #"""
                        const int off0 = fc.y * 40 + 7 - (qpos0 - rbBase) + fc.x;
                        const int off1 = (fc.y + 8) * 40 + 7 - (qpos1 - rbBase) + fc.x;
                        const float4 bA0 = float4(*reinterpret_cast<const threadgroup packed_float4*>(scratch + off0));
                        const float4 bB0 = float4(*reinterpret_cast<const threadgroup packed_float4*>(scratch + off0 + 16));
                        const float4 bA1 = float4(*reinterpret_cast<const threadgroup packed_float4*>(scratch + off1));
                        const float4 bB1 = float4(*reinterpret_cast<const threadgroup packed_float4*>(scratch + off1 + 16));
            """#
            : #"""
                        const float4 bA0 = *reinterpret_cast<const threadgroup float4*>(scratch + fc.y * BIAS_STRIDE + bias_col(fc.x));
                        const float4 bB0 = *reinterpret_cast<const threadgroup float4*>(scratch + fc.y * BIAS_STRIDE + bias_col(16 + fc.x));
                        const float4 bA1 = *reinterpret_cast<const threadgroup float4*>(scratch + (fc.y + 8) * BIAS_STRIDE + bias_col(fc.x));
                        const float4 bB1 = *reinterpret_cast<const threadgroup float4*>(scratch + (fc.y + 8) * BIAS_STRIDE + bias_col(16 + fc.x));
            """#
        let rbZero =
            ringBias
            ? "threadgroup_zero_span(rb, 16 * 10, lane, 32);"
            : "threadgroup_zero_span(scratch, 16 * BIAS_STRIDE, lane, 32);"
        let valueStageGeometry =
            combineValueStages
            ? "    static_assert(S_IN_REG && (PREFILL_REG8 ? (REG_NF == 8 && STAGE_NF == 0) : (REG_NF == 4 && STAGE_NF == 4)) && NS == 1);\n"
            : ""
        return #"""
                constexpr int NF = D / 16;          // dim fragments
                constexpr int BK = 32;              // keys per tile
                constexpr int STAGE_NF = (PREFILL_REG8 && DENSE_PREFILL && NF == 8 && GQA <= 3)
                    ? 0
                    : ((NF <= 4)
                        ? (DENSE_PREFILL ? 0 : 2)
                        : ((DENSE_PREFILL && GQA <= 3 && NF == 8) ? 4 : (NF - 2)));
                constexpr int REG_NF = NF - STAGE_NF;
                constexpr bool KH_OUTER = (DENSE_PREFILL && NF == 8);
                constexpr bool S_IN_REG = KH_OUTER;
            \#(valueStageGeometry)    const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint tid = thread_position_in_threadgroup.x;
                const int L = TM ? q_shape[1] : q_shape[2];
                const int QH = TM ? q_shape[2] : q_shape[1];
                const int KVH = QH / GQA;
                PAGES_DECL
                const int NQT = DENSE_PREFILL ? L / QPT : (L + QPT - 1) / QPT;
                const uint tg = threadgroup_position_in_grid.x;
                const uint blk_div = (NS == 1) ? uint((QPT * GQA + 15) / 16) : 1u;
                const uint tg_tile = (NS == 1) ? (tg / blk_div) : tg;
                const int blk_idx = (NS == 1) ? int(tg - tg_tile * blk_div) : int(sg);
                const uint qt_idx = tg_tile / uint(KVH);
                const int qt = NQT - 1 - int(qt_idx);
                const int kvh = int(tg_tile - qt_idx * uint(KVH));
                const int b = int(threadgroup_position_in_grid.y);
                const int maxp = tables_shape[1];
                const device int32_t* info = rowinfo + b * 8;
                const int qstart = info[0];
                const int base = info[1];
                const uint tlen = uint(info[2]);
                const int window = info[3];
                const float scale_log2e = as_type<float>(info[4]);
                const int i0 = qt * QPT;
                const int i1 = (DENSE_PREFILL ? i0 + QPT : min(L, i0 + QPT)) - 1;
                const int pairs = (i1 - i0 + 1) * GQA;
                if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                    && thread_position_in_grid.z == 0) {
                    fence[0] = wfence[0] + 1;
                }
                if (HAS_WRITE) {
                    if constexpr (NS == 1) {
                        constexpr int W_V = 16 / sizeof(T);
                        constexpr int W_DV = D / W_V;
                        const int w_total = (i1 - i0 + 1) * W_DV;
                        const int w_stride = 32 * int(blk_div);
                        const int w_tid = blk_idx * 32 + int(tid);
                        const device int32_t* wtable = tables + (size_t)b * maxp;
                        if (((qstart + i0) / S) == ((qstart + i1) / S)) {
                            const int entry = wtable[((qstart + i0) / S) % int(tlen)];
                            if (pages.holds(entry)) {
                                device T* kp = const_cast<device T*>(pages.key_page(entry)) + (size_t)kvh * S * D;
                                device T* vp = const_cast<device T*>(pages.value_page(entry)) + (size_t)kvh * S * D;
                                const int slot0 = (qstart + i0) % S;
                                for (int idx = w_tid; idx < w_total; idx += w_stride) {
                                    const int di = idx / W_DV;
                                    const int e = (idx % W_DV) * W_V;
                                    const size_t dst = (size_t)(slot0 + di) * D + e;
                                    const size_t src = (size_t)ink2::io_row<TM>(b, kvh, i0 + di, KVH, L) * D + e;
                                    *reinterpret_cast<device uint4*>(kp + dst) = *reinterpret_cast<const device uint4*>(knew + src);
                                    *reinterpret_cast<device uint4*>(vp + dst) = *reinterpret_cast<const device uint4*>(vnew + src);
                                }
                            }
                        } else {
                            for (int idx = w_tid; idx < w_total; idx += w_stride) {
                                const int di = idx / W_DV;
                                const int e = (idx % W_DV) * W_V;
                                const int pos = qstart + i0 + di;
                                const int entry = wtable[(pos / S) % int(tlen)];
                                if (!pages.holds(entry)) continue;
                                const size_t dst = ((size_t)kvh * S + (pos % S)) * D + e;
                                const size_t src = (size_t)ink2::io_row<TM>(b, kvh, i0 + di, KVH, L) * D + e;
                                *reinterpret_cast<device uint4*>(const_cast<device T*>(pages.key_page(entry)) + dst) =
                                    *reinterpret_cast<const device uint4*>(knew + src);
                                *reinterpret_cast<device uint4*>(const_cast<device T*>(pages.value_page(entry)) + dst) =
                                    *reinterpret_cast<const device uint4*>(vnew + src);
                            }
                        }
                    } else {
                        ink2::write_new_tokens<T, S, D, 32 * NS, TM>(
                            b, kvh, KVH, L, i0, i1, knew, vnew, tables + (size_t)b * maxp, int(tlen), qstart,
                            pages, tid);
                    }
                }
                const int pair0 = blk_idx * 16;
                if (!DENSE_PREFILL && pair0 >= pairs) return;
                const short2 fc = na::coord(lane);
                const int last_pair = DENSE_PREFILL ? pair0 + 15 : min(pair0 + 15, pairs - 1);
                const int qfirst = qstart + i0 + pair0 / GQA;
                const int qlast = qstart + i0 + last_pair / GQA;
                const int kmin = DENSE_PREFILL ? 0 : ink2::lowest_key(qfirst, base, window);
                const int kall_lo = DENSE_PREFILL ? 0 : ink2::lowest_key(qlast, base, window);
                const int kall_hi = qfirst;

                const int pr0 = pair0 + fc.y, pr1 = pr0 + 8;
                const bool pres0 = DENSE_PREFILL || pr0 < pairs;
                const bool pres1 = DENSE_PREFILL || pr1 < pairs;
                const uint qr0 = pres0 ? ink2::io_row<TM>(b, kvh * GQA + pr0 % GQA, i0 + pr0 / GQA, QH, L) : 0u;
                const uint qr1 = pres1 ? ink2::io_row<TM>(b, kvh * GQA + pr1 % GQA, i0 + pr1 / GQA, QH, L) : 0u;
                const int qpos0 = pres0 ? (qstart + i0 + pr0 / GQA) : -1;
                const int qpos1 = pres1 ? (qstart + i0 + pr1 / GQA) : -1;

                threadgroup float4 tg_o_all[STAGE_NF > 0 ? (NS * STAGE_NF * 2 * 32) : 1];
                threadgroup volatile float4* tg_o = tg_o_all + (STAGE_NF > 0 ? sg * (STAGE_NF * 2 * 32) : 0u);
                vec<float, 8> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                vec<float, 8> o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
                if constexpr (STAGE_NF > 0 && !(DENSE_PREFILL && KH_OUTER)) {
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < STAGE_NF; c++) {
                        tg_o[(c * 2 + 0) * 32 + lane] = float4(0.0f);
                        tg_o[(c * 2 + 1) * 32 + lane] = float4(0.0f);
                    }
                }
                vec<T, 8> rf_hoisted;
                if constexpr (BIAS == 1) {
                    if (DREL == 16) {
                        const vec<T, 4> rv0 = pres0 ? *reinterpret_cast<const device vec<T, 4>*>(rel + (size_t)qr0 * DREL + fc.x) : vec<T, 4>(T(0));
                        const vec<T, 4> rv1 = pres1 ? *reinterpret_cast<const device vec<T, 4>*>(rel + (size_t)qr1 * DREL + fc.x) : vec<T, 4>(T(0));
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) { rf_hoisted[e] = rv0[e]; rf_hoisted[4 + e] = rv1[e]; }
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) {
                            const int t = fc.x + e;
                            rf_hoisted[e] = (pres0 && t < DREL) ? rel[(size_t)qr0 * DREL + t] : T(0);
                            rf_hoisted[4 + e] = (pres1 && t < DREL) ? rel[(size_t)qr1 * DREL + t] : T(0);
                        }
                    }
                }
                float m[2] = {-FLT_MAX, -FLT_MAX};
                float l[2] = {0.0f, 0.0f};
            \#(rbLayout)
                const device int32_t* table = tables + (size_t)b * maxp;
                const size_t head = (size_t)kvh * S * D;
                const int dense_stride = TM ? KVH * D : D;
                const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                const int k_beg = (kmin / BK) * BK;
                uint pg_cur = (!DENSE_PREFILL && tlen > 0u) ? ((uint(k_beg) / uint(S)) % tlen) : 0u;
                for (int k0 = k_beg; k0 <= qlast; k0 += BK) {
                    const uint pg_next = (!DENSE_PREFILL && pg_cur + 1u < tlen) ? (pg_cur + 1u) : 0u;
                    const bool interior = k0 >= kall_lo && (DENSE_PREFILL || k0 >= base) && k0 + BK - 1 <= kall_hi;
                    const int dbase_raw = qfirst - (k0 + BK - 1);
                    constexpr bool ALIGN4 = (GQA >= 2 && REL % 4 == 0);
                    const int dbase = ALIGN4 ? (dbase_raw & ~3) : dbase_raw;
                    const int dspan = qlast - k0 - dbase;
                    const bool do_bias = (BIAS == 1 && dbase < REL);
            \#(rbStep)
                    const bool fast_dense = DENSE_PREFILL || (k0 >= max(kmin, qstart) && k0 + BK - 1 < qstart + L);
                    const bool fast_cached = (!fast_dense && k0 >= kmin && k0 + BK - 1 < qstart);
                    int ea = 0, eb = 0;
                    const device T* kpg0;
                    const device T* kpg1;
                    if (fast_dense) {
                        kpg0 = kn + (size_t)(k0 - qstart) * dense_stride;
                        kpg1 = kpg0 + (size_t)16 * dense_stride;
                    } else {
                        if (k0 < qstart && k0 + S > base) ea = table[pg_cur];
                        if (k0 + S < qstart && k0 + BK > base) eb = table[pg_next];
                        kpg0 = (k0 < qstart) ? (pages.key_page(ea) + head) : kn;
                        kpg1 = (k0 + S < qstart) ? (pages.key_page(eb) + head) : kn;
                    }
                    const int kstr = fast_dense ? dense_stride : D;
                    const bool uniform_kv = fast_dense || fast_cached;
                    const size_t s8 = (size_t)8 * kstr;
                    vec<float, 8> s0 = 0.0f, s1 = 0.0f;
                    {
                        const device T* kp0 = kpg0 + (size_t)fc.y * kstr + fc.x;
                        const device T* kp2 = kpg1 + (size_t)fc.y * kstr + fc.x;
                        const device T* qp0 = q + (size_t)qr0 * D + fc.x;
                        const device T* qp1 = q + (size_t)qr1 * D + fc.x;
                        if constexpr (PREFILL_REG8 && DENSE_PREFILL && (NF % 2 == 0) && NF >= 2) {
                            auto load_qk = [&](int c, thread vec<T, 8>& qc, thread vec<T, 8>& ka, thread vec<T, 8>& kb) {
                                const int co = c * 16;
                                const vec<T, 4> qv0 = *reinterpret_cast<const device vec<T, 4>*>(qp0 + co);
                                const vec<T, 4> qv1 = *reinterpret_cast<const device vec<T, 4>*>(qp1 + co);
                                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(kp0 + co);
                                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(kp2 + co);
                                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(kp0 + s8 + co);
                                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(kp2 + s8 + co);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) {
                                    qc[e] = qv0[e]; qc[4 + e] = qv1[e];
                                    ka[e] = x0[e]; ka[4 + e] = x1[e];
                                    kb[e] = y0[e]; kb[4 + e] = y1[e];
                                }
                            };
                            vec<T, 8> qc0, ka0, kb0, qc1, ka1, kb1;
                            load_qk(0, qc0, ka0, kb0);
                            _Pragma("clang loop unroll(disable)")
                            for (int c = 0; c < NF - 2; c += 2) {
                                load_qk(c + 1, qc1, ka1, kb1);
                                na::mma<float, T, T, true>(s0, s1, qc0, ka0, kb0);
                                load_qk(c + 2, qc0, ka0, kb0);
                                na::mma<float, T, T, true>(s0, s1, qc1, ka1, kb1);
                            }
                            load_qk(NF - 1, qc1, ka1, kb1);
                            na::mma<float, T, T, true>(s0, s1, qc0, ka0, kb0);
                            na::mma<float, T, T, true>(s0, s1, qc1, ka1, kb1);
                        } else {
                            _Pragma("clang loop unroll(disable)")
                            for (int c = 0; c < NF; c++) {
                                const int co = c * 16;
                                vec<T, 8> qc, ka, kb;
                                _Pragma("clang loop unroll(full)")
                                for (int r = 0; r < 2; r++) {
                                    const vec<T, 4> qv = (r == 0 ? pres0 : pres1)
                                        ? *reinterpret_cast<const device vec<T, 4>*>((r == 0 ? qp0 : qp1) + co)
                                        : vec<T, 4>(0);
                                    vec<T, 4> x, y;
                                    if (uniform_kv) {
                                        x = *reinterpret_cast<const device vec<T, 4>*>(kp0 + r * s8 + co);
                                        y = *reinterpret_cast<const device vec<T, 4>*>(kp2 + r * s8 + co);
                                    } else {
                                        const int pA = k0 + fc.y + r * 8;
                                        const int pB = pA + 16;
                                        x = (pA >= kmin && pA < qstart + L)
                                            ? *reinterpret_cast<const device vec<T, 4>*>((pA >= qstart ? (kn + (size_t)(pA - qstart) * dense_stride) : (kpg0 + (size_t)(pA & (S - 1)) * D)) + co + fc.x)
                                            : vec<T, 4>(0);
                                        y = (pB >= kmin && pB < qstart + L)
                                            ? *reinterpret_cast<const device vec<T, 4>*>((pB >= qstart ? (kn + (size_t)(pB - qstart) * dense_stride) : (kpg1 + (size_t)(pB & (S - 1)) * D)) + co + fc.x)
                                            : vec<T, 4>(0);
                                    }
                                    _Pragma("clang loop unroll(full)")
                                    for (int e = 0; e < 4; e++) { qc[r * 4 + e] = qv[e]; ka[r * 4 + e] = x[e]; kb[r * 4 + e] = y[e]; }
                                }
                                na::mma<float, T, T, true>(s0, s1, qc, ka, kb);
                            }
                        }
                    }
                    s0 *= scale_log2e;
                    s1 *= scale_log2e;
                    if (do_bias) {
            \#(rbRead)
                        if (DENSE_PREFILL && interior && (qlast - k0 < REL)) {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) {
                                s0[e] += bA0[e] * na::kLog2e;
                                s1[e] += bB0[e] * na::kLog2e;
                                s0[4 + e] += bA1[e] * na::kLog2e;
                                s1[4 + e] += bB1[e] * na::kLog2e;
                            }
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) {
                                const int dA0 = qpos0 - (k0 + fc.x + e);
                                if (uint(dA0) < uint(REL)) s0[e] += bA0[e] * na::kLog2e;
                                if (uint(dA0 - 16) < uint(REL)) s1[e] += bB0[e] * na::kLog2e;
                                const int dA1 = qpos1 - (k0 + fc.x + e);
                                if (uint(dA1) < uint(REL)) s0[4 + e] += bA1[e] * na::kLog2e;
                                if (uint(dA1 - 16) < uint(REL)) s1[4 + e] += bB1[e] * na::kLog2e;
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (!interior) {
                        const int lor0 = DENSE_PREFILL ? 0 : (qpos0 >= 0 ? ink2::lowest_key(qpos0, base, window) : 0x7fffffff);
                        const int lor1 = DENSE_PREFILL ? 0 : (qpos1 >= 0 ? ink2::lowest_key(qpos1, base, window) : 0x7fffffff);
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) {
                            const int kA = k0 + fc.x + e, kB = kA + 16;
                            s0[e]     = ((DENSE_PREFILL || (qpos0 >= 0 && kA >= lor0)) && kA <= qpos0) ? s0[e]     : -INFINITY;
                            s1[e]     = ((DENSE_PREFILL || (qpos0 >= 0 && kB >= lor0)) && kB <= qpos0) ? s1[e]     : -INFINITY;
                            s0[4 + e] = ((DENSE_PREFILL || (qpos1 >= 0 && kA >= lor1)) && kA <= qpos1) ? s0[4 + e] : -INFINITY;
                            s1[4 + e] = ((DENSE_PREFILL || (qpos1 >= 0 && kB >= lor1)) && kB <= qpos1) ? s1[4 + e] : -INFINITY;
                        }
                    }
                    float corr[2];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; r++) {
                        float tmax = max(max(max(s0[r * 4], s0[r * 4 + 1]), max(s0[r * 4 + 2], s0[r * 4 + 3])),
                                         max(max(s1[r * 4], s1[r * 4 + 1]), max(s1[r * 4 + 2], s1[r * 4 + 3])));
                        tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
                        tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
                        const float mn = max(m[r], tmax);
                        corr[r] = fast::exp2(m[r] - mn);
                        float ps = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) {
                            s0[r * 4 + e] = fast::exp2(s0[r * 4 + e] - mn);
                            s1[r * 4 + e] = fast::exp2(s1[r * 4 + e] - mn);
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) ps += s0[r * 4 + e];
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) ps += s1[r * 4 + e];
                        ps += simd_shuffle_xor(ps, ushort(1));
                        ps += simd_shuffle_xor(ps, ushort(8));
                        l[r] = fma(l[r], corr[r], ps);
                        m[r] = mn;
                    }
                    const device T* vpg0 = fast_dense ? (vn + (size_t)(k0 - qstart) * dense_stride) : ((k0 < qstart) ? (pages.value_page(ea) + head) : vn);
                    const device T* vpg1 = fast_dense ? (vpg0 + (size_t)16 * dense_stride) : ((k0 + S < qstart) ? (pages.value_page(eb) + head) : vn);
                    threadgroup float4* s_tg = reinterpret_cast<threadgroup float4*>(scratch);
                    if constexpr (!S_IN_REG) {
                        s_tg[0 * 32 + lane] = float4(s0[0], s0[1], s0[2], s0[3]);
                        s_tg[1 * 32 + lane] = float4(s0[4], s0[5], s0[6], s0[7]);
                        s_tg[2 * 32 + lane] = float4(s1[0], s1[1], s1[2], s1[3]);
                        s_tg[3 * 32 + lane] = float4(s1[4], s1[5], s1[6], s1[7]);
                    }
                    auto scale_o = [&](thread vec<float, 8>& oc) {
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) { oc[e] *= corr[0]; oc[4 + e] *= corr[1]; }
                    };
                    if constexpr (REG_NF >= 2) { scale_o(o0); scale_o(o1); }
                    if constexpr (REG_NF >= 4) { scale_o(o2); scale_o(o3); }
                    if constexpr (REG_NF >= 8) { scale_o(o4); scale_o(o5); scale_o(o6); scale_o(o7); }

                    if constexpr (KH_OUTER) {
                        const device T* v0_a = vpg0 + (size_t)fc.y * kstr + fc.x;
                        const device T* v1_a = v0_a + s8;
                        const device T* v0_b = vpg1 + (size_t)fc.y * kstr + fc.x;
                        const device T* v1_b = v0_b + s8;
                        if constexpr (PREFILL_REG8 && REG_NF == 8 && STAGE_NF == 0) {
                            auto load_v = [&](const device T* va0, const device T* va1, int c,
                                              thread vec<T, 8>& va, thread vec<T, 8>& vb) {
                                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(va0 + c * 16);
                                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(va0 + (c + 1) * 16);
                                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(va1 + c * 16);
                                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(va1 + (c + 1) * 16);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) { va[e] = x0[e]; va[4 + e] = x1[e]; vb[e] = y0[e]; vb[4 + e] = y1[e]; }
                            };
                            vec<T, 8> va0, vb0, va1, vb1;
                            load_v(v0_a, v1_a, 0, va0, vb0);
                            load_v(v0_b, v1_b, 0, va1, vb1);
                            na::mma<float, float, T, false>(o0, o1, s0, va0, vb0);
                            load_v(v0_a, v1_a, 2, va0, vb0);
                            na::mma<float, float, T, false>(o0, o1, s1, va1, vb1);
                            load_v(v0_b, v1_b, 2, va1, vb1);
                            na::mma<float, float, T, false>(o2, o3, s0, va0, vb0);
                            load_v(v0_a, v1_a, 4, va0, vb0);
                            na::mma<float, float, T, false>(o2, o3, s1, va1, vb1);
                            load_v(v0_b, v1_b, 4, va1, vb1);
                            na::mma<float, float, T, false>(o4, o5, s0, va0, vb0);
                            load_v(v0_a, v1_a, 6, va0, vb0);
                            na::mma<float, float, T, false>(o4, o5, s1, va1, vb1);
                            load_v(v0_b, v1_b, 6, va1, vb1);
                            na::mma<float, float, T, false>(o6, o7, s0, va0, vb0);
                            na::mma<float, float, T, false>(o6, o7, s1, va1, vb1);
                        } else {
                            auto do_c_ptr = [&](const device T* va0, const device T* va1, int c,
                                                thread const vec<float, 8>& p_frag,
                                                thread vec<float, 8>& oc0, thread vec<float, 8>& oc1) {
                                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(va0 + c * 16);
                                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(va0 + (c + 1) * 16);
                                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(va1 + c * 16);
                                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(va1 + (c + 1) * 16);
                                vec<T, 8> va, vb;
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) { va[e] = x0[e]; va[4 + e] = x1[e]; vb[e] = y0[e]; vb[4 + e] = y1[e]; }
                                na::mma<float, float, T, false>(oc0, oc1, p_frag, va, vb);
                            };
                            if constexpr (REG_NF >= 2) {
                                do_c_ptr(v0_a, v1_a, 0, s0, o0, o1);
                                do_c_ptr(v0_b, v1_b, 0, s1, o0, o1);
                            }
                            if constexpr (REG_NF >= 4) {
                                do_c_ptr(v0_a, v1_a, 2, s0, o2, o3);
                                do_c_ptr(v0_b, v1_b, 2, s1, o2, o3);
                            }
                            if constexpr (STAGE_NF > 0) {
                                const bool first_k = (k0 == k_beg);
                                _Pragma("clang loop unroll(disable)")
                                for (int sc = 0; sc < STAGE_NF; sc += 2) {
                                    vec<float, 8> oc0 = 0.0f, oc1 = 0.0f;
                                    if (!first_k) {
                                        const float4 a0 = tg_o[(sc * 2 + 0) * 32 + lane];
                                        const float4 a1 = tg_o[(sc * 2 + 1) * 32 + lane];
                                        const float4 b0 = tg_o[((sc + 1) * 2 + 0) * 32 + lane];
                                        const float4 b1 = tg_o[((sc + 1) * 2 + 1) * 32 + lane];
                                        oc0 = vec<float, 8>(a0.x * corr[0], a0.y * corr[0], a0.z * corr[0], a0.w * corr[0],
                                                            a1.x * corr[1], a1.y * corr[1], a1.z * corr[1], a1.w * corr[1]);
                                        oc1 = vec<float, 8>(b0.x * corr[0], b0.y * corr[0], b0.z * corr[0], b0.w * corr[0],
                                                            b1.x * corr[1], b1.y * corr[1], b1.z * corr[1], b1.w * corr[1]);
                                    }
                                    do_c_ptr(v0_a, v1_a, REG_NF + sc, s0, oc0, oc1);
                                    do_c_ptr(v0_b, v1_b, REG_NF + sc, s1, oc0, oc1);
                                    tg_o[(sc * 2 + 0) * 32 + lane] = float4(oc0[0], oc0[1], oc0[2], oc0[3]);
                                    tg_o[(sc * 2 + 1) * 32 + lane] = float4(oc0[4], oc0[5], oc0[6], oc0[7]);
                                    tg_o[((sc + 1) * 2 + 0) * 32 + lane] = float4(oc1[0], oc1[1], oc1[2], oc1[3]);
                                    tg_o[((sc + 1) * 2 + 1) * 32 + lane] = float4(oc1[4], oc1[5], oc1[6], oc1[7]);
                                }
                            }
                        }
                    } else {
                        auto pv_pair = [&](int c, thread vec<float, 8>& oc0, thread vec<float, 8>& oc1) {
                            _Pragma("clang loop unroll(disable)")
                            for (int kh = 0; kh < 2; kh++) {
                                const float4 p0 = s_tg[(kh * 2 + 0) * 32 + lane];
                                const float4 p1 = s_tg[(kh * 2 + 1) * 32 + lane];
                                const vec<float, 8> p_frag(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
                                const device T* vpg = (kh == 0) ? vpg0 : vpg1;
                                const int pos0 = k0 + kh * 16 + fc.y, pos1 = pos0 + 8;
                                const bool ok0 = DENSE_PREFILL || uniform_kv || (pos0 >= kmin && pos0 < qstart + L);
                                const bool ok1 = DENSE_PREFILL || uniform_kv || (pos1 >= kmin && pos1 < qstart + L);
                                const device T* v0 = (DENSE_PREFILL || uniform_kv)
                                    ? (vpg + (size_t)fc.y * kstr + fc.x)
                                    : ((pos0 >= qstart ? (vn + (size_t)(pos0 - qstart) * dense_stride) : (vpg + (size_t)(pos0 & (S - 1)) * D)) + fc.x);
                                const device T* v1 = (DENSE_PREFILL || uniform_kv)
                                    ? (v0 + s8)
                                    : ((pos1 >= qstart ? (vn + (size_t)(pos1 - qstart) * dense_stride) : (vpg + (size_t)(pos1 & (S - 1)) * D)) + fc.x);
                                const vec<T, 4> x0 = ok0 ? *reinterpret_cast<const device vec<T, 4>*>(v0 + c * 16) : vec<T, 4>(0);
                                const vec<T, 4> y0 = ok0 ? *reinterpret_cast<const device vec<T, 4>*>(v0 + (c + 1) * 16) : vec<T, 4>(0);
                                const vec<T, 4> x1 = ok1 ? *reinterpret_cast<const device vec<T, 4>*>(v1 + c * 16) : vec<T, 4>(0);
                                const vec<T, 4> y1 = ok1 ? *reinterpret_cast<const device vec<T, 4>*>(v1 + (c + 1) * 16) : vec<T, 4>(0);
                                vec<T, 8> va, vb;
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) { va[e] = x0[e]; va[4 + e] = x1[e]; vb[e] = y0[e]; vb[4 + e] = y1[e]; }
                                na::mma<float, float, T, false>(oc0, oc1, p_frag, va, vb);
                            }
                        };
                        if constexpr (REG_NF >= 2) pv_pair(0, o0, o1);
                        if constexpr (REG_NF >= 4) pv_pair(2, o2, o3);
                        if constexpr (STAGE_NF > 0) {
                            _Pragma("clang loop unroll(disable)")
                            for (int sc = 0; sc < STAGE_NF; sc += 2) {
                                const float4 a0 = tg_o[(sc * 2 + 0) * 32 + lane];
                                const float4 a1 = tg_o[(sc * 2 + 1) * 32 + lane];
                                const float4 b0 = tg_o[((sc + 1) * 2 + 0) * 32 + lane];
                                const float4 b1 = tg_o[((sc + 1) * 2 + 1) * 32 + lane];
                                vec<float, 8> oc0(a0.x * corr[0], a0.y * corr[0], a0.z * corr[0], a0.w * corr[0],
                                                  a1.x * corr[1], a1.y * corr[1], a1.z * corr[1], a1.w * corr[1]);
                                vec<float, 8> oc1(b0.x * corr[0], b0.y * corr[0], b0.z * corr[0], b0.w * corr[0],
                                                  b1.x * corr[1], b1.y * corr[1], b1.z * corr[1], b1.w * corr[1]);
                                pv_pair(REG_NF + sc, oc0, oc1);
                                tg_o[(sc * 2 + 0) * 32 + lane] = float4(oc0[0], oc0[1], oc0[2], oc0[3]);
                                tg_o[(sc * 2 + 1) * 32 + lane] = float4(oc0[4], oc0[5], oc0[6], oc0[7]);
                                tg_o[((sc + 1) * 2 + 0) * 32 + lane] = float4(oc1[0], oc1[1], oc1[2], oc1[3]);
                                tg_o[((sc + 1) * 2 + 1) * 32 + lane] = float4(oc1[4], oc1[5], oc1[6], oc1[7]);
                            }
                        }
                    }
                    if (!DENSE_PREFILL) {
                        pg_cur = (pg_next + 1u < tlen) ? (pg_next + 1u) : 0u;
                    }
                }
                {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; r++) {
                        const int pair = pair0 + fc.y + r * 8;
                        if (!DENSE_PREFILL && pair >= pairs) continue;
                        const int ir = i0 + pair / GQA;
                        const int hr = kvh * GQA + pair % GQA;
                        const float2 f = ink2::sink_factors(m[r], l[r], float(sinks[ink2::io_row<TM>(b, hr, ir, QH, L)]));
                        device T* orow = out + ((size_t)(b * L + ir) * QH + hr) * D;
                        auto emit_reg = [&](int c, float4 v) {
                            vec<T, 4> ov = vec<T, 4>(
                                T(ink2::finish_value(v.x, f)), T(ink2::finish_value(v.y, f)),
                                T(ink2::finish_value(v.z, f)), T(ink2::finish_value(v.w, f)));
                            PREFILL_OGATE_EPILOGUE
                            *reinterpret_cast<device vec<T, 4>*>(orow + c * 16 + fc.x) = ov;
                        };
                        if constexpr (REG_NF >= 2) {
                            emit_reg(0, float4(o0[r * 4 + 0], o0[r * 4 + 1], o0[r * 4 + 2], o0[r * 4 + 3]));
                            emit_reg(1, float4(o1[r * 4 + 0], o1[r * 4 + 1], o1[r * 4 + 2], o1[r * 4 + 3]));
                        }
                        if constexpr (REG_NF >= 4) {
                            emit_reg(2, float4(o2[r * 4 + 0], o2[r * 4 + 1], o2[r * 4 + 2], o2[r * 4 + 3]));
                            emit_reg(3, float4(o3[r * 4 + 0], o3[r * 4 + 1], o3[r * 4 + 2], o3[r * 4 + 3]));
                        }
                        if constexpr (REG_NF >= 8) {
                            emit_reg(4, float4(o4[r * 4 + 0], o4[r * 4 + 1], o4[r * 4 + 2], o4[r * 4 + 3]));
                            emit_reg(5, float4(o5[r * 4 + 0], o5[r * 4 + 1], o5[r * 4 + 2], o5[r * 4 + 3]));
                            emit_reg(6, float4(o6[r * 4 + 0], o6[r * 4 + 1], o6[r * 4 + 2], o6[r * 4 + 3]));
                            emit_reg(7, float4(o7[r * 4 + 0], o7[r * 4 + 1], o7[r * 4 + 2], o7[r * 4 + 3]));
                        }
                        if constexpr (STAGE_NF > 0) {
                            _Pragma("clang loop unroll(disable)")
                            for (int sc = 0; sc < STAGE_NF; sc++) {
                                const int c = REG_NF + sc;
                                const float4 v = tg_o[(sc * 2 + r) * 32 + lane];
                                vec<T, 4> ov = vec<T, 4>(
                                    T(ink2::finish_value(v.x, f)), T(ink2::finish_value(v.y, f)),
                                    T(ink2::finish_value(v.z, f)), T(ink2::finish_value(v.w, f)));
                                PREFILL_OGATE_EPILOGUE
                                *reinterpret_cast<device vec<T, 4>*>(orow + c * 16 + fc.x) = ov;
                            }
                        }
                    }
                }
                // Each simdgroup used only its own slices of the bias scratch and tg_o_all,
                // so it zeroes them. A simdgroup that returned early never used them.
                simdgroup_barrier(mem_flags::mem_threadgroup);
                \#(rbZero)
                if constexpr (STAGE_NF > 0) {
                    threadgroup_zero_span(tg_o_all + sg * (STAGE_NF * 2 * 32), STAGE_NF * 2 * 32, lane, 32);
                }
            """#
    }

    /// Sequential kernel (prefill chunks). One threadgroup per (row, kv head,
    /// query tile of QPT queries); pages are staged once for all its blocks,
    /// partitions run in order and merge in registers.
    static let sequentialBody = #"""
            constexpr int NF = D / 8;
            constexpr int RS = D + 4;
            constexpr int KS = S + 2;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const int L = TM ? q_shape[1] : q_shape[2];
            const int QH = TM ? q_shape[2] : q_shape[1];
            const int KVH = TM ? knew_shape[2] : knew_shape[1];
            PAGES_DECL
            const int NQT = (L + QPT - 1) / QPT;
            const int kvh = threadgroup_position_in_grid.x / NQT;
            const int qt = threadgroup_position_in_grid.x % NQT;
            const int b = threadgroup_position_in_grid.y;
            const int maxp = tables_shape[1];
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                && thread_position_in_grid.z == 0) {
                fence[0] = wfence[0] + 1;
            }
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0];
            const int base = info[1];
            const int tlen = info[2];
            const int window = info[3];
            const int i0 = qt * QPT;
            const int i1 = min(L, i0 + QPT) - 1;
            if (HAS_WRITE) {
                ink2::write_new_tokens<T, S, D, 32 * NB, TM>(
                    b, kvh, KVH, L, i0, i1, knew, vnew, tables + (size_t)b * maxp, tlen, qstart,
                    pages, tid);
            }
            const int pairs = (i1 - i0 + 1) * GQA;
            const int pair0 = (int)sg * 8;
            const bool has_block = pair0 < pairs;
            using RelT = decltype(ink2::elem_type_val(rel));
            ink2::Block<RelT> blk;
            ink2::frag blk_o[NF];
            ink2::load_block<GQA, DREL, REL, BIAS, TM>(
                blk, rel, b, kvh, QH, L, i0, min(pair0, pairs - 1), pairs, qstart, base, window,
                lane);
            if (!has_block) blk.qpos = -1;
            const short2 fc = ink2::frag_coord(lane);
            // The tile's queries, one D-row per (query, head) pair, zero past `pairs`.
            threadgroup T q_tg[NB * 8 * D];
            constexpr int D4 = D / 4;
            for (int idx = (int)tid; idx < NB * 8 * D4; idx += 32 * NB) {
                const int pair = idx / D4;
                const int c4 = (idx % D4) * 4;
                const int i = i0 + pair / GQA;
                const int h = kvh * GQA + pair % GQA;
                *reinterpret_cast<threadgroup vec<T, 4>*>(q_tg + pair * D + c4) =
                    pair < pairs
                    ? *reinterpret_cast<const device vec<T, 4>*>(q + (size_t)ink2::io_row<TM>(b, h, i, QH, L) * D + c4)
                    : vec<T, 4>(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ink2::StagedQueries<T> queries{
                q_tg + (sg * 8 + fc.y) * D, fc.x, as_type<float>(info[4])};
            // Merged partitions: this lane's row, columns c * 8 + fc.x and + 1.
            float ro[NF * 2];
            float rm = -FLT_MAX;
            float rl = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF * 2; c++) ro[c] = 0.0f;
            threadgroup T ks[D * KS];
            threadgroup T vs[S * RS];
            const device int32_t* table = tables + (size_t)b * maxp;
            const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
            const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
            const int dense_stride = TM ? KVH * D : D;
            const int tg_lo = ink2::lowest_key(qstart + i0, base, window);
            const int tg_hi = qstart + i1;
            constexpr int HALF = PTOK / 2;
            for (int p = tg_lo / PTOK; p <= tg_hi / PTOK; p++) {
                // The partition's first half, kept while the block takes the second.
                float pm = -FLT_MAX;
                float pl = 0.0f;
                float po[NF * 2];
                for (int h = 0; h < 2; h++) {
                    if (h == 1) {
                        pm = blk.m;
                        pl = blk.l;
                        _Pragma("clang loop unroll(full)")
                        for (int c = 0; c < NF; c++) {
                            po[c * 2] = blk_o[c].thread_elements()[0];
                            po[c * 2 + 1] = blk_o[c].thread_elements()[1];
                        }
                    }
                    ink2::reset_accum<NF>(blk.m, blk.l, blk_o);
                    const int plo = max(p * PTOK + h * HALF, tg_lo);
                    const int phi = min(p * PTOK + (h + 1) * HALF - 1, tg_hi);
                    const int blo = max(p * PTOK + h * HALF, blk.lo_first);
                    const int bhi = min(p * PTOK + (h + 1) * HALF - 1, blk.qpos_last);
                    for (int pg0 = (plo / S) * S; pg0 <= phi; pg0 += S) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const int page = ink2::page_of(table, pg0, S, tlen, qstart, base);
                        const size_t head = (size_t)kvh * S * D;
                        ink2::stage_page<T, S, D, KS, RS, 32 * NB>(
                            pg0, qstart, base, L, pages.key_page(page) + head,
                            pages.value_page(page) + head, kn, vn, dense_stride, ks, vs,
                            (int)tid);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (has_block && pg0 + S - 1 >= blo && pg0 <= bhi) {
                            const ink2::StagedRows<T, KS, RS> rows{ks, vs};
                            ink2::tile_update<NF, REL, DREL, BIAS>(
                                blk, blk_o, rows, pg0, proj, lane, queries);
                        }
                    }
                }
                {
                    // Partition = first half, then the second merged in.
                    const float m1 = blk.m;
                    const float l1 = blk.l;
                    float o1[NF * 2];
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        o1[c * 2] = blk_o[c].thread_elements()[0];
                        o1[c * 2 + 1] = blk_o[c].thread_elements()[1];
                        blk_o[c].thread_elements()[0] = po[c * 2];
                        blk_o[c].thread_elements()[1] = po[c * 2 + 1];
                    }
                    blk.m = pm;
                    blk.l = pl;
                    ink2::merge_half<NF>(blk.m, blk.l, blk_o, m1, l1, o1);
                }
                if (blk.qpos >= 0 && blk.lo <= (p + 1) * PTOK - 1 && blk.qpos >= p * PTOK) {
                    float a;
                    float w;
                    ink2::merge_partition_scalars(rm, rl, blk.m, blk.l, a, w);
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 2; e++) {
                            ro[c * 2 + e] = ink2::merge_value(
                                ro[c * 2 + e], blk_o[c].thread_elements()[e], a, w);
                        }
                    }
                }
            }
            if (blk.qpos >= 0) {
                const int pair = pair0 + fc.y;
                const int i = i0 + pair / GQA;
                const int h = kvh * GQA + pair % GQA;
                const float2 f =
                    ink2::sink_factors(rm, rl, float(sinks[ink2::io_row<TM>(b, h, i, QH, L)]));
                device T* orow = out + ((size_t)(b * L + i) * QH + h) * D;
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < NF; c++) {
                    SEQ_OGATE_EPILOGUE
                }
            }
            // Every thread reaches this point. Element stores keep the
            // threadgroupBytes model exact.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(q_tg, NB * 8 * D, tid, 32 * NB);
            threadgroup_zero_span(ks, D * KS, tid, 32 * NB);
            threadgroup_zero_span(vs, S * RS, tid, 32 * NB);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """#

    /// Shared Phase 1–3 core for 8-simdgroup split-phase `.fused` and `.split`
    /// kernels (`PSUB == 8`, `QPT <= 2`, `QPT * GQA <= 8`, `D % 32 == 0`, `S == 16`, `PTOK == 128`).
    /// Leaves `sg_valid`, `my_merged` (`vec<float, D/32>`), `my_m`, `my_l`, `sg_qi`, `sg_h`,
    /// `sg_qpos`, `sg_lo`, `b`, `z`, `maxparts`, `nrows`, `pfirst`, `L`, `QH`, `pairs` live.
    static let split8Core = #"""
            constexpr int NF = D / 8;
            constexpr int C_PER_SG = NF / 4;
            constexpr int E = D / 32;
            constexpr int HALF = PTOK / 2;
            constexpr int PAIRS_CAP = QPT * GQA;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const int L = TM ? q_shape[1] : q_shape[2];
            const int QH = TM ? q_shape[2] : q_shape[1];
            const int KVH = TM ? knew_shape[2] : knew_shape[1];
            PAGES_DECL
            const int groups = (L + QPT - 1) / QPT;
            const int kvh = (int)threadgroup_position_in_grid.x / groups;
            const int g = (int)threadgroup_position_in_grid.x % groups;
            const int i0 = g * QPT;
            int i1 = min(i0 + QPT - 1, L - 1);
            int pairs = (i1 - i0 + 1) * GQA;
            bool has_second = (QPT > 1) && (i1 > i0);
            ITEM_DECL
            const int maxp = tables_shape[1];
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                && thread_position_in_grid.z == 0) {
                fence[0] = wfence[0] + 1;
            }
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0], base = info[1], tlen = info[2], window = info[3];
            const float sc_l2e = as_type<float>(info[4]);
            const device int32_t* table = tables + (size_t)b * maxp;
            if (HAS_WRITE && z == 0) {
                ink2::write_new_tokens<T, S, D, 256, TM>(
                    b, kvh, KVH, L, i0, i1, knew, vnew, table, tlen, qstart, pages, tid);
            }
            DEAD_TILE
            // Sibling: the last row (2 of 3 or 3 of 4) has logical slot qstart + sib_q (flag 1, root
            // fork: sib_q = 1; flag 2, depth-1 fork, L == 4: sib_q = 2), sees keys < qstart + sib_q and
            // its own key at qstart + sib_row. In its group it takes slot 0: with sib_q = 1 the group's
            // second slot (row 2 of 4, logical qstart + 2) stays at q0 + 1; with sib_q = 2 it shares
            // q0 (sib_tie: no Toeplitz shift of the second slot's relative bias).
            const bool sib = (L == 3 || L == 4) && (info[7] != 0);
            const int sib_row = L - 1;
            const bool sib_lead = sib && i0 <= sib_row && sib_row <= i1;
            const int sib_q = min(int(info[7]), L - 2);
            const bool sib_tie = sib_lead && sib_q == 2;
            const int pfirst = ink2::lowest_key(qstart, base, window) / PTOK;
            const int p = pfirst + z;
            const int q0 = qstart + (sib_lead ? sib_q : i0), q_max = qstart + i1;
            const int lo_min = ink2::lowest_key(q0, base, window);
            const int klo = max(p * PTOK, lo_min), khi = min((p + 1) * PTOK - 1, q_max);
            const bool part_active = klo <= khi;

            threadgroup float tg_pf[8 * 128];
            threadgroup float tg_o[2 * PAIRS_CAP * D];
            threadgroup float tg_tmax[8 * 8];
            threadgroup float tg_corr[8 * 8];
            threadgroup float tg_ps[8 * 8];
            threadgroup float tg_hm[16];
            threadgroup float tg_hl[16];
            threadgroup int tg_page_id[8];
            threadgroup uchar tg_page_act[8];

            const short2 fc = ink2::frag_coord(lane);
            const bool present = fc.y < pairs;
            const int qi_slot = QPT > 1 ? (fc.y / GQA) : 0;
            const int qi_row = present ? (sib_lead ? sib_row - qi_slot : i0 + qi_slot) : i0;
            const int qh_row = present ? (kvh * GQA + (QPT > 1 ? (fc.y % GQA) : fc.y)) : (kvh * GQA);
            const bool sib_lane = sib_lead && qi_row == sib_row;
            const int qi_log = sib_lane ? sib_q : qi_row;
            const int qpos_row = present ? (qstart + qi_log) : -1;
            const int lo_row = present ? ink2::lowest_key(qpos_row, base, window) : 0;
            const int sib_skip_k = sib_lead ? (qstart + sib_q) : -1;
            const int sib_self_k = sib_lead ? (qstart + sib_row) : -1;
            const int h_idx = (int)(sg >> 2);
            const int pk = (int)(sg & 3u);
            const size_t head = (size_t)kvh * S * D;
            const int dense_stride = TM ? KVH * D : D;

            ink2::frag s0, s1;
            bool my_page_active = false;
            const int my_kp0 = p * PTOK + (int)sg * S;
            if (part_active) {
                const int hlo = max(klo, p * PTOK + h_idx * HALF);
                const int hhi = min(khi, p * PTOK + (h_idx + 1) * HALF - 1);
                const int kp_beg = (hlo / S) * S, kp_end = (hhi / S) * S;
                my_page_active = (hlo <= hhi) && (my_kp0 >= kp_beg) && (my_kp0 <= kp_end);
                const int fast_beg = max(kp_beg, ((base + S - 1) / S) * S);
                const int fast_end = min(kp_end, (qstart / S - 1) * S);
                const bool is_fast = my_page_active && (my_kp0 >= fast_beg) && (my_kp0 <= fast_end);
                int pg_entry = my_page_active
                    ? (is_fast ? table[(my_kp0 / S) % tlen] : ink2::page_of(table, my_kp0, S, tlen, qstart, base))
                    : 0;
                if (lane == 0) {
                    tg_page_act[sg] = my_page_active ? (is_fast ? 1 : 2) : 0;
                    tg_page_id[sg] = pg_entry;
                }
                if (my_page_active) {
                    const uint row = present ? ink2::io_row<TM>(b, qh_row, qi_row, QH, L) : 0u;
                    const device T* qptr = present ? (q + (size_t)row * D + fc.x) : (q + fc.x);
                    const device T* rel_ptr = present ? (rel + (size_t)row * DREL) : rel;
                    const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                    const float tmax = ink2::page_qk_bias_tmax<NF, REL, DREL, BIAS, D, GQA, 8, ((U4_OPT & 1) != 0)>(
                        s0, s1, my_kp0, is_fast, D, pages.key_page(pg_entry) + head, kn, dense_stride,
                        qptr, sc_l2e, q0, has_second && !sib_tie, qpos_row, lo_row, qstart, base, L, rel_ptr, present, proj, lane,
                        sib_skip_k, sib_self_k, sib_lane);
                    if (fc.x == 0) tg_tmax[sg * 8 + fc.y] = tmax;
                } else if (fc.x == 0) {
                    tg_tmax[sg * 8 + fc.y] = -FLT_MAX;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (part_active && my_page_active) {
                float m_prev = -FLT_MAX;
                for (int j = 0; j < pk; j++) {
                    if (tg_page_act[h_idx * 4 + j] != 0) m_prev = max(m_prev, tg_tmax[(h_idx * 4 + j) * 8 + fc.y]);
                }
                const float mn = max(m_prev, tg_tmax[sg * 8 + fc.y]);
                const float corr = exp2(m_prev - mn);
                const float4 pfv(
                    exp2(s0.thread_elements()[0] - mn), exp2(s0.thread_elements()[1] - mn),
                    exp2(s1.thread_elements()[0] - mn), exp2(s1.thread_elements()[1] - mn));
                *reinterpret_cast<threadgroup float4*>(tg_pf + sg * 128 + lane * 4) = pfv;
                float ps = (pfv.x + pfv.y) + (pfv.z + pfv.w);
                ps += simd_shuffle_xor(ps, ushort(1));
                ps += simd_shuffle_xor(ps, ushort(8));
                if (fc.x == 0) {
                    tg_corr[sg * 8 + fc.y] = corr;
                    tg_ps[sg * 8 + fc.y] = ps;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int d_blk = pk, c_base = d_blk * C_PER_SG;
            ink2::frag o[C_PER_SG];
            _Pragma("clang loop unroll(full)")
            for (int ci = 0; ci < C_PER_SG; ci++) o[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float half_m = -FLT_MAX, half_l = 0.0f;
            if (part_active) {
                const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
                for (int j = 0; j < 4; j++) {
                    const int pg_slot = h_idx * 4 + j;
                    const uchar act = tg_page_act[pg_slot];
                    if (act == 0) continue;
                    const float corr = tg_corr[pg_slot * 8 + fc.y];
                    const float ps = tg_ps[pg_slot * 8 + fc.y];
                    half_m = max(half_m, tg_tmax[pg_slot * 8 + fc.y]);
                    half_l = fma(half_l, corr, ps);
                    const float4 pfv = *reinterpret_cast<threadgroup const float4*>(tg_pf + pg_slot * 128 + lane * 4);
                    ink2::frag pf0, pf1;
                    ink2::set_frag(pf0, pfv.x, pfv.y);
                    ink2::set_frag(pf1, pfv.z, pfv.w);
                    const device T* vpage = pages.value_page(tg_page_id[pg_slot]) + head;
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < C_PER_SG; ci++) {
                        o[ci].thread_elements()[0] *= corr;
                        o[ci].thread_elements()[1] *= corr;
                    }
                    if (act == 1) {
                        const device T* vp0 = vpage + (size_t)fc.y * D + c_base * 8 + fc.x;
                        const device T* vp1 = vp0 + 8 * D;
                        float2 va[C_PER_SG], vb[C_PER_SG];
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            va[ci] = float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + ci * 8));
                            vb[ci] = float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + ci * 8));
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            ink2::frag vf0, vf1;
                            ink2::set_frag(vf0, va[ci].x, va[ci].y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            ink2::set_frag(vf1, vb[ci].x, vb[ci].y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    } else {
                        const int kp0 = p * PTOK + pg_slot * S;
                        const int pv0 = kp0 + fc.y, pv1 = pv0 + 8;
                        const bool vok0 = pv0 >= base && pv0 < qstart + L, vok1 = pv1 >= base && pv1 < qstart + L;
                        const device T* vp0 = (pv0 >= qstart ? (vn + (size_t)(pv0 - qstart) * dense_stride) : (vpage + (size_t)fc.y * D)) + c_base * 8 + fc.x;
                        const device T* vp1 = (pv1 >= qstart ? (vn + (size_t)(pv1 - qstart) * dense_stride) : (vpage + (size_t)(fc.y + 8) * D)) + c_base * 8 + fc.x;
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            const float2 v0 = vok0 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + ci * 8)) : float2(0.0f);
                            ink2::frag vf0; ink2::set_frag(vf0, v0.x, v0.y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            const float2 v1 = vok1 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + ci * 8)) : float2(0.0f);
                            ink2::frag vf1; ink2::set_frag(vf1, v1.x, v1.y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    }
                }
            }

            if (part_active && present) {
                threadgroup float* dst = tg_o + (h_idx * PAIRS_CAP + fc.y) * D;
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < C_PER_SG; ci++) {
                    *reinterpret_cast<threadgroup float2*>(dst + (c_base + ci) * 8 + fc.x) =
                        float2(o[ci].thread_elements()[0], o[ci].thread_elements()[1]);
                }
                if (d_blk == 0 && fc.x == 0) {
                    tg_hm[h_idx * 8 + fc.y] = half_m;
                    tg_hl[h_idx * 8 + fc.y] = half_l;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using VecF = vec<float, E>;
            using VecT = vec<T, E>;
            VecF my_merged = VecF(0.0f);
            float my_m = -FLT_MAX, my_l = 0.0f;
            const int sg_slot = QPT > 1 ? ((int)sg / GQA) : 0;
            const int sg_qi = sib_lead ? sib_row - sg_slot : i0 + sg_slot;
            const int sg_h = kvh * GQA + (QPT > 1 ? ((int)sg % GQA) : (int)sg);
            const int sg_qpos = qstart + ((sib_lead && sg_qi == sib_row) ? sib_q : sg_qi);
            const int sg_qpos_hi = qstart + sg_qi;
            const int sg_lo = ink2::lowest_key(sg_qpos, base, window);
            const bool sg_valid = ((int)sg < pairs) && part_active && (sg_lo <= (p + 1) * PTOK - 1) && (sg_qpos_hi >= p * PTOK);
            if (sg_valid) {
                my_m = tg_hm[sg];
                my_l = tg_hl[sg];
                float ma, mw;
                ink2::merge_partition_scalars(my_m, my_l, tg_hm[8 + sg], tg_hl[8 + sg], ma, mw);
                const VecF h0v = reinterpret_cast<threadgroup const VecF*>(tg_o + (int)sg * D)[lane];
                const VecF h1v = reinterpret_cast<threadgroup const VecF*>(tg_o + (PAIRS_CAP + (int)sg) * D)[lane];
                my_merged = fma(h1v, mw, h0v * ma);
            }
        """#

    /// 8-simdgroup split-phase `.split` pass (exact same arithmetic as `fused8Body` and `sequential8Body`).
    static let split8Body =
        split8Core + "\n" + #"""
                if (sg_valid) {
                    const size_t slot = ((size_t)(b * QH + sg_h) * L + sg_qi) * maxparts + z;
                    const size_t slots = (size_t)nrows * QH * L * maxparts;
                    reinterpret_cast<device VecF*>(partials + slot * D)[lane] = my_merged;
                    if (lane == 0) {
                        *reinterpret_cast<device float2*>(partials + slots * D + slot * 2) = float2(my_m, my_l);
                    }
                }
            """# + "\n" + split8Zeroing

    /// Zeroes the arrays `split8Core` declares, after their last use. Every thread
    /// reaches it. Element stores keep `split8ThreadgroupBytes` exact.
    private static let split8Zeroing = #"""
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(tg_pf, 8 * 128, tid, 256);
            threadgroup_zero_span(tg_o, 2 * PAIRS_CAP * D, tid, 256);
            threadgroup_zero_span(tg_tmax, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_corr, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_ps, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_hm, 16, tid, 256);
            threadgroup_zero_span(tg_hl, 16, tid, 256);
            threadgroup_zero_span(tg_page_id, 8, tid, 256);
            threadgroup_zero_span(tg_page_act, 8, tid, 256);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """#

    /// Dead-tile skip and post-write partial-tile clamp for `fused8Body` in a batch-1
    /// verify window: fully dead tiles zero output on `z == 0` and return without reading
    /// KV or touching `counters`; partially dead tiles (e.g. `liveRows == 1` with `QPT == 2`)
    /// zero dead rows on `z == 0` and clamp `i1`/`pairs`/`has_second` (0-ULP exact on live rows).
    static let deadTile = #"""
            const int lr_lim = max(1, int(liveRows[0]));
            if (i0 >= lr_lim) {
                if (z == 0) {
                    for (int k = (int)tid; k < pairs * (D / 4); k += 256) {
                        const int pair = k / (D / 4);
                        const size_t row = (size_t)(b * L + i0 + pair / GQA) * QH + kvh * GQA + pair % GQA;
                        *reinterpret_cast<device vec<T, 4>*>(out + row * D + (k % (D / 4)) * 4) = vec<T, 4>(T(0));
                    }
                }
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }
            if (i1 >= lr_lim) {
                if (z == 0) {
                    const int dead_p0 = (lr_lim - i0) * GQA;
                    for (int k = (int)tid; k < (pairs - dead_p0) * (D / 4); k += 256) {
                        const int pair = dead_p0 + k / (D / 4);
                        const size_t row = (size_t)(b * L + i0 + pair / GQA) * QH + kvh * GQA + pair % GQA;
                        *reinterpret_cast<device vec<T, 4>*>(out + row * D + (k % (D / 4)) * 4) = vec<T, 4>(T(0));
                    }
                }
                i1 = lr_lim - 1;
                pairs = (i1 - i0 + 1) * GQA;
                has_second = (QPT > 1) && (i1 > i0);
            }
        """#

    /// 8-simdgroup split-phase fused decode/verify kernel (`PSUB == 8`).
    static let fused8Body = split8Core + "\n" + fused8Epilogue

    private static let fused8Epilogue = #"""
            (void)nrows;
            const int total_groups = (int)threadgroups_per_grid.y * (int)threadgroups_per_grid.x;
            const int gid = b * (int)threadgroups_per_grid.x + (int)threadgroup_position_in_grid.x;
            const size_t grp_slots = (size_t)PAIRS_CAP * maxparts;
            device coherent(device) float* wcoh = reinterpret_cast<device coherent(device) float*>(work);
            device coherent(device) float* vbase = wcoh + (size_t)gid * grp_slots * D;
            device coherent(device) float* mlbase = wcoh + (size_t)total_groups * grp_slots * D + (size_t)gid * grp_slots * 2;
            if (sg_valid) {
                if (maxparts == 1) {
                    const float sink_val = float(sinks[ink2::io_row<TM>(b, sg_h, sg_qi, QH, L)]);
                    const float2 f = ink2::sink_factors(my_m, my_l, sink_val);
                    VecT ov;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < E; e++) ov[e] = T(ink2::finish_value(my_merged[e], f));
                    reinterpret_cast<device VecT*>(out + ((size_t)(b * L + sg_qi) * QH + sg_h) * D)[lane] = ov;
                } else {
                    const size_t sidx = (size_t)sg * maxparts + z;
                    reinterpret_cast<device coherent(device) VecF*>(vbase + sidx * D)[lane] = my_merged;
                    if (lane == 0) {
                        *reinterpret_cast<device coherent(device) float2*>(mlbase + sidx * 2) = float2(my_m, my_l);
                    }
                }
            }
            // One partition stores its rows above; otherwise the last threadgroup to arrive
            // merges. Both are the same for the whole threadgroup, so every thread reaches
            // the zeroing at the end.
            const bool one_part = maxparts == 1;
            threadgroup uint* arrival = reinterpret_cast<threadgroup uint*>(tg_tmax);
            device atomic_uint* counter = reinterpret_cast<device atomic_uint*>(counters) + gid;
            bool last = false;
            if (!one_part) {
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (tid == 0) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    arrival[0] = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                last = arrival[0] == uint(maxparts - 1);
            }
            if (last) {
                threadgroup_barrier(mem_flags::mem_device);
                if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);

                if ((int)sg < pairs) {
                    const int pbeg = sg_lo / PTOK - pfirst, np = sg_qpos_hi / PTOK - sg_lo / PTOK + 1;
                    const size_t s0 = (size_t)sg * maxparts + pbeg;
                    const int own_k = z - pbeg;
                    const float sink_val = float(sinks[ink2::io_row<TM>(b, sg_h, sg_qi, QH, L)]);
                    float pm = -FLT_MAX, pl = 0.0f;
                    if ((int)lane < np) {
                        if ((int)lane == own_k) {
                            pm = my_m; pl = my_l;
                        } else {
                            const float2 ml = *reinterpret_cast<const device coherent(device) float2*>(mlbase + (s0 + (size_t)lane) * 2);
                            pm = ml.x; pl = ml.y;
                        }
                    }
                    float m = -FLT_MAX, l = 0.0f;
                    VecF acc = VecF(0.0f);
                    const int limit = min(np, FUSED_PARTS);
                    for (int k0 = 0; k0 < limit; k0 += 2) {
                        const VecF pv0 = (k0 == own_k)
                            ? my_merged
                            : reinterpret_cast<const device coherent(device) VecF*>(vbase + (s0 + (size_t)(k0 + 0)) * D)[lane];
                        const VecF pv1 = (k0 + 1 < limit)
                            ? ((k0 + 1 == own_k)
                                ? my_merged
                                : reinterpret_cast<const device coherent(device) VecF*>(vbase + (s0 + (size_t)(k0 + 1)) * D)[lane])
                            : VecF(0.0f);
                        float a, w;
                        ink2::merge_partition_scalars(m, l, simd_shuffle(pm, ushort(k0)), simd_shuffle(pl, ushort(k0)), a, w);
                        acc = fma(pv0, w, acc * a);
                        if (k0 + 1 < limit) {
                            ink2::merge_partition_scalars(m, l, simd_shuffle(pm, ushort(k0 + 1)), simd_shuffle(pl, ushort(k0 + 1)), a, w);
                            acc = fma(pv1, w, acc * a);
                        }
                    }
                    const float2 f = ink2::sink_factors(m, l, sink_val);
                    VecT ov;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < E; e++) ov[e] = T(ink2::finish_value(acc[e], f));
                    reinterpret_cast<device VecT*>(out + ((size_t)(b * L + sg_qi) * QH + sg_h) * D)[lane] = ov;
                }
            }
        """# + "\n" + split8Zeroing

    /// 8-simdgroup split-phase sequential kernel (`PSUB == 8`, `QPT <= 2`,
    /// `QPT * GQA <= 8`, `D % 32 == 0`, `S == 16`, `PTOK == 128`).
    /// Eliminates `sequentialBody`'s 320-432 B stack spills via 4-dim-parallel PV
    /// and TG-resident `tg_ro` (`PAIRS_CAP * D` floats); 0-ULP bit-identical.
    static let sequential8Body = #"""
            constexpr int NF = D / 8;
            constexpr int C_PER_SG = NF / 4;
            constexpr int HALF = PTOK / 2;
            constexpr int PAIRS_CAP = QPT * GQA;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const int L = TM ? q_shape[1] : q_shape[2];
            const int QH = TM ? q_shape[2] : q_shape[1];
            const int KVH = TM ? knew_shape[2] : knew_shape[1];
            PAGES_DECL
            const int NQT = (L + QPT - 1) / QPT;
            const uint tg = threadgroup_position_in_grid.x;
            const int qt = NQT - 1 - int(tg / uint(KVH));
            const int kvh = int(tg % uint(KVH));
            const int b = (int)threadgroup_position_in_grid.y;
            const int maxp = tables_shape[1];
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                && thread_position_in_grid.z == 0) {
                fence[0] = wfence[0] + 1;
            }
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0], base = info[1], tlen = info[2], window = info[3];
            const float sc_l2e = as_type<float>(info[4]);
            const int i0 = qt * QPT;
            const int i1 = min(L, i0 + QPT) - 1;
            const int pairs = (i1 - i0 + 1) * GQA;
            const bool has_second = (QPT > 1) && (i1 > i0);
            const device int32_t* table = tables + (size_t)b * maxp;
            if (HAS_WRITE) {
                ink2::write_new_tokens<T, S, D, 256, TM>(
                    b, kvh, KVH, L, i0, i1, knew, vnew, table, tlen, qstart, pages, tid);
            }
            // Sibling (last row, logical slot qstart + sib_q) leads its group, as in split8Core.
            const bool sib = (L == 3 || L == 4) && (info[7] != 0);
            const int sib_row = L - 1;
            const bool sib_lead = sib && i0 <= sib_row && sib_row <= i1;
            const int sib_q = min(int(info[7]), L - 2);
            const bool sib_tie = sib_lead && sib_q == 2;
            const int q0 = qstart + (sib_lead ? sib_q : i0), q_max = qstart + i1;
            const int lo_min = ink2::lowest_key(q0, base, window);
            const int pfirst = lo_min / PTOK;
            const int plast = q_max / PTOK;

            constexpr int TG_PF_FLOATS = (PAIRS_CAP * (D + 2) > 8 * 128) ? (PAIRS_CAP * (D + 2)) : (8 * 128);
            threadgroup float tg_pf[TG_PF_FLOATS];
            threadgroup float tg_ro[PAIRS_CAP * D];
            threadgroup float tg_tmax[8 * 8];
            threadgroup float tg_corr[8 * 8];
            threadgroup float tg_ps[8 * 8];
            threadgroup int tg_page_id[8];
            threadgroup uchar tg_page_act[8];

            const short2 fc = ink2::frag_coord(lane);
            const bool present = fc.y < pairs;
            const int qi_slot = QPT > 1 ? (fc.y / GQA) : 0;
            const int qi_row = present ? (sib_lead ? sib_row - qi_slot : i0 + qi_slot) : i0;
            const int qh_row = present ? (kvh * GQA + (QPT > 1 ? (fc.y % GQA) : fc.y)) : (kvh * GQA);
            const bool sib_lane = sib_lead && qi_row == sib_row;
            const int qi_log = sib_lane ? sib_q : qi_row;
            const int qpos_row = present ? (qstart + qi_log) : -1;
            const int lo_row = present ? ink2::lowest_key(qpos_row, base, window) : 0;
            const int sib_skip_k = sib_lead ? (qstart + sib_q) : -1;
            const int sib_self_k = sib_lead ? (qstart + sib_row) : -1;
            const int h_idx = (int)(sg >> 2);
            const int pk = (int)(sg & 3u);
            const int d_blk = pk, c_base = d_blk * C_PER_SG;
            const size_t head = (size_t)kvh * S * D;
            const uint row = present ? ink2::io_row<TM>(b, qh_row, qi_row, QH, L) : 0u;
            const device T* qptr = present ? (q + (size_t)row * D + fc.x) : (q + fc.x);
            const device T* rel_ptr = present ? (rel + (size_t)row * DREL) : rel;
            const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
            const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
            const int dense_stride = TM ? KVH * D : D;

            float rm = -FLT_MAX, rl = 0.0f;
            if (h_idx == 0 && present) {
                threadgroup float* rop = tg_ro + fc.y * D;
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < C_PER_SG; ci++) {
                    *reinterpret_cast<threadgroup float2*>(rop + (c_base + ci) * 8 + fc.x) = float2(0.0f);
                }
            }

            for (int p = pfirst; p <= plast; p++) {
                const int klo = max(p * PTOK, lo_min), khi = min((p + 1) * PTOK - 1, q_max);
                ink2::frag s0, s1;
                const int my_kp0 = p * PTOK + (int)sg * S;
                const int hlo = max(klo, p * PTOK + h_idx * HALF);
                const int hhi = min(khi, p * PTOK + (h_idx + 1) * HALF - 1);
                const int kp_beg = (hlo / S) * S, kp_end = (hhi / S) * S;
                const bool my_page_active = (hlo <= hhi) && (my_kp0 >= kp_beg) && (my_kp0 <= kp_end);
                const int fast_beg = max(kp_beg, ((base + S - 1) / S) * S);
                const int fast_end = min(kp_end, (qstart / S - 1) * S);
                const bool is_fast = my_page_active && (my_kp0 >= fast_beg) && (my_kp0 <= fast_end);
                const bool is_dense = my_page_active && (my_kp0 >= max(base, qstart)) && (my_kp0 + S <= qstart + L);
                int pg_entry = 0;
                if (my_page_active && !is_dense) {
                    pg_entry = is_fast ? table[(my_kp0 / S) % tlen] : ink2::page_of(table, my_kp0, S, tlen, qstart, base);
                }
                if (lane == 0) {
                    tg_page_act[sg] = my_page_active ? (is_fast ? 1 : (is_dense ? 3 : 2)) : 0;
                    tg_page_id[sg] = pg_entry;
                }
                if (my_page_active) {
                    const device T* kbase = is_dense
                        ? (kn + (size_t)(my_kp0 - qstart) * dense_stride)
                        : (pages.key_page(pg_entry) + head);
                    const int kstr = is_dense ? dense_stride : D;
                    const float tmax = ink2::page_qk_bias_tmax<NF, REL, DREL, BIAS, D, GQA, 4>(
                        s0, s1, my_kp0, is_fast || is_dense, kstr, kbase, kn, dense_stride,
                        qptr, sc_l2e, q0, has_second && !sib_tie, qpos_row, lo_row, qstart, base, L, rel_ptr, present, proj, lane,
                        sib_skip_k, sib_self_k, sib_lane);
                    if (fc.x == 0) tg_tmax[sg * 8 + fc.y] = tmax;
                } else if (fc.x == 0) {
                    tg_tmax[sg * 8 + fc.y] = -FLT_MAX;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (my_page_active) {
                    float m_prev = -FLT_MAX;
                    for (int j = 0; j < pk; j++) {
                        if (tg_page_act[h_idx * 4 + j] != 0) m_prev = max(m_prev, tg_tmax[(h_idx * 4 + j) * 8 + fc.y]);
                    }
                    const float mn = max(m_prev, tg_tmax[sg * 8 + fc.y]);
                    const float corr = exp2(m_prev - mn);
                    const float4 pfv(
                        exp2(s0.thread_elements()[0] - mn), exp2(s0.thread_elements()[1] - mn),
                        exp2(s1.thread_elements()[0] - mn), exp2(s1.thread_elements()[1] - mn));
                    *reinterpret_cast<threadgroup float4*>(tg_pf + sg * 128 + lane * 4) = pfv;
                    float ps = (pfv.x + pfv.y) + (pfv.z + pfv.w);
                    ps += simd_shuffle_xor(ps, ushort(1));
                    ps += simd_shuffle_xor(ps, ushort(8));
                    if (fc.x == 0) {
                        tg_corr[sg * 8 + fc.y] = corr;
                        tg_ps[sg * 8 + fc.y] = ps;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                ink2::frag o[C_PER_SG];
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < C_PER_SG; ci++) o[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float half_m = -FLT_MAX, half_l = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const int pg_slot = h_idx * 4 + j;
                    const uchar act = tg_page_act[pg_slot];
                    if (act == 0) continue;
                    const float corr = tg_corr[pg_slot * 8 + fc.y];
                    const float ps = tg_ps[pg_slot * 8 + fc.y];
                    half_m = max(half_m, tg_tmax[pg_slot * 8 + fc.y]);
                    half_l = fma(half_l, corr, ps);
                    const float4 pfv = *reinterpret_cast<threadgroup const float4*>(tg_pf + pg_slot * 128 + lane * 4);
                    ink2::frag pf0, pf1;
                    ink2::set_frag(pf0, pfv.x, pfv.y);
                    ink2::set_frag(pf1, pfv.z, pfv.w);
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < C_PER_SG; ci++) {
                        o[ci].thread_elements()[0] *= corr;
                        o[ci].thread_elements()[1] *= corr;
                    }
                    if (act == 1 || act == 3) {
                        const int kp0 = p * PTOK + pg_slot * S;
                        const int vstr = (act == 3) ? dense_stride : D;
                        const device T* vbase_p = (act == 3)
                            ? (vn + (size_t)(kp0 - qstart) * dense_stride)
                            : (pages.value_page(tg_page_id[pg_slot]) + head);
                        const device T* vp0 = vbase_p + (size_t)fc.y * vstr + c_base * 8 + fc.x;
                        const device T* vp1 = vp0 + (size_t)8 * vstr;
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            const float2 v0 = float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + ci * 8));
                            ink2::frag vf0; ink2::set_frag(vf0, v0.x, v0.y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            const float2 v1 = float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + ci * 8));
                            ink2::frag vf1; ink2::set_frag(vf1, v1.x, v1.y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    } else {
                        const int kp0 = p * PTOK + pg_slot * S;
                        const int pv0 = kp0 + fc.y, pv1 = pv0 + 8;
                        const bool vok0 = pv0 >= base && pv0 < qstart + L, vok1 = pv1 >= base && pv1 < qstart + L;
                        const device T* vpage = pages.value_page(tg_page_id[pg_slot]) + head;
                        const device T* vp0 = (pv0 >= qstart ? (vn + (size_t)(pv0 - qstart) * dense_stride) : (vpage + (size_t)fc.y * D)) + c_base * 8 + fc.x;
                        const device T* vp1 = (pv1 >= qstart ? (vn + (size_t)(pv1 - qstart) * dense_stride) : (vpage + (size_t)(fc.y + 8) * D)) + c_base * 8 + fc.x;
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            const float2 v0 = vok0 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + ci * 8)) : float2(0.0f);
                            ink2::frag vf0; ink2::set_frag(vf0, v0.x, v0.y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            const float2 v1 = vok1 ? float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + ci * 8)) : float2(0.0f);
                            ink2::frag vf1; ink2::set_frag(vf1, v1.x, v1.y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (h_idx == 1 && present) {
                    threadgroup float* dst = tg_pf + fc.y * (D + 2);
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < C_PER_SG; ci++) {
                        *reinterpret_cast<threadgroup float2*>(dst + (c_base + ci) * 8 + fc.x) =
                            float2(o[ci].thread_elements()[0], o[ci].thread_elements()[1]);
                    }
                    if (d_blk == 0 && fc.x == 0) {
                        dst[D] = half_m;
                        dst[D + 1] = half_l;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (h_idx == 0 && present && lo_row <= (p + 1) * PTOK - 1 && qstart + qi_row >= p * PTOK) {
                    threadgroup const float* src = tg_pf + fc.y * (D + 2);
                    threadgroup float* rop = tg_ro + fc.y * D;
                    float ha, hb;
                    ink2::merge_partition_scalars(half_m, half_l, src[D], src[D + 1], ha, hb);
                    float pa, pb;
                    ink2::merge_partition_scalars(rm, rl, half_m, half_l, pa, pb);
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < C_PER_SG; ci++) {
                        const float2 hv = *reinterpret_cast<threadgroup const float2*>(src + (c_base + ci) * 8 + fc.x);
                        const float2 rv = *reinterpret_cast<threadgroup const float2*>(rop + (c_base + ci) * 8 + fc.x);
                        *reinterpret_cast<threadgroup float2*>(rop + (c_base + ci) * 8 + fc.x) = float2(
                            ink2::merge_value(rv.x, ink2::merge_value(o[ci].thread_elements()[0], hv.x, ha, hb), pa, pb),
                            ink2::merge_value(rv.y, ink2::merge_value(o[ci].thread_elements()[1], hv.y, ha, hb), pa, pb));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (h_idx == 0 && present) {
                const float2 f = ink2::sink_factors(rm, rl, float(sinks[ink2::io_row<TM>(b, qh_row, qi_row, QH, L)]));
                threadgroup const float* rop = tg_ro + fc.y * D;
                device T* orow = out + ((size_t)(b * L + qi_row) * QH + qh_row) * D;
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < C_PER_SG; ci++) {
                    const float2 rv = *reinterpret_cast<threadgroup const float2*>(rop + (c_base + ci) * 8 + fc.x);
                    SEQ8_OGATE_EPILOGUE
                }
            }
            // Every thread reaches this point. Element stores keep
            // `sequential8ThreadgroupBytes` exact.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(tg_pf, TG_PF_FLOATS, tid, 256);
            threadgroup_zero_span(tg_ro, PAIRS_CAP * D, tid, 256);
            threadgroup_zero_span(tg_tmax, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_corr, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_ps, 8 * 8, tid, 256);
            threadgroup_zero_span(tg_page_id, 8, tid, 256);
            threadgroup_zero_span(tg_page_act, 8, tid, 256);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """#

    /// Helpers for `fused8PrepBody`: exact 0-ULP simd reduction + TG-sourced Q/rel/K QK^T.
    static let fusedPrepHeader = #"""
        namespace ink2 {
        inline float prep_simd_total(float v) {
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            v += simd_shuffle_down(v, 2);
            v += simd_shuffle_down(v, 1);
            return v;
        }

        template <int NF, int REL, int DREL, int BIAS, int D, int GQA, int QK_U, bool U4_KQ = false, bool U4_SLOW = false, typename T, typename PT>
        inline float page_qk_bias_tmax_tg(
            thread frag& s0, thread frag& s1, int kp0, bool is_fast,
            const device T* kpage, const threadgroup T* kn_tg,
            const threadgroup T* qptr, float sc_l2e,
            int q0, bool has_second, int qpos, int lo, int qstart, int base, int L,
            const threadgroup T* rel_ptr, bool present, const device PT* proj, uint lane,
            int sib_skip_k = -1, int sib_self_k = -1, bool sib_lane = true)
        {
            const short2 fc = frag_coord(lane);
            s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (is_fast) {
                if constexpr (U4_KQ && sizeof(T) == 2 && (NF % 4 == 0)) {
                    const threadgroup T* q_row = qptr - fc.x;
                    const int sub = fc.x >> 1;
                    const device T* kp0_row = kpage + (size_t)(fc.x + (fc.y & 1)) * D + (fc.y >> 1) * 8;
                    const device T* kp1_row = kp0_row + (size_t)8 * D;
                    #pragma clang loop unroll(disable)
                    for (int c0 = 0; c0 < NF; c0 += 4) {
                        const uint4 k0_raw = *reinterpret_cast<const device uint4*>(kp0_row + c0 * 8);
                        const uint4 k1_raw = *reinterpret_cast<const device uint4*>(kp1_row + c0 * 8);
                        const uint4 qt = transpose_q4(*reinterpret_cast<const threadgroup uint4*>(q_row + (c0 + sub) * 8), lane);
                        const uint4 k0t = transpose_k4(k0_raw, lane);
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < 4; ci++) {
                            const vec<T, 2> qv = as_type<vec<T, 2>>(qt[ci]);
                            const vec<T, 2> kv0 = as_type<vec<T, 2>>(k0t[ci]);
                            frag qc, kt0;
                            set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                            set_frag(kt0, float(kv0[0]), float(kv0[1]));
                            simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                        }
                        const uint4 k1t = transpose_k4(k1_raw, lane);
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < 4; ci++) {
                            const vec<T, 2> qv = as_type<vec<T, 2>>(qt[ci]);
                            const vec<T, 2> kv1 = as_type<vec<T, 2>>(k1t[ci]);
                            frag qc, kt1;
                            set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                            set_frag(kt1, float(kv1[0]), float(kv1[1]));
                            simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                        }
                    }
                } else {
                    const device T* kp0_ptr = kpage + (size_t)fc.x * D + fc.y;
                    const device T* kp1_ptr = kp0_ptr + (size_t)8 * D;
                    constexpr int U = (NF >= QK_U && NF % QK_U == 0) ? QK_U : NF;
                    #pragma clang loop unroll(disable)
                    for (int c0 = 0; c0 < NF; c0 += U) {
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < U; ci++) {
                            const int c = c0 + ci;
                            const vec<T, 2> qv = *reinterpret_cast<const threadgroup vec<T, 2>*>(qptr + c * 8);
                            frag qc, kt0, kt1;
                            set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                            set_frag(kt0, float(kp0_ptr[c * 8]), float(kp0_ptr[c * 8 + D]));
                            simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                            set_frag(kt1, float(kp1_ptr[c * 8]), float(kp1_ptr[c * 8 + D]));
                            simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                        }
                    }
                }
            } else if constexpr (U4_SLOW && sizeof(T) == 2 && (NF % 4 == 0)) {
                // The page holding qstart in the fast path's uint4 form: each lane loads its own key row
                // (fc.x + (fc.y & 1), and that row + 8) from the new-key rows in threadgroup memory or from
                // the page, or zero for rows outside [base, qstart + L) (a select, never a multiply); then
                // the fast path's transposes and the same MMA chunk order per accumulator.
                const threadgroup T* q_row = qptr - fc.x;
                const int sub = fc.x >> 1;
                const int ra = fc.x + (fc.y & 1);
                const int pa = kp0 + ra, pb = pa + 8;
                const bool oka = pa >= base && pa < qstart + L, okb = pb >= base && pb < qstart + L;
                const int coff = (fc.y >> 1) * 8;
                #pragma clang loop unroll(disable)
                for (int c0 = 0; c0 < NF; c0 += 4) {
                    const int col = c0 * 8 + coff;
                    uint4 k0_raw = uint4(0u), k1_raw = uint4(0u);
                    if (oka) {
                        if (pa >= qstart) {
                            k0_raw = *reinterpret_cast<const threadgroup uint4*>(kn_tg + (pa - qstart) * D + col);
                        } else {
                            k0_raw = *reinterpret_cast<const device uint4*>(kpage + (size_t)ra * D + col);
                        }
                    }
                    if (okb) {
                        if (pb >= qstart) {
                            k1_raw = *reinterpret_cast<const threadgroup uint4*>(kn_tg + (pb - qstart) * D + col);
                        } else {
                            k1_raw = *reinterpret_cast<const device uint4*>(kpage + (size_t)(ra + 8) * D + col);
                        }
                    }
                    const uint4 qt = transpose_q4(*reinterpret_cast<const threadgroup uint4*>(q_row + (c0 + sub) * 8), lane);
                    const uint4 k0t = transpose_k4(k0_raw, lane);
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < 4; ci++) {
                        const vec<T, 2> qv = as_type<vec<T, 2>>(qt[ci]);
                        const vec<T, 2> kv0 = as_type<vec<T, 2>>(k0t[ci]);
                        frag qc, kt0;
                        set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                        set_frag(kt0, float(kv0[0]), float(kv0[1]));
                        simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                    }
                    const uint4 k1t = transpose_k4(k1_raw, lane);
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < 4; ci++) {
                        const vec<T, 2> qv = as_type<vec<T, 2>>(qt[ci]);
                        const vec<T, 2> kv1 = as_type<vec<T, 2>>(k1t[ci]);
                        frag qc, kt1;
                        set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                        set_frag(kt1, float(kv1[0]), float(kv1[1]));
                        simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                    }
                }
            } else {
                const int p00 = kp0 + fc.x, p01 = p00 + 1, p10 = p00 + 8, p11 = p10 + 1;
                const bool ok00 = p00 >= base && p00 < qstart + L, ok01 = p01 >= base && p01 < qstart + L;
                const bool ok10 = p10 >= base && p10 < qstart + L, ok11 = p11 >= base && p11 < qstart + L;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < NF; c++) {
                    const vec<T, 2> qv = *reinterpret_cast<const threadgroup vec<T, 2>*>(qptr + c * 8);
                    frag qc, kt0, kt1;
                    set_frag(qc, float(qv[0]) * sc_l2e, float(qv[1]) * sc_l2e);
                    const float v00 = ok00 ? float(p00 >= qstart ? kn_tg[(p00 - qstart) * D + fc.y + c * 8] : kpage[(size_t)fc.x * D + fc.y + c * 8]) : 0.0f;
                    const float v01 = ok01 ? float(p01 >= qstart ? kn_tg[(p01 - qstart) * D + fc.y + c * 8] : kpage[(size_t)(fc.x + 1) * D + fc.y + c * 8]) : 0.0f;
                    const float v10 = ok10 ? float(p10 >= qstart ? kn_tg[(p10 - qstart) * D + fc.y + c * 8] : kpage[(size_t)(fc.x + 8) * D + fc.y + c * 8]) : 0.0f;
                    const float v11 = ok11 ? float(p11 >= qstart ? kn_tg[(p11 - qstart) * D + fc.y + c * 8] : kpage[(size_t)(fc.x + 9) * D + fc.y + c * 8]) : 0.0f;
                    set_frag(kt0, v00, v01);
                    simdgroup_multiply_accumulate(s0, qc, kt0, s0);
                    set_frag(kt1, v10, v11);
                    simdgroup_multiply_accumulate(s1, qc, kt1, s1);
                }
            }
            const int dbase = q0 - kp0 - 15;
            const bool has_self = (sib_self_k >= kp0 && sib_self_k < kp0 + 16);
            if (BIAS == 1 && (dbase < REL || has_self)) {
                frag a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                frag a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                frag a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const bool all_in = !has_self && (dbase >= 0 && dbase + 15 + (has_second ? 1 : 0) < REL);
                const int d_extra = q0 - kp0 + 1;
                constexpr int NKC = (DREL + 7) / 8;
                _Pragma("clang loop unroll(full)")
                for (int kc = 0; kc < NKC; kc++) {
                    const int rt = kc * 8 + fc.x;
                    float r0 = 0.0f, r1 = 0.0f;
                    if (DREL == 16) {
                        const vec<T, 2> rv = present ? *reinterpret_cast<const threadgroup vec<T, 2>*>(rel_ptr + rt) : vec<T, 2>(T(0));
                        r0 = float(rv[0]) * kLog2e;
                        r1 = float(rv[1]) * kLog2e;
                    } else if (present) {
                        r0 = (rt < DREL) ? float(rel_ptr[rt]) * kLog2e : 0.0f;
                        r1 = (rt + 1 < DREL) ? float(rel_ptr[rt + 1]) * kLog2e : 0.0f;
                    }
                    frag rf; set_frag(rf, r0, r1);
                    const int kr = kc * 8 + fc.y;
                    const bool live = (DREL == 16) || (kr < DREL);
                    const device PT* pr = proj + ((DREL == 16) ? kr : min(kr, DREL - 1)) * REL;
                    if (all_in) {
                        const int d0a = q0 - (kp0 + fc.x);
                        const int d0b = d0a - 8;
                        frag pfr0, pfr1;
                        set_frag(pfr0, live ? float(pr[d0a]) : 0.0f, live ? float(pr[d0a - 1]) : 0.0f);
                        simdgroup_multiply_accumulate(a0, rf, pfr0, a0);
                        set_frag(pfr1, live ? float(pr[d0b]) : 0.0f, live ? float(pr[d0b - 1]) : 0.0f);
                        simdgroup_multiply_accumulate(a1, rf, pfr1, a1);
                        if (has_second) {
                            frag pfr2;
                            set_frag(pfr2, (live && fc.x == 0) ? float(pr[d_extra]) : 0.0f, 0.0f);
                            simdgroup_multiply_accumulate(a2, rf, pfr2, a2);
                        }
                    } else {
                        int d0a = q0 - (kp0 + fc.x), d0b = d0a - 1;
                        int d1a = d0a - 8, d1b = d1a - 1;
                        if (has_self) {
                            const int kx = kp0 + fc.x;
                            if (kx == sib_self_k) d0a = 0;
                            if (kx + 1 == sib_self_k) d0b = 0;
                            if (kx + 8 == sib_self_k) d1a = 0;
                            if (kx + 9 == sib_self_k) d1b = 0;
                        }
                        frag pfr0, pfr1;
                        set_frag(pfr0, (live && d0a >= 0 && d0a < REL) ? float(pr[d0a]) : 0.0f,
                                       (live && d0b >= 0 && d0b < REL) ? float(pr[d0b]) : 0.0f);
                        simdgroup_multiply_accumulate(a0, rf, pfr0, a0);
                        set_frag(pfr1, (live && d1a >= 0 && d1a < REL) ? float(pr[d1a]) : 0.0f,
                                       (live && d1b >= 0 && d1b < REL) ? float(pr[d1b]) : 0.0f);
                        simdgroup_multiply_accumulate(a1, rf, pfr1, a1);
                        if (has_second) {
                            frag pfr2;
                            set_frag(pfr2, (live && fc.x == 0 && d_extra >= 0 && d_extra < REL) ? float(pr[d_extra]) : 0.0f, 0.0f);
                            simdgroup_multiply_accumulate(a2, rf, pfr2, a2);
                        }
                    }
                }
                float b00 = a0.thread_elements()[0], b01 = a0.thread_elements()[1];
                float b10 = a1.thread_elements()[0], b11 = a1.thread_elements()[1];
                if (has_second) {
                    const ushort prev_lane = ushort((fc.x == 0 || fc.x == 4) ? (lane ^ 9u) : (lane ^ 1u));
                    const float sh0 = simd_shuffle(b01, prev_lane);
                    const float sh1 = simd_shuffle(b11, prev_lane);
                    if (fc.y >= GQA) {
                        const float nb00 = (fc.x == 0) ? a2.thread_elements()[0] : sh0;
                        const float nb01 = b00;
                        const float nb10 = (fc.x == 0) ? sh0 : sh1;
                        const float nb11 = b10;
                        b00 = nb00; b01 = nb01; b10 = nb10; b11 = nb11;
                    }
                }
                if (__builtin_expect(!has_self, 1)) {
                    const int d00 = qpos - (kp0 + fc.x);
                    if (uint(d00) < uint(REL)) s0.thread_elements()[0] += b00;
                    if (uint(d00 - 1) < uint(REL)) s0.thread_elements()[1] += b01;
                    if (uint(d00 - 8) < uint(REL)) s1.thread_elements()[0] += b10;
                    if (uint(d00 - 9) < uint(REL)) s1.thread_elements()[1] += b11;
                } else {
                    const int k00 = kp0 + fc.x;
                    const int d00 = (k00 == sib_self_k) ? 0 : (qpos - k00);
                    const int d01 = (k00 + 1 == sib_self_k) ? 0 : (qpos - (k00 + 1));
                    const int d10 = (k00 + 8 == sib_self_k) ? 0 : (qpos - (k00 + 8));
                    const int d11 = (k00 + 9 == sib_self_k) ? 0 : (qpos - (k00 + 9));
                    if (uint(d00) < uint(REL)) s0.thread_elements()[0] += b00;
                    if (uint(d01) < uint(REL)) s0.thread_elements()[1] += b01;
                    if (uint(d10) < uint(REL)) s1.thread_elements()[0] += b10;
                    if (uint(d11) < uint(REL)) s1.thread_elements()[1] += b11;
                }
            }
            const int k00 = kp0 + fc.x;
            if (__builtin_expect(sib_skip_k < 0 || kp0 + 16 <= sib_skip_k, 1)) {
                s0.thread_elements()[0] = (qpos >= 0 && k00 >= lo && k00 <= qpos) ? s0.thread_elements()[0] : -INFINITY;
                s0.thread_elements()[1] = (qpos >= 0 && k00 + 1 >= lo && k00 + 1 <= qpos) ? s0.thread_elements()[1] : -INFINITY;
                s1.thread_elements()[0] = (qpos >= 0 && k00 + 8 >= lo && k00 + 8 <= qpos) ? s1.thread_elements()[0] : -INFINITY;
                s1.thread_elements()[1] = (qpos >= 0 && k00 + 9 >= lo && k00 + 9 <= qpos) ? s1.thread_elements()[1] : -INFINITY;
            } else {
                // Only the sibling query's lanes skip the rejected key and see their own key.
                const int m_skip = sib_lane ? sib_skip_k : -1, m_self = sib_lane ? sib_self_k : -1;
                s0.thread_elements()[0] = (qpos >= 0 && k00 >= lo && ((k00 <= qpos && k00 != m_skip) || k00 == m_self)) ? s0.thread_elements()[0] : -INFINITY;
                s0.thread_elements()[1] = (qpos >= 0 && k00 + 1 >= lo && ((k00 + 1 <= qpos && k00 + 1 != m_skip) || k00 + 1 == m_self)) ? s0.thread_elements()[1] : -INFINITY;
                s1.thread_elements()[0] = (qpos >= 0 && k00 + 8 >= lo && ((k00 + 8 <= qpos && k00 + 8 != m_skip) || k00 + 8 == m_self)) ? s1.thread_elements()[0] : -INFINITY;
                s1.thread_elements()[1] = (qpos >= 0 && k00 + 9 >= lo && ((k00 + 9 <= qpos && k00 + 9 != m_skip) || k00 + 9 == m_self)) ? s1.thread_elements()[1] : -INFINITY;
            }
            float tmax = max(max(s0.thread_elements()[0], s0.thread_elements()[1]), max(s1.thread_elements()[0], s1.thread_elements()[1]));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            return tmax;
        }
        }  // namespace ink2

        """#

    /// Fused `attentionPrep` + `fused8Body` (`PSUB == 8`, `KS == 4`, `L <= 4`, `D % 32 == 0`, `DREL <= 16`).
    /// Eliminates `attentionPrepKernel` dispatch and all intermediate Q/K/V/rel/sink DRAM round-trips;
    /// stages prepared Q/rel/sinks/new-KV in TG SRAM (`< 15 KB`, `63-68 GPRs`, `0 B` spill on `g17s`),
    /// writes new K/V directly to pages and updated conv states to `cn` on `z == 0`. 0-ULP exact.
    static let fused8PrepBody = #"""
            constexpr int NF = D / 8;
            constexpr int C_PER_SG = NF / 4;
            constexpr int E = D / 32;
            constexpr int HALF = PTOK / 2;
            constexpr int PAIRS_CAP = QPT * GQA;
            constexpr int DPL = D / 32;
            constexpr int QH = KVH * GQA;
            constexpr int C = KVH * D;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_position_in_threadgroup.x;
            const int b = (int)threadgroup_position_in_grid.y;
            const int z = (int)threadgroup_position_in_grid.z;
            const int maxparts = (int)threadgroups_per_grid.z;
            const int nrows = (int)threadgroups_per_grid.y;
            const int L = prod_shape[0] / nrows;
            PAGES_DECL
            const int groups = (L + QPT - 1) / QPT;
            const int kvh = (int)threadgroup_position_in_grid.x / groups;
            const int g = (int)threadgroup_position_in_grid.x % groups;
            const int i0 = g * QPT;
            int i1 = min(i0 + QPT - 1, L - 1);
            int pairs = (i1 - i0 + 1) * GQA;
            bool has_second = (QPT > 1) && (i1 > i0);
            const int maxp = tables_shape[1];
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
                && thread_position_in_grid.z == 0) {
                fence[0] = wfence[0] + 1;
            }
            const device int32_t* info = rowinfo + b * 8;
            const int qstart = info[0], base = info[1], tlen = info[2], window = info[3];
            const float sc_l2e = as_type<float>(info[4]);
            const device int32_t* table = tables + (size_t)b * maxp;
            const int live_cap = LIVE_CAP_EXPR;
            const bool sib = (L == 3 || L == 4) && (info[7] != 0);

            if (i0 >= live_cap) {
                if (z == 0) {
                    if (HAS_WRITE) {
                        for (int t = i0; t <= i1; t++) {
                            const int pos = qstart + t;
                            const int page = table[(pos / S) % tlen];
                            const size_t dst = ((size_t)kvh * S + (pos % S)) * D;
                            if ((int)tid < D / 4) {
                                *reinterpret_cast<device vec<T, 4>*>(const_cast<device T*>(pages.key_page(page)) + dst + tid * 4) = vec<T, 4>(T(0));
                                *reinterpret_cast<device vec<T, 4>*>(const_cast<device T*>(pages.value_page(page)) + dst + tid * 4) = vec<T, 4>(T(0));
                            }
                        }
                    }
                    if constexpr (!PPACK) {
                        for (int k = (int)tid; k < pairs * (D / 4); k += 256) {
                            const int pair = k / (D / 4);
                            const size_t row = (size_t)(b * L + i0 + pair / GQA) * QH + kvh * GQA + pair % GQA;
                            *reinterpret_cast<device vec<T, 4>*>(out + row * D + (k % (D / 4)) * 4) = vec<T, 4>(T(0));
                        }
                    }
                }
                // The whole threadgroup returns here, before it uses threadgroup memory.
                return;
            }
            if (i1 >= live_cap) {
                if (z == 0) {
                    if (HAS_WRITE) {
                        for (int t = live_cap; t <= i1; t++) {
                            const int pos = qstart + t;
                            const int page = table[(pos / S) % tlen];
                            const size_t dst = ((size_t)kvh * S + (pos % S)) * D;
                            if ((int)tid < D / 4) {
                                *reinterpret_cast<device vec<T, 4>*>(const_cast<device T*>(pages.key_page(page)) + dst + tid * 4) = vec<T, 4>(T(0));
                                *reinterpret_cast<device vec<T, 4>*>(const_cast<device T*>(pages.value_page(page)) + dst + tid * 4) = vec<T, 4>(T(0));
                            }
                        }
                    }
                    if constexpr (!PPACK) {
                        const int dead_p0 = (live_cap - i0) * GQA;
                        for (int k = (int)tid; k < (pairs - dead_p0) * (D / 4); k += 256) {
                            const int pair = dead_p0 + k / (D / 4);
                            const size_t row = (size_t)(b * L + i0 + pair / GQA) * QH + kvh * GQA + pair % GQA;
                            *reinterpret_cast<device vec<T, 4>*>(out + row * D + (k % (D / 4)) * 4) = vec<T, 4>(T(0));
                        }
                    }
                }
                i1 = live_cap - 1;
                pairs = (i1 - i0 + 1) * GQA;
                has_second = (QPT > 1) && (i1 > i0);
            }

            // Sibling: the last row (2 of 3 or 3 of 4) has logical slot qstart + sib_q and leads its
            // group (split8Core). L == 3: its key takes the rejected key's scratch slot, so no
            // masking. L == 4: all keys are staged and its lanes mask qstart + sib_q .. qstart + 2.
            const int sib_row = L - 1;
            const bool sib_lead = sib && i0 <= sib_row && sib_row <= i1;
            const int sib_q = min(int(info[7]), L - 2);
            const bool sib_tie = sib_lead && sib_q == 2;
            const bool altRoot = sib_lead && L == 3;
            const int lastKey = altRoot ? 1 : i1;
            alignas(16) threadgroup T tg_q[PAIRS_CAP * D];
            threadgroup T tg_rel[PAIRS_CAP * DREL];
            threadgroup T tg_sk[PAIRS_CAP];
            alignas(16) threadgroup T tg_kn[4 * D];
            threadgroup T tg_vn[4 * D];

            // Fused attentionPrep preamble (lexically scoped so all prep GPRs die before Phase 1).
            {
                const int p_est = ink2::lowest_key(qstart, base, window) / PTOK + z;
                const bool need_kv = (z == 0) || ((p_est + 1) * PTOK > qstart && p_est * PTOK <= qstart + lastKey);
                if (need_kv) {
                    const bool isKey = sg < 4u;
                    const int t = (int)(sg & 3u);
                    if (t <= i1 && !(altRoot && t == 1)) {
                        const int r = b * L + t;
                        const bool r_live = r < live_cap;
                        const int c0 = kvh * D;
                        threadgroup T* kv_tg = (isKey ? tg_kn : tg_vn) + ((altRoot && t == 2) ? 1 : t) * D;
                        device T* pg_dst = nullptr;
                        if (HAS_WRITE && z == 0 && t >= i0) {
                            const int pos = qstart + t;
                            const int page = table[(pos / S) % tlen];
                            pg_dst = const_cast<device T*>(isKey ? pages.key_page(page) : pages.value_page(page))
                                + ((size_t)kvh * S + (pos % S)) * D;
                        }
                        if (!r_live) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < DPL; i++) {
                                const int d = (int)lane + 32 * i;
                                kv_tg[d] = T(0);
                                if (pg_dst) pg_dst[d] = T(0);
                            }
                        } else {
                            const int off = isKey ? KO : VO;
                            const int doff = isKey ? KDO : VDO;
                            const device float* cw = isKey ? kw : vw;
                            const float denom = metal::precise::sqrt(float(FULL ? 9 : 5));
                            const bool doCap = (z == 0 && t >= i0) && (CAP || t == L - 1);
                            const size_t cnOff = size_t(CAP ? r : b) * 3 * (2 * C) + (isKey ? 0 : C) + c0;
                            const device T* pr = prod + size_t(r) * NTOT;
                            const device T* pNow = pr + off + c0;
                            const size_t pb0 = (size_t)b * 3 * (2 * C) + (isKey ? 0 : C) + c0;
                            const int t_eff = (sib && t == sib_row) ? sib_q : t;
                            const device T* s1 = (t_eff >= 1) ? (prod + size_t(b * L + t_eff - 1) * NTOT + off + c0) : (convPrev + pb0 + (size_t)(t_eff + 2) * (2 * C));
                            const device T* s2 = (t_eff >= 2) ? (prod + size_t(b * L + t_eff - 2) * NTOT + off + c0) : (convPrev + pb0 + (size_t)(t_eff + 1) * (2 * C));
                            const device T* s3 = (t_eff >= 3) ? (prod + size_t(b * L + t_eff - 3) * NTOT + off + c0) : (convPrev + pb0 + (size_t)t_eff * (2 * C));
                            float y[DPL];
                            float ss = 0.0f;
                            if constexpr (FULL) {
                                const float dt0 = float(pr[doff + kvh * 4 + 0]);
                                const float dt1 = float(pr[doff + kvh * 4 + 1]);
                                const float dt2 = float(pr[doff + kvh * 4 + 2]);
                                const float dt3 = float(pr[doff + kvh * 4 + 3]);
                                const device float* cw0 = cw + 0 * C + c0;
                                const device float* cw1 = cw + 1 * C + c0;
                                const device float* cw2 = cw + 2 * C + c0;
                                const device float* cw3 = cw + 3 * C + c0;
                                _Pragma("clang loop unroll(full)")
                                for (int i = 0; i < DPL; i++) {
                                    const int d = (int)lane + 32 * i;
                                    const T now_t = pNow[d], h1 = s1[d], h2 = s2[d], h3 = s3[d];
                                    if (doCap) {
                                        cn[cnOff + 2 * (2 * C) + d] = now_t;
                                        cn[cnOff + 1 * (2 * C) + d] = h1;
                                        cn[cnOff + 0 * (2 * C) + d] = h2;
                                    }
                                    const float now = float(now_t);
                                    float acc = fma(now, cw0[d] + dt0, 0.0f);
                                    acc = fma(float(h1), cw1[d] + dt1, acc);
                                    acc = fma(float(h2), cw2[d] + dt2, acc);
                                    acc = fma(float(h3), cw3[d] + dt3, acc);
                                    float yi = (acc + now) / denom;
                                    if (RR) yi = float(static_cast<T>(yi));
                                    y[i] = yi;
                                    ss = fma(yi, yi, ss);
                                }
                            } else {
                                const device float4* cw4 = ((const device float4*)cw) + c0;
                                _Pragma("clang loop unroll(full)")
                                for (int i = 0; i < DPL; i++) {
                                    const int d = (int)lane + 32 * i;
                                    const float4 c4 = cw4[d];
                                    const T now_t = pNow[d], h0 = s3[d], h1 = s2[d], h2 = s1[d];
                                    if (doCap) {
                                        cn[cnOff + 0 * (2 * C) + d] = h1;
                                        cn[cnOff + 1 * (2 * C) + d] = h2;
                                        cn[cnOff + 2 * (2 * C) + d] = now_t;
                                    }
                                    const float now = float(now_t);
                                    float acc = fma(float(h0), c4.x, 0.0f);
                                    acc = fma(float(h1), c4.y, acc);
                                    acc = fma(float(h2), c4.z, acc);
                                    acc = fma(now, c4.w, acc);
                                    float yi = (acc + now) / denom;
                                    if (RR) yi = float(static_cast<T>(yi));
                                    y[i] = yi;
                                    ss = fma(yi, yi, ss);
                                }
                            }
                            ss = simd_shuffle(ink2::prep_simd_total(ss), 0);
                            const float f = isKey
                                ? min(prm[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f)
                                : metal::precise::rsqrt(ss / float(D) + prm[2]);
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < DPL; i++) {
                                const int d = (int)lane + 32 * i;
                                const T val = static_cast<T>(y[i] * f);
                                kv_tg[d] = val;
                                if (pg_dst) pg_dst[d] = val;
                            }
                        }
                    }
                }
                if ((int)sg < pairs) {
                    const int t_slot = QPT > 1 ? ((int)sg / GQA) : 0;
                    const int t = sib_lead ? sib_row - t_slot : i0 + t_slot;
                    const int h = kvh * GQA + (QPT > 1 ? ((int)sg % GQA) : (int)sg);
                    const int r = b * L + t;
                    const bool r_live = r < live_cap;
                    threadgroup T* q_tg = tg_q + (int)sg * D;
                    threadgroup T* rel_tg = tg_rel + (int)sg * DREL;
                    if (!r_live) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < DPL; i++) q_tg[(int)lane + 32 * i] = T(0);
                        if ((int)lane < DREL) rel_tg[lane] = T(0);
                        if (lane == 0) tg_sk[sg] = T(0);
                    } else {
                        float tau = 1.0f;
                        if constexpr (FULL) {
                            const int t_pos = (sib && t == sib_row) ? sib_q : t;
                            const float ratio = (float(qstart + t_pos) + 1.0f) / prm[3];
                            tau = 1.0f + prm[4] * metal::precise::log(max(ratio, 1.0f));
                        }
                        const device T* pr = prod + size_t(r) * NTOT;
                        const device T* pq = pr + QO + h * D;
                        const auto pqs = qs + h * D;
                        float qv[DPL];
                        float ss = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < DPL; i++) {
                            const int d = (int)lane + 32 * i;
                            qv[i] = float(pq[d]) * float(pqs[d]);
                            ss = fma(qv[i], qv[i], ss);
                        }
                        ss = simd_shuffle(ink2::prep_simd_total(ss), 0);
                        const float fq = min(prm[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < DPL; i++) {
                            const int d = (int)lane + 32 * i;
                            const float c = RR ? float(static_cast<T>(qv[i] * fq)) : qv[i] * fq;
                            q_tg[d] = static_cast<T>(c * tau);
                        }
                        const float rv = ((int)lane < DREL) ? float(pr[RO + h * DREL + lane]) * float(rsc[h * DREL + lane]) : 0.0f;
                        float rss = rv * rv;
                        rss += simd_shuffle_down(rss, 8);
                        rss += simd_shuffle_down(rss, 4);
                        rss += simd_shuffle_down(rss, 2);
                        rss += simd_shuffle_down(rss, 1);
                        rss = simd_shuffle(rss, 0);
                        const float fr = min(prm[1] / (metal::precise::sqrt(rss) + 1e-6f), 1.0f);
                        if ((int)lane < DREL) {
                            const float c = RR ? float(static_cast<T>(rv * fr)) : rv * fr;
                            rel_tg[lane] = static_cast<T>(c * tau);
                        }
                        if (lane == 0) tg_sk[sg] = pr[SO + h];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int pfirst = ink2::lowest_key(qstart, base, window) / PTOK;
            const int p = pfirst + z;
            const int q0 = qstart + (sib_lead ? sib_q : i0), q_max = qstart + lastKey;
            const int lo_min = ink2::lowest_key(q0, base, window);
            const int klo = max(p * PTOK, lo_min), khi = min((p + 1) * PTOK - 1, q_max);
            const bool part_active = klo <= khi;

            threadgroup float tg_pf[8 * 128];
            threadgroup float tg_o[2 * PAIRS_CAP * D];
            threadgroup float tg_tmax[8 * 8];
            threadgroup float tg_corr[8 * 8];
            threadgroup float tg_ps[8 * 8];
            threadgroup float tg_hm[16];
            threadgroup float tg_hl[16];
            threadgroup int tg_page_id[8];
            threadgroup uchar tg_page_act[8];

            const short2 fc = ink2::frag_coord(lane);
            const bool present = fc.y < pairs;
            const int qi_slot = QPT > 1 ? (fc.y / GQA) : 0;
            const int qi_row = present ? (sib_lead ? sib_row - qi_slot : i0 + qi_slot) : i0;
            const bool sib_lane = sib_lead && qi_row == sib_row;
            const int qi_log = sib_lane ? sib_q : qi_row;
            const int qpos_row = present ? (qstart + qi_log) : -1;
            const int lo_row = present ? ink2::lowest_key(qpos_row, base, window) : 0;
            // L == 3 needs no sibling masking: the rejected key was never staged.
            const int sib_skip_k = (sib_lead && !altRoot) ? (qstart + sib_q) : -1;
            const int sib_self_k = (sib_lead && !altRoot) ? (qstart + sib_row) : -1;
            const int h_idx = (int)(sg >> 2);
            const int pk = (int)(sg & 3u);
            const size_t head = (size_t)kvh * S * D;

            ink2::frag s0, s1;
            bool my_page_active = false;
            const int my_kp0 = p * PTOK + (int)sg * S;
            if (part_active) {
                const int hlo = max(klo, p * PTOK + h_idx * HALF);
                const int hhi = min(khi, p * PTOK + (h_idx + 1) * HALF - 1);
                const int kp_beg = (hlo / S) * S, kp_end = (hhi / S) * S;
                my_page_active = (hlo <= hhi) && (my_kp0 >= kp_beg) && (my_kp0 <= kp_end);
                const int fast_beg = max(kp_beg, ((base + S - 1) / S) * S);
                const int fast_end = min(kp_end, (qstart / S - 1) * S);
                const bool is_fast = my_page_active && (my_kp0 >= fast_beg) && (my_kp0 <= fast_end);
                int pg_entry = my_page_active
                    ? (is_fast ? table[(my_kp0 / S) % tlen] : ink2::page_of(table, my_kp0, S, tlen, qstart, base))
                    : 0;
                if (lane == 0) {
                    tg_page_act[sg] = my_page_active ? (is_fast ? 1 : 2) : 0;
                    tg_page_id[sg] = pg_entry;
                }
                if (my_page_active) {
                    const threadgroup T* qptr = present ? (tg_q + fc.y * D + fc.x) : (tg_q + fc.x);
                    const threadgroup T* rel_ptr = present ? (tg_rel + fc.y * DREL) : tg_rel;
                    const float tmax = ink2::page_qk_bias_tmax_tg<NF, REL, DREL, BIAS, D, GQA, 8, ((U4_OPT & 1) != 0), ((U4_OPT & 2) != 0)>(
                        s0, s1, my_kp0, is_fast, pages.key_page(pg_entry) + head, tg_kn,
                        qptr, sc_l2e, q0, has_second && !sib_tie, qpos_row, lo_row, qstart, base, lastKey + 1, rel_ptr, present, proj, lane,
                        sib_skip_k, sib_self_k, sib_lane);
                    if (fc.x == 0) tg_tmax[sg * 8 + fc.y] = tmax;
                } else if (fc.x == 0) {
                    tg_tmax[sg * 8 + fc.y] = -FLT_MAX;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (part_active && my_page_active) {
                float m_prev = -FLT_MAX;
                for (int j = 0; j < pk; j++) {
                    if (tg_page_act[h_idx * 4 + j] != 0) m_prev = max(m_prev, tg_tmax[(h_idx * 4 + j) * 8 + fc.y]);
                }
                const float mn = max(m_prev, tg_tmax[sg * 8 + fc.y]);
                const float corr = exp2(m_prev - mn);
                const float4 pfv(
                    exp2(s0.thread_elements()[0] - mn), exp2(s0.thread_elements()[1] - mn),
                    exp2(s1.thread_elements()[0] - mn), exp2(s1.thread_elements()[1] - mn));
                *reinterpret_cast<threadgroup float4*>(tg_pf + sg * 128 + lane * 4) = pfv;
                float ps = (pfv.x + pfv.y) + (pfv.z + pfv.w);
                ps += simd_shuffle_xor(ps, ushort(1));
                ps += simd_shuffle_xor(ps, ushort(8));
                if (fc.x == 0) {
                    tg_corr[sg * 8 + fc.y] = corr;
                    tg_ps[sg * 8 + fc.y] = ps;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int d_blk = pk, c_base = d_blk * C_PER_SG;
            ink2::frag o[C_PER_SG];
            _Pragma("clang loop unroll(full)")
            for (int ci = 0; ci < C_PER_SG; ci++) o[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float half_m = -FLT_MAX, half_l = 0.0f;
            if (part_active) {
                for (int j = 0; j < 4; j++) {
                    const int pg_slot = h_idx * 4 + j;
                    const uchar act = tg_page_act[pg_slot];
                    if (act == 0) continue;
                    const float corr = tg_corr[pg_slot * 8 + fc.y];
                    const float ps = tg_ps[pg_slot * 8 + fc.y];
                    half_m = max(half_m, tg_tmax[pg_slot * 8 + fc.y]);
                    half_l = fma(half_l, corr, ps);
                    const float4 pfv = *reinterpret_cast<threadgroup const float4*>(tg_pf + pg_slot * 128 + lane * 4);
                    ink2::frag pf0, pf1;
                    ink2::set_frag(pf0, pfv.x, pfv.y);
                    ink2::set_frag(pf1, pfv.z, pfv.w);
                    const device T* vpage = pages.value_page(tg_page_id[pg_slot]) + head;
                    _Pragma("clang loop unroll(full)")
                    for (int ci = 0; ci < C_PER_SG; ci++) {
                        o[ci].thread_elements()[0] *= corr;
                        o[ci].thread_elements()[1] *= corr;
                    }
                    if (act == 1) {
                        const device T* vp0 = vpage + (size_t)fc.y * D + c_base * 8 + fc.x;
                        const device T* vp1 = vp0 + 8 * D;
                        float2 va[C_PER_SG], vb[C_PER_SG];
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            va[ci] = float2(*reinterpret_cast<const device vec<T, 2>*>(vp0 + ci * 8));
                            vb[ci] = float2(*reinterpret_cast<const device vec<T, 2>*>(vp1 + ci * 8));
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            ink2::frag vf0, vf1;
                            ink2::set_frag(vf0, va[ci].x, va[ci].y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            ink2::set_frag(vf1, vb[ci].x, vb[ci].y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    } else {
                        const int kp0 = p * PTOK + pg_slot * S;
                        const int pv0 = kp0 + fc.y, pv1 = pv0 + 8;
                        const bool vok0 = pv0 >= base && pv0 <= q_max, vok1 = pv1 >= base && pv1 <= q_max;
                        _Pragma("clang loop unroll(full)")
                        for (int ci = 0; ci < C_PER_SG; ci++) {
                            const int col = (c_base + ci) * 8 + fc.x;
                            const float2 v0 = vok0 ? float2(pv0 >= qstart
                                ? *reinterpret_cast<const threadgroup vec<T, 2>*>(tg_vn + (pv0 - qstart) * D + col)
                                : *reinterpret_cast<const device vec<T, 2>*>(vpage + (size_t)fc.y * D + col)) : float2(0.0f);
                            ink2::frag vf0; ink2::set_frag(vf0, v0.x, v0.y);
                            simdgroup_multiply_accumulate(o[ci], pf0, vf0, o[ci]);
                            const float2 v1 = vok1 ? float2(pv1 >= qstart
                                ? *reinterpret_cast<const threadgroup vec<T, 2>*>(tg_vn + (pv1 - qstart) * D + col)
                                : *reinterpret_cast<const device vec<T, 2>*>(vpage + (size_t)(fc.y + 8) * D + col)) : float2(0.0f);
                            ink2::frag vf1; ink2::set_frag(vf1, v1.x, v1.y);
                            simdgroup_multiply_accumulate(o[ci], pf1, vf1, o[ci]);
                        }
                    }
                }
            }

            if (part_active && present) {
                threadgroup float* dst = tg_o + (h_idx * PAIRS_CAP + fc.y) * D;
                _Pragma("clang loop unroll(full)")
                for (int ci = 0; ci < C_PER_SG; ci++) {
                    *reinterpret_cast<threadgroup float2*>(dst + (c_base + ci) * 8 + fc.x) =
                        float2(o[ci].thread_elements()[0], o[ci].thread_elements()[1]);
                }
                if (d_blk == 0 && fc.x == 0) {
                    tg_hm[h_idx * 8 + fc.y] = half_m;
                    tg_hl[h_idx * 8 + fc.y] = half_l;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            using VecF = vec<float, E>;
            using VecT = vec<T, E>;
            VecF my_merged = VecF(0.0f);
            float my_m = -FLT_MAX, my_l = 0.0f;
            const int sg_slot = QPT > 1 ? ((int)sg / GQA) : 0;
            const int sg_qi = sib_lead ? sib_row - sg_slot : i0 + sg_slot;
            const int sg_h = kvh * GQA + (QPT > 1 ? ((int)sg % GQA) : (int)sg);
            const int sg_qpos = qstart + ((sib_lead && sg_qi == sib_row) ? sib_q : sg_qi);
            // L == 3 keeps the sibling's key at its logical slot; L == 4 reads it at qstart + 3.
            const int sg_qpos_hi = altRoot ? sg_qpos : qstart + sg_qi;
            const int sg_lo = ink2::lowest_key(sg_qpos, base, window);
            const bool sg_valid = ((int)sg < pairs) && part_active && (sg_lo <= (p + 1) * PTOK - 1) && (sg_qpos_hi >= p * PTOK);
            if (sg_valid) {
                my_m = tg_hm[sg];
                my_l = tg_hl[sg];
                float ma, mw;
                ink2::merge_partition_scalars(my_m, my_l, tg_hm[8 + sg], tg_hl[8 + sg], ma, mw);
                const VecF h0v = reinterpret_cast<threadgroup const VecF*>(tg_o + (int)sg * D)[lane];
                const VecF h1v = reinterpret_cast<threadgroup const VecF*>(tg_o + (PAIRS_CAP + (int)sg) * D)[lane];
                my_merged = fma(h1v, mw, h0v * ma);
            }
        """# + "\n"
        + fused8Epilogue.replacingOccurrences(
            of: "sinks[ink2::io_row<TM>(b, sg_h, sg_qi, QH, L)]", with: "tg_sk[sg]"
        )
        .replacingOccurrences(of: fused8OutStore, with: fusedPrepGatedOutStore)
        .replacingOccurrences(
            of: fused8PrepZeroingAnchor, with: fused8PrepZeroingAnchor + "\n" + fused8PrepZeroing)

    /// The prep arrays of `fused8PrepBody` are zeroed with the split-phase arrays, after
    /// the final merge reads `tg_sk`. Element stores keep `fused8PrepThreadgroupBytes` exact.
    private static let fused8PrepZeroingAnchor = "threadgroup_zero_span(tg_page_act, 8, tid, 256);"
    private static let fused8PrepZeroing = #"""
            threadgroup_zero_span(tg_q, PAIRS_CAP * D, tid, 256);
            threadgroup_zero_span(tg_rel, PAIRS_CAP * DREL, tid, 256);
            threadgroup_zero_span(tg_sk, PAIRS_CAP, tid, 256);
            threadgroup_zero_span(tg_kn, 4 * D, tid, 256);
            threadgroup_zero_span(tg_vn, 4 * D, tid, 256);
        """#

    private static let fused8OutStore =
        "reinterpret_cast<device VecT*>(out + ((size_t)(b * L + sg_qi) * QH + sg_h) * D)[lane] = ov;"

    /// `OGATE`: the oProj output gate applied once here, bit-exactly as `bytes_load_og_bf16`
    /// (`bf16(float(bf16 attn) * ink2_sigmoid(float(gate)))`, gate = `prod[row, OGO + h * D + d]`).
    /// `PPACK`: stores directly in W3 pair layout `[4, QH * D]` consumed by `oProjPostAttnConvPreKernel`
    /// with one `uint4` load per lane/K32 and zero SIMD shuffles (`0-ULP` exact).
    private static let fusedPrepGatedOutStore = #"""
                    if constexpr (OGATE) {
                        const device T* gp = prod + (size_t)(b * L + sg_qi) * NTOT + OGO + sg_h * D + lane * E;
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < E; e++) {
                            const float gv = float(gp[e]);
                            const float gy = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
                            ov[e] = T(float(ov[e]) * (gv < 0.0f ? gy : 1.0f - gy));
                        }
                    }
                    if constexpr (PPACK) {
                        const int pRow = b * L + sg_qi;
                        const int pLive = min(nrows * L, live_cap);
                        const uint pK = uint(QH * D);
                        const uint col0 = uint(sg_h * D) + lane * uint(E);
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < E; e++) {
                            const uint col = col0 + uint(e);
                            const uint pos = (col & ~7u) + ((col & 1u) << 2) + ((col >> 1) & 3u);
                            device T* pBase = out + 2u * pos;
                            const T val = ov[e];
                            pBase[(uint(pRow) >> 1) * 2u * pK + (uint(pRow) & 1u)] = val;
                            if (pRow + 1 == pLive) {
                                if (pRow == 0) pBase[1] = val;
                                if (pRow < 2) pBase[2u * pK] = val;
                                if (pRow < 3) pBase[2u * pK + 1u] = val;
                            }
                        }
                    } else {
                        reinterpret_cast<device VecT*>(out + ((size_t)(b * L + sg_qi) * QH + sg_h) * D)[lane] = ov;
                    }
        """#
}

// MARK: - Final-merge loop one partition per step (`DARKBLOOM_INKLING2_CS_ROLL`)

extension Inkling2PagedAttentionMetal {
    static func csOnce(_ s: String, _ old: String, _ new: String, from: String? = nil) -> String {
        let words = old.split(whereSeparator: { $0 == " " || $0 == "\n" }).map {
            NSRegularExpression.escapedPattern(for: String($0))
        }
        let rx = try! NSRegularExpression(pattern: words.joined(separator: "\\s+"))
        let ns = s as NSString
        let start = from.map { ns.range(of: $0).location } ?? 0
        precondition(start != NSNotFound, "Inkling2 CS1 kernel source changed: \(from ?? "")")
        let m = rx.firstMatch(in: s, range: NSRange(location: start, length: ns.length - start))
        precondition(m != nil, "Inkling2 CS1 kernel source changed: \(old.prefix(60))")
        return ns.replacingCharacters(in: m!.range, with: new)
    }

    private static let csNoUnroll = "_Pragma(\"clang loop unroll(disable)\")"

    /// `fused8PrepBody` with the CS bits applied. 64: the final merge of the partitions takes one
    /// partition per step, kept rolled (the record's step of two runs the same per-partition merges,
    /// `merge_partition_scalars` then `fma`, in the same order on the same values: same bits, 0.57 KB
    /// less kernel text on g17s).
    static func fusedPrepBodyCS(
        bits: Int, directPrefixLength: Int = 0, directSliding: Bool = false,
        shortPrefix: Bool = false
    ) -> String {
        var b = fused8PrepBody
        if bits & 64 != 0 {
            // The final merge takes one partition per step (the record's step of two runs the same
            // per-partition merges in the same order).
            b = csOnce(
                b,
                """
                for (int k0 = 0; k0 < limit; k0 += 2) {
                    const VecF pv0 = (k0 == own_k)
                        ? my_merged
                        : reinterpret_cast<const device coherent(device) VecF*>(vbase + (s0 + (size_t)(k0 + 0)) * D)[lane];
                    const VecF pv1 = (k0 + 1 < limit)
                        ? ((k0 + 1 == own_k)
                            ? my_merged
                            : reinterpret_cast<const device coherent(device) VecF*>(vbase + (s0 + (size_t)(k0 + 1)) * D)[lane])
                        : VecF(0.0f);
                    float a, w;
                    ink2::merge_partition_scalars(m, l, simd_shuffle(pm, ushort(k0)), simd_shuffle(pl, ushort(k0)), a, w);
                    acc = fma(pv0, w, acc * a);
                    if (k0 + 1 < limit) {
                        ink2::merge_partition_scalars(m, l, simd_shuffle(pm, ushort(k0 + 1)), simd_shuffle(pl, ushort(k0 + 1)), a, w);
                        acc = fma(pv1, w, acc * a);
                    }
                }
                """,
                csNoUnroll + """

                    for (int k0 = 0; k0 < limit; k0++) {
                        const VecF pv0 = (k0 == own_k)
                            ? my_merged
                            : reinterpret_cast<const device coherent(device) VecF*>(vbase + (s0 + (size_t)k0) * D)[lane];
                        float a, w;
                        ink2::merge_partition_scalars(m, l, simd_shuffle(pm, ushort(k0)), simd_shuffle(pl, ushort(k0)), a, w);
                        acc = fma(pv0, w, acc * a);
                    }
                    """)
        }
        guard (2 ... 4).contains(directPrefixLength) else { return b }
        // attendFusedPrep checks prod.shape[0] == batch * queries. Direct prefix/sliding
        // requires batch == 1 and QPT == 2, so the grid's groups are known here.
        var direct = directSliding ? directSlidingBody(b) : directPrefixBody(b)
        if shortPrefix {
            // With GQA 3 and eight SIMD groups, floor(x/3) == (3*x)>>3
            // for both sg and the fragment row. All page positions are nonnegative.
            // Earlier pages of an active page in this half are always active.
            direct =
                """
                static_assert(GQA == 3 && S == 16 && PTOK == 128, "shortPrefix specialization assumes GQA == 3, S == 16, PTOK == 128");
                """ + "\n" + direct
            direct = csOnce(direct, "if (tg_page_act[h_idx * 4 + j] != 0) m_prev =", "m_prev =")
            // A prefix has no holes. Stop at the first page after q_max,
            // and derive the V path directly from the first new token.
            direct = csOnce(direct, "threadgroup uchar tg_page_act[8];", "")
            direct = csOnce(direct, "threadgroup_zero_span(tg_page_act, 8, tid, 256);", "")
            direct = csOnce(direct, "tg_page_act[sg] = my_page_active ? (is_fast ? 1 : 2) : 0;", "")
            direct = csOnce(
                direct, "const uchar act = tg_page_act[pg_slot];", "const int pg = 8 * p + pg_slot;"
            )
            direct = csOnce(direct, "if (act == 0) continue;", "if (pg > (q_max >> 4)) break;")
            direct = csOnce(direct, "if (act == 1) {", "if (pg < (qstart >> 4)) {")
            direct = direct.replacingOccurrences(
                of: "QPT > 1 ? ((int)sg / GQA) : 0", with: "int((3u * sg) >> 3u)"
            )
            .replacingOccurrences(
                of: "(QPT > 1 ? ((int)sg % GQA) : (int)sg)",
                with: "(int(sg) - 3 * int((3u * sg) >> 3u))"
            )
            .replacingOccurrences(of: "QPT > 1 ? (fc.y / GQA) : 0", with: "((3 * int(fc.y)) >> 3)")
            .replacingOccurrences(of: "(pos % S)", with: "(pos & (S - 1))")
            .replacingOccurrences(of: "sg_qpos_hi / PTOK", with: "(sg_qpos_hi >> 7)")
        }
        return csOnce(
            direct, "const int L = prod_shape[0] / nrows;",
            "constexpr int L = \(directPrefixLength);")
    }

    // Prefix of at most REL positions, base = 0. For a live query the
    // distance fits iff the key is causal, or it is the remapped self.
    // The bias applies to the whole fragment as before. Only the sibling's
    // lanes replace the logical last key with their physical self.
    static let shortPrefixHeader: String = {
        var h = csOnce(fusedPrepHeader, "if (BIAS == 1 && (dbase < REL || has_self))", "")
        h = csOnce(
            h, "!has_self && (dbase >= 0 && dbase + 15 + (has_second ? 1 : 0) < REL)", "dbase >= 0")
        for d in ["d0a", "d0b", "d1a", "d1b", "d_extra"] {
            h = csOnce(h, "\(d) >= 0 && \(d) < REL", "\(d) >= 0")
        }
        guard let start = h.range(of: "if (__builtin_expect(!has_self, 1))")?.lowerBound,
            let end = h.range(of: "float tmax = max(", range: start ..< h.endIndex)?.lowerBound
        else {
            preconditionFailure("shortPrefixHeader: missing bias/causal block anchor")
        }
        h.replaceSubrange(
            start ..< end,
            with: """
                    const bool remap = sib_lane && sib_skip_k >= 0;
                    const int last = qpos - int(remap);
                    const int self_key = remap ? sib_self_k : -1;
                    const int k = kp0 + fc.x;
                    if (k     <= qpos || k     == sib_self_k) s0.thread_elements()[0] += b00;
                    if (k + 1 <= qpos || k + 1 == sib_self_k) s0.thread_elements()[1] += b01;
                    if (k + 8 <= qpos || k + 8 == sib_self_k) s1.thread_elements()[0] += b10;
                    if (k + 9 <= qpos || k + 9 == sib_self_k) s1.thread_elements()[1] += b11;
                    if (k     > last && k     != self_key) s0.thread_elements()[0] = -INFINITY;
                    if (k + 1 > last && k + 1 != self_key) s0.thread_elements()[1] = -INFINITY;
                    if (k + 8 > last && k + 8 != self_key) s1.thread_elements()[0] = -INFINITY;
                    if (k + 9 > last && k + 9 != self_key) s1.thread_elements()[1] = -INFINITY;
                }

                """)
        return h
    }()

    private static func directSlidingBody(_ source: String) -> String {
        // Sliding-window decode (B = 1, QPT = 2, maxparts > 1, base = 0, end > window):
        // same specialization as directPrefixBody with compile-time ring length TLEN.
        var b = csOnce(
            source, "const int b = (int)threadgroup_position_in_grid.y;", "constexpr int b = 0;")
        b = csOnce(b, "const int nrows = (int)threadgroups_per_grid.y;", "constexpr int nrows = 1;")
        b = csOnce(
            b,
            """
            const int kvh = (int)threadgroup_position_in_grid.x / groups;
            const int g = (int)threadgroup_position_in_grid.x % groups;
            """,
            """
            const int kvh = int(threadgroup_position_in_grid.x >> uint(groups - 1));
                const int g = int(threadgroup_position_in_grid.x & uint(groups - 1));
            """)
        b = csOnce(
            b, "const int qstart = info[0], base = info[1], tlen = info[2], window = info[3];",
            "const int qstart = info[0]; constexpr int base = 0, tlen = TLEN, window = WIN;")
        b = b.replacingOccurrences(
            of: "const bool r_live = r < live_cap;", with: "constexpr bool r_live = true;")
        b = b.replacingOccurrences(
            of: "table[(pos / S) % tlen]", with: "table[(uint(pos) / S) % uint(TLEN)]")
        b = b.replacingOccurrences(of: "maxparts == 1", with: "false")
        b = csOnce(b, "constexpr int HALF = PTOK / 2;", "")
        guard let start = b.range(of: "        const int hlo = max(klo,"),
            let end = b.range(of: "        if (lane == 0)", range: start.upperBound ..< b.endIndex)
        else {
            preconditionFailure("directSlidingBody: missing page activity block anchor")
        }
        b.replaceSubrange(
            start.lowerBound ..< end.lowerBound,
            with: """
                        my_page_active = (my_kp0 + (S - 1) >= klo) && (my_kp0 <= khi);
                        const bool is_fast = my_page_active && (my_kp0 + (S - 1) < qstart);
                        const int pg_entry = (my_page_active && my_kp0 < qstart) ? table[(uint(my_kp0) / S) % uint(TLEN)] : 0;

                """)
        return b
    }

    private static func directPrefixBody(_ source: String) -> String {
        // QPT = 2 and L = 2...4 give one or two groups per KV head.
        var b = csOnce(
            source, "const int b = (int)threadgroup_position_in_grid.y;", "constexpr int b = 0;")
        b = csOnce(b, "const int nrows = (int)threadgroups_per_grid.y;", "constexpr int nrows = 1;")
        b = csOnce(
            b, "const int qstart = info[0], base = info[1], tlen = info[2], window = info[3];",
            "const int qstart = info[0], tlen = info[2]; constexpr int base = 0, window = 0;")
        b = csOnce(
            b,
            """
            const int kvh = (int)threadgroup_position_in_grid.x / groups;
            const int g = (int)threadgroup_position_in_grid.x % groups;
            """,
            """
            const int kvh = int(threadgroup_position_in_grid.x >> uint(groups - 1));
                const int g = int(threadgroup_position_in_grid.x & uint(groups - 1));
            """)
        // Both prep blocks run only for t <= i1 after clipping i1 to live_cap - 1.
        b = b.replacingOccurrences(
            of: "const bool r_live = r < live_cap;", with: "constexpr bool r_live = true;")
        // All writes, including dead rows, have pos < tlen*S + 4. Only page tlen wraps.
        b = b.replacingOccurrences(
            of: "table[(pos / S) % tlen]",
            with: "table[uint(pos) / S == uint(tlen) ? 0u : uint(pos) / S]")
        b = b.replacingOccurrences(of: "maxparts == 1", with: "false")

        // Each SIMD group owns one aligned page. Only pages containing old keys read the table.
        b = csOnce(b, "constexpr int HALF = PTOK / 2;", "")
        guard let start = b.range(of: "        const int hlo = max(klo,"),
            let end = b.range(of: "        if (lane == 0)", range: start.upperBound ..< b.endIndex)
        else {
            preconditionFailure("directPrefixBody: missing page activity block anchor")
        }
        b.replaceSubrange(
            start.lowerBound ..< end.lowerBound,
            with: """
                        my_page_active = my_kp0 <= q_max;
                        const bool is_fast = my_kp0 + (S - 1) < qstart;
                        const int pg_entry = my_page_active && my_kp0 < qstart ? table[uint(my_kp0) / S] : 0;

                """)
        return b
    }
}

// MARK: - Dense r8 prefill grid order and early value load (`DARKBLOOM_INKLING2_PREFILL_ATTN_GRID`)

extension Inkling2PagedAttentionMetal {
    /// `prefillSource` with the grid bits: 1 orders threadgroups (query tile, block, kv head), 2 loads the
    /// tile's first value fragments before the last Q K^T MMA. Same bits; nil if an anchor is missing.
    static func prefillGridSource(_ body: String, bits: Int) -> String? {
        func once(_ s: String?, _ old: String, _ new: String) -> String? {
            guard let s, let r = s.range(of: old) else { return nil }
            return s.replacingCharacters(in: r, with: new)
        }
        var b: String? = body
        if bits & 1 != 0 {
            b = once(b, "const uint tg_tile = (NS == 1) ? (tg / blk_div) : tg;", "")
            b = once(
                b, "const int blk_idx = (NS == 1) ? int(tg - tg_tile * blk_div) : int(sg);", "")
            b = once(b, "const uint qt_idx = tg_tile / uint(KVH);", prefillGridMapping)
            b = once(b, "const int kvh = int(tg_tile - qt_idx * uint(KVH));", "")
        }
        if bits & 2 != 0 {
            b = once(
                b, "vec<float, 8> s0 = 0.0f, s1 = 0.0f;",
                "vec<float, 8> s0 = 0.0f, s1 = 0.0f;\n vec<T, 8> pva0, pvb0, pva1, pvb1;")
            let m0 = "na::mma<float, T, T, true>(s0, s1, qc0, ka0, kb0);"
            let m1 = "na::mma<float, T, T, true>(s0, s1, qc1, ka1, kb1);"
            let tail = try! NSRegularExpression(
                pattern: #"load_qk\(NF - 1, qc1, ka1, kb1\);\s*"#
                    + NSRegularExpression.escapedPattern(for: m0)
                    + #"\s*"# + NSRegularExpression.escapedPattern(for: m1))
            guard var s = b,
                let mt = tail.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)),
                let r = Range(mt.range, in: s)
            else { return nil }
            s.replaceSubrange(
                r, with: "load_qk(NF - 1, qc1, ka1, kb1);\n" + m0 + "\n" + prefillValueEarly + m1)
            b = once(s, "load_v(v0_a, v1_a, 0, va0, vb0);", "va0 = pva0; vb0 = pvb0;")
        }
        return b
    }

    /// Threadgroup -> (query tile, block, kv head), kv head innermost.
    private static let prefillGridMapping = """
        const uint m_run = blk_div * uint(KVH) * 1u;
        const uint m_g = tg / m_run, m_r = tg - m_g * m_run;
        const uint m_per = uint(KVH) * 1u;
        const int blk_idx = int(m_r / m_per);
        const uint m_r2 = m_r % m_per;
        const uint qt_idx = m_g * 1u + m_r2 / uint(KVH);
        const int kvh = int(m_r2 % uint(KVH));
        """

    /// The tile's first value fragments (`load_v(v0_a, v1_a, 0, ...)`) from the dense value rows.
    private static let prefillValueEarly = """
        {
            const device T* e_v0 = vn + (size_t)(k0 - qstart) * dense_stride + (size_t)fc.y * kstr + fc.x;
            auto e_load = [&](const device T* r0, thread vec<T, 8>& va, thread vec<T, 8>& vb) {
                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(r0);
                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(r0 + 16);
                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(r0 + s8);
                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(r0 + s8 + 16);
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) { va[e] = x0[e]; va[4 + e] = x1[e]; vb[e] = y0[e]; vb[4 + e] = y1[e]; }
            };
            e_load(e_v0, pva0, pvb0);
        """ + "\n    \n}\n"
}
