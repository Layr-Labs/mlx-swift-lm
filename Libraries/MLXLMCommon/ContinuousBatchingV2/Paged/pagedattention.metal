// pagedattention.metal
//
// CBv2 paged-attention decode kernels (ContinuousBatchingV2, WS-C).
//
// Two-pass flash-decoding over paged K/V slabs. Pass A ("part") computes
// unnormalized attention partials over fixed-size token PARTITIONS of each
// sequence; pass B ("merge") reduces the partials per query head with a
// global online-softmax merge. Design goals, in order:
//
//   1. Batch-composition invariance: each pass-A threadgroup touches exactly
//      one (sequence, kv-head, partition) triple, and each pass-B threadgroup
//      one (sequence, query-head) pair. A row's partition count depends only
//      on ITS OWN attended length (fixed PTOK), so its arithmetic — including
//      summation order — is bit-identical regardless of batchmates. Excess
//      threadgroups launched for longer batchmates return early and their
//      output slots are never read.
//   2. Enough parallelism to saturate memory bandwidth at B=1: splitting the
//      context into PTOK-token partitions launches B*KVH*ceil(len/PTOK)
//      threadgroups (vLLM V1/V2 partitioning, MLX sdpa_vector_2pass shape),
//      instead of B*KVH.
//   3. KV bytes are read once per HEAD GROUP: a kv head's GQA query heads
//      are processed HPT at a time (GQA/HPT threadgroups — HPT == GQA and
//      exactly one read for the fleet's d64/d128 shapes; large head dims
//      split so smem/registers stay bounded), each K/V row load serving
//      every query head in the group (unlike the vLLM/mistral.rs ports
//      which launch one threadgroup per QUERY head).
//   4. Sliding windows are start-offset arithmetic (storage eviction is
//      handled by the host-side ring page tables) — never mask arrays.
//   5. Attention sinks (GPT-OSS) contribute to the softmax DENOMINATOR only,
//      folded in at merge time exactly like vLLM's `s_aux` / SGLang's
//      `deno += exp(sink - max)`.
//
// Attribution
// -----------
// The overall structure (block tables, online softmax over paged K/V,
// split-K partials + merge, denominator-only sinks with exp2 arithmetic,
// -FLT_MAX sentinel instead of -INF) is adapted from:
//   - vLLM's paged_attention_v2 CUDA kernels (Apache-2.0)
//     https://github.com/vllm-project/vllm
//   - mistral.rs Metal port, mistralrs-paged-attn/src/metal/kernels/
//     pagedattention.metal (MIT, Copyright (c) 2024 Eric Buehler)
//     https://github.com/EricLBuehler/mistral.rs
//   - vllm-metal kernels_v2/pagedattention.metal (Apache-2.0,
//     "Copyright contributors to the vLLM project")
//     https://github.com/vllm-project/vllm-metal
//   - Apple MLX sdpa_vector_2pass kernels (MIT-like MLX license, © Apple)
//     https://github.com/ml-explore/mlx
// The code below is a re-derivation for the MLXFast.metalKernel calling
// convention (auto-generated signature, body + header split); no lines are
// copied verbatim, but keep this header when editing.
//
// Calling convention (see PagedAttentionKernel.swift)
// ---------------------------------------------------
// Template parameters (pass A / pass B):
//   T          element type of q / kcache / vcache / out (half or float)
//   D          head dimension, one of {64, 128, 256, 512} (D % 32 == 0)
//   S          page size in tokens (16)
//   GQA        query heads per kv head (queryHeads / kvHeads)
//   HPT        query heads per pass-A threadgroup (divides GQA; a kv
//              head's heads split across GQA/HPT threadgroups so smem and
//              the register accumulator never scale with full GQA at
//              large D — PagedAttentionKernel.headsPerThreadgroup)
//   NSG        simdgroups per pass-A threadgroup (32 KB smem budget)
//   PTOK       tokens per partition (PagedAttentionKernel.partitionTokens,
//              256; PTOK % S == 0)
//   HAS_WRITE  (pass A) fuse the decode KV write: each row's new K/V tile
//              is written IN PLACE into the slabs before attending (see
//              "In-place slab writes" below)
//   HAS_SOFTCAP (pass A) apply logit softcapping: qk = cap * tanh(qk / cap)
//   HAS_SINKS   (pass B) fold per-head sink logits into the denominator
//
// Pass A inputs (all row-contiguous):
//   q        [B, KVH*GQA, D]   queries for this step (NOT pre-scaled;
//                              scale arrives via params[1])
//   knew     [B, KVH, D]       this step's key tile, slab dtype
//                              (HAS_WRITE only)
//   vnew     [B, KVH, D]       this step's value tile (HAS_WRITE only)
//   kcache   [P, KVH, S, D]    key slab for this layer group
//   vcache   [P, KVH, S, D]    value slab for this layer group
//   tables   [B, MAXP] int32   physical page id per logical page slot;
//                              windowed rows are ring-indexed (see below)
//   seqinfo  [B, 8]    int32   {attendStart, attendLen, tableLen,
//                               writePage, writeSlot, 0, 0, 0}
//                              (writePage/writeSlot read under HAS_WRITE)
//   params   [8]       float   {softcap, scale, 0...}
//
// In-place slab writes (HAS_WRITE + paged_kv_write)
// -------------------------------------------------
// The slabs are STABLE buffers written in place through const-cast device
// pointers — never versioned through MLX slice updates. Rationale: MLX's
// gpu::eval retains every op's INPUT data handles until the command buffer
// completes, so a slice-update on a slab that an attention kernel read in
// the same (or any in-flight) command buffer fails donation and degrades
// into a FULL-SLAB copy — measured at ~370 GiB of copies per decoded token
// on GPT-OSS-20B (docs/engine-v2/kernel-research.md §3).
//
// Safety argument (MLX encoders are concurrent with hazard tracking at
// declared-buffer granularity, so in-place writes are invisible to the
// tracker and ordering must come from graph edges):
//   - Decode (HAS_WRITE): SINGLE writer per byte — only the hgroup-0
//     threadgroup of a row's last partition stores the tile, and NO
//     threadgroup reads that slot from the slab in the same dispatch:
//     the newest position is always loaded from the knew/vnew inputs
//     (bit-identical bytes). Every other slab byte a dispatch reads was
//     written by an earlier, fence/graph-ordered dispatch. Windowed rings
//     cannot alias: the overwritten slot held a position >= ring*S older
//     than the query, outside every attendable window.
//   - Bulk writes (paged_kv_write, prefill chunks / prefix adoption): the
//     kernel emits a fence array chained through the group
//     (fence = prev + 1); every gather of the group's slabs consumes the
//     latest fence, giving both scheduling order and the memory barrier.
//   - Across engine steps, step N+1's graph always consumes step N's
//     outputs (chained decode feeds lazy tokens) or the loop host-syncs
//     at finalize — either forces step N's writes to complete first.
// Pass A outputs:
//   partials [B, KVH*GQA, MAXPART, D] float  unnormalized value partials
//   meta     [B, KVH*GQA, MAXPART, 2] float  {m, l} per partition (log2
//                                            domain; m == -FLT_MAX when the
//                                            partition holds no tokens)
// Pass B inputs: partials, meta, seqinfo, sinks [>=KVH*GQA] float
// Pass B output: out [B, KVH*GQA, D] dtype T
//
// Page resolution: token at absolute position p lives in table slot
// (p / S) % tableLen, slot p % S. Full-attention rows set tableLen to the
// table capacity so the modulo is the identity; windowed rows set tableLen
// to their ring length. attendStart/attendLen select exactly the window
// the current query may attend to (window clamping happens on the host
// from absolute positions — plain Swift Int math, no device sync).
//
// Pass A grid: threads = (KVH * (GQA/HPT) * 32 * NSG, B, MAXPART),
//              tg = (32 * NSG, 1, 1).
// Pass B grid: threads = (KVH * GQA * 32, B, 1), tg = (32, 1, 1).
//
// Threadgroup memory — SINGLE SOURCE OF TRUTH for eligibility
// -----------------------------------------------------------
// Pass A allocates exactly two threadgroup buffers (in the generated body,
// PagedAttentionMSL.partBody):
//   threadgroup float q_smem[HPT * D];
//   threadgroup float red_smem[NSG * HPT * (D + 2)];   // RSTRIDE = D + 2
// Pass B allocates NONE. Both buffers are float regardless of T, and the
// HAS_SOFTCAP / HAS_SINKS variants add none. The Swift-side eligibility
// math (PagedAttentionKernel.partThreadgroupBytes / ineligibilityReason /
// mergeRecordMetaFloats / threadgroupMemoryLimit) models these allocations
// byte-for-byte against Metal's 32 KB per-threadgroup cap; a dispatch over
// the cap is an UNCATCHABLE process fatal, so PagedKVBackend refuses such
// shapes at construction. If you change any threadgroup allocation here or
// in partBody, update those Swift constants (CBv2PagedEligibilityTests
// guards the pairing).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_math>

using namespace metal;

// Same text as ThreadgroupScratch.metalSource (PagedScratchClearTests checks).
#ifndef MLXLM_THREADGROUP_CLEAR
#define MLXLM_THREADGROUP_CLEAR
#include <metal_stdlib>

// Zero every byte of an alignas(16) threadgroup array: 16-byte stores, then a
// byte tail. Volatile keeps the compiler from dropping stores no thread reads.
template <typename T, int N>
inline void threadgroup_zero_array(
    threadgroup T (&array)[N], const uint lid, const uint threads) {
  constexpr uint n_bytes = sizeof(array);
  constexpr uint n_vectors = n_bytes / 16;
  constexpr uint n_tail = n_bytes % 16;
  auto vectors = reinterpret_cast<volatile threadgroup uint4*>(&array);
  for (uint i = lid; i < n_vectors; i += threads) {
    vectors[i] = uint4(0);
  }
  auto tail = reinterpret_cast<volatile threadgroup uchar*>(&array) + n_vectors * 16;
  for (uint i = lid; i < n_tail; i += threads) {
    tail[i] = 0;
  }
}

// Zero `count` elements at `scratch`, an array passed as a pointer. It has no
// barriers: call it between two barriers, from every thread of the threadgroup.
template <typename T>
inline void threadgroup_zero_span(
    threadgroup T* scratch, const uint count, const uint lid, const uint threads) {
  volatile threadgroup T* values = scratch;
  for (uint i = lid; i < count; i += threads) {
    values[i] = T(0);
  }
}

// Zero whole arrays after their last use. Every thread calls it once; lid is its
// index and threads is the threadgroup size. One barrier first, so no thread still
// reads them. None after: the arrays are not used again, so no later access needs
// ordering against these stores.
template <typename... Arrays>
inline void threadgroup_clear(
    const uint lid, const uint threads, threadgroup Arrays&... arrays) {
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
  (void)cleared;
}

// threadgroup_clear without its barrier, for a kernel whose own threadgroup
// barrier already follows every use of the arrays.
template <typename... Arrays>
inline void threadgroup_zero_arrays(
    const uint lid, const uint threads, threadgroup Arrays&... arrays) {
  const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
  (void)cleared;
}

#endif

namespace cbv2 {

// Fixed signed-Hadamard basis shared with the affine packed writer.
inline float paged_query_sign(uint index) {
    uint x = index + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Vectorized row load: each lane owns EPT contiguous elements of a K/V row.
template <typename T, int EPT>
inline void load_row(const device T* row, uint lane, thread float* dst) {
    if (EPT % 4 == 0) {
        const device vec<T, 4>* v4 = reinterpret_cast<const device vec<T, 4>*>(row + lane * EPT);
#pragma unroll
        for (int e = 0; e < EPT / 4; e++) {
            vec<T, 4> v = v4[e];
            dst[e * 4 + 0] = float(v.x);
            dst[e * 4 + 1] = float(v.y);
            dst[e * 4 + 2] = float(v.z);
            dst[e * 4 + 3] = float(v.w);
        }
    } else {
        const device vec<T, 2>* v2 = reinterpret_cast<const device vec<T, 2>*>(row + lane * EPT);
#pragma unroll
        for (int e = 0; e < EPT / 2; e++) {
            vec<T, 2> v = v2[e];
            dst[e * 2 + 0] = float(v.x);
            dst[e * 2 + 1] = float(v.y);
        }
    }
}

// Pass A: one threadgroup handles one (sequence b, kv head, partition)
// triple and all GQA query heads that map onto that kv head. Each simdgroup
// consumes the partition's tokens strided by NSG with a private online
// softmax per query head; the simdgroup states are merged through
// threadgroup memory and written out UNNORMALIZED with their (m, l) meta
// (flash-decoding split-K).
// HPT (heads per threadgroup) splits a kv head's GQA query heads across
// GQA/HPT threadgroups so neither the threadgroup-memory surfaces
// (q_smem, red_smem) nor the per-thread accumulator (HPT * D / 32 floats)
// scale with the full GQA factor at large head dims. HPT == GQA keeps the
// original single-threadgroup-per-kv-head shape (the fleet's d64/d128
// configs); Gemma-4 global layers (D=512, GQA=8) run HPT=2. The split is
// per-HEAD, so no head's summation order changes — batch-composition
// invariance and per-row determinism are untouched.
// Both storage layouts feed exactly the same attention arithmetic.
template <typename T> struct PagedKVPage {
    const device T* key;
    const device T* value;
    template<int EPT>
    void load(size_t base, uint lane, thread float* k, thread float* v) const {
        load_row<T, EPT>(key + base, lane, k);
        load_row<T, EPT>(value + base, lane, v);
    }
    template<int WIDTH, int TG>
    void write(size_t base, const device T* k, const device T* v, int lin) const {
        device T* kd = const_cast<device T*>(key) + base;
        device T* vd = const_cast<device T*>(value) + base;
        for (int i = lin; i < WIDTH; i += TG) { kd[i] = k[i]; vd[i] = v[i]; }
    }
};

template <typename T> struct PagedSlabAccessor {
    const device T* keys;
    const device T* values;
    size_t page_elements;
    bool is_native_position(int) const { return false; }
    PagedKVPage<T> write_page(int page) const {
        return {keys + (size_t)page * page_elements, values + (size_t)page * page_elements};
    }
    PagedKVPage<T> read_page(const device int32_t* table, int logical, int length) const {
        return write_page(table[logical % length]);
    }
};

// records: row, partition, first logical page, page count, write binding,
// write local page, max partitions, reserved; followed by (binding, local page).
template <typename T, int N> struct PagedSegmentAccessor {
    const device T* buffers[N];
    const device int64_t* value_offsets;
    const device int32_t* record;
    size_t page_elements;

    bool is_native_position(int) const { return false; }
    PagedKVPage<T> page(int binding, int local) const {
        if (binding < 0 || binding >= N || local < 0
            || (size_t)local >= (size_t)value_offsets[binding] / page_elements) {
            binding = 0; local = 0;
        }
        const device T* base = buffers[binding] + (size_t)local * page_elements;
        return {base, base + value_offsets[binding]};
    }
    PagedKVPage<T> write_page(int ignored) const { return page(record[4], record[5]); }
    PagedKVPage<T> read_page(const device int32_t* ignored, int logical, int length) const {
        const int index = logical - record[2];
        if (index < 0 || index >= record[3]) return page(0, 0);
        return page(record[8 + 2 * index], record[9 + 2 * index]);
    }
};

template <
    typename T, int D, int S, int GQA, int HPT, int NSG, int PTOK, bool HAS_WRITE,
    bool HAS_SOFTCAP, typename Cache, typename MaskPointer = const device bool*>
inline void paged_attention_part_cached_impl(
    const device T* q,
    const device T* knew,
    const device T* vnew,
    thread const Cache& cache,
    const device int32_t* tables,
    const device int32_t* seqinfo,
    const device float* params,
    const int kvh,
    const int maxp,
    const int maxpart,
    threadgroup float* q_smem,   // [HPT * D]
    threadgroup float* red_smem, // [NSG * HPT * (D + 2)]
    device float* partials,
    device float* meta,
    uint3 tgpig,
    uint3 tpitg,
    uint sgitg,
    uint lane,
    int64_t query_row_stride = 0,
    int64_t query_head_stride = 0,
    int query_index = -1,
    int query_rotation = 0,
    int64_t query_feature_stride = 1,
    bool has_query_strides = false,
    threadgroup float* native_q_smem = nullptr,
    bool uses_visible_range = false,
    MaskPointer allowed_mask = nullptr,
    int64_t mask_query_stride = 0,
    int64_t mask_key_stride = 0
) {
    static_assert(GQA % HPT == 0, "HPT must divide GQA");
    constexpr int SPLITS = GQA / HPT; // threadgroups per (kv head, partition)
    constexpr int EPT = D / 32;      // K/V elements owned per lane
    constexpr int TG = 32 * NSG;     // threads per threadgroup
    constexpr int RSTRIDE = D + 2;   // per-(sg, head) merge record: acc[D], m, l
                                     // (mirrored: PagedAttentionKernel.mergeRecordMetaFloats)

    const int kv_head = tgpig.x / SPLITS;
    const int hgroup = tgpig.x % SPLITS;
    const int b = tgpig.y;
    const int part = tgpig.z;
    const int lin = tpitg.x;

    const device int32_t* info = seqinfo + b * 8;
    const int attend_start = info[0];
    const int attend_len = info[1];
    const int table_len = info[2];

    // Partitions past this row's attended length: nothing to do, and the
    // output slot is never read by the merge pass. The whole threadgroup
    // returns here, before it uses threadgroup memory.
    const int lo = part * PTOK;
    if (lo >= attend_len) {
        return;
    }
    const int hi = min(attend_len, lo + PTOK);

    const device int32_t* table = tables + (size_t)b * (size_t)maxp;
    const float softcap = params[0];
    const float scale = params[1];

    // Fused decode write, SINGLE writer per byte: only the hgroup-0
    // threadgroup of the row's last partition stores the step's K/V tile.
    // NOTHING in this dispatch reads the written slot from the slab —
    // every threadgroup that attends the newest position loads it from
    // the knew/vnew INPUTS instead (bit-identical to the stored bytes, so
    // numerics cannot differ), which makes the write race-free without a
    // cross-threadgroup ordering primitive. Later dispatches order after
    // this one through the write-fence chain / step-graph edges (file
    // header). The slabs are stable buffers; the const_cast is the
    // documented in-place write contract, not a hack around MLX donation.
    const size_t tile_src = ((size_t)b * (size_t)kvh + (size_t)kv_head) * D;
    if (HAS_WRITE && hgroup == 0 && part == (attend_len - 1) / PTOK) {
        const int wpage = info[3];
        const int wslot = info[4];
        const auto page = cache.write_page(wpage);
        const size_t dst = ((size_t)kv_head * S + (size_t)wslot) * D;
        page.template write<D, TG>(dst, knew + tile_src, vnew + tile_src, lin);
    }

    // Stage the (scaled) queries for this threadgroup's HPT query heads.
    const int q_head0 = kv_head * GQA + hgroup * HPT;
    // Dense native callers preserve their original staging arithmetic. Packed
    // callers retain both bases: native recent/pending K uses original Q.
    const int64_t qr = has_query_strides ? query_row_stride : (int64_t)(kvh * GQA) * D;
    const int64_t qh = has_query_strides ? query_head_stride : D;
    const int qi = query_index >= 0 ? query_index : b;
    for (int i = lin; i < HPT * D; i += TG) {
        const int64_t offset = (int64_t)qi * qr + (q_head0 + i / D) * qh
            + (i % D) * query_feature_stride;
        const float value = float(q[offset]);
        if (native_q_smem != nullptr) native_q_smem[i] = value * scale;
        q_smem[i] = query_rotation == 0 ? value * scale
            : value * paged_query_sign((i % D) % query_rotation);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (query_rotation != 0) {
        float next[(HPT * D + TG - 1) / TG];
        for (int stride = 1; stride < query_rotation; stride <<= 1) {
            for (int i = lin, j = 0; i < HPT * D; i += TG, j++) {
                float a = q_smem[i], b = q_smem[i ^ stride];
                next[j] = (i & stride) ? b - a : a + b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = lin, j = 0; i < HPT * D; i += TG, j++) q_smem[i] = next[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = lin; i < HPT * D; i += TG) {
            q_smem[i] = (q_smem[i] * rsqrt(float(query_rotation))) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Per-simdgroup online softmax state (identical across lanes for m/l,
    // per-lane slices of the value accumulator).
    float m[HPT];
    float l[HPT];
    float acc[HPT][EPT];
#pragma unroll
    for (int g = 0; g < HPT; g++) {
        m[g] = -FLT_MAX;
        l[g] = 0.0f;
#pragma unroll
        for (int e = 0; e < EPT; e++) {
            acc[g][e] = 0.0f;
        }
    }

    float kf[EPT];
    float vf[EPT];
    for (int i = lo + (int)sgitg; i < hi; i += NSG) {
        const int absolute_position = attend_start + i;
        if (uses_visible_range && (absolute_position < info[3] || absolute_position >= info[4])) continue;
        if (allowed_mask != nullptr && !allowed_mask[int64_t(qi) * mask_query_stride + int64_t(i) * mask_key_stride]) continue;
        if (HAS_WRITE && i == attend_len - 1) {
            // The newest position: read the step's tile from the INPUTS,
            // never from the slab slot the fused write races on (see the
            // single-writer comment above). Bit-identical values.
            load_row<T, EPT>(knew + tile_src, lane, kf);
            load_row<T, EPT>(vnew + tile_src, lane, vf);
        } else {
            const int pos = attend_start + i;
            const int lpage = pos / S;
            const int slot = pos % S;
            const auto page = cache.read_page(table, lpage, table_len);
            const size_t base = ((size_t)kv_head * S + (size_t)slot) * D;
            page.template load<EPT>(base, lane, kf, vf);
        }

#pragma unroll
        for (int g = 0; g < HPT; g++) {
            float partial = 0.0f;
#pragma unroll
            for (int e = 0; e < EPT; e++) {
                const threadgroup float* basis = native_q_smem != nullptr
                    && cache.is_native_position(attend_start + i) ? native_q_smem : q_smem;
                partial += basis[g * D + lane * EPT + e] * kf[e];
            }
            float qk = simd_sum(partial);
            if (HAS_SOFTCAP) {
                qk = softcap * precise::tanh(qk / softcap);
            }
            qk *= M_LOG2E_F;

            const float m_new = max(m[g], qk);
            const float corr = exp2(m[g] - m_new);
            const float p = exp2(qk - m_new);
            l[g] = l[g] * corr + p;
#pragma unroll
            for (int e = 0; e < EPT; e++) {
                acc[g][e] = acc[g][e] * corr + p * vf[e];
            }
            m[g] = m_new;
        }
    }

    // Publish per-simdgroup states.
    threadgroup float* mine = red_smem + (size_t)(sgitg * HPT) * RSTRIDE;
#pragma unroll
    for (int g = 0; g < HPT; g++) {
#pragma unroll
        for (int e = 0; e < EPT; e++) {
            mine[g * RSTRIDE + lane * EPT + e] = acc[g][e];
        }
        if (lane == 0) {
            mine[g * RSTRIDE + D] = m[g];
            mine[g * RSTRIDE + D + 1] = l[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge across simdgroups and write the UNNORMALIZED partition partial
    // plus its (m, l) meta. Query heads round-robin over simdgroups; lanes
    // cover the head dim.
    for (int g = sgitg; g < HPT; g += NSG) {
        float pm = -FLT_MAX;
        for (int s = 0; s < NSG; s++) {
            pm = max(pm, red_smem[(size_t)(s * HPT + g) * RSTRIDE + D]);
        }
        float pl = 0.0f;
        for (int s = 0; s < NSG; s++) {
            const float ms = red_smem[(size_t)(s * HPT + g) * RSTRIDE + D];
            const float ls = red_smem[(size_t)(s * HPT + g) * RSTRIDE + D + 1];
            pl += ls * exp2(ms - pm);
        }

        const size_t slot =
            ((size_t)b * (size_t)(kvh * GQA) + (size_t)(q_head0 + g)) * (size_t)maxpart
            + (size_t)part;
        device float* prow = partials + slot * D;
        for (int e = (int)lane; e < D; e += 32) {
            float v = 0.0f;
            for (int s = 0; s < NSG; s++) {
                const float ms = red_smem[(size_t)(s * HPT + g) * RSTRIDE + D];
                v += red_smem[(size_t)(s * HPT + g) * RSTRIDE + e] * exp2(ms - pm);
            }
            prow[e] = v;
        }
        if (lane == 0) {
            meta[slot * 2] = pm;
            meta[slot * 2 + 1] = pl;
        }
    }

    // Every thread reaches this point, so the barriers match. Element stores
    // need no wider alignment, so the partThreadgroupBytes model stays exact.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_zero_span(q_smem, HPT * D, lin, TG);
    threadgroup_zero_span(red_smem, NSG * HPT * RSTRIDE, lin, TG);
    if (native_q_smem != nullptr) {
        threadgroup_zero_span(native_q_smem, HPT * D, lin, TG);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass A, side-by-side form (PagedAttentionKernel.sideBySideHeadsPerRound).
// When HPT < GQA, the plain form launches GQA/HPT threadgroups for each
// (sequence, kv head, partition), and each one loads the partition's keys
// and values. This form puts those head groups next to each other in one
// threadgroup: head group g owns simdgroups [g * NSG, (g + 1) * NSG) and
// keeps the plain form's token stride, online softmax and simdgroup merge
// order. The head-group count does not enter a head's arithmetic, so each
// partial and (m, l) has the plain form's bits. Merge records go through
// threadgroup memory HRED heads at a time. Dense native callers only: no
// query rotation, packed basis, mask or visible range.
template <
    typename T, int D, int S, int GQA, int HPT, int NSG, int PTOK, int HRED, bool HAS_WRITE,
    bool HAS_SOFTCAP, typename Cache>
inline void paged_attention_part_side_impl(
    const device T* q,
    const device T* knew,
    const device T* vnew,
    thread const Cache& cache,
    const device int32_t* tables,
    const device int32_t* seqinfo,
    const device float* params,
    const int kvh,
    const int maxp,
    const int maxpart,
    threadgroup float* q_smem,   // [GQA * D]
    threadgroup float* red_smem, // [NSG * HRED * (D + 2)]
    device float* partials,
    device float* meta,
    uint3 tgpig,
    uint3 tpitg,
    uint sgitg,
    uint lane
) {
    static_assert(GQA % HPT == 0, "HPT must divide GQA");
    static_assert(HPT % HRED == 0, "HRED must divide HPT");
    constexpr int SPLITS = GQA / HPT;  // head groups in this threadgroup
    constexpr int EPT = D / 32;
    constexpr int TG = 32 * NSG * SPLITS;
    constexpr int GROUP_TG = 32 * NSG; // one head group: the plain form's threadgroup
    constexpr int NSGT = NSG * SPLITS;
    constexpr int RSTRIDE = D + 2;
    constexpr int ROUNDS = HPT / HRED;

    const int kv_head = tgpig.x;
    const int b = tgpig.y;
    const int part = tgpig.z;
    const int lin = tpitg.x;
    const int hgroup = (int)sgitg / NSG;
    const int sg = (int)sgitg % NSG;

    const device int32_t* info = seqinfo + b * 8;
    const int attend_start = info[0];
    const int attend_len = info[1];
    const int table_len = info[2];

    const int lo = part * PTOK;
    if (lo >= attend_len) {
        return;
    }
    const int hi = min(attend_len, lo + PTOK);

    const device int32_t* table = tables + (size_t)b * (size_t)maxp;
    const float softcap = params[0];
    const float scale = params[1];

    // Fused decode write: head group 0 stores the step's K/V tile, as the
    // plain form's hgroup-0 threadgroup does (single writer per byte).
    const size_t tile_src = ((size_t)b * (size_t)kvh + (size_t)kv_head) * D;
    if (HAS_WRITE && hgroup == 0 && part == (attend_len - 1) / PTOK) {
        const int wpage = info[3];
        const int wslot = info[4];
        const auto page = cache.write_page(wpage);
        const size_t dst = ((size_t)kv_head * S + (size_t)wslot) * D;
        page.template write<D, GROUP_TG>(dst, knew + tile_src, vnew + tile_src, lin);
    }

    // Stage the scaled queries of every query head of this kv head.
    const int q_head0 = kv_head * GQA;
    const int64_t qr = (int64_t)(kvh * GQA) * D;
    const int64_t qh = D;
    for (int i = lin; i < GQA * D; i += TG) {
        const int64_t offset = (int64_t)b * qr + (q_head0 + i / D) * qh + (i % D);
        const float value = float(q[offset]);
        q_smem[i] = value * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* group_q = q_smem + (size_t)(hgroup * HPT) * D;

    float m[HPT];
    float l[HPT];
    float acc[HPT][EPT];
#pragma unroll
    for (int g = 0; g < HPT; g++) {
        m[g] = -FLT_MAX;
        l[g] = 0.0f;
#pragma unroll
        for (int e = 0; e < EPT; e++) {
            acc[g][e] = 0.0f;
        }
    }

    float kf[EPT];
    float vf[EPT];
    for (int i = lo + sg; i < hi; i += NSG) {
        if (HAS_WRITE && i == attend_len - 1) {
            load_row<T, EPT>(knew + tile_src, lane, kf);
            load_row<T, EPT>(vnew + tile_src, lane, vf);
        } else {
            const int pos = attend_start + i;
            const int lpage = pos / S;
            const int slot = pos % S;
            const auto page = cache.read_page(table, lpage, table_len);
            const size_t base = ((size_t)kv_head * S + (size_t)slot) * D;
            page.template load<EPT>(base, lane, kf, vf);
        }

#pragma unroll
        for (int g = 0; g < HPT; g++) {
            float partial = 0.0f;
#pragma unroll
            for (int e = 0; e < EPT; e++) {
                partial += group_q[g * D + lane * EPT + e] * kf[e];
            }
            float qk = simd_sum(partial);
            if (HAS_SOFTCAP) {
                qk = softcap * precise::tanh(qk / softcap);
            }
            qk *= M_LOG2E_F;

            const float m_new = max(m[g], qk);
            const float corr = exp2(m[g] - m_new);
            const float p = exp2(qk - m_new);
            l[g] = l[g] * corr + p;
#pragma unroll
            for (int e = 0; e < EPT; e++) {
                acc[g][e] = acc[g][e] * corr + p * vf[e];
            }
            m[g] = m_new;
        }
    }

    // Publish and merge HRED heads of one head group at a time, the
    // simdgroup states in index order as in the plain form.
#pragma unroll
    for (int hg = 0; hg < SPLITS; hg++) {
#pragma unroll
        for (int r = 0; r < ROUNDS; r++) {
            if (hgroup == hg) {
                threadgroup float* mine = red_smem + (size_t)(sg * HRED) * RSTRIDE;
#pragma unroll
                for (int k = 0; k < HRED; k++) {
#pragma unroll
                    for (int e = 0; e < EPT; e++) {
                        mine[k * RSTRIDE + lane * EPT + e] = acc[r * HRED + k][e];
                    }
                    if (lane == 0) {
                        mine[k * RSTRIDE + D] = m[r * HRED + k];
                        mine[k * RSTRIDE + D + 1] = l[r * HRED + k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int k = (int)sgitg; k < HRED; k += NSGT) {
                float pm = -FLT_MAX;
                for (int s = 0; s < NSG; s++) {
                    pm = max(pm, red_smem[(size_t)(s * HRED + k) * RSTRIDE + D]);
                }
                float pl = 0.0f;
                for (int s = 0; s < NSG; s++) {
                    const float ms = red_smem[(size_t)(s * HRED + k) * RSTRIDE + D];
                    const float ls = red_smem[(size_t)(s * HRED + k) * RSTRIDE + D + 1];
                    pl += ls * exp2(ms - pm);
                }

                const size_t slot =
                    ((size_t)b * (size_t)(kvh * GQA) + (size_t)(q_head0 + hg * HPT + r * HRED + k))
                        * (size_t)maxpart
                    + (size_t)part;
                device float* prow = partials + slot * D;
                for (int e = (int)lane; e < D; e += 32) {
                    float v = 0.0f;
                    for (int s = 0; s < NSG; s++) {
                        const float ms = red_smem[(size_t)(s * HRED + k) * RSTRIDE + D];
                        v += red_smem[(size_t)(s * HRED + k) * RSTRIDE + e] * exp2(ms - pm);
                    }
                    prow[e] = v;
                }
                if (lane == 0) {
                    meta[slot * 2] = pm;
                    meta[slot * 2 + 1] = pl;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // The last round's closing barrier follows every use of both arrays and
    // nothing follows the zeroing, so it needs no barrier of its own. Both
    // arrays are written in full before they are read, so they need no
    // initialization either.
    threadgroup_zero_span(q_smem, GQA * D, lin, NSGT * 32);
    threadgroup_zero_span(red_smem, NSG * HRED * RSTRIDE, lin, NSGT * 32);
}

template <
    typename T, int D, int S, int GQA, int HPT, int NSG, int PTOK, bool HAS_WRITE,
    bool HAS_SOFTCAP>
inline void paged_attention_part_impl(
    const device T* q,
    const device T* knew,
    const device T* vnew,
    const device T* kcache,
    const device T* vcache,
    const device int32_t* tables,
    const device int32_t* seqinfo,
    const device float* params,
    const int kvh,
    const int maxp,
    const int maxpart,
    threadgroup float* q_smem,   // [HPT * D]
    threadgroup float* red_smem, // [NSG * HPT * (D + 2)]
    device float* partials,
    device float* meta,
    uint3 tgpig,
    uint3 tpitg,
    uint sgitg,
    uint lane
) {
    const PagedSlabAccessor<T> cache{kcache, vcache, (size_t)kvh * S * D};
    paged_attention_part_cached_impl<T, D, S, GQA, HPT, NSG, PTOK, HAS_WRITE, HAS_SOFTCAP>(
        q, knew, vnew, cache, tables, seqinfo, params, kvh, maxp, maxpart,
        q_smem, red_smem, partials, meta, tgpig, tpitg, sgitg, lane);
}

// Pass B: one threadgroup (a single simdgroup) merges one (sequence, query
// head)'s partition partials with a global softmax merge; sinks fold into
// the denominator only. The partition count is recomputed from the row's
// OWN attended length, so slots written for longer batchmates are ignored.
template <typename T, int D, int PTOK, bool HAS_SINKS>
inline void paged_attention_merge_impl(
    const device float* partials,
    const device float* meta,
    const device int32_t* seqinfo,
    const device float* sinks,
    const int heads,
    const int maxpart,
    device T* out,
    uint3 tgpig,
    uint lane,
    int output_columns = 0
) {
    constexpr int EPT = D / 32;

    const int head = tgpig.x;
    const int b = tgpig.y;
    const int attend_len = seqinfo[b * 8 + 1];
    const int parts = (attend_len + PTOK - 1) / PTOK;

    const size_t row = (size_t)b * (size_t)heads + (size_t)head;
    const device float* mrow = meta + row * (size_t)maxpart * 2;
    const device float* prow = partials + row * (size_t)maxpart * D;

    float gm = -FLT_MAX;
    for (int p = 0; p < parts; p++) {
        gm = max(gm, mrow[p * 2]);
    }
    float sink_scaled = -FLT_MAX;
    if (HAS_SINKS) {
        sink_scaled = sinks[head] * M_LOG2E_F;
        gm = max(gm, sink_scaled);
    }

    float gl = 0.0f;
    float acc[EPT];
#pragma unroll
    for (int e = 0; e < EPT; e++) {
        acc[e] = 0.0f;
    }
    for (int p = 0; p < parts; p++) {
        const float ms = mrow[p * 2];
        const float ls = mrow[p * 2 + 1];
        const float w = exp2(ms - gm);
        gl += ls * w;
        const device float* pp = prow + p * D;
#pragma unroll
        for (int e = 0; e < EPT; e++) {
            acc[e] += pp[lane * EPT + e] * w;
        }
    }
    if (HAS_SINKS) {
        // Denominator-only: the sink contributes exp(sink - max) to the
        // normalizer and nothing to the value accumulation.
        gl += exp2(sink_scaled - gm);
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;

    device T* orow = output_columns > 0
        ? out + ((size_t)head * output_columns + seqinfo[b * 8 + 5]) * D
        : out + row * D;
#pragma unroll
    for (int e = 0; e < EPT; e++) {
        orow[lane * EPT + e] = T(acc[e] * inv);
    }
}

// Bulk in-place KV write (prefill chunks, prefix adoption): scatter an
// [KVH, N, D] tile into the slabs at host-computed physical slots
// (page * S + slot per token). Emits a chained fence value so gathers of
// the same group order after every prior bulk write (file header,
// "In-place slab writes"). Grid: threads = (D, KVH, N).
template <typename T, int S>
inline void paged_kv_write_impl(
    const device T* ktile,        // [KVH, N, D]
    const device T* vtile,        // [KVH, N, D]
    const device int32_t* slots,  // [>= max(N, 8)] physical page * S + slot
                                  // (padded to >= 8 so the generated
                                  // signature keeps the device space)
    const constant int32_t* prev, // [1] previous fence in the group chain
                                  // (constant space: MLX places < 8-element
                                  // inputs there)
    const device T* kcache,       // [P, KVH, S, D] written in place
    const device T* vcache,       // [P, KVH, S, D] written in place
    const int kvh,
    const int n,
    const int d,
    device int32_t* fence,        // [1] fence output (prev + 1)
    uint3 tpig
) {
    const int e = tpig.x;
    const int h = tpig.y;
    const int t = tpig.z;
    if (e >= d || h >= kvh || t >= n) {
        return;
    }
    const int idx = slots[t];
    const int page = idx / S;
    const int slot = idx % S;
    const size_t dst = (((size_t)page * (size_t)kvh + (size_t)h) * S + (size_t)slot) * d;
    const size_t src = ((size_t)h * (size_t)n + (size_t)t) * d;
    const_cast<device T*>(kcache)[dst + e] = ktile[src + e];
    const_cast<device T*>(vcache)[dst + e] = vtile[src + e];
    if (e == 0 && h == 0 && t == 0) {
        fence[0] = prev[0] + 1;
    }
}

} // namespace cbv2
