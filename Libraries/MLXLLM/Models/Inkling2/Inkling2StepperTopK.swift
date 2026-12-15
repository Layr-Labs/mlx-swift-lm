import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Stepper last row: exact logits where a certified upper bound reaches the 8th-largest seed
/// logit, `-inf` elsewhere, so the top-8 is unchanged.
///
/// Uses the exact `Inkling2Kernels.rowProduct` 8x8 BF16 MMA `SK = splitK(K)` reduction so every
/// unmasked candidate logit matches `Inkling2Model.logits(_:)` under `Inkling2RowExact.active`
/// bit-for-bit (`0-ULP`).
///
/// Strictly API-gated: allowed ONLY when `CBv2StepperForward.active == true`,
/// `DARKBLOOM_INKLING2_STEPPER_TOPK != 0`, and `CBv2StepperForward.topKContext` satisfies
/// `topK <= 8 && !needsProbabilities && !isSampled && !hasConstraints && logitBias == nil && penalties == nil`.
/// All `EngineLoopV2` serving paths bind `CBv2StepperForward.active == false` and fall back
/// to full finite vocabulary logits.
enum Inkling2StepperTopK {
    static let switchKey = "DARKBLOOM_INKLING2_STEPPER_TOPK"

    @TaskLocal static var enabledOverride: Bool? = nil

    static func parseEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        Inkling2DecodeSwitches.envFlag(switchKey, environment: environment)
    }

    static let enabledFromEnvironment: Bool = parseEnabled()

    static var enabled: Bool { enabledOverride ?? enabledFromEnvironment }

    /// Maximum top-K depth whose exact logits are guaranteed finite and unmasked.
    static let depth = CBv2StepperTopKContext.maximumTopK
    static let seeds = 64
    static let exactThreadgroups = 128

    /// Maximum threadgroup memory used by any `Inkling2StepperTopK` kernel:
    /// `seedKernel` (`1024` threads = `32` SGs, `SK = 2` -> `16` slots):
    /// `vals[64]` (`256 B`) + `buf[16 * 2 * 64]` (`8,192 B`) = `8,448 B` (`<= 24,576 B`).
    /// `exactKernel` (`256` threads = `8` SGs, `SK = 2` -> `4` slots): `2,048 B`.
    static let maxThreadgroupBytes: Int =
        (seeds + 32 * 64) * MemoryLayout<Float>.size

    /// Strict fail-closed API gate: returns `true` ONLY when an opt-in single-row stepper
    /// forward explicitly provides an eligible `CBv2StepperTopKContext`.
    static func isEligible(
        active: Bool? = CBv2StepperForward.active,
        context: CBv2StepperTopKContext? = CBv2StepperForward.topKContext
    ) -> Bool {
        guard active == true, enabled, let context else { return false }
        return context.allowsTopKMaskedLogits
    }

    /// `[..., N]` float32 softcapped logits for one bf16 row `hidden` (`[..., K]`), or nil.
    static func logits(head: Inkling2CertifiedHead, hidden: MLXArray) -> MLXArray? {
        let n = head.rows
        let k = head.columns
        guard isEligible(), hidden.dtype == .bfloat16, hidden.size == k, hidden.dim(-1) == k,
            k % 256 == 0, n >= depth,
            maxThreadgroupBytes <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        else { return nil }
        let x = hidden.reshaped([1, k])
        let (norm, tauBits) = Inkling2CertifiedHead.upperNormWithTau(x)
        let l = launches(n: n, k: k)
        let hi = l.stage1([head.codes4, head.scales4, head.rowMeta4, x, norm, tauBits])[0]
        let state = l.seed([x, head.weight, head.softcapTable, head.upperEnvelope, tauBits, hi])[0]
        let list = l.compact([hi, state])[0]
        let out = l.exact([x, head.weight, head.softcapTable, list, state])[0]
        return out.reshaped(Array(hidden.shape.dropLast()) + [n])
    }

    struct Launches {
        let stage1, seed, compact, exact: MLXFast.MLXFastKernel.Launch
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache: [Int: Launches] = [:]

    static func launches(n: Int, k: Int) -> Launches {
        lock.withLock {
            if let hit = cache[n &* 65536 &+ k] { return hit }
            let bm = 8
            let tm = 4
            let sk = Inkling2Kernels.splitK(k)
            let groups = (n + tm * bm - 1) / (tm * bm)
            let built = Launches(
                stage1: stage1Kernel.prepare(
                    template: [("K", k), ("N", n), ("BM", bm)],
                    grid: (groups * 32 * bm, 1, 1), threadGroup: (32 * bm, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.uint16]),
                seed: seedKernel.prepare(
                    template: [("K", k), ("N", n), ("SK", sk), ("SEEDS", seeds), ("DEPTH", depth)],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: [[2]], outputDTypes: [.uint32]),
                compact: compactKernel.prepare(
                    template: [("N", n)],
                    grid: (((n + 3) / 4 + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.uint32]),
                exact: exactKernel.prepare(
                    template: [("K", k), ("N", n), ("SK", sk)],
                    grid: (exactThreadgroups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.float32], initValue: -Float.infinity))
            cache[n &* 65536 &+ k] = built
            return built
        }
    }

    static let header = Inkling2CertifiedHead.certifiedHeader

    /// LM16 int4 bounds of every row (`hi`: ordered bf16 upper bound of the product) and, per
    /// bucket `row % 64`, the row with the largest proxy (`tauBits[64...]` as ulong pairs).
    static let stage1Kernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_stage1",
        inputNames: ["codes", "scales", "meta", "x", "norm", "tauBits"],
        outputNames: ["hi"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint base = (threadgroup_position_in_grid.x * uint(BM) + sg) * 4u;
            if (base >= uint(N)) return;
            float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
            ink2_lm16_kloop<1, 4, K, N, 1, true, false>(codes, scales, x, base, lane, acc);
            #pragma unroll
            for (int t = 0; t < 4; t++) acc[t][0] = simd_sum(acc[t][0]);
            if (lane != 0u) return;
            const float hn = norm[0];
            const device float2* meta2 = (const device float2*)meta;
            device atomic_ulong* best = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
            ushort hOut[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                const uint ri = base + uint(t);
                hOut[t] = 0u;
                if (ri < uint(N)) {
                    const float2 mb = meta2[ri];
                    const float ai = acc[t][0] * mb.x;
                    uint lb, hb; ink2_bound_bits(ai, mb.y, hn, lb, hb);
                    hOut[t] = ushort(ink2_bf16_to_ord(hb));
                    const uint oa = ink2_float_to_ord(ai);
                    const ulong pair = (ulong(oa) << 32) | ulong(ri);
                    const uint b = ri & 63u;
                    if (oa != 0u && pair > reinterpret_cast<const device ulong*>(tauBits + 64)[b]) {
                        atomic_max_explicit(best + b, pair, memory_order_relaxed);
                    }
                }
            }
            if (base + 4u <= uint(N)) {
                *((device ushort4*)(hi + base)) = ushort4(hOut[0], hOut[1], hOut[2], hOut[3]);
            } else {
                for (int t = 0; t < 4; t++) if (base + uint(t) < uint(N)) hi[base + uint(t)] = hOut[t];
            }
            """,
        header: header, mutableInputs: ["tauBits"])

    /// `state[1]`: least `hi` order whose upper envelope reaches the DEPTH-th largest exact seed
    /// logit (`-inf` if a seed is NaN); `state[0]`: list count.
    /// Uses `rowProduct`'s exact 8x8 BF16 MMA `SK = splitK(K)` reduction (`0-ULP` vs `Inkling2RowExact`).
    static let seedKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_seed",
        inputNames: ["x", "w", "table", "upper", "tauBits", "hi"],
        outputNames: ["state"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup;
            (void)hi;  // orders this after stage 1
            constexpr uint SLOTS = 32u / uint(SK);
            const uint slot = sg / uint(SK);
            const uint ks = sg % uint(SK);
            threadgroup float vals[SEEDS];
            threadgroup float buf[32 * 64];
            threadgroup float* mine = buf + (slot * uint(SK) + ks) * 64u;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            const device ulong* pairs = reinterpret_cast<const device ulong*>(tauBits + 64);
            for (uint base = 0u; base < uint(SEEDS); base += SLOTS) {
                const uint s = base + slot;
                const ulong p = pairs[s];
                const uint j = uint(p & 0xFFFFFFFFul);
                const bool valid = (p != 0ul && j < uint(N));
                if (valid) {
                    const device bfloat* wrow = w + size_t(j) * K;
                    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (int blk = int(ks); blk < K / 32; blk += SK) {
                        const uint4 aw = *((const device uint4*)(wrow + blk * 32 + (fn / 2) * 8));
                        simdgroup_matrix<bfloat, 8, 8> A0, A1, A2, A3;
                        A0.thread_elements()[0] = as_type<bfloat>(ushort(aw.x)); A0.thread_elements()[1] = as_type<bfloat>(ushort(aw.x >> 16));
                        A1.thread_elements()[0] = as_type<bfloat>(ushort(aw.y)); A1.thread_elements()[1] = as_type<bfloat>(ushort(aw.y >> 16));
                        A2.thread_elements()[0] = as_type<bfloat>(ushort(aw.z)); A2.thread_elements()[1] = as_type<bfloat>(ushort(aw.z >> 16));
                        A3.thread_elements()[0] = as_type<bfloat>(ushort(aw.w)); A3.thread_elements()[1] = as_type<bfloat>(ushort(aw.w >> 16));
                        const uint4 u = *((const device uint4*)(x + blk * 32 + (fm / 2) * 8));
                        ink2_mma_b4(acc, A0, A1, A2, A3, u, u, sh);
                    }
                    simdgroup_store(acc, mine, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks == 0u && lane == 0u) {
                    float v = -INFINITY;
                    if (valid) {
                        float sum = buf[slot * uint(SK) * 64u];
                        #pragma unroll
                        for (int sp = 1; sp < SK; sp++) sum += buf[(slot * uint(SK) + uint(sp)) * 64u];
                        v = table[as_type<ushort>(static_cast<bfloat>(sum))];
                    }
                    vals[s] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                float top[DEPTH];
                for (int i = 0; i < DEPTH; i++) top[i] = -INFINITY;
                bool nanSeed = false;
                for (uint s = 0u; s < uint(SEEDS); s++) {
                    float v = vals[s];
                    if (isnan(v)) { nanSeed = true; continue; }
                    for (int i = 0; i < DEPTH; i++) { if (v > top[i]) { const float t = top[i]; top[i] = v; v = t; } }
                }
                const float tau = nanSeed ? -INFINITY : top[DEPTH - 1];
                uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                while (lo_o < hi_o) {
                    const uint mid = (lo_o + hi_o) >> 1;
                    if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u;
                }
                state[0] = 0u; state[1] = lo_o;
            }
            """,
        header: header)

    /// `list`: rows with `hi >= state[1]`, in any order; `state[0]` counts them.
    static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_compact",
        inputNames: ["hi", "state"],
        outputNames: ["list"],
        source: """
            const uint gid = thread_position_in_grid.x, lane = thread_index_in_simdgroup;
            const uint minHb = state[1], r0 = gid * 4u;
            uint mask = 0u;
            if (r0 + 4u <= uint(N)) {
                const ushort4 h4 = ((const device ushort4*)hi)[gid];
                mask = (uint(h4.x) >= minHb ? 1u : 0u) | (uint(h4.y) >= minHb ? 2u : 0u)
                    | (uint(h4.z) >= minHb ? 4u : 0u) | (uint(h4.w) >= minHb ? 8u : 0u);
            } else {
                for (uint t = 0u; t < 4u; t++) if (r0 + t < uint(N) && uint(hi[r0 + t]) >= minHb) mask |= 1u << t;
            }
            const uint cnt = popcount(mask);
            const uint pre = simd_prefix_exclusive_sum(cnt), tot = simd_sum(cnt);
            uint base = 0u;
            if (lane == 0u && tot > 0u) {
                base = atomic_fetch_add_explicit((device atomic_uint*)state, tot, memory_order_relaxed);
            }
            uint pos = simd_broadcast(base, 0) + pre;
            for (uint t = 0u; t < 4u; t++) if ((mask >> t) & 1u) list[pos++] = r0 + t;
            """,
        header: header, mutableInputs: ["state"])

    /// Exact softcapped logits of the listed rows using `rowProduct`'s 8x8 BF16 MMA `SK = splitK(K)`
    /// reduction (`0-ULP` vs `Inkling2RowExact`); `out` is pre-filled with `-inf`.
    static let exactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_exact",
        inputNames: ["x", "w", "table", "list", "state"],
        outputNames: ["out"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            constexpr uint SLOTS = 8u / uint(SK);
            const uint slot = sg / uint(SK);
            const uint ks = sg % uint(SK);
            const uint count = state[0];
            const uint stride = threadgroups_per_grid.x * SLOTS;
            threadgroup float buf[8 * 64];
            threadgroup float* mine = buf + (slot * uint(SK) + ks) * 64u;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            for (uint base = tg * SLOTS; base < count; base += stride) {
                const uint e = base + slot;
                const bool valid = (e < count);
                uint j = 0u;
                if (valid) {
                    j = list[e];
                    const device bfloat* wrow = w + size_t(j) * K;
                    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (int blk = int(ks); blk < K / 32; blk += SK) {
                        const uint4 aw = *((const device uint4*)(wrow + blk * 32 + (fn / 2) * 8));
                        simdgroup_matrix<bfloat, 8, 8> A0, A1, A2, A3;
                        A0.thread_elements()[0] = as_type<bfloat>(ushort(aw.x)); A0.thread_elements()[1] = as_type<bfloat>(ushort(aw.x >> 16));
                        A1.thread_elements()[0] = as_type<bfloat>(ushort(aw.y)); A1.thread_elements()[1] = as_type<bfloat>(ushort(aw.y >> 16));
                        A2.thread_elements()[0] = as_type<bfloat>(ushort(aw.z)); A2.thread_elements()[1] = as_type<bfloat>(ushort(aw.z >> 16));
                        A3.thread_elements()[0] = as_type<bfloat>(ushort(aw.w)); A3.thread_elements()[1] = as_type<bfloat>(ushort(aw.w >> 16));
                        const uint4 u = *((const device uint4*)(x + blk * 32 + (fm / 2) * 8));
                        ink2_mma_b4(acc, A0, A1, A2, A3, u, u, sh);
                    }
                    simdgroup_store(acc, mine, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (valid && ks == 0u && lane == 0u) {
                    float sum = buf[slot * uint(SK) * 64u];
                    #pragma unroll
                    for (int sp = 1; sp < SK; sp++) sum += buf[(slot * uint(SK) + uint(sp)) * 64u];
                    out[j] = table[as_type<ushort>(static_cast<bfloat>(sum))];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        header: header)
}
