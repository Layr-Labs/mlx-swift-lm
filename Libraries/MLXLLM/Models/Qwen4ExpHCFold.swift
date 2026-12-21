// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The wide HC launch (`qwen4_hc_norm_hybrid_w16`) with the norm folded into
/// the qdot pass (`qwen4_hc_norm_hybrid_fold`).
///
/// Today's launch normalizes in a separate first pass: half its SIMD groups
/// re-read all four streams' `hyper` / `branch` values from L2 in four
/// dependent loops, then a barrier. The qdot pass then reads every value
/// again, and its weight loads start after that barrier.
///
/// The fold instead has each SIMD group load its blocks' values once into
/// registers. It forms each virtual norm thread's sum of squares in the norm
/// launch's order. An 8-bit down block's lane holds two norm threads and an
/// inject lane holds one, so `simd_shuffle` rebuilds each virtual SIMD
/// group's lane order before the same `simd_sum`: the same partials. After
/// the barrier it computes `r` for its stream with the same ops, normalizes
/// from registers, and writes `hidden` / `normed` once per block (threadgroup
/// `b % QUADS`). The qdots, staging, lane chains and tail are unchanged.
/// BIT-IDENTICAL: hidden, normed, combined (and act).
///
/// Per window width (REF KI1c, interleaved 200-link chains on captured A3B
/// layer-2 inputs, all arms bit-identical):
/// - One token: 2 down rows a threadgroup, with the rows' weight bytes,
///   scales and biases loaded into registers before the barrier (`PFW`).
///   12.77 -> 11.20 us a launch.
/// - Several tokens: 4 rows, no prefetch. 13.48 -> 13.24 us; prefetch there
///   costs +1.38.
///
/// Covers 8-bit down and inject banks whose SIMD groups' blocks stay in one
/// stream (`covers`); others keep today's launch. `qwen4_moe` by default; an
/// on word extends it to Flash-Next; `DARKBLOOM_QWEN4_HC_FOLD=0` (also
/// `false/no/off`, read once) keeps today's kernel (source unchanged).
enum Qwen4ExpHCFold {
    static let environmentKey = "DARKBLOOM_QWEN4_HC_FOLD"

    /// Tests only: the switch for mixers built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Down rows a threadgroup: 2 for one token, 4 for several (KI1c).
    static func foldRows(tokens: Int) -> Int { tokens == 1 ? 2 : 4 }

    /// The weight prefetch before the barrier: one token only (KI1c).
    static func prefetch(tokens: Int) -> Bool { tokens == 1 }

    /// Whether the folded launch reproduces this bank and split. It needs
    /// 8-bit down and inject rows (two norm threads a down lane, one an
    /// inject lane), four streams, every SIMD group's blocks in one stream,
    /// and rows that fill the threadgroups.
    static func covers(
        hidden: Int, width: Int, rows: Int, downBits: Int, injectBits: Int, split: Int,
        groupRows: Int
    ) -> Bool {
        guard downBits == 8, injectBits == 8, width == 4 * hidden, hidden % 256 == 0,
            hidden / 128 <= 32, split == 16 || split == 32, width % (256 * split) == 0,
            width % (128 * split) == 0, groupRows > 0, rows % groupRows == 0
        else { return false }
        let downBlocks = width / 256 / split
        let injectBlocks = width / 128 / split
        return (hidden / 256) % downBlocks == 0 && (hidden / 128) % injectBlocks == 0
    }

    /// `DARKBLOOM_QWEN4_HC_FOLD_OPT`: 0B-spill `uint2` PFW + tight TGP (`8.4/16.1K` vs `31.5K`) + `uint2` loads.
    static let optEnvironmentKey = "DARKBLOOM_QWEN4_HC_FOLD_OPT"
    enum OptMode: Sendable { case off, race, force }
    static let optMode: OptMode = {
        let r = Qwen4ExpEnvironment.snapshot[optEnvironmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return .force }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return .race }
        return .off
    }()
    private static let optLock = NSLock()
    nonisolated(unsafe) private static var optChecked = false
    nonisolated(unsafe) private static var optSelected = false
    static var useOptimized: Bool { optLock.withLock { optSelected } }

    static func preCheckOptimized(norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear) {
        guard optMode != .off, Device.defaultDevice().deviceType == .gpu else { return }
        if optLock.withLock({ let d = optChecked; optChecked = true; return d }) { return }
        guard let bank = Qwen4ExpHCHybrid.compatible(down: down, injection: injection),
            let dB = bank.down.biases, let iB = bank.injection.biases,
            bank.down.bits == 8, bank.injection.bits == 8, bank.width == 8192, bank.rows == 256
        else { return }
        let H = 2048, W = bank.width, R = bank.rows, S = 16
        let eps = MLXArray([norm.eps]), inv = MLXArray([Float(1.0 / Double(H))])
        let hdr = qwen4HCHybridHeader + "\n" + qwen4HCFoldRaceHeader + "\n" + qwen4HCFoldHeader + "\n"
        let ins = ["hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"]
        let outs = ["hidden", "normed", "combined"]
        let stockK = MLXFast.metalKernel(name: "qwen4_hc_fold_opt_ref_r\(R)", inputNames: ins, outputNames: outs, source: qwen4HCNormHybridFoldStockSource(rows: R), header: hdr, ensureRowContiguous: true)
        let optK = MLXFast.metalKernel(name: "qwen4_hc_fold_opt_cand_r\(R)", inputNames: ins, outputNames: outs, source: qwen4HCNormHybridFoldOptSource(rows: R), header: hdr, ensureRowContiguous: true)
        func run(_ k: MLXFast.MLXFastKernel, _ h: MLXArray, _ b: MLXArray, _ g: MLXArray, _ dw: MLXArray, _ t: Int, _ rpt: Int, _ pfw: Bool, _ res: Bool) -> [MLXArray] {
            k([h, b, g, norm.weight, eps, inv, dw, bank.down.scales, dB, bank.injection.weight, bank.injection.scales, iB],
              template: [("T", DType.bfloat16), ("WT", norm.weight.dtype), ("H", H), ("RESIDUAL", res), ("DOWN_BITS", 8), ("INJECT_BITS", 8), ("K", W), ("STAGED", 240), ("WARM", false), ("SPLIT", S), ("IRPT", 1), ("RPT", rpt), ("PFW", pfw)],
              grid: (32 * S, R / rpt + 4, t), threadGroup: (32 * S, 1, 1),
              outputShapes: [res ? [1, t, W] : [1], [1, t, W], [1, t, R + 4]], outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        let won: Bool = (try? withError { fault -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            func mk(_ t: Int, _ s: UInt64, _ sc: Float) -> (MLXArray, MLXArray, MLXArray) {
                ((MLXRandom.normal([1, t, W], key: MLXRandom.key(s)) * sc).asType(.bfloat16),
                 (MLXRandom.normal([1, t, H], key: MLXRandom.key(s + 1)) * sc).asType(.bfloat16),
                 sigmoid(MLXRandom.normal([1, t, 4], key: MLXRandom.key(s + 2))).asType(.bfloat16))
            }
            for (ci, c) in [(1, 2, true), (2, 4, false), (3, 8, false)].enumerated() {
                for res in [true, false] {
                    for (si, sc) in [Float(0.03), Float(2.5)].enumerated() {
                        let (h, b, g) = mk(c.0, UInt64(0x4843_4600 + ci * 16 + (res ? 8 : 0) + si * 3), sc)
                        let ref = run(stockK, h, res ? b : h, res ? g : h, bank.down.weight, c.0, c.1, c.2, res)
                        let cand = run(optK, h, res ? b : h, res ? g : h, bank.down.weight, c.0, c.1, c.2, res)
                        guard ref.count == 3, cand.count == 3 else { return false }
                        try fault.check()
                        var ch: [MLXArray] = []
                        for i in (res ? 0 : 1) ..< 3 { ch.append(all(ref[i].view(dtype: .uint16) .== cand[i].view(dtype: .uint16))) }
                        try checkedEval(ch)
                        for x in ch where !x.item(Bool.self) { return false }
                    }
                }
            }
            if optMode == .force { return true }
            let pb = 8
            var banks: [MLXArray] = []
            for i in 0 ..< (3 * pb) { banks.append(bank.down.weight + MLXArray(UInt32(truncatingIfNeeded: (i + 1) * 0x0101_0101))) }
            func raceCold(_ lbl: String, _ t: Int, _ rpt: Int, _ pfw: Bool, _ cut: Double) throws -> Bool {
                let (h, b, g) = mk(t, UInt64(0x4843_5000 + t * 8), 1.5)
                try checkedEval(banks + [h, b, g])
                try checkedEval(run(stockK, h, b, g, banks[0], t, rpt, pfw, true) + run(optK, h, b, g, banks[0], t, rpt, pfw, true))
                try fault.check()
                return try Qwen4ExpKernelChoice.preferAlternative(lbl, outputs: pb, timeGraphConstruction: false, trials: 16, cutoff: cut, run: { alt, i in
                    let k = alt ? optK : stockK
                    var ys: [MLXArray] = []
                    for j in 0 ..< pb { ys.append(run(k, h, b, g, banks[i * pb + j], t, rpt, pfw, true)[2]) }
                    return ys
                })
            }
            guard try raceCold("hc fold opt T=1 RPT=2 PFW", 1, 2, true, 0.985) else { return false }
            return try raceCold("hc fold opt T=2 RPT=4 guard", 2, 4, false, 1.005)
        }) ?? false
        optLock.withLock { optSelected = won }
        FileHandle.standardError.write(Data("[qwen4-hc-fold-opt] 0B-spill+8.4K/16.1K-TGP+u2: \(optMode == .force ? "forced" : (won ? "selected" : "kept stock"))\n".utf8))
    }
}

/// Folded wide launches built (tests).
enum Qwen4ExpHCFoldInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var count = 0
    static func record() { lock.withLock { count += 1 } }
    static func snapshot() -> Int { lock.withLock { count } }
}

/// The fold's helper: `hc_qdot`'s 8-bit branch over weight bytes already in
/// registers (the same arithmetic).
private let qwen4HCFoldRaceHeader = """
template <typename T, int N, int bits>
inline float hc_load_vector_regs(const thread T* x, thread float* xt) {
 float s = 0.0f; for (int i = 0; i < N; ++i) { s += x[i]; xt[i] = x[i]; } return s;
}
template <typename T, bool RES>
inline T hc_stream_value(const device T* hr, const device T* br, const thread T* g, int h, int s, int j) {
 if (RES) { T w = br[j] * g[s]; return hr[s * h + j] + w; }
 return hr[s * h + j];
}
template <typename T, typename WT>
inline T hc_normed_value(T h, float r, const device WT* w, int p) {
 return T((float(h) * r) * (1.0f + float(w[p])));
}
"""

let qwen4HCFoldHeader = """

    /// `hc_qdot`'s 8-bit branch over weight bytes already in registers (the same arithmetic).
    template <int N, int bits>
    inline float hc_qdot_regs(
        const thread uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        static_assert(bits == 8, "hc_qdot_regs: 8-bit rows");
        float accum = 0.0f;
        for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        return scale * accum + sum * bias;
    }

    template <int N, int bits>
    inline float hc_qdot_u2_regs(uint2 w2, const thread float* xt, float sc, float bi, float sum) {
     static_assert(bits == 8 && N == 8, "u2r");
     const uchar4 lo = as_type<uchar4>(w2.x), hi = as_type<uchar4>(w2.y);
     float a = 0.0f;
     a += xt[0]*lo.x; a += xt[1]*lo.y; a += xt[2]*lo.z; a += xt[3]*lo.w;
     a += xt[4]*hi.x; a += xt[5]*hi.y; a += xt[6]*hi.z; a += xt[7]*hi.w;
     return sc * a + sum * bi;
    }

    template <int N, int bits>
    inline float hc_qdot_u2(const device uint8_t* w, const thread float* xt, float sc, float bi, float sum) {
     static_assert(bits == 8 && (N == 4 || N == 8), "u2");
     if (N == 8) return hc_qdot_u2_regs<8, 8>(*(const device uint2*)w, xt, sc, bi, sum);
     const uchar4 lo = as_type<uchar4>(*(const device uint*)w);
     float a = 0.0f;
     a += xt[0]*lo.x; a += xt[1]*lo.y; a += xt[2]*lo.z; a += xt[3]*lo.w;
     return sc * a + sum * bi;
    }

    """

func qwen4HCNormHybridFoldSource(rows: Int) -> String {
    Qwen4ExpHCFold.useOptimized
        ? qwen4HCNormHybridFoldOptSource(rows: rows)
        : qwen4HCNormHybridFoldStockSource(rows: rows)
}

func qwen4HCNormHybridFoldOptSource(rows: Int) -> String {
    var t = qwen4HCNormHybridFoldStockSource(rows: rows)
    func sub(_ a: String, _ b: String) {
        precondition(t.components(separatedBy: a).count == 2, "HC fold opt anchor")
        t = t.replacingOccurrences(of: a, with: b)
    }
    let alignment = t.contains("alignas(16) threadgroup float staged_q") ? "alignas(16) " : ""
    sub(alignment + "threadgroup float staged_q[STAGED * 32];",
        "constexpr int DS = RPT*(K/256-K/(256*SPLIT)), IS = IRPT*(K/128-K/(128*SPLIT)), US = DS>IS?DS:IS;\nstatic_assert(US <= STAGED, \"staged\");\nalignas(16) threadgroup float staged_q[US * 32];")
    sub("uint8_t wq[PFW ? NQ : 1][PFW ? RPT : 1][VPT];", "uint2 wq[PFW ? NQ : 1][PFW ? RPT : 1];")
    sub("for (int q = 0; q < NQ; ++q) {\n        const int b = int(sg) * NQ + q;\n        const int k = b * BLOCK;\n        for (int i = 0; i < VPT; ++i) {\n            const int p = k + int(lane) * VPT + i;\n            hb[q][i]",
        "#pragma unroll\n    for (int q = 0; q < NQ; ++q) {\n        const int b = int(sg) * NQ + q;\n        const int k = b * BLOCK;\n        #pragma unroll\n        for (int i = 0; i < VPT; ++i) {\n            const int p = k + int(lane) * VPT + i;\n            hb[q][i]")
    sub("for (int row = 0; row < RPT; ++row) {\n                for (int i = 0; i < VPT; ++i) {\n                    wq[PFW ? q : 0][PFW ? row : 0][i] = wp[row * ROW_BYTES + i];\n                }",
        "#pragma unroll\n            for (int row = 0; row < RPT; ++row) {\n                wq[PFW ? q : 0][PFW ? row : 0] = *(const device uint2*)(wp + row * ROW_BYTES);")
    sub("for (int q = 0; q < NQ; ++q) {\n        const int b = int(sg) * NQ + q;\n        const int k = b * BLOCK;\n        for (int i = 0; i < VPT; ++i) {\n            const int p = k + int(lane) * VPT + i;\n            xb[i]",
        "#pragma unroll\n    for (int q = 0; q < NQ; ++q) {\n        const int b = int(sg) * NQ + q;\n        const int k = b * BLOCK;\n        #pragma unroll\n        for (int i = 0; i < VPT; ++i) {\n            const int p = k + int(lane) * VPT + i;\n            xb[i]")
    sub("for (int row = 0; row < RPT; ++row) {\n            const float qv = PFW\n                ? hc_qdot_regs<VPT, DOWN_BITS>(",
        "#pragma unroll\n        for (int row = 0; row < RPT; ++row) {\n            const float qv = PFW\n                ? hc_qdot_u2_regs<VPT, DOWN_BITS>(")
    sub(": hc_qdot<VPT, DOWN_BITS>(", ": hc_qdot_u2<VPT, DOWN_BITS>(")
    sub("q = hc_qdot<VPT, INJECT_BITS>(", "q = hc_qdot_u2<VPT, INJECT_BITS>(")
    sub("q = hc_qdot_safe<VPT, INJECT_BITS>(", "q = hc_qdot_u2<VPT, INJECT_BITS>(")
    return t
}

func qwen4HCNormHybridFoldStockSource(rows: Int) -> String {
    """
    const uint tg = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int NSIMD = H / 128;
    constexpr int QUADS = \(rows) / RPT;
    static_assert(K == 4 * H && NSIMD <= 32, "HC fold: four streams, at most 32 norm partials a stream");
    static_assert(SPLIT == 16 || SPLIT == 32, "HC fold: split 16 / 32");
    const int irow0 = (int(tg) - QUADS) * IRPT;
    const device T* hyper_row = hyper + size_t(tok) * K;
    const device T* branch_row = branch + size_t(tok) * H;
    T inject_row[4];
    for (int s = 0; s < 4; ++s) {
        inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
    }
    alignas(16) threadgroup float hc_part[4 * NSIMD];
    alignas(16) threadgroup float staged_q[STAGED * 32];
    alignas(16) threadgroup float lead_q[(RPT > 4 ? RPT : 4) * 32];
    constexpr int GROUPS = K / 64;

    if (tg < uint(QUADS)) {
        constexpr int PF = hc_pack_factor<DOWN_BITS>();
        constexpr int BP = hc_bytes_per_pack<DOWN_BITS>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NQ = NB / SPLIT;
        static_assert(VPT == 8 && H % BLOCK == 0 && (H / BLOCK) % NQ == 0,
            "HC fold: two norm threads a down lane, a SIMD group's blocks in one stream");
        const int out_row = int(tg) * RPT;
        // This SIMD group's NQ blocks lie in one stream (H / BLOCK blocks a stream).
        const int s = (int(sg) * NQ * BLOCK) / H;
        T hb[NQ][VPT];
        uint8_t wq[PFW ? NQ : 1][PFW ? RPT : 1][VPT];
        float wsc[PFW ? NQ : 1][PFW ? RPT : 1];
        float wbi[PFW ? NQ : 1][PFW ? RPT : 1];
        for (int q = 0; q < NQ; ++q) {
            const int b = int(sg) * NQ + q;
            const int k = b * BLOCK;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                hb[q][i] = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, p - s * H);
            }
            if (PFW) {
                const device uint8_t* wp = (const device uint8_t*)down_w
                    + out_row * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
                const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                for (int row = 0; row < RPT; ++row) {
                    for (int i = 0; i < VPT; ++i) {
                        wq[PFW ? q : 0][PFW ? row : 0][i] = wp[row * ROW_BYTES + i];
                    }
                    wsc[PFW ? q : 0][PFW ? row : 0] = float(sp[row * GROUPS]);
                    wbi[PFW ? q : 0][PFW ? row : 0] = float(bp[row * GROUPS]);
                }
            }
            // qwen4_hc_norm's per-thread sums of squares: lane l holds the block's virtual threads 2l (values
            // 0..3) and 2l + 1 (values 4..7), each summed in the norm launch's order.
            float ta = 0.0f;
            float tb = 0.0f;
            for (int i = 0; i < 4; ++i) {
                float y = static_cast<float>(hb[q][i]);
                float sq = y * y;
                ta = sq + ta;
            }
            for (int i = 4; i < 8; ++i) {
                float y = static_cast<float>(hb[q][i]);
                float sq = y * y;
                tb = sq + tb;
            }
            // The block's virtual SIMD group v: its lane j is thread 32v + j, held by lane 16v + j/2 (ta for even
            // j, tb for odd j). The same 32 values in the same lanes as the norm launch's simd_sum.
            const int vb = 2 * (b % (H / BLOCK));
            for (int v = 0; v < 2; ++v) {
                const ushort src = ushort(16 * v + int(lane) / 2);
                const float a = simd_shuffle(ta, src);
                const float c = simd_shuffle(tb, src);
                const float partial = simd_sum((lane & 1u) == 0u ? a : c);
                if (lane == 0) {
                    hc_part[s * NSIMD + vb + v] = partial;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r;
        {
            float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
            float sum = simd_sum(value);
            float mean = sum * inv[0];
            float shifted = mean + eps[0];
            r = metal::precise::rsqrt(shifted);
        }

        float result[RPT > 4 ? RPT : 4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int q = 0; q < NQ; ++q) {
            const int b = int(sg) * NQ + q;
            const int k = b * BLOCK;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                xb[i] = hc_normed_value<T, WT>(hb[q][i], r, weight, p);
            }
            if (int(tg) == b % QUADS) {
                // One writer per block (every threadgroup computes the same values).
                for (int i = 0; i < VPT; ++i) {
                    const int p = k + int(lane) * VPT + i;
                    if (RESIDUAL) {
                        hidden[size_t(tok) * K + p] = hb[q][i];
                    }
                    normed[size_t(tok) * K + p] = xb[i];
                }
            }
            float sum = hc_load_vector_regs<T, VPT, DOWN_BITS>(xb, xv);
            const device uint8_t* wp = (const device uint8_t*)down_w
                + out_row * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
            const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            for (int row = 0; row < RPT; ++row) {
                const float qv = PFW
                    ? hc_qdot_regs<VPT, DOWN_BITS>(
                          wq[PFW ? q : 0][PFW ? row : 0], xv, wsc[PFW ? q : 0][PFW ? row : 0],
                          wbi[PFW ? q : 0][PFW ? row : 0], sum)
                    : hc_qdot<VPT, DOWN_BITS>(
                          wp + row * ROW_BYTES, xv, float(sp[row * GROUPS]), float(bp[row * GROUPS]), sum);
                if (sg == 0) {
                    result[row] += qv;
                } else {
                    staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)] = qv;
                }
            }
        }
        if (sg == 0) {
            for (int row = 0; row < RPT; ++row) {
                lead_q[row * 32 + int(lane)] = result[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < uint(RPT)) {
            const int row = int(sg);
            // Owned exit wipes: after the barrier above, thread (row, lane) is the only
            // reader of lead_q[row * 32 + lane] and of its staged_q column.
            float acc = lead_q[row * 32 + int(lane)];
            \(KernelScratch.owned("lead_q", at: "row * 32 + int(lane)", as: "float"))
            for (int b = NQ; b < NB; ++b) {
                acc += staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
                \(KernelScratch.owned("staged_q", at: "(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)", as: "float"))
            }
            acc = simd_sum(acc);
            if (lane == 0) combined[size_t(tok) * \(rows + 4) + out_row + row] = T(acc);
        }
    } else {
        constexpr int IPF = hc_pack_factor<INJECT_BITS>();
        constexpr int IBP = hc_bytes_per_pack<INJECT_BITS>();
        constexpr int IROW_BYTES = K * IBP / IPF;
        constexpr int VPT = IPF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NE = NB / SPLIT;
        static_assert(VPT == 4 && H % BLOCK == 0 && (H / BLOCK) % NE == 0,
            "HC fold: one norm thread an inject lane, a SIMD group's blocks in one stream");
        // This SIMD group's NE blocks lie in one stream (H / BLOCK blocks a stream).
        const int s = (int(sg) * NE * BLOCK) / H;
        T hb[NE][VPT];
        for (int e = 0; e < NE; ++e) {
            const int b = int(sg) * NE + e;
            const int k = b * BLOCK;
            float total = 0.0f;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                hb[e][i] = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, p - s * H);
                float y = static_cast<float>(hb[e][i]);
                float sq = y * y;
                total = sq + total;
            }
            // Lane l is thread l of the block's virtual SIMD group.
            const float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + (b % (H / BLOCK))] = partial;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r;
        {
            float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
            float sum = simd_sum(value);
            float mean = sum * inv[0];
            float shifted = mean + eps[0];
            r = metal::precise::rsqrt(shifted);
        }
        float result[4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int e = 0; e < NE; ++e) {
            const int b = int(sg) * NE + e;
            const int k = b * BLOCK;
            const device uint8_t* wp = (const device uint8_t*)inject_w
                + int(lane) * IBP + k * IBP / IPF;
            const device T* sp = inject_s + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = inject_b + int(lane) / SCALE_STEP + k / 64;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                xb[i] = hc_normed_value<T, WT>(hb[e][i], r, weight, p);
            }
            float sum = hc_load_vector_regs<T, VPT, INJECT_BITS>(xb, xv);
            for (int row = 0; row < IRPT; ++row) {
                float q;
                if (b < NB - 1) {
                    q = hc_qdot<VPT, INJECT_BITS>(
                        wp + (irow0 + row) * IROW_BYTES,
                        xv,
                        float(sp[(irow0 + row) * GROUPS]),
                        float(bp[(irow0 + row) * GROUPS]),
                        sum);
                } else {
                    q = hc_qdot_safe<VPT, INJECT_BITS>(
                        wp + (irow0 + row) * IROW_BYTES,
                        xv,
                        float(sp[(irow0 + row) * GROUPS]),
                        float(bp[(irow0 + row) * GROUPS]),
                        sum);
                }
                if (sg == 0) {
                    result[row] += q;
                } else {
                    staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = q;
                }
            }
        }
        if (sg == 0) {
            for (int row = 0; row < IRPT; ++row) {
                lead_q[row * 32 + int(lane)] = result[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < uint(IRPT)) {
            const int row = int(sg);
            // Owned exit wipes: after the barrier above, thread (row, lane) is the only
            // reader of lead_q[row * 32 + lane] and of its staged_q column.
            float acc = lead_q[row * 32 + int(lane)];
            \(KernelScratch.owned("lead_q", at: "row * 32 + int(lane)", as: "float"))
            for (int b = NE; b < NB; ++b) {
                acc += staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)];
                \(KernelScratch.owned("staged_q", at: "(row * (NB - NE) + (b - NE)) * 32 + int(lane)", as: "float"))
            }
            acc = simd_sum(acc);
            if (lane == 0) combined[size_t(tok) * \(rows + 4) + \(rows) + irow0 + row] = T(acc);
        }
    }
    // hc_part's last reads come before the second barrier above, in both branches.
    \(KernelScratch.clear("hc_part", barrier: false))
    """
}

/// The folded wide launch (`Qwen4ExpHCFold`) at 8 down rows a threadgroup
/// instead of 4 for windows of `minTokens` or more tokens (MTP verify windows,
/// folded multirow decode rows): each threadgroup's loaded and normalized
/// window serves twice the rows, so half as many threadgroups reload the
/// 4 x hidden values and recompute the norm. Every row's lane chains,
/// staging order and tail are unchanged: BIT-IDENTICAL (hidden, normed,
/// combined, act).
///
/// DECODE 2a microbench (Mac A, A3B-shaped banks, split 16, 200-link chains,
/// ABBA, bits equal; slot D6): T = 3 / 4 / 5 / 8 -3.5 / -13.5 / -13.9 /
/// -14.8 % a launch, T = 2 +4.0 %, so one- and two-token windows keep 2 / 4
/// rows (three tokens: c1 MTP depth-2 verify windows). In-situ gain not measured
/// yet: OPT-IN, `DARKBLOOM_QWEN4_HC_RPT8` with an on word (`1/true/yes/on`,
/// read once), on any Qwen4 model the fold runs on. Only kinds whose
/// load-time self-check (`preCheck`) matched 4 rows bit for bit take it; the
/// rest, and a model never prepared, keep 4 rows. The down staging must hold
/// 8 rows' chains (`fits`: split 16 at hidden 2048 fills STAGED's 240 blocks;
/// split 32 does not fit).
enum Qwen4ExpHCFoldRPT8 {
    static let environmentKey = "DARKBLOOM_QWEN4_HC_RPT8"
    /// Down rows a threadgroup.
    static let downRows = 8
    /// The narrowest window that takes 8 rows (T = 3 -3.5 %, T = 2 +4.0 %).
    static let minTokens = 3

    /// Tests only: the switch for mixers built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// The self-check and tests only: true takes 8 rows wherever they fit (no
    /// verdict, any width), false the 2 / 4 rows (nil: the plan and verdicts).
    @TaskLocal static var forced: Bool?
    /// Tests only: every self-check reports a mismatch.
    @TaskLocal static var failSelfCheckForTesting = false

    /// A verdict's kind: every value besides the rows that selects the folded
    /// launch's kernel and template (bank rows, hidden size, the banks' bits,
    /// split, staging, dispatch order, act writer, residual), so a mixer of
    /// other shapes never inherits a verdict.
    struct Kind: Hashable, CustomStringConvertible {
        let bankRows: Int
        let hidden: Int
        let downBits: Int
        let injectBits: Int
        let split: Int
        let staged: Int
        let tokenMinor: Bool
        let act: Bool
        let residual: Bool

        var description: String {
            "r\(bankRows) h\(hidden) b\(downBits)/\(injectBits) split\(split) staged\(staged)"
                + (tokenMinor ? " minor" : "") + (act ? " act" : "") + (residual ? " residual" : "")
        }
    }

    /// The self-check's view of the kind a forced call resolved (`wanted`
    /// fills it; nil where 8 rows do not apply).
    final class Probe: @unchecked Sendable {
        var kind: Kind?
    }
    @TaskLocal static var probe: Probe?

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    static func verdict(_ kind: Kind) -> Bool? { lock.withLock { verdicts[kind] } }

    /// Tests only: forget the verdicts.
    static func resetVerdictsForTesting() { lock.withLock { verdicts.removeAll() } }

    private static func record(_ kind: Kind, _ ok: Bool) {
        lock.withLock { verdicts[kind] = (verdicts[kind] ?? true) && ok }
    }

    /// Whether the down staging holds 8 rows' chains (every SIMD group's
    /// share but the first one's; an 8-bit down block is 256 values) within
    /// `staged` blocks, and the bank's rows fill the threadgroups.
    static func fits(width: Int, bankRows: Int, split: Int, staged: Int) -> Bool {
        let downBlocks = width / 256
        return bankRows % downRows == 0 && downBlocks % split == 0
            && downRows * (downBlocks - downBlocks / split) <= staged
    }

    /// Whether the folded launch of this window takes 8 rows
    /// (`Qwen4ExpHCFused.normHybrid`).
    static func wanted(
        _ plan: Qwen4ExpHCFused.Plan, tokens: Int, width: Int, bankRows: Int, downBits: Int,
        injectBits: Int, split: Int, staged: Int, tokenMinor: Bool, act: Bool, residual: Bool
    ) -> Bool {
        let eligible =
            plan.fold && tokens > 1 && downBits == 8
            && fits(width: width, bankRows: bankRows, split: split, staged: staged)
            && Qwen4ExpHCFold.covers(
                hidden: plan.hidden, width: width, rows: bankRows, downBits: downBits,
                injectBits: injectBits, split: split, groupRows: downRows)
        let kind = Kind(
            bankRows: bankRows, hidden: plan.hidden, downBits: downBits, injectBits: injectBits,
            split: split, staged: staged, tokenMinor: tokenMinor, act: act, residual: residual)
        if let sink = probe { sink.kind = eligible ? kind : nil }
        if let forced { return forced && eligible }
        guard plan.foldRPT8, eligible, tokens >= minTokens else { return false }
        // Only a kind that passed its load-time self-check; without one the
        // launch keeps 4 rows (the same bits) and nothing evaluates mid-graph.
        return verdict(kind) ?? false
    }

    /// A self-check probe's result: 8 rows do not apply, or the kind and
    /// whether it matched.
    enum Check {
        case notApplicable
        case checked(Kind, Bool)
    }

    /// One probe: the folded launch at 8 and at 4 rows on a fixed
    /// `[1, tokens, W]` window; hidden, normed, combined (and act) bit for bit.
    static func selfCheck(
        _ plan: Qwen4ExpHCFused.Plan, tokens: Int, act: Bool, residual: Bool,
        norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear
    ) -> Check {
        let width = plan.hcCount * plan.hidden
        let seed = UInt64(7_600 + tokens * 4 + (act ? 2 : 0) + (residual ? 1 : 0))
        let hyper = (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)) * 3)
            .asType(.bfloat16)
        let branch = (MLXRandom.normal([1, tokens, plan.hidden], key: MLXRandom.key(seed + 1)) * 2)
            .asType(.bfloat16)
        let gate = MLXRandom.normal([1, tokens, plan.hcCount], key: MLXRandom.key(seed + 2))
        let inject = (sigmoid(gate) * 2).asType(.bfloat16)
        let eps = MLXArray([norm.eps])
        let inverse = MLXArray([Float(1.0 / Double(plan.hidden))])
        func run(_ eight: Bool) -> [MLXArray]? {
            let out = Qwen4ExpHCFoldRPT8.$forced.withValue(eight) {
                Qwen4ExpHCFused.normHybrid(
                    plan, hyper: hyper, branch: residual ? branch : hyper,
                    inject: residual ? inject : hyper, residual: residual, norm: norm, eps: eps,
                    inverse: inverse, down: down, injection: injection, tokenGrouped: nil, act: act)
            }
            guard let out else { return nil }
            return [out.hidden, out.normed, out.combined] + (out.act.map { [$0] } ?? [])
        }
        let sink = Probe()
        let before = Qwen4ExpHCFoldRPT8Invocation.snapshot()
        let eightOut = Qwen4ExpHCFoldRPT8.$probe.withValue(sink) { run(true) }
        guard let kind = sink.kind else { return .notApplicable }
        let ran = Qwen4ExpHCFoldRPT8Invocation.snapshot() - before
        let fourOut = run(false)
        guard let eightOut, let fourOut, ran == 1,
            Qwen4ExpHCFoldRPT8Invocation.snapshot() - before == 1,
            eightOut.count == fourOut.count, !failSelfCheckForTesting
        else { return .checked(kind, false) }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(eightOut + fourOut)
        for (a, b) in zip(eightOut, fourOut) {
            guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else {
                return .checked(kind, false)
            }
            let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if differing != 0 { return .checked(kind, false) }
        }
        return .checked(kind, true)
    }

    /// Load-time self-checks (`Qwen4ExpTextModel.prepare`, before act once's,
    /// so its probes run on the launches serving takes): a verify window of
    /// `minTokens` tokens and 8 folded multirow rows, each with and without a
    /// pending injection and, where the plan acts once, with and without the
    /// act writer. `plans(tokens, foldedRows)` gives the mixer's plan for a
    /// `[1, tokens, W]` call. Returns (probes checked, of them failed).
    static func preCheck(
        plans: (Int, Bool) -> Qwen4ExpHCFused.Plan?, norm: Qwen4ExpRMSNorm, down: Linear,
        injection: Linear
    ) -> (checked: Int, failed: Int) {
        Qwen4ExpHCFold.preCheckOptimized(norm: norm, down: down, injection: injection)
        var checked = 0
        var failed = 0
        for (tokens, folded) in [(minTokens, false), (8, true)] {
            guard let plan = plans(tokens, folded), plan.fold, plan.foldRPT8 else { continue }
            for act in plan.actOnce ? [false, true] : [false] {
                for residual in [true, false] {
                    guard
                        case .checked(let kind, let ok) = selfCheck(
                            plan, tokens: tokens, act: act, residual: residual, norm: norm,
                            down: down, injection: injection)
                    else { continue }
                    record(kind, ok)
                    checked += 1
                    if !ok { failed += 1 }
                    Qwen4ExpHCFoldRPT8.log(
                        ok
                            ? "self-check ok (load) \(kind) T=\(tokens)"
                            : "self-check MISMATCH (load) \(kind) T=\(tokens): keeps 4 rows")
                }
            }
        }
        return (checked, failed)
    }

    static func log(_ message: String) {
        FileHandle.standardError.write(Data(("[qwen4-hc-rpt8] " + message + "\n").utf8))
    }
}

/// Folded wide launches at 8 down rows a threadgroup built (self-check, tests).
enum Qwen4ExpHCFoldRPT8Invocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var count = 0
    static func record() { lock.withLock { count += 1 } }
    static func snapshot() -> Int { lock.withLock { count } }
}
