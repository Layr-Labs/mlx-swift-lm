// Inkling 2 block-attention residual mix for prefill as one kernel per row.
import Foundation
import MLX
import MLXLMCommon

/// `inkling2AttentionResidual` for prefill: per token, RMS-normalize each of
/// the S states, score them against every learned query, softmax over S and
/// mix, all in FP32 in one threadgroup that reads each state once. The plain
/// graph stacks the states into an FP32 copy, normalizes it, then reads it
/// again for the scores and once more per query for the mix.
///
/// Every reduction runs in a fixed order inside the row's threadgroup (lane
/// sums, then `simd_sum`, then simdgroups in index order), so a token's result
/// depends only on its own states: not on chunking, row company or device
/// load. It is not bit-identical to the plain graph (different reduction
/// order; prefill == decode bits are not required by the gates); decode and
/// verify steps keep the plain graph.
/// Factored loop messages for prefill: `m[r, q, c] = w[r, q, 0] * (s0[r, c] * inv0[r]) + w[r, q, 1] * (s1[r, c] * inv1[r])`,
/// 0-ULP bit-identical to `Inkling2ResidualMix.mix` without materializing `[1, M, 4, H]` FP32 per loop layer.
struct Inkling2FactoredMessages {
    let s0: MLXArray  // [M, H] BF16
    let s1: MLXArray  // [M, H] BF16
    let inv0: MLXArray  // [M] FP32
    let inv1: MLXArray  // [M] FP32
    let weights: MLXArray  // [M, 4, 2] FP32 (contiguous per-layer slice)
}

enum Inkling2ResidualMix {
    /// `DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL", default: true)

    /// `DARKBLOOM_INKLING2_PAR_RMS_FOLD=0` disables parallel-lane RMS fold + `rsqrt` (`simd_shuffle`
    /// broadcast) in `singlePassAndSoftmax`, `gate1Metal`, and `gate3SharedMetal` (0-ULP, default ON).
    static let parRmsFoldEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PAR_RMS_FOLD", default: true)

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    static let threads = 256
    static let maximumStates = 8
    static let maximumQueries = 48

    private struct LaunchKey: Hashable {
        let kind: Int
        let states: Int
        let rows: Int
        let hidden: Int
        let count: Int
        let outType: DType
        let weightType: DType
        let epsBits: Int
    }

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        let launchLock = NSLock()
        var byTag: [Int: MLXFast.MLXFastKernel] = [:]
        var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let launchCapacity = 1024

        func kernel(_ tag: Int, _ make: () -> MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byTag[tag] { return k }
                let k = make()
                byTag[tag] = k
                return k
            }
        }

        func kernel(states: Int) -> MLXFast.MLXFastKernel {
            kernel(states) { Inkling2ResidualMix.make(states: states) }
        }
        func normKernel(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
            kernel(1000 + states * 8 + outputs) {
                Inkling2ResidualMix.makeNormCast(states: states, outputs: outputs)
            }
        }

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            launchLock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.launchCapacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }
    private static let kernels = Kernels()

    private static func passProlog(_ states: Int, localWeights: Bool = false) -> String {
        let weights = localWeights ? "" : " alignas(16) threadgroup float weights[NQ*S];"
        return """
            constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, SIMDS=T/32;
            constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
            alignas(16) threadgroup float partial[NQ*S*SIMDS]; alignas(16) threadgroup float stat[S*SIMDS];\(weights)
            const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
            const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
            const size_t base=size_t(row)*H;
            """
    }
    private static let softmaxTail = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q=int(tid); q<NQ; q+=T) {
        float score[S]; float top=-INFINITY;
        for (int s=0; s<S; ++s) { float total=0.0f; for (int g=0; g<SIMDS; ++g) total+=partial[(q*S+s)*SIMDS+g]; score[s]=total*SCALE; top=max(top,score[s]); }
        float sum=0.0f; for (int s=0; s<S; ++s) { score[s]=exp(score[s]-top); sum+=score[s]; }
        for (int s=0; s<S; ++s) weights[q*S+s]=score[s]/sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    private static func pass1AndSoftmax(states: Int) -> String {
        let loadScore = (0 ..< states).map { "RM_LOAD_SCORE(\($0), s\($0))" }.joined(
            separator: "\n")
        return """
            \(passProlog(states))
            float inv[S];
            #define RM_LOAD_SCORE(SI, SB) { \\
            float v[PER]; float ss=0.0f; \\
            for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float val=h<H?float(SB[base+h]):0.0f; v[j]=val; ss=fma(val,val,ss); } \\
            ss=simd_sum(ss); if (lane==0) stat[(SI)*SIMDS+simd]=ss; threadgroup_barrier(mem_flags::mem_threadgroup); \\
            float tot=0.0f; for (int g=0; g<SIMDS; ++g) tot+=stat[(SI)*SIMDS+g]; \\
            const float is=rsqrt(tot/float(H)+EPS); inv[SI]=is; for (int j=0; j<PER; ++j) v[j]*=is; \\
            for (int q=0; q<NQ; ++q) { float acc=0.0f; for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; acc=fma(v[j],h<H?queries[q*H+h]:0.0f,acc); } acc=simd_sum(acc); if (lane==0) partial[(q*S+SI)*SIMDS+simd]=acc; } \\
            }
            \(loadScore)
            #undef RM_LOAD_SCORE
            \(softmaxTail)
            """
    }

    // Used only by the two single-query BF16 post-attention kernels.
    // Each SIMD group computes the same weights in registers. States run in
    // separate lanes. Each state still visits partial sums in ascending order.
    private static let localSoftmaxTail = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float localScore = 0.0f;
        if (lane < uint(S)) {
            float localTotal = 0.0f;
            for (int g=0; g<SIMDS; ++g) localTotal+=partial[g*S+int(lane)];
            localScore = localTotal*SCALE;
        }
        float localTop = -INFINITY;
        for (int s=0; s<S; ++s) localTop=max(localTop,simd_shuffle(localScore,ushort(s)));
        const float mass = lane<uint(S) ? exp(localScore-localTop) : 0.0f;
        float massSum = 0.0f;
        for (int s=0; s<S; ++s) massSum+=simd_shuffle(mass,ushort(s));
        const float prob = mass/massSum;
        float weights[S];
        for (int s=0; s<S; ++s) weights[s]=simd_shuffle(prob,ushort(s));
        """

    private static func singlePassAndSoftmax(
        states: Int, lastStateExpr: String? = nil, localWeights: Bool = false
    ) -> String {
        let r = 0 ..< states
        let publish = r.map { i in
            localWeights ? "partial[simd*S+\(i)]=a\(i);" : "partial[(q*S+\(i))*SIMDS+simd]=a\(i);"
        }.joined(separator: "")
        let loadLines = r.map { i in
            let expr =
                (i == states - 1 && lastStateExpr != nil) ? lastStateExpr! : "float(s\(i)[base+h])"
            return
                "const float x\(i)=h<H?\(expr):0.0f; v\(i)[j]=x\(i); ss\(i)=fma(x\(i),x\(i),ss\(i));"
        }.joined(separator: "\n")
        let rmsFold: String
        if parRmsFoldEnabled {
            rmsFold = """
                if (lane==0) { \(r.map { "stat[simd*S+\($0)]=ss\($0);" }.joined(separator: "")) }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float _iv=0.0f;
                if (lane<uint(S)) {
                float _tot=0.0f; for (int g=0; g<SIMDS; ++g) _tot+=stat[g*S+int(lane)];
                _iv=rsqrt(_tot/float(H)+EPS);
                }
                const float \(r.map { "is\($0)=simd_shuffle(_iv,ushort(\($0)))" }.joined(separator: ","));
                """
        } else {
            rmsFold = """
                if (lane==0) { \(r.map { "stat[\($0)*SIMDS+simd]=ss\($0);" }.joined(separator: "")) }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float \(r.map { "t\($0)=0.0f" }.joined(separator: ","));
                for (int g=0; g<SIMDS; ++g) { \(r.map { "t\($0)+=stat[\($0)*SIMDS+g];" }.joined(separator: "")) }
                const float \(r.map { "is\($0)=rsqrt(t\($0)/float(H)+EPS)" }.joined(separator: ","));
                """
        }
        return """
            \(passProlog(states, localWeights: localWeights))
            float \(r.map { "v\($0)[PER]" }.joined(separator: ",")); float \(r.map { "ss\($0)=0.0f" }.joined(separator: ","));
            for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; \(loadLines) }
            \(r.map { "ss\($0)=simd_sum(ss\($0));" }.joined(separator: ""))
            \(rmsFold)
            for (int j=0; j<PER; ++j) { \(r.map { "v\($0)[j]*=is\($0);" }.joined(separator: "")) }
            for (int q=0; q<NQ; ++q) {
            float \(r.map { "a\($0)=0.0f" }.joined(separator: ","));
            for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float qv=h<H?queries[q*H+h]:0.0f; \(r.map { "a\($0)=fma(v\($0)[j],qv,a\($0));" }.joined(separator: "")) }
            \(r.map { "a\($0)=simd_sum(a\($0));" }.joined(separator: ""))
            if (lane==0) { \(publish) }
            }
            \(localWeights ? localSoftmaxTail : softmaxTail)
            """
    }

    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_s\(states)",
            inputNames: names + ["queries"],
            outputNames: ["out"],
            source: source(states: states),
            header: ThreadgroupScratch.metalSource,
            ensureRowContiguous: true
        )
    }

    /// Zero-spill residual mix: single-pass in-register for `S <= 4`, streaming for `S > 4` (0-ULP exact).
    static func source(states: Int) -> String {
        if states >= 2 && states <= 4 {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let outFmas = (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(
                separator: " ")
            return """
                \(singlePassAndSoftmax(states: states))
                const size_t outBase=size_t(row)*NQ*H;
                for (int q=0; q<NQ; ++q) {
                const float \(wLoads);
                for (int j=0; j<PER; ++j) {
                const int h=int(tid)+j*T;
                if (h<H) { float acc=0.0f; \(outFmas) out[outBase+size_t(q)*H+h]=acc; }
                }
                }
                threadgroup_clear(tid, T, partial, stat, weights);
                """
        }
        let names = (0 ..< states).map { "s\($0)" }
        let pass2Loads = names.enumerated().map {
            "xv[\($0)] = float(\($1)[base + h]) * inv[\($0)];"
        }.joined(separator: "\n")
        return """
            \(pass1AndSoftmax(states: states))
            const size_t outBase = size_t(row) * NQ * H;
            for (int j = 0; j < PER; ++j) {
                const int h = int(tid) + j * T;
                if (h < H) {
                    float xv[S];
                    \(pass2Loads)
                    for (int q = 0; q < NQ; ++q) {
                        float acc = 0.0f;
                        for (int s = 0; s < S; ++s) acc = fma(weights[q * S + s], xv[s], acc);
                        out[outBase + size_t(q) * H + h] = acc;
                    }
                }
            }
            threadgroup_clear(tid, T, partial, stat, weights);
            """
    }

    private static let rmsNormTail = #"""
        {
        #pragma clang fp contract(off)
        for (int g=int(simd); g<NG; g+=SIMDS) {
        const int c0=g*128+int(lane)*4;
        const float tv0=tmp[c0], tv1=tmp[c0+1], tv2=tmp[c0+2], tv3=tmp[c0+3];
        float total=0.0f; total=(tv0*tv0)+total; total=(tv1*tv1)+total; total=(tv2*tv2)+total; total=(tv3*tv3)+total;
        total=simd_sum(total); if (lane==0) sh[g]=total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd==0) { const float red=simd_sum(int(lane)<NG?sh[lane]:0.0f); if (lane==0) sh[0]=red; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ninv=metal::precise::rsqrt(sh[0]*as_type<float>(INV_C)+as_type<float>(NORM_EPS));
        const bool vecW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(op)&(sizeof(vec<Y,4>)-1ul))==0ul;
        for (int g=int(simd); g<NG; g+=SIMDS) {
        const int c0=g*128+int(lane)*4; float4 wv;
        if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
        else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
        const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(tmp[c0]*ninv)),static_cast<Y>(wv.y*(tmp[c0+1]*ninv)),static_cast<Y>(wv.z*(tmp[c0+2]*ninv)),static_cast<Y>(wv.w*(tmp[c0+3]*ninv)));
        if (vecY) { *(device vec<Y,4>*)(op+c0)=ov; }
        else { op[c0]=ov[0]; op[c0+1]=ov[1]; op[c0+2]=ov[2]; op[c0+3]=ov[3]; }
        }
        }
        """#

    /// Fused zero-spill residual mix + exact 128-element-tree weighted RMSNorm + cast
    /// for `outputs` in `{1, 3}` (single-pass for `S <= 5`, 0-ULP bit-identical to `mix` + `rmsNormCast`).
    private static func makeNormCast(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_s\(states)_q\(outputs)",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: normCastSource(states: states, outputs: outputs),
            header: ThreadgroupScratch.metalSource,
            ensureRowContiguous: true
        )
    }

    static func normCastSource(states: Int, outputs: Int) -> String {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let singlePass = states >= 2 && states <= 5
        let pass1 =
            singlePass ? singlePassAndSoftmax(states: states) : pass1AndSoftmax(states: states)
        let mixLine: String
        if singlePass {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let fmas = (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(
                separator: " ")
            mixLine = """
                const float \(wLoads);
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
                """
        } else {
            let mixAccum = sNames.enumerated().map {
                "acc=fma(wq[\($0)],float(\($1)[base+h])*inv[\($0)],acc);"
            }.joined(separator: "\n")
            mixLine = """
                float wq[S]; for (int s=0; s<S; ++s) wq[s]=weights[q*S+s];
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(mixAccum) tmp[h]=acc; } }
                """
        }
        return """
            constexpr int NQ=\(outputs), NG=H/128;
            \(pass1)
            alignas(16) threadgroup float tmp[H]; alignas(16) threadgroup float sh[32];
            const device W* nws[NQ]={\(wNames.joined(separator: ","))};
            device Y* outs[NQ]={\(oNames.joined(separator: ","))};
            for (int q=0; q<NQ; ++q) {
            \(mixLine)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device W* nw=nws[q]; device Y* op=outs[q]+base;
            \(rmsNormTail)
            if (q+1<NQ) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_clear(tid, T, partial, stat, weights, tmp, sh);
            """
    }

    /// Single-launch factored loop messages for an entire pass (`1` launch vs `12` `residual_mix_s2`,
    /// 0-ULP bit-identical to `make(states: 2)` `T=256, SIMDS=8, PER=9`).
    private static let prepareLoopMsgsKernel = MLXFast.metalKernel(
        name: "inkling2_prepare_loop_msgs",
        inputNames: ["s0", "s1", "queries"], outputNames: ["inv0", "inv1", "out_w"],
        source: prepareLoopMessagesSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true
    )

    static let prepareLoopMessagesSource = #"""
        constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
        constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
        alignas(16) threadgroup float stat[2*SIMDS];
        alignas(16) threadgroup float partial[NQ*2*SIMDS];
        const int row=int(threadgroup_position_in_grid.y), M=int(threadgroups_per_grid.y);
        const uint tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t base=size_t(row)*H;
        float v0[PER], v1[PER]; float ss0=0.0f, ss1=0.0f;
        for (int j=0; j<PER; ++j) {
            const int h=int(tid)+j*T;
            const float a=h<H?float(s0[base+h]):0.0f, b=h<H?float(s1[base+h]):0.0f;
            v0[j]=a; ss0=fma(a,a,ss0); v1[j]=b; ss1=fma(b,b,ss1);
        }
        ss0=simd_sum(ss0); ss1=simd_sum(ss1);
        if (lane==0) { stat[simd]=ss0; stat[SIMDS+simd]=ss1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot0=0.0f, tot1=0.0f;
        for (int g=0; g<SIMDS; ++g) { tot0+=stat[g]; tot1+=stat[SIMDS+g]; }
        const float is0=rsqrt(tot0/float(H)+EPS), is1=rsqrt(tot1/float(H)+EPS);
        if (tid==0) { inv0[row]=is0; inv1[row]=is1; }
        for (int j=0; j<PER; ++j) { v0[j]*=is0; v1[j]*=is1; }
        _Pragma("clang loop unroll(disable)")
        for (int q=0; q<NQ; ++q) {
            float a0=0.0f, a1=0.0f;
            for (int j=0; j<PER; ++j) {
                const int h=int(tid)+j*T; const float qv=h<H?queries[size_t(q)*H+h]:0.0f;
                a0=fma(v0[j],qv,a0); a1=fma(v1[j],qv,a1);
            }
            a0=simd_sum(a0); a1=simd_sum(a1);
            if (lane==0) { partial[(q*2+0)*SIMDS+simd]=a0; partial[(q*2+1)*SIMDS+simd]=a1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid)<NQ) {
            float sc0=0.0f, sc1=0.0f;
            for (int g=0; g<SIMDS; ++g) { sc0+=partial[(tid*2+0)*SIMDS+g]; sc1+=partial[(tid*2+1)*SIMDS+g]; }
            sc0*=SCALE; sc1*=SCALE; const float top=max(sc0,sc1);
            sc0=exp(sc0-top); sc1=exp(sc1-top); const float sm=sc0+sc1;
            const int lay=int(tid)>>2, qq=int(tid)&3;
            const size_t o=((size_t(lay)*M+row)*4+qq)*2;
            out_w[o+0]=sc0/sm; out_w[o+1]=sc1/sm;
        }
        threadgroup_clear(tid, T, stat, partial);
        """#

    static func prepareLoopMessages(
        queries: MLXArray, s0: MLXArray, s1: MLXArray
    ) -> (s0: MLXArray, s1: MLXArray, inv0: MLXArray, inv1: MLXArray, weights: MLXArray)? {
        guard active, Inkling2StageFusion.active, queries.ndim == 3, queries.dim(1) == 4,
            queries.dtype == .float32,
            s0.ndim == 3, s1.ndim == 3, s0.dim(0) == 1, s0.shape == s1.shape,
            s0.dtype == .bfloat16, s1.dtype == .bfloat16
        else { return nil }
        let loopLayers = queries.dim(0)
        let rows = s0.dim(1)
        let hidden = s0.dim(2)
        let nq = loopLayers * 4
        guard hidden == 2304, rows >= 32, nq <= maximumQueries, queries.dim(2) == hidden else {
            return nil
        }
        let s0Flat = s0.squeezed(axis: 0)
        let s1Flat = s1.squeezed(axis: 0)
        let key = LaunchKey(
            kind: 20, states: 2, rows: rows, hidden: hidden, count: nq, outType: .float32,
            weightType: .bfloat16, epsBits: 0)
        let launch = kernels.launch(key) {
            prepareLoopMsgsKernel.prepare(
                template: [("H", hidden), ("NQ", nq)],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows], [rows], [loopLayers, rows, 4, 2]],
                outputDTypes: [.float32, .float32, .float32])
        }
        let out = launch([s0Flat, s1Flat, queries.reshaped(nq, hidden)])
        return (s0Flat, s1Flat, out[0], out[1], out[2])
    }

    /// Whether the kernel covers this mix.
    static func supported(queries: MLXArray, states: [MLXArray]) -> Bool {
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        return active && !states.isEmpty && states.count <= maximumStates
            && count <= maximumQueries && queries.dtype == .float32
            && states.allSatisfy { $0.dim(-1) == hidden && $0.shape == states[0].shape }
    }

    /// `queries` `[nq, hidden]` or `[..., hidden]` FP32; `states` the S
    /// arrays `[..., hidden]` (BF16 or FP32). Returns `[..., nq, hidden]` FP32.
    static func mix(queries: MLXArray, states: [MLXArray]) -> MLXArray {
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let key = LaunchKey(
            kind: 0, states: states.count, rows: rows, hidden: hidden, count: count,
            outType: .float32, weightType: .float32, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(states: states.count).prepare(
                template: [("H", hidden), ("NQ", count)],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, count, hidden]], outputDTypes: [.float32])
        }
        return launch(states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(count, hidden)])[
            0
        ]
        .reshaped(outer + [count, hidden])
    }

    private static let mixNormFuseEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_MIX_NORM_FUSE", default: true)

    private static func mixNormCast(
        queries: MLXArray, states: [MLXArray], norms: [Inkling2RMSNorm], dtype: DType
    ) -> [MLXArray]? {
        let nq = norms.count
        guard mixNormFuseEnabled, Inkling2StageFusion.active,
            Inkling2StageFusion.rmsNormCastFuseEnabled,
            supported(queries: queries, states: states)
        else { return nil }
        let hidden = queries.dim(-1)
        let w0 = norms[0].weight
        let eps = norms[0].eps
        guard queries.size == nq * hidden, hidden > 1024, hidden <= 4096, hidden % 128 == 0,
            Inkling2StageFusion.floatTypes.contains(w0.dtype),
            Inkling2StageFusion.floatTypes.contains(dtype),
            norms.allSatisfy({
                $0.eps == eps && $0.weight.ndim == 1 && $0.weight.dim(0) == hidden
                    && $0.weight.dtype == w0.dtype
            })
        else { return nil }
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        guard rows > 0 else { return nil }
        let (epsB, invB) = (
            Inkling2StageFusion.bits(eps), Inkling2StageFusion.bits(Float(1.0 / Double(hidden)))
        )
        let key = LaunchKey(
            kind: nq, states: states.count, rows: rows, hidden: hidden, count: nq, outType: dtype,
            weightType: w0.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.normKernel(states: states.count, outputs: nq).prepare(
                template: [
                    ("H", hidden), ("W", w0.dtype), ("Y", dtype), ("INV_C", invB),
                    ("NORM_EPS", epsB),
                ],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: Array(repeating: [rows, hidden], count: nq),
                outputDTypes: Array(repeating: dtype, count: nq))
        }
        let inputs =
            states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(nq, hidden)]
            + norms.map(\.weight)
        return launch(inputs).map { $0.reshaped(outer + [hidden]) }
    }

    static func mixNormCast1(
        queries: MLXArray, states: [MLXArray], norm: Inkling2RMSNorm, dtype: DType
    ) -> MLXArray? {
        mixNormCast(queries: queries, states: states, norms: [norm], dtype: dtype)?[0]
    }

    static func mixNormCast3(
        queries: MLXArray, states: [MLXArray],
        norms: (Inkling2RMSNorm, Inkling2RMSNorm, Inkling2RMSNorm), dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard
            let o = mixNormCast(
                queries: queries, states: states, norms: [norms.0, norms.1, norms.2], dtype: dtype)
        else { return nil }
        return (o[0], o[1], o[2])
    }

    private static let postAttnConvHeader = #"""
        template <typename T, typename TW, bool HAS_PREV, bool ADD_HID>
        static inline float rm_pac(const device T* att, const device T* prev, const device TW* taps, const device T* hid, device float* resOut, device T* convNext, int row, int L, int H, int h, float div) {
        #pragma clang fp contract(off)
        const size_t off=size_t(row)*H+h; const T xv=att[off];
        const T w0=row>=3?att[size_t(row-3)*H+h]:(HAS_PREV?prev[size_t(row)*H+h]:T(0));
        const T w1=row>=2?att[size_t(row-2)*H+h]:(HAS_PREV?prev[size_t(row+1)*H+h]:T(0));
        const T w2=row>=1?att[size_t(row-1)*H+h]:(HAS_PREV?prev[size_t(row+2)*H+h]:T(0));
        const device TW* tp=taps+size_t(h)*4; const float cur=float(xv);
        float acc=float(w0)*float(tp[0]); acc=acc+(float(w1)*float(tp[1])); acc=acc+(float(w2)*float(tp[2])); acc=acc+(cur*float(tp[3]));
        float val=float(static_cast<T>((acc+cur)/div));
        if constexpr (ADD_HID) val=float(hid[off])+val;
        resOut[off]=val;
        if (row==L-1) { convNext[h]=w1; convNext[size_t(H)+h]=w2; convNext[size_t(2)*H+h]=xv; }
        return val;
        }
        """#
    /// `PF_RES16`: `resOut` keeps the BF16 conv value `cvT`; the uint4 MoE combine rebuilds the FP32
    /// residual `float(hid) + float(cvT)` from it. `val` is unchanged.
    private static let postAttnConvHeader16 = #"""
        template <typename T, typename TW, bool HAS_PREV, bool ADD_HID>
        static inline float rm_pac(const device T* att, const device T* prev, const device TW* taps, const device T* hid, device T* resOut, device T* convNext, int row, int L, int H, int h, float div) {
        #pragma clang fp contract(off)
        const size_t off=size_t(row)*H+h; const T xv=att[off];
        const T w0=(row>=3 || HAS_PREV) ? (row>=3 ? att+size_t(row-3)*H : prev+size_t(row)*H)[h] : T(0);
        const T w1=(row>=2 || HAS_PREV) ? (row>=2 ? att+size_t(row-2)*H : prev+size_t(row+1)*H)[h] : T(0);
        const T w2=(row>=1 || HAS_PREV) ? (row>=1 ? att+size_t(row-1)*H : prev+size_t(row+2)*H)[h] : T(0);
        const device TW* tp=taps+size_t(h)*4; const float cur=float(xv);
        float acc=float(w0)*float(tp[0]); acc=acc+(float(w1)*float(tp[1])); acc=acc+(float(w2)*float(tp[2])); acc=acc+(cur*float(tp[3]));
        const T cvT=static_cast<T>((acc+cur)/div); float val=float(cvT);
        if constexpr (ADD_HID) val=float(hid[off])+val;
        resOut[off]=cvT;
        if (row==L-1) { convNext[h]=w1; convNext[size_t(H)+h]=w2; convNext[size_t(2)*H+h]=xv; }
        return val;
        }
        """#
    private static let convLastExpr =
        "rm_pac<AT,TW,HAS_PREV,ADD_HID>(att,prev,taps,hid,resOut,convNext,int(row),L,H,h,as_type<float>(DIV))"

    private static func fmaSnippet(_ states: Int, _ qPref: String = "") -> (String, String) {
        (
            (0 ..< states).map { "wq\($0)=weights[\(qPref)\($0)]" }.joined(separator: ","),
            (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(separator: "")
        )
    }

    fileprivate static func gate1Metal(
        hDecl: String, qIdx: String, ms0: String, ms1: String, mPreloaded: Bool,
        giDst: String, sb: String, stat: String
    ) -> String {
        let mLoad =
            mPreloaded
            ? "mv=fma(mw0,\(ms0)[j],mv); mv=fma(mw1,\(ms1)[j],mv);"
            : "if (i<H) { const float a=float(\(ms0)[base+i])*i0, b=float(\(ms1)[base+i])*i1; mv=fma(mw0,a,mv); mv=fma(mw1,b,mv); }"
        let fold =
            parRmsFoldEnabled
            ? """
            if (lane==0) { \(stat)[\(sb)+simd*2]=sh; \(stat)[\(sb)+simd*2+1]=sm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float _giv=0.0f;
            if (lane<2u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=\(stat)[\(sb)+g*2+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
            const float ih=simd_shuffle(_giv,ushort(0)), im=simd_shuffle(_giv,ushort(1));
            """
            : """
            if (lane==0) { \(stat)[\(sb)+simd]=sh; \(stat)[\(sb)+SIMDS+simd]=sm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=\(stat)[\(sb)+g]; tm+=\(stat)[\(sb)+SIMDS+g]; }
            const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
            """
        return """
            const float mw0=mw[(row*4+\(qIdx))*2], mw1=mw[(row*4+\(qIdx))*2+1];
            float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
            for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            \(hDecl)
            float mv=0.0f; \(mLoad)
            xh[j]=hv; xm[j]=mv; sh=fma(hv,hv,sh); sm=fma(mv,mv,sm);
            }
            sh=simd_sum(sh); sm=simd_sum(sm);
            \(fold)
            device bfloat* op=\(giDst)+ob;
            for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=bfloat(xh[j]*ih); op[H+i]=bfloat(xm[j]*im); } }
            """
    }

    fileprivate static func gate3SharedMetal(
        hDecl: String, ms0: String, ms1: String, stat: String
    ) -> String {
        let fold =
            parRmsFoldEnabled
            ? """
            if (lane==0) { \(stat)[simd*4]=sh; \(stat)[simd*4+1]=sm0; \(stat)[simd*4+2]=sm1; \(stat)[simd*4+3]=sm2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float _giv=0.0f;
            if (lane<4u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=\(stat)[g*4+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
            const float ih=simd_shuffle(_giv,ushort(0)), im0=simd_shuffle(_giv,ushort(1)), im1=simd_shuffle(_giv,ushort(2)), im2=simd_shuffle(_giv,ushort(3));
            """
            : """
            if (lane==0) { \(stat)[simd]=sh; \(stat)[SIMDS+simd]=sm0; \(stat)[2*SIMDS+simd]=sm1; \(stat)[3*SIMDS+simd]=sm2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
            for (int g=0; g<SIMDS; ++g) { th+=\(stat)[g]; tm0+=\(stat)[SIMDS+g]; tm1+=\(stat)[2*SIMDS+g]; tm2+=\(stat)[3*SIMDS+g]; }
            const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
            """
        return """
            const float w00=mw[row*8], w01=mw[row*8+1], w10=mw[row*8+2], w11=mw[row*8+3], w20=mw[row*8+4], w21=mw[row*8+5];
            float xh[PER]; float sh=0.0f, sm0=0.0f, sm1=0.0f, sm2=0.0f;
            for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            \(hDecl)
            const float a=\(ms0)[j], b=\(ms1)[j]; xh[j]=hv; sh=fma(hv,hv,sh);
            float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
            float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
            float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
            }
            sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
            \(fold)
            device bfloat *p0=o0+ob, *p1=o1+ob, *p2=o2+ob;
            for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            if (i<H) {
            const bfloat rh=bfloat(xh[j]*ih); const float a=\(ms0)[j], b=\(ms1)[j];
            float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
            float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
            float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
            p0[i]=rh; p0[H+i]=bfloat(m0*im0); p1[i]=rh; p1[H+i]=bfloat(m1*im1); p2[i]=rh; p2[H+i]=bfloat(m2*im2);
            }
            }
            """
    }

    private static func makePostAttnMlpNorm(states: Int, res16: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpnorm_s\(states)\(res16 ? "_r16" : "")",
            inputNames: (0 ..< (states - 1)).map { "s\($0)" } + [
                "att", "prev", "taps", "hid", "queries", "nw",
            ],
            outputNames: ["resOut", "convNext", "mlpOut"],
            source: postAttnMlpNormSource(states: states, res16: res16),
            header: ThreadgroupScratch.metalSource
                + (res16 ? postAttnConvHeader16 : postAttnConvHeader),
            ensureRowContiguous: true)
    }

    /// With `res16` the softmax weights stay in registers, so only the other arrays are cleared.
    static func postAttnMlpNormSource(states: Int, res16: Bool) -> String {
        let (wLoads, fmas) = fmaSnippet(states)
        return """
            constexpr int NQ=1, NG=H/128; const int L=int(threadgroups_per_grid.y);
            \(singlePassAndSoftmax(states: states, lastStateExpr: convLastExpr, localWeights: res16))
            alignas(16) threadgroup float tmp[H]; alignas(16) threadgroup float sh[32]; const float \(wLoads);
            for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device Y* op=mlpOut+base;
            \(rmsNormTail)
            threadgroup_clear(tid, T, partial, stat\(res16 ? "" : ", weights"), tmp, sh);
            """
    }

    private static func makePostAttnMlpGate(states: Int, res16: Bool) -> MLXFast.MLXFastKernel {
        let inBase = (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid"]
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpgate_s\(states)\(res16 ? "_r16" : "")",
            inputNames: inBase + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["resOut", "convNext", "mlpInOut", "giOut"],
            source: postAttnMlpGateSource(states: states, res16: res16),
            header: ThreadgroupScratch.metalSource
                + (res16 ? postAttnConvHeader16 : postAttnConvHeader),
            ensureRowContiguous: true)
    }

    static func postAttnMlpGateSource(states: Int, res16: Bool) -> String {
        let (wLoads, fmas) = fmaSnippet(states)
        let hDecl =
            "float hv=0.0f; if (i<H) { float acc=0.0f; \(fmas) hv=acc; mlpInOut[base+i]=hv; }"
        let tail =
            "alignas(16) threadgroup float gstat[2*SIMDS]; const float i0=inv0[row], i1=inv1[row]; const size_t ob=size_t(row)*2*H;\nconst float \(wLoads);\n"
            + gate1Metal(
                hDecl: hDecl, qIdx: "3", ms0: "ms0", ms1: "ms1", mPreloaded: false, giDst: "giOut",
                sb: "0", stat: "gstat")
        return "constexpr int NQ=1; const int L=int(threadgroups_per_grid.y);\n"
            + singlePassAndSoftmax(
                states: states, lastStateExpr: convLastExpr, localWeights: res16) + "\n" + tail
            + "\nthreadgroup_clear(tid, T, partial, stat\(res16 ? "" : ", weights"), gstat);\n"
    }

    private static func pacSetup(
        _ conv: Inkling2ShortConvolution, _ attended: MLXArray, _ hidden: MLXArray,
        _ mlpBlocks: [MLXArray], _ queries: MLXArray, _ slot: Int, _ state: Inkling2StepState
    ) -> (l: Int, h: Int, states: Int, prev: MLXArray, hasPrev: Bool, baseInputs: [MLXArray])? {
        guard active, Inkling2StageFusion.active, conv.kernel == 4, attended.ndim == 3,
            attended.dim(0) == 1,
            attended.shape == hidden.shape, attended.dtype == hidden.dtype,
            Inkling2StageFusion.floatTypes.contains(attended.dtype),
            Inkling2StageFusion.floatTypes.contains(conv.weight.dtype), queries.dtype == .float32
        else { return nil }
        let l = attended.dim(1)
        let h = attended.dim(2)
        let states = mlpBlocks.count + 1
        guard l >= 16, h > 1024, h <= 4096, h % 128 == 0, (1 ... 5).contains(states),
            conv.weight.size == h * 4, queries.size == h,
            mlpBlocks.allSatisfy({
                $0.shape == attended.shape && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        let stored = state.convState(slot: slot, .postAttention)
        if let stored {
            guard stored.shape == [1, 3, h], stored.dtype == attended.dtype else { return nil }
        }
        let prev = stored ?? Inkling2StageFusion.constants.dummy(attended.dtype)
        let baseInputs =
            mlpBlocks.map { $0.reshaped(l, h) } + [
                attended.reshaped(l, h), prev.reshaped(-1), conv.weight.reshaped(h, 4),
                hidden.reshaped(l, h), queries.reshaped(1, h),
            ]
        return (l, h, states, prev, stored != nil, baseInputs)
    }

    /// With `res16`, `resOut` is the BF16 conv value; other consumers get the FP32 residual lazily
    /// with `rm_pac`'s add, and the uint4 MoE combine rebuilds it from `parts`.
    private static func pacResidual(_ resOut: MLXArray, hidden: MLXArray, addHid: Bool, res16: Bool)
        -> (residual: MLXArray, parts: (conv: MLXArray, hidden: MLXArray?)?)
    {
        guard res16 else { return (resOut, nil) }
        let conv = resOut.asType(.float32)
        return (addHid ? hidden.asType(.float32) + conv : conv, (resOut, addHid ? hidden : nil))
    }

    static func postAttnConvMixNorm1(
        _ conv: Inkling2ShortConvolution, attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, mlpBlocks: [MLXArray], queries: MLXArray,
        norm: Inkling2RMSNorm, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (residual: MLXArray, mlpNormed: MLXArray, parts: (conv: MLXArray, hidden: MLXArray?)?)? {
        guard mixNormFuseEnabled, Inkling2StageFusion.rmsNormCastFuseEnabled,
            Inkling2StageFusion.floatTypes.contains(norm.weight.dtype),
            Inkling2StageFusion.floatTypes.contains(dtype),
            let s = pacSetup(conv, attended, hidden, mlpBlocks, queries, slot, state),
            norm.weight.shape == [s.h]
        else { return nil }
        let addHid = !isBlockBoundary
        let divB = Inkling2StageFusion.bits(sqrt(Float(5)))
        let (epsB, invB) = (
            Inkling2StageFusion.bits(norm.eps), Inkling2StageFusion.bits(Float(1.0 / Double(s.h)))
        )
        let twCode = conv.weight.dtype == .float32 ? 8 : (conv.weight.dtype == .float16 ? 4 : 0)
        let res16 = Inkling2PrefillOpt.pfRes16 && attended.dtype == .bfloat16
        let key = LaunchKey(
            kind: 40 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0) + twCode + (res16 ? 100 : 0),
            states: s.states, rows: s.l, hidden: s.h, count: 1, outType: dtype,
            weightType: norm.weight.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.kernel((res16 ? 2500 : 2100) + s.states) {
                makePostAttnMlpNorm(states: s.states, res16: res16)
            }.prepare(
                template: [
                    ("H", s.h), ("AT", attended.dtype), ("TW", conv.weight.dtype),
                    ("W", norm.weight.dtype), ("Y", dtype), ("HAS_PREV", s.hasPrev),
                    ("ADD_HID", addHid), ("DIV", divB), ("INV_C", invB), ("NORM_EPS", epsB),
                ],
                grid: (threads, s.l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h]],
                outputDTypes: [res16 ? attended.dtype : .float32, attended.dtype, dtype])
        }
        let out = launch(s.baseInputs + [norm.weight])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        let r = pacResidual(
            out[0].reshaped(1, s.l, s.h), hidden: hidden, addHid: addHid, res16: res16)
        return (r.residual, out[2].reshaped(1, s.l, s.h), r.parts)
    }

    static func postAttnConvMixGate1Factored(
        _ conv: Inkling2ShortConvolution, attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, mlpBlocks: [MLXArray], queries: MLXArray,
        messages f: Inkling2FactoredMessages, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (
        residual: MLXArray, mlpIn: MLXArray, gi: MLXArray,
        parts: (conv: MLXArray, hidden: MLXArray?)?
    )? {
        guard Inkling2GateInput.enabled, dtype == .bfloat16, attended.dtype == .bfloat16,
            let s = pacSetup(conv, attended, hidden, mlpBlocks, queries, slot, state),
            s.h == 2304, s.l == f.s0.dim(0)
        else { return nil }
        let addHid = !isBlockBoundary
        let divB = Inkling2StageFusion.bits(sqrt(Float(5)))
        let res16 = Inkling2PrefillOpt.pfRes16
        let key = LaunchKey(
            kind: 80 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0) + (res16 ? 100 : 0), states: s.states,
            rows: s.l, hidden: s.h, count: 1, outType: .bfloat16, weightType: conv.weight.dtype,
            epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel((res16 ? 2600 : 2200) + s.states) {
                makePostAttnMlpGate(states: s.states, res16: res16)
            }.prepare(
                template: [
                    ("H", s.h), ("AT", DType.bfloat16), ("TW", conv.weight.dtype),
                    ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("DIV", divB),
                ],
                grid: (threads, s.l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h], [s.l, 2 * s.h]],
                outputDTypes: [res16 ? .bfloat16 : .float32, .bfloat16, .float32, .bfloat16])
        }
        let out = launch(s.baseInputs + [f.s0, f.s1, f.inv0, f.inv1, f.weights])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        let r = pacResidual(
            out[0].reshaped(1, s.l, s.h), hidden: hidden, addHid: addHid, res16: res16)
        return (r.residual, out[2].reshaped(1, s.l, s.h), out[3].reshaped(1, s.l, 2 * s.h), r.parts)
    }

    private static func makeAttnMixGate3(states: Int) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        return MLXFast.metalKernel(
            name: "inkling2_pf_attnmix_gate3_s\(states)",
            inputNames: sNames + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["hOut", "o0", "o1", "o2"],
            source: attnMixGate3Source(states: states),
            header: ThreadgroupScratch.metalSource,
            ensureRowContiguous: true)
    }

    static func attnMixGate3Source(states: Int) -> String {
        let (wLoadsS, fmasS) = fmaSnippet(states)
        let (wLoadsQ, fmasQ) = fmaSnippet(states, "q*S+")
        let hDeclS = "float hv=0.0f; if (i<H) { float acc=0.0f; \(fmasS) hv=acc; hOut[base+i]=hv; }"
        let hDeclQ =
            "float hv=0.0f; if (i<H) { float acc=0.0f; \(fmasQ) hv=acc; hOut[(size_t(row)*3+q)*H+i]=hv; }"
        return """
            constexpr int NQ=SHARED_H?1:3; const int L=int(threadgroups_per_grid.y);
            \(singlePassAndSoftmax(states: states))
            alignas(16) threadgroup float gstat[4*SIMDS];
            const float i0=inv0[row], i1=inv1[row];
            const size_t ob=size_t(row)*2*H;
            float mv0[PER], mv1[PER];
            for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; mv0[j]=i<H?(float(ms0[base+i])*i0):0.0f; mv1[j]=i<H?(float(ms1[base+i])*i1):0.0f; }
            if constexpr (SHARED_H) {
            const float \(wLoadsS);
            \(gate3SharedMetal(hDecl: hDeclS, ms0: "mv0", ms1: "mv1", stat: "gstat"))
            } else {
            device bfloat* outs[3]={o0,o1,o2};
            for (int q=0; q<3; ++q) {
            const int sb=(q&1)*2*SIMDS;
            const float \(wLoadsQ);
            \(gate1Metal(hDecl: hDeclQ, qIdx: "q", ms0: "mv0", ms1: "mv1", mPreloaded: true, giDst: "outs[q]", sb: "sb", stat: "gstat"))
            }
            }
            threadgroup_clear(tid, T, partial, stat, weights, gstat);
            """
    }

    /// 0-ULP fused `attentionInput` residual mix + `Inkling2GateInput.normalized3Factored` (saves 1 launch + FP32 h DRAM read).
    static func attnMixGate3Factored(
        queries: MLXArray, states: [MLXArray], sharedH: Bool,
        messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (h: MLXArray, gi0: MLXArray, gi1: MLXArray, gi2: MLXArray)? {
        guard active, Inkling2StageFusion.active, Inkling2GateInput.enabled, dtype == .bfloat16,
            queries.dtype == .float32,
            (1 ... 5).contains(states.count)
        else { return nil }
        let l = f.s0.dim(0)
        let h = f.s0.dim(1)
        let nq = sharedH ? 1 : 3
        guard h == 2304, l > 0, queries.size == nq * h,
            states.allSatisfy({
                $0.ndim == 3 && $0.dim(0) == 1 && $0.dim(1) == l && $0.dim(2) == h
                    && $0.dtype == states[0].dtype
                    && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        let inputs =
            states.map { $0.reshaped(l, h) }
            + [queries.reshaped(nq, h), f.s0, f.s1, f.inv0, f.inv1, f.weights]
        let hShape = sharedH ? [l, h] : [l, 3, h]
        let key = LaunchKey(
            kind: 90 + (sharedH ? 1 : 0), states: states.count, rows: l, hidden: h, count: nq,
            outType: .bfloat16, weightType: states[0].dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2300 + states.count) { makeAttnMixGate3(states: states.count) }.prepare(
                template: [("H", h), ("SHARED_H", sharedH)],
                grid: (threads, l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [hShape, [l, 2 * h], [l, 2 * h], [l, 2 * h]],
                outputDTypes: [.float32, .bfloat16, .bfloat16, .bfloat16])
        }
        let out = launch(inputs)
        let hRes = sharedH ? out[0].reshaped(1, l, h) : out[0].reshaped(1, l, 3, h)
        return (
            hRes, out[1].reshaped(1, l, 2 * h), out[2].reshaped(1, l, 2 * h),
            out[3].reshaped(1, l, 2 * h)
        )
    }

    private static func makeAttnMixGate3Shared(states: Int) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        return MLXFast.metalKernel(
            name: "inkling2_pf_attnmix_gate3_shared_s\(states)",
            inputNames: sNames + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["hOut", "rhOut", "m0Out", "m1Out", "m2Out"],
            source: attnMixGate3SharedSource(states: states),
            header: ThreadgroupScratch.metalSource,
            ensureRowContiguous: true)
    }

    /// The mix's arrays live in the inner block, so they are cleared before it closes.
    static func attnMixGate3SharedSource(states: Int) -> String {
        let (wLoadsS, fmasS) = fmaSnippet(states)
        let fold =
            parRmsFoldEnabled
            ? """
            if (lane==0) { gstat[simd*4]=sh; gstat[simd*4+1]=sm0; gstat[simd*4+2]=sm1; gstat[simd*4+3]=sm2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float _giv=0.0f;
            if (lane<4u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=gstat[g*4+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
            const float ih=simd_shuffle(_giv,ushort(0)), im0=simd_shuffle(_giv,ushort(1)), im1=simd_shuffle(_giv,ushort(2)), im2=simd_shuffle(_giv,ushort(3));
            """
            : """
            if (lane==0) { gstat[simd]=sh; gstat[SIMDS+simd]=sm0; gstat[2*SIMDS+simd]=sm1; gstat[3*SIMDS+simd]=sm2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
            for (int g=0; g<SIMDS; ++g) { th+=gstat[g]; tm0+=gstat[SIMDS+g]; tm1+=gstat[2*SIMDS+g]; tm2+=gstat[3*SIMDS+g]; }
            const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
            """
        return """
            constexpr int NQ=1; const int L=int(threadgroups_per_grid.y); (void)L;
            const uint row_g=threadgroup_position_in_grid.y, tid_g=thread_position_in_threadgroup.x;
            const uint lane_g=thread_index_in_simdgroup, simd_g=simdgroup_index_in_threadgroup;
            const size_t base_g=size_t(row_g)*H;
            constexpr int T_G=\(threads), PER_G=(H+T_G-1)/T_G, SIMDS_G=T_G/32;
            float xh[PER_G]; float sh=0.0f;
            {
            \(singlePassAndSoftmax(states: states))
            const float \(wLoadsS);
            for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            float hv=0.0f; if (i<H) { float acc=0.0f; \(fmasS) hv=acc; hOut[base+i]=hv; }
            xh[j]=hv; sh=fma(hv,hv,sh);
            }
            threadgroup_clear(tid, T, partial, stat, weights);
            }
            alignas(16) threadgroup float gstat[4*SIMDS_G];
            const uint lane=lane_g, simd=simd_g; constexpr int SIMDS=SIMDS_G;
            const float i0=inv0[row_g], i1=inv1[row_g];
            const float w00=mw[row_g*8], w01=mw[row_g*8+1], w10=mw[row_g*8+2], w11=mw[row_g*8+3], w20=mw[row_g*8+4], w21=mw[row_g*8+5];
            float mv0[PER_G], mv1[PER_G]; float sm0=0.0f, sm1=0.0f, sm2=0.0f;
            for (int j=0; j<PER_G; ++j) {
            const int i=int(tid_g)+j*T_G;
            const float a=i<H?(float(ms0[base_g+i])*i0):0.0f, b=i<H?(float(ms1[base_g+i])*i1):0.0f;
            mv0[j]=a; mv1[j]=b;
            float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
            float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
            float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
            }
            sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
            \(fold)
            device bfloat *prh=rhOut+base_g, *pm0=m0Out+base_g, *pm1=m1Out+base_g, *pm2=m2Out+base_g;
            for (int j=0; j<PER_G; ++j) {
            const int i=int(tid_g)+j*T_G;
            if (i<H) {
            prh[i]=bfloat(xh[j]*ih);
            const float a=mv0[j], b=mv1[j];
            float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
            float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
            float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
            pm0[i]=bfloat(m0*im0); pm1[i]=bfloat(m1*im1); pm2[i]=bfloat(m2*im2);
            }
            }
            threadgroup_clear(tid_g, uint(T_G), gstat);
            """
    }

    /// 0-ULP shared-H sliding attention mix + gate input emitting one `rh` plane + 3 `m` planes
    /// (avoids writing duplicate `rh` 3x across 20 sliding visits -> -94.4 MB BF16 stores).
    static func attnMixGate3SharedFactored(
        queries: MLXArray, states: [MLXArray],
        messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (h: MLXArray, rh: MLXArray, m0: MLXArray, m1: MLXArray, m2: MLXArray)? {
        guard active, Inkling2StageFusion.active, Inkling2GateInput.enabled, dtype == .bfloat16,
            queries.dtype == .float32,
            (1 ... 5).contains(states.count)
        else { return nil }
        let l = f.s0.dim(0)
        let h = f.s0.dim(1)
        guard h == 2304, l >= 32, queries.size == h,
            states.allSatisfy({
                $0.ndim == 3 && $0.dim(0) == 1 && $0.dim(1) == l && $0.dim(2) == h
                    && $0.dtype == states[0].dtype
                    && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        let inputs =
            states.map { $0.reshaped(l, h) }
            + [queries.reshaped(1, h), f.s0, f.s1, f.inv0, f.inv1, f.weights]
        let key = LaunchKey(
            kind: 92, states: states.count, rows: l, hidden: h, count: 1, outType: .bfloat16,
            weightType: states[0].dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2400 + states.count) { makeAttnMixGate3Shared(states: states.count) }
                .prepare(
                    template: [("H", h)],
                    grid: (threads, l, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[l, h], [l, h], [l, h], [l, h], [l, h]],
                    outputDTypes: [.float32, .bfloat16, .bfloat16, .bfloat16, .bfloat16])
        }
        let out = launch(inputs)
        return (
            out[0].reshaped(1, l, h), out[1].reshaped(1, l, h),
            out[2].reshaped(1, l, h), out[3].reshaped(1, l, h), out[4].reshaped(1, l, h)
        )
    }
}

/// A message gate's input for prefill: `[rms(h), rms(m)]` concatenated and
/// cast to the down projection's dtype, one threadgroup per token reading `h`
/// and `m` once (the plain graph runs two normalizations, a concatenation and
/// a cast through FP32 intermediates). Fixed-order reductions inside the
/// token's threadgroup: a token never depends on chunking or row company.
/// Decode and verify steps keep the plain graph.
enum Inkling2GateInput {
    /// `DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL", default: true)

    private struct LaunchKey: Hashable {
        let kind: Int
        let rows: Int
        let hidden: Int
        let dtype: DType
    }

    private final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let capacity = 1024

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = cache[key] { return l }
                if cache.count >= Self.capacity { cache.removeAll() }
                let l = make()
                cache[key] = l
                return l
            }
        }
    }
    private static let launches = Launches()

    /// Zero-copy strided gate input (`ensureRowContiguous: false`, 0-ULP exact).
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_gate_input", inputNames: ["h", "m"], outputNames: ["out"],
        source: source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false
    )

    static var source: String {
        return #"""
            constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
            alignas(16) threadgroup float stat[2*SIMDS];
            const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
            const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
            const int64_t hb=int64_t(row)*h_strides[0], hs1=h_strides[1], mb=int64_t(row)*m_strides[0], ms1=m_strides[1];
            float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
            for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            xh[j]=i<H?float(h[hb+int64_t(i)*hs1]):0.0f; xm[j]=i<H?float(m[mb+int64_t(i)*ms1]):0.0f;
            sh=fma(xh[j],xh[j],sh); sm=fma(xm[j],xm[j],sm);
            }
            sh=simd_sum(sh); sm=simd_sum(sm);
            if (lane==0) { stat[simd]=sh; stat[SIMDS+simd]=sm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[g]; tm+=stat[SIMDS+g]; }
            const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
            const size_t outBase=size_t(row)*2*H;
            for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { out[outBase+i]=static_cast<OutT>(xh[j]*ih); out[outBase+H+i]=static_cast<OutT>(xm[j]*im); } }
            threadgroup_clear(tid, T, stat);
            """#
    }

    /// Fused 3-gate attention input (`q, k, v`, zero strided copies, 0-ULP exact).
    private static let kernel3 = MLXFast.metalKernel(
        name: "inkling2_gate_input3",
        inputNames: ["h", "msgs"], outputNames: ["o0", "o1", "o2"],
        source: threeGateSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false
    )

    static let threeGateSource = #"""
        constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
        alignas(16) threadgroup float stat[4*SIMDS];
        const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t outBase=size_t(row)*2*H;
        device OutT* outs[3]={o0,o1,o2};
        const int64_t ms0=msgs_strides[0], ms1=msgs_strides[1];
        if constexpr (SHARED_H) {
        const int64_t hb=int64_t(row)*h_strides[0];
        float xh[PER]; float sh=0.0f;
        for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; xh[j]=i<H?float(h[hb+i]):0.0f; sh=fma(xh[j],xh[j],sh); }
        sh=simd_sum(sh); if (lane==0) stat[simd]=sh; threadgroup_barrier(mem_flags::mem_threadgroup);
        float th=0.0f; for (int g=0; g<SIMDS; ++g) th+=stat[g];
        const float ih=rsqrt(th/float(H)+1e-6f);
        OutT rh[PER]; for (int j=0; j<PER; ++j) rh[j]=static_cast<OutT>(xh[j]*ih);
        for (int q=0; q<3; ++q) {
        const int64_t mb=int64_t(row)*ms0+int64_t(q)*ms1;
        float xm[PER]; float sm=0.0f;
        for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; xm[j]=i<H?float(msgs[mb+i]):0.0f; sm=fma(xm[j],xm[j],sm); }
        sm=simd_sum(sm); if (lane==0) stat[(q+1)*SIMDS+simd]=sm; threadgroup_barrier(mem_flags::mem_threadgroup);
        float tm=0.0f; for (int g=0; g<SIMDS; ++g) tm+=stat[(q+1)*SIMDS+g];
        const float im=rsqrt(tm/float(H)+1e-6f);
        device OutT* op=outs[q]+outBase;
        for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=rh[j]; op[H+i]=static_cast<OutT>(xm[j]*im); } }
        }
        } else {
        const int64_t hs0=h_strides[0], hs1=h_strides[1];
        for (int q=0; q<3; ++q) {
        const int64_t hb=int64_t(row)*hs0+int64_t(q)*hs1, mb=int64_t(row)*ms0+int64_t(q)*ms1;
        float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
        for (int j=0; j<PER; ++j) {
        const int i=int(tid)+j*T;
        xh[j]=i<H?float(h[hb+i]):0.0f; xm[j]=i<H?float(msgs[mb+i]):0.0f;
        sh=fma(xh[j],xh[j],sh); sm=fma(xm[j],xm[j],sm);
        }
        sh=simd_sum(sh); sm=simd_sum(sm);
        const int sb=(q&1)*2*SIMDS;
        if (lane==0) { stat[sb+simd]=sh; stat[sb+SIMDS+simd]=sm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[sb+g]; tm+=stat[sb+SIMDS+g]; }
        const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
        device OutT* op=outs[q]+outBase;
        for (int j=0; j<PER; ++j) {
        const int i=int(tid)+j*T;
        if (i<H) { op[i]=static_cast<OutT>(xh[j]*ih); op[H+i]=static_cast<OutT>(xm[j]*im); }
        }
        }
        }
        threadgroup_clear(tid, T, stat);
        """#

    static func supported(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> Bool {
        enabled && h.shape == m.shape && [DType.bfloat16, .float16].contains(dtype)
    }

    private static func view2D(_ a: MLXArray, rows: Int, cols: Int) -> MLXArray {
        if a.ndim == 2 { return a }
        if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
        return a.reshaped(rows, cols)
    }

    /// `h`, `m` `[..., H]`. Returns `[..., 2H]` in `dtype` (zero-copy on `[1, L, H]` slices).
    static func normalized(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> MLXArray {
        let hidden = h.dim(-1)
        var outer = h.shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let launch = launches.launch(LaunchKey(kind: 0, rows: rows, hidden: hidden, dtype: dtype)) {
            kernel.prepare(
                template: [("H", hidden), ("OutT", dtype)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 2 * hidden]], outputDTypes: [dtype])
        }
        return launch([view2D(h, rows: rows, cols: hidden), view2D(m, rows: rows, cols: hidden)])[0]
            .reshaped(outer + [2 * hidden])
    }

    /// Fused 3-gate attention input for `[1, L, H]` (`sharedH == true`) or `[1, L, 3, H]`
    /// (`sharedH == false`) and `messages` `[1, L, 4, H]`. Returns `(q, k, v)` `[1, L, 2H]`.
    static func normalized3(
        h: MLXArray, sharedH: Bool, messages: MLXArray, dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard enabled, [DType.bfloat16, .float16].contains(dtype),
            messages.ndim == 4, messages.dim(0) == 1, messages.dim(2) >= 3, messages.strides[3] == 1
        else { return nil }
        let l = messages.dim(1)
        let hidden = messages.dim(3)
        guard l > 0, hidden > 0 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == hidden, h.strides[2] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == l, h.dim(2) >= 3, h.dim(3) == hidden,
                h.strides[3] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        }
        let mView = messages.squeezed(axis: 0)
        let launch = launches.launch(
            LaunchKey(kind: sharedH ? 1 : 2, rows: l, hidden: hidden, dtype: dtype)
        ) {
            kernel3.prepare(
                template: [("H", hidden), ("OutT", dtype), ("SHARED_H", sharedH)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let o = launch([hView, mView])
        return (
            o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden),
            o[2].reshaped(1, l, 2 * hidden)
        )
    }

    private static let factoredProlog = """
        constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
        const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t base=size_t(row)*H, ob=size_t(row)*2*H;
        const float i0=inv0[row], i1=inv1[row];
        """

    private static let kernelFactored1 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact1",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["out"],
        source: factored1Source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true
    )

    static let factored1Source =
        factoredProlog + "alignas(16) threadgroup float stat[2*SIMDS];\n"
        + Inkling2ResidualMix.gate1Metal(
            hDecl: "const float hv=i<H?h[base+i]:0.0f;", qIdx: "QIDX",
            ms0: "s0", ms1: "s1", mPreloaded: false, giDst: "out", sb: "0", stat: "stat")
        + "\nthreadgroup_clear(tid, T, stat);\n"

    private static let kernelFactored3 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact3",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["o0", "o1", "o2"],
        source: factored3Source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true
    )

    static let factored3Source =
        factoredProlog + """
            alignas(16) threadgroup float stat[4*SIMDS];
            float v0[PER], v1[PER];
            for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; v0[j]=i<H?(float(s0[base+i])*i0):0.0f; v1[j]=i<H?(float(s1[base+i])*i1):0.0f; }
            if constexpr (SHARED_H) {
            \(Inkling2ResidualMix.gate3SharedMetal(hDecl: "const float hv=i<H?h[base+i]:0.0f;", ms0: "v0", ms1: "v1", stat: "stat"))
            } else {
            device bfloat* outs[3]={o0,o1,o2};
            for (int q=0; q<3; ++q) {
            const int sb=(q&1)*2*SIMDS;
            \(Inkling2ResidualMix.gate1Metal(hDecl: "const float hv=i<H?h[(size_t(row)*3+q)*H+i]:0.0f;", qIdx: "q", ms0: "v0", ms1: "v1", mPreloaded: true, giDst: "outs[q]", sb: "sb", stat: "stat"))
            }
            }
            threadgroup_clear(tid, T, stat);
            """

    static func normalizedFactored(
        h: MLXArray, messages f: Inkling2FactoredMessages, qIndex: Int, dtype: DType
    ) -> MLXArray? {
        guard enabled, dtype == .bfloat16, h.dtype == .float32, h.ndim == 3, h.dim(0) == 1,
            h.dim(2) == 2304, h.dim(1) == f.s0.dim(0)
        else { return nil }
        let l = h.dim(1)
        let hidden = 2304
        let launch = launches.launch(
            LaunchKey(kind: 10 + qIndex, rows: l, hidden: hidden, dtype: dtype)
        ) {
            kernelFactored1.prepare(
                template: [("H", hidden), ("QIDX", qIndex)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden]], outputDTypes: [.bfloat16])
        }
        return launch([h.squeezed(axis: 0), f.s0, f.s1, f.inv0, f.inv1, f.weights])[0].reshaped(
            1, l, 2 * hidden)
    }

    static func normalized3Factored(
        h: MLXArray, sharedH: Bool, messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard enabled, dtype == .bfloat16, h.dtype == .float32 else { return nil }
        let l = f.s0.dim(0)
        let hidden = f.s0.dim(1)
        guard hidden == 2304, l > 0 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == hidden else { return nil }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == 3, h.dim(3) == hidden
            else { return nil }
            hView = h.squeezed(axis: 0)
        }
        let launch = launches.launch(
            LaunchKey(kind: sharedH ? 21 : 22, rows: l, hidden: hidden, dtype: dtype)
        ) {
            kernelFactored3.prepare(
                template: [("H", hidden), ("SHARED_H", sharedH)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        let o = launch([hView, f.s0, f.s1, f.inv0, f.inv1, f.weights])
        return (
            o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden),
            o[2].reshaped(1, l, 2 * hidden)
        )
    }
}
