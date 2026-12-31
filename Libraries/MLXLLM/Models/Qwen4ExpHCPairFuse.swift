// Copyright © 2026 Eigen Labs / Darkbloom.
// Wave 18-CleanRocket: W=8 HC 240->120 launch collapse (fused norm+project & 8-SG upmix+mixed_sums,
// dense/interleaved factors, 0-ULP bit-exact, 80-mixer cold-DRAM raced, 0 B spill on applegpu_g17s).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpHCPairFuse {
    enum Mode: String { case off, auto, force }

    private static func parseMode(_ k: String) -> Mode {
        guard
            let r = Qwen4ExpEnvironment.snapshot[k]?.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(),
            !r.isEmpty
        else { return .off }
        if ["0", "false", "off", "no"].contains(r) { return .off }
        if r == "force" { return .force }
        if ["1", "true", "on", "yes", "auto", "race"].contains(r) { return .auto }
        return .off
    }

    static let normProjectPair8Mode = parseMode("DARKBLOOM_QWEN4_HC_NORM_PROJ_PAIR8")
    static let upmixSumsPair8Mode = parseMode("DARKBLOOM_QWEN4_HC_UPMIX_SUMS_PAIR8")
    static var normProjectPair8Enabled: Bool { normProjectPair8Mode != .off }
    static var upmixSumsPair8Enabled: Bool { upmixSumsPair8Mode != .off }
    static var anyEnabled: Bool { normProjectPair8Enabled || upmixSumsPair8Enabled }

    private static let lock = NSLock()
    private final class FacEntry: @unchecked Sendable {
        weak var w: MLXArray?
        let words: MLXArray
        init(_ w: MLXArray, _ words: MLXArray) {
            self.w = w
            self.words = words
        }
    }
    private struct NPPlan: Sendable {
        let launch: MLXFast.MLXFastKernel.Launch
        let fac: Bool
    }
    private struct UpPlan: Sendable {
        let withSums: MLXFast.MLXFastKernel.Launch?
        let noSums: MLXFast.MLXFastKernel.Launch?
    }

    nonisolated(unsafe) private static var npPlan: NPPlan?
    nonisolated(unsafe) private static var upPlan: UpPlan?
    nonisolated(unsafe) private static var hcFac = [ObjectIdentifier: FacEntry]()

    private static func facFor(_ w: MLXArray) -> MLXArray? {
        let e = lock.withLock { hcFac[ObjectIdentifier(w)] }
        return e?.w === w ? e?.words : nil
    }
    private static func packFac(_ s: MLXArray, _ b: MLXArray) -> MLXArray {
        contiguous(
            b.view(dtype: .uint16).asType(.uint32) * MLXArray(UInt32(65_536))
                + s.view(dtype: .uint16).asType(.uint32))
    }
    private static func rndBF(_ sh: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(sh, key: MLXRandom.key(seed)).asType(.bfloat16)
    }
    private static func bitEq(_ a: [MLXArray], _ b: [MLXArray]) -> Bool {
        guard !a.isEmpty, a.count == b.count else { return false }
        return
            (try? withError { err -> Bool in
                var c = [MLXArray]()
                for i in 0 ..< a.count {
                    guard a[i].shape == b[i].shape, a[i].dtype == b[i].dtype else { return false }
                    let wt: DType = a[i].dtype.size == 4 ? .uint32 : .uint16
                    c.append(arrayEqual(a[i].view(dtype: wt), b[i].view(dtype: wt)))
                }
                try err.check()
                try checkedEval(c)
                return c.allSatisfy { $0.item(Bool.self) }
            }) ?? false
    }
    private static func isQ8Affine(_ l: Linear?) -> QuantizedLinear? {
        guard let q = l as? QuantizedLinear, q.bits == 8, q.groupSize == 64, q.mode == .affine,
            q.biases != nil
        else { return nil }
        return q
    }

    // MARK: Part A.1 — Fused HC Norm + Down/Inject Projection (W=8, 54-56 GPR, 0 B spill, 16 KiB TGP)

    private static let hcNPHeader: String = {
        var s = qwen4HCActHeader
        s += "\n"
        s += """
            using namespace metal;
            #define QU _Pragma("clang loop unroll(full)")
            #define QD _Pragma("clang loop unroll(disable)")
            static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2,"a");
            template<typename T,int N,int R,bool F>
            inline void hc_lw(const device uint* w,const device T* sc,const device T* bs,const device uint* fc,
              uint r0,uint col,thread uchar4(&q)[R][N/4],thread float(&s)[R],thread float(&b)[R]){
              QU for(int r=0;r<R;++r){
                uint p=(r0+uint(r))*8192u+col;
                if(N==8){uint2 pw=uint2(*(const device packed_uint2*)(w+p/4u));q[r][0]=as_type<uchar4>(pw.x);q[r][1]=as_type<uchar4>(pw.y);}
                else q[r][0]=as_type<uchar4>(w[p/4u]);
                uint g=p/64u;
                if(F){uint fw=fc[g];s[r]=float(as_type<T>(ushort(fw&0xffffu)));b[r]=float(as_type<T>(ushort(fw>>16)));}
                else{s[r]=float(sc[g]);b[r]=float(bs[g]);}
              }
            }
            template<typename T,typename WT,int N,int R,int PB,bool H,bool F>
            inline void hc_sub8(const device T* hy,const device T* br,const device T* ij,
              const device T* hy2,const device T* br2,const device T* ij2,const device WT* wt,
              const device uint* w,const device T* sc,const device T* bs,const device uint* fc,
              device T* cb,device T* cb2,device T* ac,device T* ac2,threadgroup float* pt,
              uint r0,uint sg,uint lane,float rlo,bool bf){
              constexpr int BLK=8192/(32*N),PASS=BLK/PB,STEP=PB/8,OUTS=8*R,OWN=(OUTS+7)/8;
              static_assert(STEP>=1&&PASS*PB==BLK&&OUTS*PB<=128,"g");
              float acc[OWN]; QU for(int o=0;o<OWN;++o) acc[o]=0.0f;
              QD for(int p=0;p<PASS;++p){
                if(bf||p>0) threadgroup_barrier(mem_flags::mem_threadgroup);
                uchar4 qa[H?STEP:1][R][N/4]; float sa[H?STEP:1][R],ba[H?STEP:1][R];
                if(H){QU for(int u=0;u<STEP;++u) hc_lw<T,N,R,F>(w,sc,bs,fc,r0,((uint(p*PB)+sg*uint(STEP)+uint(u))*32u+lane)*uint(N),qa[u],sa[u],ba[u]);}
                QU for(int u=0;u<STEP;++u){
                  uint lb=sg*uint(STEP)+uint(u),col=((uint(p*PB)+lb)*32u+lane)*uint(N),st=col>>11,cs=col&2047u;
                  uchar4 q[R][N/4]; float s[R],b[R];
                  if(H){QU for(int r=0;r<R;++r){for(int j=0;j<N/4;++j)q[r][j]=qa[u][r][j];s[r]=sa[u][r];b[r]=ba[u][r];}}
                  else hc_lw<T,N,R,F>(w,sc,bs,fc,r0,col,q,s,b);
                  float wf[N]; QU for(int k=0;k<N;++k) wf[k]=1.0f+float(wt[col+uint(k)]);
                  QD for(int t=0;t<8;++t){
                    float rts=simd_broadcast(rlo,ushort(t*4+int(st)));
                    const device T* ht=(t>=4)?(hy2+uint(t-4)*8192u):(hy+uint(t)*8192u);
                    const device T* bt=(t>=4)?(br2+uint(t-4)*2048u):(br+uint(t)*2048u);
                    T gts=((t>=4)?(ij2+uint(t-4)*4u):(ij+uint(t)*4u))[st];
                    float4 xv[N/4]; float sum=0.0f;
                    QU for(int j=0;j<N/4;++j){
                      vec<T,4> h0=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(ht+col+uint(j*4))));
                      vec<T,4> b0=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(bt+cs+uint(j*4))));
                      QU for(int k=0;k<4;++k){T w0=b0[k]*gts;T h=h0[k]+w0;float scaled=float(h)*rts;float out=scaled*wf[j*4+k];float fv=float(T(out));xv[j][k]=fv;sum+=fv;}
                    }
                    QU for(int r=0;r<R;++r){
                      float dot=0.0f; QU for(int j=0;j<N/4;++j) for(int k=0;k<4;++k) dot+=xv[j][k]*q[r][j][k];
                      pt[(uint(t*R+r)*uint(PB)+lb)*32u+lane]=s[r]*dot+sum*b[r];
                    }
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                QU for(int o=0;o<OWN;++o){uint oi=uint(o*8)+sg;if(oi<uint(OUTS))QU for(int i=0;i<PB;++i)acc[o]+=pt[(oi*uint(PB)+uint(i))*32u+lane];}
              }
              QU for(int o=0;o<OWN;++o){
                uint oi=uint(o*8)+sg;
                if(oi<uint(OUTS)){
                  float red=simd_sum(acc[o]);
                  if(lane==0u){
                    uint tok=oi/uint(R),row=r0+oi%uint(R),tk=tok&3u; T v=T(red);
                    (tok>=4u?cb2:cb)[tk*260u+(N==8?0u:256u)+row]=v;
                    if(N==8)(tok>=4u?ac2:ac)[tk*256u+row]=hca_activate(v);
                  }
                }
              }
            }
            """
        s += "\n"
        return s
    }()

    private static func makeHCNPKernel(fac: Bool) -> MLXFast.MLXFastKernel {
        var ins = [
            "hyper", "branch", "inject", "weight", "eps", "inv", "hyper2", "branch2", "inject2",
        ]
        ins +=
            fac
            ? ["down_w", "down_f", "inject_w", "inject_f"]
            : ["down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"]
        let outs = [
            "hidden", "normed", "combined", "act", "hidden2", "normed2", "combined2", "act2",
        ]
        let ds = fac ? "(const device T*)0" : "down_s"
        let db = fac ? "(const device T*)0" : "down_b"
        let df = fac ? "down_f" : "(const device uint*)0"
        let js = fac ? "(const device T*)0" : "inject_s"
        let jb = fac ? "(const device T*)0" : "inject_b"
        let jf = fac ? "inject_f" : "(const device uint*)0"
        let fc = fac ? "true" : "false"
        let src = """
            static_assert(DOWN_TGS==32||DOWN_TGS==64,"p");
            constexpr uint CPT=64u/uint(DOWN_TGS),SGS=uint(DOWN_TGS)/4u;
            uint tg=threadgroup_position_in_grid.y,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
            float eps_v=eps[0],inv_v=inv[0]; alignas(16) threadgroup float pt[16*8*32];
            bool is_d=tg<uint(DOWN_TGS); uint my_s=is_d?(tg/SGS):4u,my_g0=is_d?((tg%SGS)*CPT):0u;
            QD for(uint ts=sg;ts<32u;ts+=8u){
              uint tok=ts>>2,st=ts&3u; bool hi=tok>=4u; uint tk=hi?(tok-4u):tok;
              const device T* hp=(hi?hyper2:hyper)+tk*8192u,*bp=(hi?branch2:branch)+tk*2048u,*ip=(hi?inject2:inject)+tk*4u;
              device T* hd=(hi?hidden2:hidden)+tk*8192u,*nr=(hi?normed2:normed)+tk*8192u;
              T g=ip[st]; bool sv=is_d&&(st==my_s); T hs[CPT][4]; float mp=0.0f;
              QD for(uint g16=0u;g16<16u;++g16){
                uint bo=(g16*32u+lane)*4u,ho=st*2048u+bo;
                vec<T,4> bv=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(bp+bo)));
                vec<T,4> hyv=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(hp+ho)));
                vec<T,4> hv; float tot=0.0f;
                QU for(int i=0;i<4;++i){T w0=bv[i]*g;T h=hyv[i]+w0;hv[i]=h;float y=float(h);float sq=y*y;tot=sq+tot;}
                if(sv&&g16>=my_g0&&g16<my_g0+CPT){*(device packed_ushort4*)(hd+ho)=as_type<ushort4>(hv);uint ci=g16-my_g0;QU for(int i=0;i<4;++i)hs[ci][i]=hv[i];}
                float ps=simd_sum(tot); if(lane==g16)mp=ps;
              }
              float mean=simd_sum(mp)*inv_v; float shifted=mean+eps_v; float r=metal::precise::rsqrt(shifted); if(lane==0u)pt[ts]=r;
              if(sv){QU for(uint ci=0u;ci<CPT;++ci){uint ho=st*2048u+((my_g0+ci)*32u+lane)*4u;vec<T,4> nv;QU for(int i=0;i<4;++i){float scaled=float(hs[ci][i])*r;float factor=1.0f+float(weight[ho+uint(i)]);nv[i]=T(scaled*factor);}*(device packed_ushort4*)(nr+ho)=as_type<ushort4>(nv);}}
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r0=pt[lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(is_d){
              constexpr int RPT=256/DOWN_TGS,SPN=RPT/2;
              QD for(int sp=0;sp<SPN;++sp) hc_sub8<T,WT,8,2,8,HOIST,\(fc)>(hyper,branch,inject,hyper2,branch2,inject2,weight,down_w,\(ds),\(db),\(df),combined,combined2,act,act2,pt,tg*uint(RPT)+uint(sp*2),sg,lane,r0,sp>0);
            }else{
              hc_sub8<T,WT,4,1,16,HOIST,\(fc)>(hyper,branch,inject,hyper2,branch2,inject2,weight,inject_w,\(js),\(jb),\(jf),combined,combined2,act,act2,pt,tg-uint(DOWN_TGS),sg,lane,r0,false);
            }
            \(KernelScratch.clear("pt"))
            """
        return MLXFast.metalKernel(
            name: fac ? "qwen4_hc_np_pair8_f" : "qwen4_hc_np_pair8",
            inputNames: ins, outputNames: outs, source: src, header: hcNPHeader,
            ensureRowContiguous: true)
    }

    private static let hcNPSplit = makeHCNPKernel(fac: false)
    private static let hcNPSplitFac = makeHCNPKernel(fac: true)

    // MARK: Part A.2 — HC Upmix 8-SG/TG + Fused mixed_sums (83 GPR, 0 B spill, 64 B TGP)

    private static let hcUpHeader: String = {
        var s = upmixHeader
        s += "\n"
        if Qwen4ExpLaneSums.on("quad") {
            s += Qwen4ExpLaneSums.header
            s += "\n"
        }
        return s
    }()

    private static func makeHCUpKernel(sums: Bool) -> MLXFast.MLXFastKernel {
        let ins = [
            "combined", "w", "scales", "biases", "normed", "act", "combined2", "normed2", "act2",
        ]
        var outs = ["mixed", "injection", "mixed2", "injection2"]
        if sums { outs.append("mixed_sums") }
        let red =
            Qwen4ExpLaneSums.on("quad")
            ? "const T up=T(qwen4_lane_sum<16>(v,lane));"
            : "T up=T(0);_Pragma(\"clang loop unroll(full)\")for(int i=0;i<16;++i){T r=T(simd_sum(v[i]));up=lane==uint(i)?r:up;}"
        let td = sums ? "alignas(16) threadgroup T tg_m[4][8];" : ""
        let ts = sums ? "tg_m[lt][sg]=mv;" : ""
        let et =
            sums
            ? "threadgroup_barrier(mem_flags::mem_threadgroup);if(sg==0u&&lane<4u){float s8=0.0f;_Pragma(\"clang loop unroll(full)\")for(int j=0;j<8;++j)s8+=float(tg_m[lane][j]);mixed_sums[(uint(ch)*4u+lane)*256u+tg]=s8;}if(ch==0)threadgroup_barrier(mem_flags::mem_threadgroup);"
            : ""
        let src = """
            uint tg=threadgroup_position_in_grid.y,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
            if(tg==256u){if(sg==0u&&lane<32u){uint tok=lane>>2,st=lane&3u;T g=hcu_sigmoid((tok>=4u?combined2:combined)[(tok&3u)*260u+256u+st]/T(4.0f));(tok>=4u?injection2:injection)[(tok&3u)*4u+st]=T(2.0f)*g;}return;}
            uint col=tg*8u+sg,lt=(lane>>2)&3u,ls=lane&3u; \(td)
            uchar4 lo[4],hi[4]; float sc[4],bs[4];
            _Pragma("clang loop unroll(full)")for(int s=0;s<4;++s){
              uint row=col+uint(s)*2048u; uint2 wd=uint2(*(const device packed_uint2*)(w+row*64u+lane*2u));
              lo[s]=as_type<uchar4>(wd.x);hi[s]=as_type<uchar4>(wd.y);
              sc[s]=float(scales[row*4u+(lane>>3)]);bs[s]=float(biases[row*4u+(lane>>3)]);
            }
            #pragma clang loop unroll(disable)
            for(int ch=0;ch<2;++ch){
              const device T* ap=(ch==0?act:act2); T sv=T(0); if(lane<16u)sv=(ch==0?normed:normed2)[lt*8192u+col+ls*2048u]; float v[16];
              _Pragma("clang loop unroll(full)")for(int t=0;t<4;++t){
                const device packed_ushort4* a=(const device packed_ushort4*)(ap+uint(t)*256u+lane*8u);
                vec<T,4> a0=as_type<vec<T,4>>(ushort4(a[0])),a1=as_type<vec<T,4>>(ushort4(a[1])); float xv[8],sum=0.0f;
                for(int i=0;i<4;++i){sum+=a0[i];xv[i]=a0[i];} for(int i=0;i<4;++i){sum+=a1[i];xv[4+i]=a1[i];}
                _Pragma("clang loop unroll(full)")for(int s=0;s<4;++s){float acc=0.0f;for(int i=0;i<4;++i)acc+=xv[i]*lo[s][i];for(int i=0;i<4;++i)acc+=xv[4+i]*hi[s][i];v[t*4+s]=sc[s]*acc+sum*bs[s];}
              }
              \(red)
              T lf=(hcu_sigmoid(up)*sv)+T(0);
              float l1=quad_broadcast(float(lf),ushort(1)),l2=quad_broadcast(float(lf),ushort(2)),l3=quad_broadcast(float(lf),ushort(3));
              if(ls==0u&&lane<16u){T tot=lf;tot=T(l1)+tot;tot=T(l2)+tot;tot=T(l3)+tot;T mv=tot*T(0.25f);(ch==0?mixed:mixed2)[lt*2048u+col]=mv;\(ts)}
              \(et)
            }
            \(sums ? KernelScratch.clear("tg_m") : "")
            """
        return MLXFast.metalKernel(
            name: sums ? "qwen4_hc_up_pair8_sum" : "qwen4_hc_up_pair8",
            inputNames: ins, outputNames: outs, source: src, header: hcUpHeader,
            ensureRowContiguous: true)
    }

    private static let hcUpSumsDense = makeHCUpKernel(sums: true)
    private static let hcUpNoSumsDense = makeHCUpKernel(sums: false)

    private static let refLaneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_hc_pair8_ref_lane_sums", inputNames: ["x"], outputNames: ["sums"],
        source: """
            uint i=thread_position_in_grid.x; if(i>=2048u)return;
            uint t=i>>8u,c=i&255u;
            const device packed_ushort4* a=(const device packed_ushort4*)(x+t*2048u+c*8u);
            float4 u=float4(as_type<vec<T,4>>(ushort4(a[0]))),v=float4(as_type<vec<T,4>>(ushort4(a[1])));
            float s=0.0f;for(int j=0;j<4;++j)s+=u[j];for(int j=0;j<4;++j)s+=v[j];sums[i]=s;
            """, header: "\n", ensureRowContiguous: true)

    // MARK: Runtime Entrypoints

    static func applyNormProjectPair8(_ a: [MLXArray], _ b: [MLXArray]) -> ([MLXArray], [MLXArray])?
    {
        guard normProjectPair8Enabled, a.count == 12, b.count == 12 else { return nil }
        guard let p = lock.withLock({ npPlan }) else { return nil }
        let o: [MLXArray]
        if p.fac {
            guard let df = facFor(a[6]), let jf = facFor(a[9]) else { return nil }
            o = p.launch([a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], a[6], df, a[9], jf])
        } else {
            o = p.launch([
                a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], a[6], a[7], a[8], a[9], a[10],
                a[11],
            ])
        }
        guard o.count == 8 else { return nil }
        return ([o[0], o[1], o[2], o[3]], [o[4], o[5], o[6], o[7]])
    }

    static func applyUpmixPair8(
        _ inputs: [MLXArray], emitSums: Bool
    ) -> (a: [MLXArray], b: [MLXArray], mixedSums: MLXArray?)? {
        guard upmixSumsPair8Enabled, inputs.count == 9 else { return nil }
        guard let plan = lock.withLock({ upPlan }) else { return nil }
        guard let launch = emitSums ? plan.withSums : plan.noSums else { return nil }
        let o = launch(inputs)
        guard o.count == (emitSums ? 5 : 4) else { return nil }
        return ([o[0], o[1]], [o[2], o[3]], emitSums ? o[4] : nil)
    }

    // MARK: Load-Time 0-ULP Bit-Check & 80-Mixer Cold-DRAM Race (178 MiB >> 48 MB SLC)

    static func prepareAll(layers: [Qwen4ExpDecoderLayer], incumbentPair: Qwen4ExpHCWindow.Pair?) {
        guard anyEnabled else { return }
        var mixers = [Qwen4ExpGatedResidual]()
        mixers.reserveCapacity(layers.count * 2)
        for l in layers {
            mixers.append(l.attnHyperConnection)
            mixers.append(l.mlpHyperConnection)
        }
        if normProjectPair8Enabled {
            prepareNormProjectPair8(mixers: mixers, incumbent: incumbentPair)
        }
        if upmixSumsPair8Enabled { prepareUpmixSumsPair8(mixers: mixers) }
    }

    private static func prepareNormProjectPair8(
        mixers: [Qwen4ExpGatedResidual], incumbent: Qwen4ExpHCWindow.Pair?
    ) {
        guard normProjectPair8Mode != .off, Device.defaultDevice().deviceType == .gpu else {
            return
        }
        lock.withLock {
            npPlan = nil
            hcFac.removeAll()
        }
        var elig = [Qwen4ExpGatedResidual]()
        for m in mixers
        where m.useCombine && m.hcCount == 4 && m.hiddenSize == 2048 && m.hcLowrank == 256
            && isQ8Affine(m.inputMixWeightDown) != nil && isQ8Affine(m.blockInjectWeight) != nil
        { elig.append(m) }
        guard !elig.isEmpty else { return }
        let wt = elig[0].hcNorm.weight.dtype
        let inv = MLXArray([Float(1.0 / 2048.0)])
        var facs = [ObjectIdentifier: FacEntry]()
        var banks = [(a: [MLXArray], b: [MLXArray], df: MLXArray, jf: MLXArray)]()
        let okB =
            (try? withError { err -> Bool in
                for (i, m) in elig.enumerated() {
                    guard let d = isQ8Affine(m.inputMixWeightDown), let db = d.biases,
                        let j = isQ8Affine(m.blockInjectWeight), let jb = j.biases
                    else { continue }
                    let s = UInt64(0x6100_0000 + i * 16)
                    let hA = rndBF([1, 4, 8192], s + 1)
                    let bA = rndBF([1, 4, 2048], s + 2)
                    let gA = (sigmoid(rndBF([1, 4, 4], s + 3)) * 2).asType(.bfloat16)
                    let hB = rndBF([1, 4, 8192], s + 4)
                    let bB = rndBF([1, 4, 2048], s + 5)
                    let gB = (sigmoid(rndBF([1, 4, 4], s + 6)) * 2).asType(.bfloat16)
                    let eps = ResidualRMSNorm.Constants.shared.epsilon(m.hcNorm.eps)
                    let df = packFac(d.scales, db)
                    let jf = packFac(j.scales, jb)
                    try checkedEval([hA, bA, gA, hB, bB, gB, df, jf])
                    try err.check()
                    facs[ObjectIdentifier(d.weight)] = FacEntry(d.weight, df)
                    facs[ObjectIdentifier(j.weight)] = FacEntry(j.weight, jf)
                    let t: [MLXArray] = [
                        m.hcNorm.weight, eps, inv, d.weight, d.scales, db, j.weight, j.scales, jb,
                    ]
                    banks.append(([hA, bA, gA] + t, [hB, bB, gB] + t, df, jf))
                }
                return !banks.isEmpty
            }) ?? false
        guard okB else { return }
        let xs = [1, 4, 8192]
        let oS = [xs, xs, [1, 4, 260], [1, 4, 256], xs, xs, [1, 4, 260], [1, 4, 256]]
        let oD = [DType](repeating: .bfloat16, count: 8)
        func prep(_ dtg: Int, _ fac: Bool) -> NPPlan {
            NPPlan(
                launch: (fac ? hcNPSplitFac : hcNPSplit).prepare(
                    template: [
                        ("T", DType.bfloat16), ("WT", wt), ("DOWN_TGS", dtg),
                        ("HOIST", Qwen4ExpHCWindowHoist.enabled),
                    ],
                    grid: (256, dtg + 4, 1), threadGroup: (256, 1, 1), outputShapes: oS,
                    outputDTypes: oD), fac: fac)
        }
        func runC(_ p: NPPlan, _ x: (a: [MLXArray], b: [MLXArray], df: MLXArray, jf: MLXArray))
            -> [MLXArray]
        {
            let a = x.a
            let b = x.b
            return p.fac
                ? p.launch([
                    a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], a[6], x.df, a[9], x.jf,
                ])
                : p.launch([
                    a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], a[6], a[7], a[8], a[9],
                    a[10], a[11],
                ])
        }
        func runR(
            _ x: (a: [MLXArray], b: [MLXArray], df: MLXArray, jf: MLXArray),
            _ m: Qwen4ExpGatedResidual
        ) -> [MLXArray]? {
            if let incumbent, let p = incumbent(x.a, x.b) { return p.0 + p.1 }
            guard let pA = m.fusedPlan(x.a[0]), let pB = m.fusedPlan(x.b[0]),
                let ij = m.blockInjectWeight,
                let nA = Qwen4ExpHCFused.normHybrid(
                    pA, hyper: x.a[0], branch: x.a[1], inject: x.a[2], residual: true,
                    norm: m.hcNorm, eps: x.a[4], inverse: x.a[5], down: m.inputMixWeightDown,
                    injection: ij, tokenGrouped: nil, act: true), let aA = nA.act,
                let nB = Qwen4ExpHCFused.normHybrid(
                    pB, hyper: x.b[0], branch: x.b[1], inject: x.b[2], residual: true,
                    norm: m.hcNorm, eps: x.a[4], inverse: x.a[5], down: m.inputMixWeightDown,
                    injection: ij, tokenGrouped: nil, act: true), let aB = nB.act
            else { return nil }
            return [nA.hidden, nA.normed, nA.combined, aA, nB.hidden, nB.normed, nB.combined, aB]
        }
        var okC = [(String, NPPlan)]()
        for c in [
            ("tg36-dense", prep(32, false)), ("tg68-dense", prep(64, false)),
            ("tg36-fac", prep(32, true)), ("tg68-fac", prep(64, true)),
        ] {
            var ex = true
            for i in [0, banks.count / 2, banks.count - 1] {
                guard let r = runR(banks[i], elig[i]), bitEq(r, runC(c.1, banks[i])) else {
                    ex = false
                    break
                }
            }
            if ex { okC.append(c) }
        }
        guard !okC.isEmpty else {
            FileHandle.standardError.write(
                Data("[qwen4-hc-norm-proj-pair8] 0-ULP failed, off\n".utf8))
            return
        }
        var chosen: (String, NPPlan)? = nil
        var bestR = 1.0
        var rNotes = [String]()
        if normProjectPair8Mode == .force || incumbent == nil {
            chosen = okC[0]
        } else if let incumbent {
            for c in okC {
                if let r = try? Qwen4ExpHCPrefillNax.coldRace(
                    "HC norm project pair8 \(c.0)", pairs: 10, warmup: 1, cutoff: 0.985,
                    run: { alt in
                        var o = [MLXArray]()
                        o.reserveCapacity(banks.count)
                        for bk in banks {
                            if alt {
                                let g = runC(c.1, bk)
                                if g.count == 8 { o.append(g[6]) }
                            } else if let p = incumbent(bk.a, bk.b) {
                                o.append(p.1[2])
                            }
                        }
                        return o
                    })
                {
                    rNotes.append("\(c.0)=\(r.text)")
                    if r.won, r.ratio ?? 0 < bestR {
                        bestR = r.ratio ?? 0
                        chosen = c
                    }
                }
            }
        }
        lock.withLock {
            npPlan = chosen?.1
            hcFac = (chosen?.1.fac == true) ? facs : [:]
        }
        let rs = rNotes.isEmpty ? String(format: "%.4f", bestR) : rNotes.joined(separator: ",")
        let st =
            chosen != nil
            ? "\(chosen!.0) used (\(rs), banks=\(banks.count))"
            : "kept incumbent (\(rs), banks=\(banks.count))"
        FileHandle.standardError.write(Data("[qwen4-hc-norm-proj-pair8] \(st)\n".utf8))
    }

    private static func prepareUpmixSumsPair8(mixers: [Qwen4ExpGatedResidual]) {
        guard upmixSumsPair8Mode != .off else { return }
        lock.withLock { upPlan = nil }
        guard Device.defaultDevice().deviceType == .gpu,
            let curLaunch = Qwen4ExpHCFused.pairUpmixLaunch()
        else { return }
        var elig = [Qwen4ExpGatedResidual]()
        for m in mixers
        where m.useCombine && m.hcCount == 4 && m.hiddenSize == 2048 && m.hcLowrank == 256
            && isQ8Affine(m.inputMixWeightUp) != nil
        {
            elig.append(m)
        }
        guard !elig.isEmpty else { return }
        let oS = [[1, 4, 2048], [1, 4, 4], [1, 4, 2048], [1, 4, 4]]
        let oD: [DType] = [.bfloat16, .bfloat16, .bfloat16, .bfloat16]
        let sL = refLaneSumsKernel.prepare(
            template: [("T", DType.bfloat16)], grid: (2048, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[2048]], outputDTypes: [.float32])
        func prepUp(_ k: MLXFast.MLXFastKernel, _ sums: Bool) -> MLXFast.MLXFastKernel.Launch {
            k.prepare(
                template: [("T", DType.bfloat16)], grid: (256, 257, 1), threadGroup: (256, 1, 1),
                outputShapes: sums ? oS + [[2048]] : oS, outputDTypes: sums ? oD + [.float32] : oD)
        }
        let wsD = prepUp(hcUpSumsDense, true)
        let nsD = prepUp(hcUpNoSumsDense, false)
        var banks = [[MLXArray]]()
        let okB =
            (try? withError { err -> Bool in
                for (i, m) in elig.enumerated() {
                    guard let u = isQ8Affine(m.inputMixWeightUp), let ub = u.biases else {
                        continue
                    }
                    let s = UInt64(0x6200_0000 + i * 16)
                    let a = [
                        rndBF([1, 4, 260], s + 1), rndBF([1, 4, 8192], s + 2),
                        rndBF([1, 4, 256], s + 3),
                        rndBF([1, 4, 260], s + 4), rndBF([1, 4, 8192], s + 5),
                        rndBF([1, 4, 256], s + 6),
                    ]
                    try checkedEval(a)
                    try err.check()
                    banks.append([a[0], u.weight, u.scales, ub, a[1], a[2], a[3], a[4], a[5]])
                }
                return !banks.isEmpty
            }) ?? false
        guard okB else { return }

        func verify(_ cand: MLXFast.MLXFastKernel.Launch, sums: Bool) -> Bool {
            for i in [0, banks.count / 2, banks.count - 1] {
                let bk = banks[i]
                let ref = curLaunch(bk)
                guard ref.count == 4 else { return false }
                let got = cand(bk)
                if sums {
                    guard let rs = sL([concatenated([ref[0], ref[2]], axis: 1)]).first,
                        bitEq(ref + [rs], got)
                    else { return false }
                } else {
                    guard bitEq(ref, got) else { return false }
                }
            }
            return true
        }
        let sumOK = verify(wsD, sums: true)
        let noSumOK = verify(nsD, sums: false)
        var pickSum: MLXFast.MLXFastKernel.Launch? = nil
        var pickNo: MLXFast.MLXFastKernel.Launch? = nil
        var notes = [String]()
        if upmixSumsPair8Mode == .force {
            if sumOK {
                pickSum = wsD
                notes.append("sums=dense(forced)")
            }
            if noSumOK {
                pickNo = nsD
                notes.append("nosums=dense(forced)")
            }
        } else {
            var sTag = "off"
            var nTag = "off"
            if sumOK,
                let r = try? Qwen4ExpHCPrefillNax.coldRace(
                    "HC upmix pair8 dense sums", pairs: 10, warmup: 1, cutoff: 0.985,
                    run: { alt in
                        var o = [MLXArray]()
                        o.reserveCapacity(banks.count)
                        for bk in banks {
                            if alt {
                                let g = wsD(bk)
                                if g.count == 5 { o.append(g[4]) }
                            } else {
                                let u = curLaunch(bk)
                                if u.count == 4,
                                    let f = sL([concatenated([u[0], u[2]], axis: 1)]).first
                                {
                                    o.append(f)
                                }
                            }
                        }
                        return o
                    })
            {
                if r.won {
                    pickSum = wsD
                    sTag = "dense"
                }
                notes.append("s_dense=\(r.text)")
            }
            if noSumOK,
                let r = try? Qwen4ExpHCPrefillNax.coldRace(
                    "HC upmix pair8 dense", pairs: 10, warmup: 1, cutoff: 0.985,
                    run: { alt in
                        var o = [MLXArray]()
                        o.reserveCapacity(banks.count)
                        for bk in banks {
                            if alt {
                                let g = nsD(bk)
                                if g.count == 4 { o.append(g[2]) }
                            } else {
                                let u = curLaunch(bk)
                                if u.count == 4 { o.append(u[2]) }
                            }
                        }
                        return o
                    })
            {
                if r.won {
                    pickNo = nsD
                    nTag = "dense"
                }
                notes.append("n_dense=\(r.text)")
            }
            notes.append("pick=(\(sTag),\(nTag))")
        }
        if pickSum != nil || pickNo != nil {
            lock.withLock { upPlan = UpPlan(withSums: pickSum, noSums: pickNo) }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-hc-upmix-sums-pair8] banks=\(banks.count) \(notes.joined(separator: " "))\n"
                    .utf8))
    }
}
