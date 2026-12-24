// Inkling 2 attention projection stage after the products, fused for prefill.
// Reference: transformers PR 51050 `modeling_inkling2_loop.py` (Apache-2.0).
import Foundation
import MLX
import MLXNN

/// Prefill attention projection stage (0-ULP identical to `Inkling2Fused` and
/// plain MLX): unified `prepareAll` (Q+R+K+V in one launch on fresh prefill),
/// vectorized clips with in-kernel `logScale`, and streaming short convolutions.
enum Inkling2ProjectionFusion {
    static let enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PROJECTION_FUSION", default: true)
    static let prepAllEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREP_ALL", default: true)
    static let prepAllTile = {
        let value = Inkling2Env.int("DARKBLOOM_INKLING2_PREPARE_ALL_BT", default: 8)
        // Q, relative state and sink work shares one token per lane.
        return (1 ... 32).contains(value) ? value : 8
    }()
    static let packedPrefillKVEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PACKED_PREFILL_KV", default: true)
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { (override ?? enabled) && Inkling2StageFusion.active }

    /// `DARKBLOOM_INKLING2_PREP_ANY_LENGTH=1`: `prepareAll` over more than
    /// `fixedLengthRows` rows reads the row and request counts from its input's
    /// shape, so one compiled program serves every prompt length. Off by default:
    /// both are compiled in, and each new length waits for its own compile. The
    /// counts are only used as integers, so the bits are the same.
    static let anyLengthEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREP_ANY_LENGTH", default: false)
    @TaskLocal static var anyLengthOverride: Bool? = nil
    static let fixedLengthRows = 8

    static let wideRow = 128
    static let simpleReductionRows = 32
    static let smallRow = 64
    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    enum Tail {
        case clip(Float)
        case norm(Float)
    }
    enum LogScale {
        case none
        case tau(MLXArray)
        case positions(MLXArray, floor: Int, alpha: Float)
    }

    static func clip(_ products: MLXArray, _ module: Inkling2ScaledL2Clip, tau: MLXArray?)
        -> MLXArray?
    {
        clip(products, module, logScale: tau.map { .tau($0) } ?? .none)
    }

    static func clip(_ products: MLXArray, _ module: Inkling2ScaledL2Clip, logScale: LogScale)
        -> MLXArray?
    {
        let scale = module.scale
        guard active, products.ndim == 3, scale.ndim == 2, floatTypes.contains(products.dtype),
            floatTypes.contains(scale.dtype), products.strides[2] == 1
        else { return nil }
        let (b, l) = (products.dim(0), products.dim(1))
        let (heads, d) = (scale.dim(0), scale.dim(1))
        let rows = b * l * heads
        let wide = d == wideRow
        guard products.dim(2) == heads * d, rows > 0,
            wide ? rows >= simpleReductionRows : d <= smallRow
        else { return nil }
        let (tauMode, tauValues, floorB, alphaB): (Int, MLXArray, Int, Int)
        switch logScale {
        case .none: (tauMode, tauValues, floorB, alphaB) = (0, constants.floats, 0, 0)
        case .tau(let tau):
            guard tau.dtype == .float32, tau.size == l || tau.size == b * l else { return nil }
            (tauMode, tauValues, floorB, alphaB) = (tau.size == l ? 1 : 2, tau.reshaped(-1), 0, 0)
        case .positions(let pos, let floor, let alpha):
            guard pos.ndim == 2, pos.dtype == .int32, pos.dim(1) == l,
                pos.dim(0) == 1 || pos.dim(0) == b
            else { return nil }
            (tauMode, tauValues, floorB, alphaB) = (
                pos.dim(0) == 1 ? 3 : 4, pos, bits(Float(floor)), bits(alpha)
            )
        }
        let thrB = bits(module.threshold)
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", products.dtype), ("S", scale.dtype), ("TT", tauValues.dtype), ("H", heads),
            ("D", d), ("TAU", tauMode), ("THR", thrB), ("CEPS", bits(clipEpsilon)),
            ("FLR", floorB), ("ALP", alphaB),
        ]
        let key = Key(
            kind: wide ? 0 : 1, types: [products.dtype, scale.dtype, tauValues.dtype],
            values: [heads, d, b, l, tauMode, thrB, floorB, alphaB])
        let launch = launches.launch(key) {
            wide
                ? clipWideKernel.prepare(
                    template: tpl, grid: ((rows + 7) / 8 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[b, l, heads, d]], outputDTypes: [products.dtype])
                : clipSmallKernel.prepare(
                    template: tpl, grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[b, l, heads, d]], outputDTypes: [products.dtype])
        }
        return launch([products, scale, tauValues])[0]
    }

    /// Unified single-dispatch Q+R+S+K+V prep for prefill (fresh or carried conv state, 0-ULP exact).
    static func prepareAll(
        queryProducts qx: MLXArray, queryClip qc: Inkling2ScaledL2Clip,
        relativeProducts rx: MLXArray, relativeClip rc: Inkling2ScaledL2Clip,
        sinkProducts sx: MLXArray,
        keyConvolution kMod: Module, keyProducts kx: MLXArray, keyInput kIn: MLXArray,
        keyProjected kProj: MLXArray?, qkThreshold: Float,
        valueConvolution vMod: Module, valueProducts vx: MLXArray, valueInput vIn: MLXArray,
        valueProjected vProj: MLXArray?, eps: Float,
        kvHeads: Int, logScale: LogScale, slot: Int, state: Inkling2StepState
    ) -> (
        queries: MLXArray, relativeStates: MLXArray, sinks: MLXArray, keys: MLXArray,
        values: MLXArray
    )? {
        guard active, prepAllEnabled, Inkling2StageFusion.active else { return nil }
        let kStored = state.convState(slot: slot, .key)
        let vStored = state.convState(slot: slot, .value)
        guard (kStored != nil) == (vStored != nil) else { return nil }
        let hasPrev = kStored != nil
        let dtype = qx.dtype
        guard floatTypes.contains(dtype), qx.ndim == 3, rx.ndim == 3, sx.ndim == 3, kx.ndim == 3,
            vx.ndim == 3,
            rx.dtype == dtype, sx.dtype == dtype, kx.dtype == dtype, vx.dtype == dtype,
            qx.strides[2] == 1, rx.strides[2] == 1, sx.strides[2] == 1,
            kx.strides[2] == 1, kx.strides == vx.strides
        else { return nil }
        let (b, l) = (qx.dim(0), qx.dim(1))
        let qs = qc.scale
        let rs = rc.scale
        let qHeads = qs.dim(0)
        let rDim = rs.dim(1)
        let kvC = kvHeads * wideRow
        guard rx.dim(0) == b, rx.dim(1) == l, sx.shape == [b, l, qHeads],
            kx.dim(0) == b, kx.dim(1) == l, vx.dim(0) == b, vx.dim(1) == l,
            qs.ndim == 2, rs.ndim == 2, qs.dim(1) == wideRow, rs.dim(0) == qHeads, rDim == 16,
            qs.dtype == rs.dtype, floatTypes.contains(qs.dtype),
            qs.strides == [wideRow, 1], rs.strides == [rDim, 1],
            qx.dim(2) == qHeads * wideRow, rx.dim(2) == qHeads * rDim, kx.dim(2) == kvC,
            vx.dim(2) == kvC,
            b * l * kvHeads >= simpleReductionRows, b * l * qHeads >= simpleReductionRows
        else { return nil }

        let (tauMode, tauValues, floorB, alphaB): (Int, MLXArray, Int, Int)
        switch logScale {
        case .none: (tauMode, tauValues, floorB, alphaB) = (0, constants.ints, 0, 0)
        case .tau: return nil
        case .positions(let pos, let floor, let alpha):
            guard pos.ndim == 2, pos.dtype == .int32, pos.dim(1) == l,
                pos.dim(0) == 1 || pos.dim(0) == b
            else { return nil }
            (tauMode, tauValues, floorB, alphaB) = (
                pos.dim(0) == 1 ? 3 : 4, pos, bits(Float(floor)), bits(alpha)
            )
        }

        let isDyn: Bool
        let kernel: Int
        let kTaps: MLXArray
        let vTaps: MLXArray
        let kDyn: MLXArray
        let vDyn: MLXArray
        if let kd = kMod as? Inkling2DynamicShortConvolution,
            let vd = vMod as? Inkling2DynamicShortConvolution
        {
            kernel = kd.kernel
            guard vd.kernel == kernel, kernel >= 2, kernel <= 8, kd.heads == kvHeads,
                vd.heads == kvHeads,
                kd.staticWeight.shape == [kernel, kvC], vd.staticWeight.shape == [kernel, kvC],
                kd.staticWeight.strides == [kvC, 1], vd.staticWeight.strides == [kvC, 1],
                kd.staticWeight.dtype == vd.staticWeight.dtype,
                floatTypes.contains(kd.staticWeight.dtype)
            else { return nil }
            let kp = kProj ?? Inkling2RowExact.matmul(kIn, transposedWeight: kd.weightProjection)
            let vp = vProj ?? Inkling2RowExact.matmul(vIn, transposedWeight: vd.weightProjection)
            guard kp.ndim == 3, vp.ndim == 3, kp.shape == [b, l, kvHeads * kernel],
                vp.shape == [b, l, kvHeads * kernel], kp.strides[2] == 1, kp.strides == vp.strides,
                kp.dtype == vp.dtype, floatTypes.contains(kp.dtype)
            else { return nil }
            (isDyn, kTaps, vTaps, kDyn, vDyn) = (true, kd.staticWeight, vd.staticWeight, kp, vp)
        } else if let ks = kMod as? Inkling2ShortConvolution,
            let vs = vMod as? Inkling2ShortConvolution
        {
            kernel = ks.kernel
            guard vs.kernel == kernel, kernel >= 2, kernel <= 8,
                ks.weight.shape == [kvC, 1, kernel], vs.weight.shape == [kvC, 1, kernel],
                ks.weight.strides == [kernel, kernel, 1], vs.weight.strides == [kernel, kernel, 1],
                ks.weight.dtype == vs.weight.dtype, floatTypes.contains(ks.weight.dtype)
            else { return nil }
            let d = constants.dummy(dtype)
            (isDyn, kTaps, vTaps, kDyn, vDyn) = (false, ks.weight, vs.weight, d, d)
        } else {
            return nil
        }

        let kPrev: MLXArray
        let vPrev: MLXArray
        if let ks = kStored, let vs = vStored {
            guard ks.shape == [b, kernel - 1, kvC], vs.shape == [b, kernel - 1, kvC],
                ks.dtype == dtype, vs.dtype == dtype, ks.strides[2] == 1, ks.strides == vs.strides
            else { return nil }
            (kPrev, vPrev) = (ks, vs)
        } else {
            let d = constants.dummy(dtype)
            (kPrev, vPrev) = (d, d)
        }

        let packedEngine: Inkling2EngineStepState? =
            if packedPrefillKVEnabled, Inkling2PrefillStep.active,
                Inkling2Diagnostics.section == nil,
                b == 1, l > 16, let engine = state as? Inkling2EngineStepState,
                engine.allowsPackedPrefillKV, engine.dtype == dtype,
                kernel == engine.configuration.convKernelSize,
                kvC == engine.configuration.kvHeads * engine.configuration.headDim
            {
                engine
            } else {
                nil
            }
        let packed = packedEngine != nil
        let bt = prepAllTile
        let nsg = 4
        let chunks = (l + bt - 1) / bt
        let tgs = (b * chunks * (qHeads + 2 * kvHeads) + nsg - 1) / nsg
        let divB = bits(sqrt(Float(isDyn ? 2 * kernel + 1 : kernel + 1)))
        let qThrB = bits(qc.threshold)
        let rThrB = bits(rc.threshold)
        let kThrB = bits(qkThreshold)
        let epsB = bits(eps)
        let anyLength = (anyLengthOverride ?? anyLengthEnabled) && l > fixedLengthRows
        let types: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("S", qs.dtype), ("TW", kTaps.dtype), ("Q", kDyn.dtype),
        ]
        let counts: [(String, any KernelTemplateArg)] = anyLength ? [] : [("B", b), ("L", l)]
        let tpl: [(String, any KernelTemplateArg)] =
            types + counts + [
                ("HQ", qHeads), ("HKV", kvHeads), ("K", kernel), ("BT", bt),
                ("NSG", nsg),
                ("DYN", isDyn), ("HAS_PREV", hasPrev), ("TAU", tauMode), ("QTHR", qThrB),
                ("RTHR", rThrB), ("KTHR", kThrB),
                ("NEPS", epsB), ("CEPS", bits(clipEpsilon)), ("INV", bits(1 / Float(wideRow))),
                ("DIV", divB), ("FLR", floorB), ("ALP", alphaB),
            ]
        let key = Key(
            kind: (packed ? 5 : 4) + (anyLength ? 2 : 0),
            types: [dtype, qs.dtype, kTaps.dtype, kDyn.dtype],
            values: [
                qHeads, kvHeads, kernel, b, l, (isDyn ? 2 : 0) | (hasPrev ? 1 : 0), tauMode, qThrB,
                rThrB, kThrB, epsB, floorB, alphaB,
            ])
        let launch = launches.launch(key) {
            let kernelVariant =
                switch (packed, anyLength) {
                case (true, false): prepAllPackedKVKernel
                case (false, false): prepAllKernel
                case (true, true): prepAllPackedKVAnyLengthKernel
                case (false, true): prepAllAnyLengthKernel
                }
            var shapes = [
                [b, l, qHeads, wideRow], [b, l, qHeads, rDim], [b, l, qHeads],
                [b, l, kvHeads, wideRow], [b, kernel - 1, packed ? 2 * kvC : kvC],
                [b, l, kvHeads, wideRow],
            ]
            if !packed { shapes.append([b, kernel - 1, kvC]) }
            return kernelVariant.prepare(
                template: tpl, grid: (tgs * nsg * 32, 1, 1), threadGroup: (nsg * 32, 1, 1),
                outputShapes: shapes, outputDTypes: Array(repeating: dtype, count: shapes.count))
        }
        let out = launch([
            qx, qs, rx, rs, sx, tauValues, kx, kPrev, kTaps, kDyn, vx, vPrev, vTaps, vDyn,
        ])
        if let packedEngine {
            packedEngine.setPackedPrefillKV(slot: slot, conv: out[4])
        } else {
            state.setConvState(slot: slot, .key, out[4], input: kx)
            state.setConvState(slot: slot, .value, out[6], input: vx)
        }
        return (out[0], out[1], out[2], out[3], out[5])
    }

    static func convolution(
        _ module: Module, _ products: MLXArray, input: MLXArray, projected: MLXArray?,
        heads: Int, tail: Tail, dtype: DType, slot: Int, kind: Inkling2ConvKind,
        state: Inkling2StepState
    ) -> MLXArray? {
        guard active, products.ndim == 3, products.dtype == dtype, floatTypes.contains(dtype),
            products.strides[2] == 1
        else { return nil }
        let (b, l, c) = (products.dim(0), products.dim(1), products.dim(2))
        guard c == heads * wideRow, b * l * heads >= simpleReductionRows else { return nil }

        let kernel: Int
        let taps: MLXArray
        var dynamic: MLXArray? = nil
        if let m = module as? Inkling2DynamicShortConvolution {
            kernel = m.kernel
            guard m.heads == heads, m.staticWeight.shape == [kernel, c],
                floatTypes.contains(m.staticWeight.dtype)
            else { return nil }
            let p =
                projected ?? Inkling2RowExact.matmul(input, transposedWeight: m.weightProjection)
            guard p.ndim == 3, p.shape == [b, l, heads * kernel], floatTypes.contains(p.dtype)
            else { return nil }
            (taps, dynamic) = (m.staticWeight, p)
        } else if let m = module as? Inkling2ShortConvolution {
            kernel = m.kernel
            guard m.weight.size == c * kernel, floatTypes.contains(m.weight.dtype) else {
                return nil
            }
            taps =
                (m.weight.ndim == 3 && m.weight.shape == [c, 1, kernel])
                ? m.weight : m.weight.reshaped(c, 1, kernel)
        } else {
            return nil
        }
        guard kernel >= 2, kernel <= 8 else { return nil }

        let stored = state.convState(slot: slot, kind)
        let hasPrev = stored != nil
        if let stored {
            guard stored.shape == [b, kernel - 1, c], floatTypes.contains(stored.dtype) else {
                return nil
            }
        }
        let previous = stored ?? constants.dummy(dtype)
        let divB = bits(sqrt(Float(dynamic == nil ? kernel + 1 : 2 * kernel + 1)))
        let (tailCode, tailVal): (Int, Float) =
            switch tail {
            case .clip(let t): (0, t)
            case .norm(let e): (1, e)
            }
        let dynVals = dynamic ?? constants.floats
        let writesState = Inkling2StageFusion.active && previous.dtype == dtype
        let bt = 8
        let nsg = 4
        let chunks = (l + bt - 1) / bt
        let tgs = (b * chunks * heads + nsg - 1) / nsg
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("P", previous.dtype), ("TW", taps.dtype), ("Q", dynVals.dtype),
            ("H", heads), ("K", kernel), ("BT", bt), ("NSG", nsg),
            ("DYN", dynamic != nil), ("HAS_PREV", hasPrev), ("TAIL", tailCode),
            ("DIV", divB), ("TV", bits(tailVal)), ("CEPS", bits(clipEpsilon)),
            ("INV", bits(1 / Float(wideRow))),
        ]
        let key = Key(
            kind: writesState ? 3 : 2, types: [dtype, previous.dtype, taps.dtype, dynVals.dtype],
            values: [
                heads, kernel, b, l, dynamic != nil ? 1 : 0, hasPrev ? 1 : 0, tailCode,
                bits(tailVal),
            ])
        let launch = launches.launch(key) {
            let grid = (tgs * nsg * 32, 1, 1)
            return writesState
                ? convolutionStateKernel.prepare(
                    template: tpl, grid: grid, threadGroup: (nsg * 32, 1, 1),
                    outputShapes: [[b, l, heads, wideRow], [b, kernel - 1, c]],
                    outputDTypes: [dtype, dtype])
                : convolutionKernel.prepare(
                    template: tpl, grid: grid, threadGroup: (nsg * 32, 1, 1),
                    outputShapes: [[b, l, heads, wideRow]], outputDTypes: [dtype])
        }
        let out = launch([products, previous, taps, dynVals])
        let next: MLXArray
        if writesState {
            next = out[1]
        } else if let stored {
            next = concatenated([stored, products], axis: 1)[0..., l ..< (l + kernel - 1), 0...]
        } else if l >= kernel - 1 {
            next = products[0..., (l - (kernel - 1))..., 0...]
        } else {
            next =
                concatenated(
                    [MLXArray.zeros([b, kernel - 1, c], dtype: dtype), products], axis: 1)[
                    0..., l ..< (l + kernel - 1), 0...]
        }
        state.setConvState(slot: slot, kind, next, input: products)
        return out[0]
    }

    static let clipEpsilon: Float = 1e-6
    static func bits(_ value: Float) -> Int { Int(Int32(bitPattern: value.bitPattern)) }
    struct Key: Hashable {
        let kind: Int
        let types: [DType]
        let values: [Int]
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        static let capacity = 1024
        func launch(_ key: Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.capacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
        /// Kinds launched over `rows` rows (tests).
        func kinds(rows: Int) -> Set<Int> {
            lock.withLock {
                Set(
                    launches.keys.filter { $0.values.count > 4 && $0.values[4] == rows }.map(\.kind)
                )
            }
        }
    }
    static let launches = Launches()

    final class Constants: @unchecked Sendable {
        let floats: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8)).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        let bf16s: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8)).asType(.bfloat16).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        let fp16s: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8)).asType(.float16).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        let ints: MLXArray = {
            let a = MLXArray([Int32](repeating: 0, count: 8)).reshaped(1, 8)
            eval(a)
            return a
        }()
        func dummy(_ dtype: DType) -> MLXArray {
            switch dtype {
            case .bfloat16: bf16s
            case .float16: fp16s
            default: floats
            }
        }
    }
    static let constants = Constants()

    // MARK: - Kernels

    static let header = #"""
        inline float pf_clip(float tot, float thr, float eps) {
        #pragma clang fp contract(off)
        float r = thr / (metal::precise::sqrt(tot) + eps);
        return metal::isnan(r) ? r : (r < 1.0f ? r : 1.0f);
        }
        inline float pf_lscale(int pos, float flr, float alp) {
        #pragma clang fp contract(off)
        float r = (float(pos) + 1.0f) / flr;
        return r > 1.0f ? (1.0f + alp * metal::precise::log(r)) : 1.0f;
        }
        template <typename E> inline vec<E,4> pf_ld4(const device E* p, bool ok) {
        return ok ? *(const device vec<E,4>*)p : vec<E,4>(p[0],p[1],p[2],p[3]);
        }
        template <typename E> inline vec<E,4> pf_ld4(const constant E* p, bool ok) {
        return ok ? *(const constant vec<E,4>*)p : vec<E,4>(p[0],p[1],p[2],p[3]);
        }
        template <typename E> inline float4 pf_f4(vec<E,4> v) {
        return float4(float(v[0]),float(v[1]),float(v[2]),float(v[3]));
        }
        inline float pf_ssq4(float4 v) {
        #pragma clang fp contract(off)
        float s = 0.0f; s = (v.x*v.x)+s; s = (v.y*v.y)+s; s = (v.z*v.z)+s; s = (v.w*v.w)+s; return s;
        }
        template <typename E> inline vec<E,4> pf_scale4(float4 v, float f, bool doT, float tv) {
        E r0=static_cast<E>(v.x*f), r1=static_cast<E>(v.y*f), r2=static_cast<E>(v.z*f), r3=static_cast<E>(v.w*f);
        if (doT) { r0=static_cast<E>(float(r0)*tv); r1=static_cast<E>(float(r1)*tv); r2=static_cast<E>(float(r2)*tv); r3=static_cast<E>(float(r3)*tv); }
        return vec<E,4>(r0,r1,r2,r3);
        }
        template <int TM, typename Ptr> inline float pf_tau(Ptr tau, const constant int64_t* ts, int b, int t, int tok, int flr, int alp) {
        if (TM==1) return float(tau[t*ts[0]]);
        if (TM==2) return float(tau[tok*ts[0]]);
        if (TM==3) return pf_lscale(int(tau[t*ts[1]]), as_type<float>(flr), as_type<float>(alp));
        if (TM==4) return pf_lscale(int(tau[b*ts[0]+t*ts[1]]), as_type<float>(flr), as_type<float>(alp));
        return 1.0f;
        }
        """#

    static let clipWideKernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_wide", inputNames: ["x", "scale", "tau"],
        outputNames: ["y"],
        source: #"""
            #pragma clang fp contract(off)
            int lane=int(thread_index_in_simdgroup), L=x_shape[1], row=int(threadgroup_position_in_grid.x)*8+int(simdgroup_index_in_threadgroup);
            if (row >= x_shape[0]*L*H) return;
            int tok=row/H, head=row-tok*H, b=tok/L, t=tok-b*L, first=lane*4;
            int64_t base=b*x_strides[0]+t*x_strides[1]+head*128+first;
            vec<T,4> xv=pf_ld4(x+base, ((base&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul));
            int64_t sb=head*scale_strides[0]+first*scale_strides[1], ss1=scale_strides[1];
            vec<S,4> sv=(ss1==1&&((sb&3)==0)&&((reinterpret_cast<ulong>(scale)&(sizeof(vec<S,4>)-1ul))==0ul))
                ? *(const device vec<S,4>*)(scale+sb) : vec<S,4>(scale[sb],scale[sb+ss1],scale[sb+2*ss1],scale[sb+3*ss1]);
            float4 v=pf_f4(xv)*pf_f4(sv);
            float f=pf_clip(simd_sum(pf_ssq4(v)), as_type<float>(THR), as_type<float>(CEPS));
            float tv=pf_tau<TAU>(tau, tau_strides, b, t, tok, FLR, ALP);
            *(device vec<T,4>*)(y+int64_t(tok)*(H*128)+head*128+first)=pf_scale4<T>(v, f, TAU!=0, tv);
            """#, header: header, ensureRowContiguous: false)

    static let clipSmallKernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_small", inputNames: ["x", "scale", "tau"],
        outputNames: ["y"],
        source: #"""
            #pragma clang fp contract(off)
            int row=int(thread_position_in_grid.x), L=x_shape[1];
            if (row >= x_shape[0]*L*H) return;
            int tok=row/H, head=row-tok*H, b=tok/L, t=tok-b*L;
            int64_t base=b*x_strides[0]+t*x_strides[1]+head*D, sb=head*scale_strides[0], ss1=scale_strides[1];
            float v[D];
            if (D%4==0&&((base&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul)&&ss1==1&&((sb&3)==0)&&((reinterpret_cast<ulong>(scale)&(sizeof(vec<S,4>)-1ul))==0ul)) {
                for (int g=0;g<D;g+=4) { float4 u=pf_f4(*(const device vec<T,4>*)(x+base+g))*pf_f4(*(const device vec<S,4>*)(scale+sb+g)); v[g]=u.x;v[g+1]=u.y;v[g+2]=u.z;v[g+3]=u.w; }
            } else { for (int i=0;i<D;++i) v[i]=float(x[base+i])*float(scale[sb+i*ss1]); }
            float tot=0.0f; for (int i=0;i<D;++i) tot=(v[i]*v[i])+tot;
            float f=pf_clip(tot, as_type<float>(THR), as_type<float>(CEPS));
            float tv=pf_tau<TAU>(tau, tau_strides, b, t, tok, FLR, ALP);
            int64_t out=int64_t(tok)*(H*D)+head*D;
            if (D%4==0&&((out&3)==0)&&((reinterpret_cast<ulong>(y)&(sizeof(vec<T,4>)-1ul))==0ul)) {
                for (int g=0;g<D;g+=4) *(device vec<T,4>*)(y+out+g)=pf_scale4<T>(float4(v[g],v[g+1],v[g+2],v[g+3]), f, TAU!=0, tv);
            } else { for (int i=0;i<D;++i) { T r=static_cast<T>(v[i]*f); if (TAU!=0) r=static_cast<T>(float(r)*tv); y[out+i]=r; } }
            """#, header: header, ensureRowContiguous: false)

    static let prepAllKernel = makePrepAllKernel(packedHistory: false)
    static let prepAllPackedKVKernel = makePrepAllKernel(packedHistory: true)
    static let prepAllAnyLengthKernel = makePrepAllKernel(packedHistory: false, anyLength: true)
    static let prepAllPackedKVAnyLengthKernel = makePrepAllKernel(
        packedHistory: true, anyLength: true)

    private static func makePrepAllKernel(
        packedHistory: Bool, anyLength: Bool = false
    ) -> MLXFast.MLXFastKernel {
        // Empty keeps the compiled-in counts' text as it was.
        let counts = anyLength ? "int B=qx_shape[0], L=qx_shape[1]; " : ""
        let historyPointer = packedHistory ? "knext + (isV ? HKV * 128 : 0)" : "isV?vnext:knext"
        let historyChannels = packedHistory ? "2 * HKV * 128" : "HKV*128"
        var outputNames = ["qy", "ry", "sy", "ky", "knext", "vy"]
        if !packedHistory { outputNames.append("vnext") }
        return MLXFast.metalKernel(
            name: (packedHistory
                ? "inkling2_projection_prep_all_packed_kv" : "inkling2_projection_prep_all")
                + (anyLength ? "_any_length" : ""),
            inputNames: [
                "qx", "qs", "rx", "rs", "sx", "pos", "kx", "kprev", "ktaps", "kdyn", "vx", "vprev",
                "vtaps", "vdyn",
            ],
            outputNames: outputNames,
            source: #"""
                #pragma clang fp contract(off)
                \#(counts)int lane=int(thread_index_in_simdgroup), chunks=(L+BT-1)/BT;
                constexpr int STREAMS=HQ+2*HKV;
                int sg=int(threadgroup_position_in_grid.x)*NSG+int(simdgroup_index_in_threadgroup);
                if (sg>=B*chunks*STREAMS) return;
                int s=sg%STREAMS, bc=sg/STREAMS, b=bc/chunks, chunk=bc-b*chunks, t0=chunk*BT, tEnd=min(L,t0+BT), nTok=tEnd-t0;
                if (s<HQ) {
                    int head=s, first=lane*4; float myTau=1.0f;
                    if (TAU!=0 && lane<nTok) {
                        int tt=t0+lane, pv=(TAU==3)?int(pos[tt*pos_strides[1]]):int(pos[b*pos_strides[0]+tt*pos_strides[1]]);
                        myTau=pf_lscale(pv, as_type<float>(FLR), as_type<float>(ALP));
                    }
                    int64_t qsb=head*qs_strides[0]+first*qs_strides[1], qss1=qs_strides[1];
                    vec<S,4> qsv=(qss1==1&&((qsb&3)==0)&&((reinterpret_cast<ulong>(qs)&(sizeof(vec<S,4>)-1ul))==0ul))
                        ? *(const device vec<S,4>*)(qs+qsb)
                        : vec<S,4>(qs[qsb],qs[qsb+qss1],qs[qsb+2*qss1],qs[qsb+3*qss1]);
                    float4 sv=pf_f4(qsv);
                    int64_t qBase=int64_t(b)*qx_strides[0]+head*128+first, qxs1=qx_strides[1];
                    bool vecQX=((qBase&3)==0)&&((qxs1&3)==0)&&((reinterpret_cast<ulong>(qx)&(sizeof(vec<T,4>)-1ul))==0ul);
                    for (int k=0;k<nTok;++k) {
                        int t=t0+k;
                        float4 v=pf_f4(pf_ld4(qx+qBase+int64_t(t)*qxs1, vecQX))*sv;
                        float f=pf_clip(simd_sum(pf_ssq4(v)), as_type<float>(QTHR), as_type<float>(CEPS));
                        float tv=(TAU!=0)?simd_shuffle(myTau, k):1.0f;
                        *(device vec<T,4>*)(qy+(int64_t(b)*L+t)*(HQ*128)+head*128+first)=pf_scale4<T>(v, f, TAU!=0, tv);
                    }
                    if (lane<nTok) {
                        int t=t0+lane;
                        sy[(int64_t(b)*L+t)*HQ+head]=sx[int64_t(b)*sx_strides[0]+int64_t(t)*sx_strides[1]+head];
                        int64_t rBase=int64_t(b)*rx_strides[0]+int64_t(t)*rx_strides[1]+head*16;
                        bool vecRX=((rBase&3)==0)&&((reinterpret_cast<ulong>(rx)&(sizeof(vec<T,4>)-1ul))==0ul);
                        int64_t rsb=head*rs_strides[0], rss1=rs_strides[1];
                        bool vecRS=(rss1==1&&((rsb&3)==0)&&((reinterpret_cast<ulong>(rs)&(sizeof(vec<S,4>)-1ul))==0ul));
                        float4 rv[4]; float tot=0.0f;
                        _Pragma("clang loop unroll(full)") for (int g=0;g<4;++g) {
                            vec<S,4> rsv=vecRS ? *(const device vec<S,4>*)(rs+rsb+g*4)
                                : vec<S,4>(rs[rsb+(g*4+0)*rss1],rs[rsb+(g*4+1)*rss1],rs[rsb+(g*4+2)*rss1],rs[rsb+(g*4+3)*rss1]);
                            float4 v=pf_f4(pf_ld4(rx+rBase+g*4, vecRX))*pf_f4(rsv);
                            rv[g]=v; tot=(v.x*v.x)+tot; tot=(v.y*v.y)+tot; tot=(v.z*v.z)+tot; tot=(v.w*v.w)+tot;
                        }
                        float f=pf_clip(tot, as_type<float>(RTHR), as_type<float>(CEPS));
                        int64_t rout=(int64_t(b)*L+t)*(HQ*16)+head*16;
                        _Pragma("clang loop unroll(full)") for (int g=0;g<4;++g)
                            *(device vec<T,4>*)(ry+rout+g*4)=pf_scale4<T>(rv[g], f, TAU!=0, myTau);
                    }
                } else {
                    int kv=s-HQ; bool isV=(kv>=HKV); int head=isV?(kv-HKV):kv;
                    const device T* x=isV?vx:kx; const device T* prev=isV?vprev:kprev;
                    const device TW* taps=isV?vtaps:ktaps; const device Q* dyn=isV?vdyn:kdyn;
                    device T* y=isV?vy:ky; device T* next=\#(historyPointer);
                    int64_t xs0=kx_strides[0], xs1=kx_strides[1];
                    int c0=head*128+lane*4; int64_t xb=int64_t(b)*xs0+c0;
                    bool vecX=((xb&3)==0)&&((xs1&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul);
                    int64_t pb=HAS_PREV?(int64_t(b)*kprev_strides[0]+c0):0, ps1=HAS_PREV?kprev_strides[1]:0;
                    bool vecP=HAS_PREV&&((pb&3)==0)&&((ps1&3)==0)&&((reinterpret_cast<ulong>(prev)&(sizeof(vec<T,4>)-1ul))==0ul);
                    constexpr int HM=K-1; float div=as_type<float>(DIV); float4 tap[K];
                    bool twOk=((reinterpret_cast<ulong>(taps)&(sizeof(vec<TW,4>)-1ul))==0ul);
                    if (DYN) {
                        _Pragma("clang loop unroll(full)") for (int j=0;j<K;++j) tap[j]=pf_f4(pf_ld4(taps+j*(HKV*128)+c0, twOk));
                    } else if (K==4 && twOk) {
                        float4 t0v=pf_f4(*(const device vec<TW,4>*)(taps+(c0+0)*4)), t1v=pf_f4(*(const device vec<TW,4>*)(taps+(c0+1)*4));
                        float4 t2v=pf_f4(*(const device vec<TW,4>*)(taps+(c0+2)*4)), t3v=pf_f4(*(const device vec<TW,4>*)(taps+(c0+3)*4));
                        tap[0]=float4(t0v.x,t1v.x,t2v.x,t3v.x); tap[1]=float4(t0v.y,t1v.y,t2v.y,t3v.y);
                        tap[2]=float4(t0v.z,t1v.z,t2v.z,t3v.z); tap[3]=float4(t0v.w,t1v.w,t2v.w,t3v.w);
                    } else {
                        _Pragma("clang loop unroll(full)") for (int j=0;j<K;++j)
                            tap[j]=float4(float(taps[(c0+0)*K+j]),float(taps[(c0+1)*K+j]),float(taps[(c0+2)*K+j]),float(taps[(c0+3)*K+j]));
                    }
                    vec<T,4> winT[HM];
                    _Pragma("clang loop unroll(full)") for (int h=0;h<HM;++h) {
                        int r=t0+h;
                        winT[h]=(r<HM)?(HAS_PREV?pf_ld4(prev+pb+int64_t(r)*ps1, vecP):vec<T,4>(T(0))):pf_ld4(x+xb+int64_t(r-HM)*xs1, vecX);
                    }
                    for (int t=t0;t<tEnd;++t) {
                        vec<T,4> xcur=pf_ld4(x+xb+int64_t(t)*xs1, vecX); float4 cur=pf_f4(xcur), acc;
                        if (DYN) {
                            int64_t db=int64_t(b)*kdyn_strides[0]+int64_t(t)*kdyn_strides[1]+head*K;
                            acc=cur*(tap[0]+float(dyn[db]));
                            _Pragma("clang loop unroll(full)") for (int j=1;j<K;++j) acc=acc+(pf_f4(winT[K-1-j])*(tap[j]+float(dyn[db+j])));
                        } else {
                            acc=pf_f4(winT[0])*tap[0];
                            _Pragma("clang loop unroll(full)") for (int j=1;j<HM;++j) acc=acc+(pf_f4(winT[j])*tap[j]);
                            acc=acc+(cur*tap[HM]);
                        }
                        float4 cv=(acc+cur)/div, v=float4(float(static_cast<T>(cv.x)),float(static_cast<T>(cv.y)),float(static_cast<T>(cv.z)),float(static_cast<T>(cv.w)));
                        float tot=simd_sum(pf_ssq4(v));
                        float f=isV?metal::precise::rsqrt(tot*as_type<float>(INV)+as_type<float>(NEPS)):pf_clip(tot, as_type<float>(KTHR), as_type<float>(CEPS));
                        *(device vec<T,4>*)(y+(int64_t(b)*L+t)*(HKV*128)+c0)=vec<T,4>(static_cast<T>(v.x*f),static_cast<T>(v.y*f),static_cast<T>(v.z*f),static_cast<T>(v.w*f));
                        _Pragma("clang loop unroll(full)") for (int j=0;j<HM-1;++j) winT[j]=winT[j+1];
                        winT[HM-1]=xcur;
                    }
                    if (tEnd==L) { _Pragma("clang loop unroll(full)") for (int r=0;r<HM;++r) *(device vec<T,4>*)(next+(int64_t(b)*HM+r)*(\#(historyChannels))+c0)=winT[r]; }
                }
                """#, header: header, ensureRowContiguous: false)
    }

    static let convolutionKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution", inputNames: ["x", "prev", "taps", "dyn"],
        outputNames: ["y"], source: convolutionSource, header: header, ensureRowContiguous: false)

    static let convolutionStateKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution_state", inputNames: ["x", "prev", "taps", "dyn"],
        outputNames: ["y", "next"],
        source: convolutionSource + #"""
            if (tEnd==L) { _Pragma("clang loop unroll(full)") for (int r=0;r<HM;++r) *(device vec<T,4>*)(next+(int64_t(b)*HM+r)*(H*128)+c0)=winT[r]; }
            """#, header: header, ensureRowContiguous: false)

    static let convolutionSource = #"""
        #pragma clang fp contract(off)
        int lane=int(thread_index_in_simdgroup), L=x_shape[1], B=x_shape[0], chunks=(L+BT-1)/BT;
        int sg=int(threadgroup_position_in_grid.x)*NSG+int(simdgroup_index_in_threadgroup);
        if (sg>=B*chunks*H) return;
        int head=sg%H, bc=sg/H, b=bc/chunks, chunk=bc-b*chunks, t0=chunk*BT, tEnd=min(L,t0+BT), c0=head*128+lane*4;
        int64_t xb=int64_t(b)*x_strides[0]+c0, xs1=x_strides[1];
        bool vecX=((xb&3)==0)&&((xs1&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul);
        constexpr int HM=K-1; float div=as_type<float>(DIV); float4 tap[K];
        if (DYN) {
            int64_t ts0=taps_strides[0], ts1=taps_strides[1];
            _Pragma("clang loop unroll(full)") for (int j=0;j<K;++j) {
                int64_t tb=int64_t(j)*ts0+int64_t(c0)*ts1;
                tap[j]=float4(float(taps[tb]),float(taps[tb+ts1]),float(taps[tb+2*ts1]),float(taps[tb+3*ts1]));
            }
        } else {
            int64_t ts0=taps_strides[0], ts2=taps_strides[2];
            _Pragma("clang loop unroll(full)") for (int j=0;j<K;++j) {
                int64_t tj=int64_t(j)*ts2;
                tap[j]=float4(float(taps[int64_t(c0+0)*ts0+tj]),float(taps[int64_t(c0+1)*ts0+tj]),float(taps[int64_t(c0+2)*ts0+tj]),float(taps[int64_t(c0+3)*ts0+tj]));
            }
        }
        vec<T,4> winT[HM]; float4 winF[HM];
        _Pragma("clang loop unroll(full)") for (int h=0;h<HM;++h) {
            int r=t0+h;
            if (r<HM) {
                if (HAS_PREV) {
                    int64_t pb=int64_t(b)*prev_strides[0]+int64_t(r)*prev_strides[1], ps2=prev_strides[2];
                    float4 pf=float4(float(prev[pb+int64_t(c0+0)*ps2]),float(prev[pb+int64_t(c0+1)*ps2]),float(prev[pb+int64_t(c0+2)*ps2]),float(prev[pb+int64_t(c0+3)*ps2]));
                    winF[h]=pf; winT[h]=vec<T,4>(static_cast<T>(pf.x),static_cast<T>(pf.y),static_cast<T>(pf.z),static_cast<T>(pf.w));
                } else { winF[h]=float4(0.0f); winT[h]=vec<T,4>(T(0)); }
            } else { vec<T,4> pv=pf_ld4(x+xb+int64_t(r-HM)*xs1, vecX); winT[h]=pv; winF[h]=pf_f4(pv); }
        }
        for (int t=t0;t<tEnd;++t) {
            vec<T,4> xcur=pf_ld4(x+xb+int64_t(t)*xs1, vecX); float4 cur=pf_f4(xcur), acc;
            if (DYN) {
                int64_t db=int64_t(b)*dyn_strides[0]+int64_t(t)*dyn_strides[1]+int64_t(head*K)*dyn_strides[2], ds2=dyn_strides[2];
                acc=cur*(tap[0]+float(dyn[db]));
                _Pragma("clang loop unroll(full)") for (int j=1;j<K;++j) acc=acc+(winF[K-1-j]*(tap[j]+float(dyn[db+int64_t(j)*ds2])));
            } else {
                acc=winF[0]*tap[0];
                _Pragma("clang loop unroll(full)") for (int j=1;j<HM;++j) acc=acc+(winF[j]*tap[j]);
                acc=acc+(cur*tap[HM]);
            }
            float4 cv=(acc+cur)/div, v=float4(float(static_cast<T>(cv.x)),float(static_cast<T>(cv.y)),float(static_cast<T>(cv.z)),float(static_cast<T>(cv.w)));
            float tot=simd_sum(pf_ssq4(v));
            float f=(TAIL==0)?pf_clip(tot, as_type<float>(TV), as_type<float>(CEPS)):metal::precise::rsqrt(tot*as_type<float>(INV)+as_type<float>(TV));
            *(device vec<T,4>*)(y+(int64_t(b)*L+t)*(H*128)+c0)=vec<T,4>(static_cast<T>(v.x*f),static_cast<T>(v.y*f),static_cast<T>(v.z*f),static_cast<T>(v.w*f));
            _Pragma("clang loop unroll(full)") for (int j=0;j<HM-1;++j) { winT[j]=winT[j+1]; winF[j]=winF[j+1]; }
            winT[HM-1]=xcur; winF[HM-1]=cur;
        }
        """#
}
