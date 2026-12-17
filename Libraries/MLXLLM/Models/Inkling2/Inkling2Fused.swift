// Compiled elementwise chains for Inkling 2. Each closure traces the same ops,
// dtypes and order as the plain path in Inkling2Math and the conv modules, so
// results are unchanged; compilation only stops materializing intermediates
// and merges their launches.
import Foundation
import MLX
import MLXLMCommon

enum Inkling2Fused {
    /// `DARKBLOOM_INKLING2_FUSED=0` restores the plain op-by-op graphs.
    static let enabled: Bool = Inkling2Env.bool("DARKBLOOM_INKLING2_FUSED", default: true)

    /// `DARKBLOOM_INKLING2_CONCAT_PROJECTIONS=0` keeps the separate attention
    /// projections at `prepare()` (no concatenated row-exact buffers).
    static let concatenatedProjections: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CONCAT_PROJECTIONS", default: true)

    /// Test hook: overrides `concatenatedProjections` at run time for the
    /// current task (the buffers themselves are built by `prepare()`).
    @TaskLocal static var concatenationOverride: Bool? = nil
    /// Whether prepared concatenated products are used. Independent of
    /// `active`: concatenation changes which products run, compilation only
    /// how elementwise chains are launched.
    static var concatenationActive: Bool { concatenationOverride ?? concatenatedProjections }

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    /// Opt-in switch (`DARKBLOOM_INKLING2_LUT_SWIGLU=1`) enabling the 65,536-entry
    /// BF16 SwiGLU LUT kernel (`512 KiB` per `(gateCap, upCap)` pair).
    /// Default OFF so unbudgeted resident GPU buffers stay at `0 B` unless opted in.
    static let lutSwiGLUKey = "DARKBLOOM_INKLING2_LUT_SWIGLU"
    static let lutSwiGLUEnabled: Bool = Inkling2Env.bool(lutSwiGLUKey, default: false)
    @TaskLocal static var lutSwiGLUOverride: Bool? = nil
    static var lutSwiGLUActive: Bool { lutSwiGLUOverride ?? lutSwiGLUEnabled }

    typealias Function = @Sendable ([MLXArray]) -> [MLXArray]

    private final class Cache: @unchecked Sendable {
        let lock = NSLock()
        var functions: [String: Function] = [:]
        var actLUTs: [UInt64: (MLXArray, MLXArray)] = [:]
        var actLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
        func function(_ key: String, _ make: () -> Function) -> Function {
            lock.withLock {
                if let f = functions[key] { return f }
                let f = make()
                functions[key] = f
                return f
            }
        }
        func actLUT(gateCap: Float, upCap: Float) -> (MLXArray, MLXArray) {
            let key = (UInt64(gateCap.bitPattern) << 32) | UInt64(upCap.bitPattern)
            if let hit = lock.withLock({ actLUTs[key] }) { return hit }
            let all = MLXArray(Array(UInt16(0) ... UInt16.max), [65536]).view(dtype: .bfloat16)
                .asType(.float32)
            let gLut = Inkling2Math.softcap(all, gateCap) * sigmoid(all)
            let uLut = Inkling2Math.softcap(all, upCap)
            eval(gLut, uLut)
            return lock.withLock {
                if let hit = actLUTs[key] { return hit }
                actLUTs[key] = (gLut, uLut)
                return (gLut, uLut)
            }
        }
        func actLaunch(total: Int) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let l = actLaunches[total] { return l }
                if actLaunches.count >= 512 { actLaunches.removeAll() }
                let threads = (total + 3) / 4
                let l = Inkling2Fused.expertActLUTKernel.prepare(
                    grid: (((threads + 255) / 256) * 256, 1, 1),
                    threadGroup: (256, 1, 1),
                    outputShapes: [[total]], outputDTypes: [.bfloat16])
                actLaunches[total] = l
                return l
            }
        }
        func invalidateLUTs() {
            lock.withLock {
                actLUTs.removeAll()
                actLaunches.removeAll()
            }
        }
        var cachedLUTCount: Int {
            lock.withLock { actLUTs.count }
        }
    }
    private static let cache = Cache()

    /// Evicts cached BF16 SwiGLU LUT arrays and launches (called on model teardown
    /// and `invalidateDecodeProjections()`).
    static func invalidateLUTs() {
        cache.invalidateLUTs()
    }

    static var cachedLUTCount: Int {
        cache.cachedLUTCount
    }

    /// 0-ULP BF16 interleaved softcapped SwiGLU via cached exact GPU-built 65536-entry LUTs
    /// (12 GPR, 0 B spill on `g17s`/`g15d`, eliminates BF16->FP32 copy + strided SFU graph).
    private static let expertActLUTKernel = MLXFast.metalKernel(
        name: "inkling2_fused_expert_act_lut",
        inputNames: ["x", "gLut", "uLut"], outputNames: ["y"],
        source: #"""
            #pragma clang fp contract(off)
            const size_t total=size_t(x_shape[0])>>1, o=size_t(thread_position_in_grid.x)*4;
            if (o>=total) return;
            if (o+4<=total&&((reinterpret_cast<ulong>(x)&15ul)==0ul)&&((reinterpret_cast<ulong>(y)&7ul)==0ul)) {
            const uint4 xv=*(const device uint4*)(x+o*2);
            *(device bfloat4*)(y+o)=bfloat4(
            bfloat(gLut[xv.x&0xFFFFu]*uLut[xv.x>>16]), bfloat(gLut[xv.y&0xFFFFu]*uLut[xv.y>>16]),
            bfloat(gLut[xv.z&0xFFFFu]*uLut[xv.z>>16]), bfloat(gLut[xv.w&0xFFFFu]*uLut[xv.w>>16]));
            } else {
            const size_t end=min(o+4,total);
            for (size_t i=o; i<end; ++i) y[i]=bfloat(gLut[as_type<ushort>(x[i*2])]*uLut[as_type<ushort>(x[i*2+1])]);
            }
            """#,
        ensureRowContiguous: true)

    static func call(
        _ key: String, shapeless: Bool, _ inputs: [MLXArray], _ body: @escaping Function
    )
        -> [MLXArray]
    {
        cache.function(key) { MLX.compile(shapeless: shapeless, body) }(inputs)
    }

    static func unweightedRMSNorm(_ x: MLXArray, eps: Float) -> MLXArray {
        call("unorm:\(eps)", shapeless: true, [x]) { a in
            [Inkling2Math.plainUnweightedRMSNorm(a[0], eps: eps)]
        }[0]
    }

    static func weightedRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        call("wnorm:\(eps)", shapeless: true, [x, weight]) { a in
            [a[1].asType(.float32) * Inkling2Math.plainUnweightedRMSNorm(a[0], eps: eps)]
        }[0]
    }

    static func l2Clip(_ x: MLXArray, threshold: Float) -> MLXArray {
        call("clip:\(threshold)", shapeless: true, [x]) { a in
            [Inkling2Math.plainL2Clip(a[0], threshold: threshold)]
        }[0]
    }

    /// `clip(x.f32 * scale.f32).asType(x.dtype)`.
    static func scaledClip(_ x: MLXArray, scale: MLXArray, threshold: Float) -> MLXArray {
        call("sclip:\(threshold):\(x.dtype)", shapeless: true, [x, scale]) { a in
            [
                Inkling2Math.plainL2Clip(
                    a[0].asType(.float32) * a[1].asType(.float32), threshold: threshold
                ).asType(a[0].dtype)
            ]
        }[0]
    }

    /// Static short convolution: `(y, next)` for `previous` `[B, k-1, C]`,
    /// `x` `[B, L, C]` and FP32 `taps` `[C, k]`.
    static func shortConvolution(_ previous: MLXArray, _ x: MLXArray, taps: MLXArray)
        -> (MLXArray, MLXArray)
    {
        let r = call("sconv:\(x.dtype)", shapeless: false, [previous, x, taps]) { a in
            let (previous, x, taps) = (a[0], a[1], a[2])
            let (l, kernel) = (x.dim(1), taps.dim(1))
            let context = concatenated(
                [previous.asType(.float32), x.asType(.float32)], axis: 1)
            var out = context[0..., 0 ..< l, 0...] * taps[0..., 0]
            for j in 1 ..< kernel {
                out = out + context[0..., j ..< (j + l), 0...] * taps[0..., j]
            }
            let y = (out + x.asType(.float32)) / sqrt(Float(kernel + 1))
            let next = concatenated([previous, x], axis: 1)[0..., l ..< (l + kernel - 1), 0...]
            return [y.asType(x.dtype), next]
        }
        return (r[0], r[1])
    }

    /// Dynamic short convolution tail: `taps` `[B, L, H, C/H, k]` FP32.
    static func dynamicConvolution(_ previous: MLXArray, _ x: MLXArray, taps: MLXArray)
        -> (MLXArray, MLXArray)
    {
        let r = call("dconv:\(x.dtype)", shapeless: false, [previous, x, taps]) { a in
            let (previous, x, taps) = (a[0], a[1], a[2])
            let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
            let kernel = taps.dim(-1)
            let context = concatenated(
                [previous.asType(.float32), x.asType(.float32)], axis: 1)
            var out: MLXArray? = nil
            for lag in 0 ..< kernel {
                let start = kernel - 1 - lag
                let window = context[0..., start ..< (start + l), 0...]
                let term = window * taps[.ellipsis, lag].reshaped(b, l, c)
                out = out.map { $0 + term } ?? term
            }
            let y = (out! + x.asType(.float32)) / sqrt(Float(2 * kernel + 1))
            let next = concatenated([previous, x], axis: 1)[0..., l ..< (l + kernel - 1), 0...]
            return [y.asType(x.dtype), next]
        }
        return (r[0], r[1])
    }

    /// `(1 - tanh(f)) * h + tanh(g) * m`, FP32.
    static func messageGateTail(_ h: MLXArray, _ m: MLXArray, f: MLXArray, g: MLXArray)
        -> MLXArray
    {
        call("mgate", shapeless: true, [h, m, f, g]) { a in
            [(1 - tanh(a[2])) * a[0] + tanh(a[3]) * a[1]]
        }[0]
    }

    /// `(attended.f32 * sigmoid(gate.f32)).asType(attended.dtype)`.
    static func outputGate(_ attended: MLXArray, gate: MLXArray) -> MLXArray {
        call("ogate:\(attended.dtype)", shapeless: true, [attended, gate]) { a in
            [(a[0].asType(.float32) * sigmoid(a[1].asType(.float32))).asType(a[0].dtype)]
        }[0]
    }

    /// Softcapped SwiGLU on interleaved gate/up rows, cast to `dtype`.
    static func expertActivation(
        _ gateUp: MLXArray, gateCap: Float, upCap: Float, dtype: DType
    ) -> MLXArray {
        if lutSwiGLUActive, gateUp.dtype == .bfloat16, dtype == .bfloat16, gateUp.ndim >= 2,
            gateUp.dim(-1) % 2 == 0, gateUp.size > 0
        {
            var outShape = gateUp.shape
            outShape[outShape.count - 1] /= 2
            let total = gateUp.size / 2
            let (gLut, uLut) = cache.actLUT(gateCap: gateCap, upCap: upCap)
            return cache.actLaunch(total: total)([gateUp.reshaped(gateUp.size), gLut, uLut])[0]
                .reshaped(outShape)
        }
        return call("act:\(gateCap):\(upCap):\(dtype)", shapeless: false, [gateUp]) { a in
            let x = a[0].asType(.float32)
            let gate = x[.ellipsis, .stride(from: 0, by: 2)]
            let up = x[.ellipsis, .stride(from: 1, by: 2)]
            return [
                (Inkling2Math.softcap(gate, gateCap) * sigmoid(gate)
                    * Inkling2Math.softcap(up, upCap)).asType(dtype)
            ]
        }[0]
    }

    /// Block attention residual over `blocks ++ [partial]` (see `plainAttentionResidual`).
    static func attentionResidual(
        queries: MLXArray, blocks: [MLXArray], partial: MLXArray
    ) -> MLXArray {
        let count = blocks.count
        return call("mix:\(count)", shapeless: false, [queries] + blocks + [partial]) { a in
            [
                plainAttentionResidual(
                    queries: a[0], blocks: Array(a[1 ..< (1 + count)]), partial: a[1 + count])
            ]
        }[0]
    }

    /// FP32 weighted sum over the expert axis, cast to `dtype`.
    static func expertCombine(_ perExpert: MLXArray, weights: MLXArray, dtype: DType) -> MLXArray {
        call("combine:\(dtype)", shapeless: true, [perExpert, weights]) { a in
            [
                (a[0].asType(.float32) * a[1].expandedDimensions(axis: -1)).sum(axis: -2).asType(
                    dtype)
            ]
        }[0]
    }
}
