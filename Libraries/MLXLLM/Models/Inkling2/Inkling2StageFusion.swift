// Inkling 2 layer stages between the matmuls as single kernels.
// Reference: transformers PR 51050 `modeling_inkling2_loop.py` (Apache-2.0).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Chains of a layer application that are not matmuls, one kernel each: the
/// post-attention and post-MLP short convolutions with the residual add (and
/// cast) that follows them, and a message gate's FP32 products with their
/// tail. Each replaces casts, concatenates and compiled elementwise kernels
/// that pass over `[tokens, hidden]` arrays several times.
///
/// Bit-identical to those chains: the kernels perform the same FP32
/// operations on the same operands in the same order and round to the model
/// dtype where the chains do. The gate products keep the fold of
/// `Inkling2ExactFP32` (from zero, one `fma` per term, k ascending).
enum Inkling2StageFusion {
    static let messageGateNormSyTgLimit = Inkling2PrefillSwitches.nonNAXThreadgroupLimit

    static func envFlag(
        _ name: String,
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(name, default: true, environment: environment)
    }

    /// `DARKBLOOM_INKLING2_STAGE_FUSION=0` keeps the chains.
    static let enabled: Bool = envFlag(Inkling2PrefillSwitches.stageFusionKey)
    /// `DARKBLOOM_INKLING2_SIGMOID_LUT=0` evaluates `metal::precise::exp` in BF16 `outputGate` instead of the 0-ULP 65,536-entry table.
    static let sigmoidLutEnabled: Bool = envFlag("DARKBLOOM_INKLING2_SIGMOID_LUT")
    /// `DARKBLOOM_INKLING2_CONV_PREFILL_STREAM=0` keeps `convolutionKernel`.
    static let convPrefillStreamEnabled: Bool = envFlag("DARKBLOOM_INKLING2_CONV_PREFILL_STREAM")
    static let convPrefillTile = {
        let value = Inkling2Env.int("DARKBLOOM_INKLING2_CONV_PREFILL_BT", default: 8)
        return (1 ... 32).contains(value) ? value : 8
    }()
    /// `DARKBLOOM_INKLING2_CONV_PREFILL_TG` (32, 64, ..., 1024): prompt conv threadgroup width.
    /// Default 64 = 1017714; #368 used 32. Same bits either way.
    static let convPrefillThreads: Int = {
        let value = Inkling2Env.int("DARKBLOOM_INKLING2_CONV_PREFILL_TG", default: 64)
        return (32 ... 1024).contains(value) && value % 32 == 0 ? value : 64
    }()
    /// `DARKBLOOM_INKLING2_CONV_PREFILL_PAIR=1` turns on #368's paired-lane `uint4` BF16 conv
    /// loads and stores. Default off = 1017714's per-lane `vec4` access. Same bits.
    static let convPrefillPairEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CONV_PREFILL_PAIR", default: false)
    private static let convPrefillPairExpr = convPrefillPairEnabled ? "true" : "false"
    /// `DARKBLOOM_INKLING2_RMSNORM_CAST_FUSE=0` keeps `norm(x).asType(dtype)`.
    static let rmsNormCastFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_RMSNORM_CAST_FUSE")
    /// `DARKBLOOM_INKLING2_MSGGATE_NORM_FUSE=0` keeps separate `messageGate` + `rmsNormCast`.
    static let messageGateNormFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MSGGATE_NORM_FUSE")
    /// `DARKBLOOM_INKLING2_RMSNORM_SIMDS18=1` uses #368's 18-simdgroup `rmsNormCast` /
    /// `rmsNormCast3` threadgroups in prompt steps too. Default: prompt steps
    /// (`Inkling2PrefillStep.active`) take 1017714's 9 simdgroups, and decode / verify keeps #368's 18.
    /// Same bits either way.
    static let rmsNormSimds18Enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_RMSNORM_SIMDS18", default: false)
    static var rmsNormSimds18: Bool { rmsNormSimds18Enabled || !Inkling2PrefillStep.active }
    /// `DARKBLOOM_INKLING2_MG_REINDEX=0` disables reindexed `makeFactoredStagedBody` threadgroup tiles
    /// (`sg[k8][row]` and `swf/swg[k8][j][tx]`; same footprint & `uint4` loads, 0-ULP, default ON).
    static let mgReindexEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_MG_REINDEX", default: true)
    /// `DARKBLOOM_INKLING2_MSGGATE_QFAST=0` disables `q = tgid.x % 3` in `msggate_fact3`
    /// so the 3 gates share `(h, s0, s1)` in L2 (default ON, 0-ULP).
    static let msgGateQFastEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_MSGGATE_QFAST", default: true)

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// Off with the plain op-by-op graphs (`DARKBLOOM_INKLING2_FUSED=0`).
    static var active: Bool { (override ?? enabled) && Inkling2Fused.active }

    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    /// What follows the convolution output `y` (in the input's dtype).
    enum Tail {
        /// `y.asType(.float32)`.
        case widened
        /// `other.asType(.float32) + y.asType(.float32)`, FP32.
        case added(MLXArray)
        /// `(residual + y.asType(.float32)).asType(dtype)`; `residual` FP32.
        case residual(MLXArray, DType)
    }

    /// `module(x, state:)` then `tail`, for `x` `[B, L, C]`: the tail's output
    /// `[B, L, C]` and the next state `[B, kernel - 1, C]`, which is stored as
    /// the layer stores it. Nil, with nothing stored, when not covered.
    static func convolution(
        _ module: Inkling2ShortConvolution, _ x: MLXArray, tail: Tail, slot: Int,
        kind: Inkling2ConvKind, state: Inkling2StepState
    ) -> (output: MLXArray, next: MLXArray)? {
        guard active, x.ndim == 3, floatTypes.contains(x.dtype) else { return nil }
        let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
        let kernel = module.kernel
        guard kernel >= 2, b * l > 0, module.weight.size == c * kernel else { return nil }

        let other: MLXArray
        let outputType: DType
        let tailCode: Int
        switch tail {
        case .widened:
            (other, outputType, tailCode) = (constants.floats, .float32, 0)
        case .added(let value):
            guard value.shape == x.shape, floatTypes.contains(value.dtype) else { return nil }
            (other, outputType, tailCode) = (value, .float32, 1)
        case .residual(let value, let dtype):
            guard value.shape == x.shape, value.dtype == .float32, floatTypes.contains(dtype)
            else { return nil }
            (other, outputType, tailCode) = (value, dtype, 2)
        }

        let stored = state.convState(slot: slot, kind)
        let hasPrev = stored != nil
        if let stored {
            guard stored.shape == [b, kernel - 1, c], stored.dtype == x.dtype else { return nil }
        }
        let previous = stored ?? constants.dummy(x.dtype)
        guard floatTypes.contains(module.weight.dtype) else { return nil }

        let baseTpl: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("TW", module.weight.dtype), ("O", other.dtype), ("Y", outputType),
            ("K", kernel), ("TAIL", tailCode), ("HAS_PREV", hasPrev),
            ("DIV", bits(sqrt(Float(kernel + 1)))),
        ]
        if convPrefillStreamEnabled, l >= 16, c >= 8, c % 4 == 0, kernel <= 8 {
            let bt = convPrefillTile
            let threads = convPrefillThreads
            let chunks = (l + bt - 1) / bt
            let key = Key(
                kind: 3, types: [x.dtype, module.weight.dtype, other.dtype, outputType],
                values: [kernel, b, l, c, tailCode, hasPrev ? 1 : 0, bt])
            let launch = launches.launch(key) {
                convolutionPrefillKernel.prepare(
                    template: baseTpl + [("BT", bt)],
                    grid: ((c / 4 + threads - 1) / threads * threads, chunks * b, 1),
                    threadGroup: (threads, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]],
                    outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, module.weight, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }
        let taps =
            (module.weight.ndim == 3 && module.weight.dim(0) == c && module.weight.dim(1) == 1
                && module.weight.dim(2) == kernel)
            ? module.weight : module.weight.reshaped(c, 1, kernel)
        let tpt = l >= 16 ? 16 : 1
        let strips = (l + tpt - 1) / tpt
        let key = Key(
            kind: 0, types: [x.dtype, taps.dtype, other.dtype, outputType],
            values: [kernel, b, l, c, tailCode, hasPrev ? 1 : 0])
        let launch = launches.launch(key) {
            convolutionKernel.prepare(
                template: baseTpl + [("TPT", tpt)],
                grid: (((c + 3) / 4 + 63) / 64 * 64, (b * strips + 3) / 4 * 4, 1),
                threadGroup: (64, 4, 1), outputShapes: [[b, l, c], [b, kernel - 1, c]],
                outputDTypes: [outputType, x.dtype])
        }
        let out = launch([x, previous, taps, other])
        state.setConvState(slot: slot, kind, out[1], input: x)
        return (out[0], out[1])
    }

    /// Single-pass `norm(x).asType(dtype)` matching MLX's `row_reduce` tree, or compiled cast.
    static func rmsNormCast(_ norm: Inkling2RMSNorm, _ x: MLXArray, dtype: DType) -> MLXArray {
        guard active, rmsNormCastFuseEnabled else { return norm(x).asType(dtype) }
        let w = norm.weight
        if x.ndim == 3, x.strides[2] == 1, w.ndim == 1, w.strides[0] == 1,
            floatTypes.contains(x.dtype), floatTypes.contains(w.dtype), floatTypes.contains(dtype)
        {
            let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
            if b * l > 0, c > 1024, c <= 4096, c % 128 == 0, w.dim(0) == c {
                let ng = c / 128
                let simds =
                    (rmsNormSimds18 && ng <= 18)
                    ? ng : ((ng % 9 == 0 && ng <= 36) ? 9 : (ng <= 8 ? ng : 8))
                let tg = simds * 32
                let (epsB, invB) = (bits(norm.eps), bits(Float(1.0 / Double(c))))
                let key = Key(
                    kind: 4, types: [x.dtype, w.dtype, dtype], values: [b, l, c, epsB, simds])
                let launch = launches.launch(key) {
                    rmsNormCastKernel.prepare(
                        template: [
                            ("T", x.dtype), ("W", w.dtype), ("Y", dtype), ("C", c),
                            ("SIMDS", simds), ("INV_C", invB), ("EPS", epsB),
                        ],
                        grid: (tg, b * l, 1), threadGroup: (tg, 1, 1),
                        outputShapes: [[b, l, c]], outputDTypes: [dtype])
                }
                return launch([x, w])[0]
            }
        }
        guard dtype != .float32 else { return norm(x) }
        let eps = norm.eps
        return Inkling2Fused.call("wnorm-cast:\(eps):\(dtype)", shapeless: true, [x, w]) { a in
            [
                (a[1].asType(.float32) * Inkling2Math.plainUnweightedRMSNorm(a[0], eps: eps))
                    .asType(dtype)
            ]
        }[0]
    }

    /// 0-ULP exact `ink2_sigmoid(float(bfloat))` table over all 65,536 BF16 bit patterns (`256 KiB`),
    /// computed once on GPU with the exact `1 / (1 + metal::precise::exp(abs(x)))` formula.
    private static let sigmoidTableBuildKernel = MLXFast.metalKernel(
        name: "inkling2_stage_sigmoid_lut_build",
        inputNames: ["dummy"],
        outputNames: ["lut"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= 65536u) return;
            const float x = float(as_type<bfloat>(ushort(i)));
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            lut[i] = x < 0.0f ? y : 1.0f - y;
            """)

    private final class SigmoidTableCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cached: MLXArray? = nil

        func table() -> MLXArray {
            lock.withLock {
                if let cached { return cached }
                let d = MLXArray([UInt32(0)], [1])
                let t = Inkling2StageFusion.sigmoidTableBuildKernel(
                    [d], grid: (65536, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[65536]], outputDTypes: [.float32])[0]
                eval(t)
                cached = t
                return t
            }
        }

        func invalidate() {
            lock.withLock { cached = nil }
        }
    }

    private static let sigmoidTableCache = SigmoidTableCache()

    static var sigmoidTable: MLXArray { sigmoidTableCache.table() }

    static func invalidateSigmoidTable() {
        sigmoidTableCache.invalidate()
    }

    /// `(attended.f32 * sigmoid(gate.f32)).asType(attended.dtype)` for 3D
    /// inputs with unit inner stride (e.g. strided concatenated `gate` slices).
    static func outputGate(_ attended: MLXArray, gate: MLXArray) -> MLXArray? {
        guard active, attended.ndim == 3, gate.ndim == 3, attended.shape == gate.shape,
            attended.dtype == gate.dtype, floatTypes.contains(attended.dtype),
            attended.strides[2] == 1, gate.strides[2] == 1, attended.size > 0
        else { return nil }
        let (b, l, c) = (attended.dim(0), attended.dim(1), attended.dim(2))
        if sigmoidLutEnabled && attended.dtype == .bfloat16 {
            let key = Key(kind: 12, types: [attended.dtype], values: [b, l, c])
            let launch = launches.launch(key) {
                outputGateLutKernel.prepare(
                    grid: (((c + 511) / 512) * 64, ((b * l + 3) / 4) * 4, 1),
                    threadGroup: (64, 4, 1),
                    outputShapes: [[b, l, c]], outputDTypes: [.bfloat16])
            }
            return launch([attended, gate, sigmoidTable])[0]
        }
        let key = Key(kind: 2, types: [attended.dtype], values: [b, l, c])
        let launch = launches.launch(key) {
            outputGateKernel.prepare(
                template: [("T", attended.dtype)],
                grid: (((c + 511) / 512) * 64, ((b * l + 3) / 4) * 4, 1),
                threadGroup: (64, 4, 1),
                outputShapes: [[b, l, c]], outputDTypes: [attended.dtype])
        }
        return launch([attended, gate])[0]
    }

    /// A message gate after its rank-`r` input `g`: the FP32 products with
    /// `fused` = `[forget; gain]` (`[2 * hidden, r]`, FP32 or exact BF16), then
    /// `(1 - tanh(f)) * h + tanh(g) * m`. `g` `[..., r]`, `h` and `m`
    /// `[..., hidden]`, all FP32. Returns `h`'s shape in FP32, or nil when the
    /// chain would not take `Inkling2ExactFP32`'s kernel and the compiled tail.
    static func messageGate(_ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray)
        -> MLXArray?
    {
        guard active, !Inkling2RowExact.active, Inkling2ExactFP32.active, fused.ndim == 2,
            g.dtype == .float32, fused.dtype == .float32 || fused.dtype == .bfloat16,
            h.dtype == .float32, m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        guard fused.dim(0) == 2 * hidden, fused.dim(0) >= 16, h.dim(-1) == hidden,
            g.dim(-1) == rank, rank > 0, rows > 0, g.size == rows * rank
        else { return nil }
        let weight = Inkling2ExactFP32.exactWeight(fused)
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let g2 = view2D(g, cols: rank)
        let h2 = view2D(h, cols: hidden)
        let m2 = view2D(m, cols: hidden)
        let key = Key(kind: 1, types: [weight.dtype], values: [rows, hidden, rank])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [("WT", weight.dtype)],
                grid: (((hidden + 31) / 32) * 32, ((rows + 31) / 32) * 8, 1),
                threadGroup: (32, 8, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        let y = launch([g2, weight, h2, m2])[0]
        return y.reshaped(h.shape)
    }

    /// Fused `messageGate` + `rmsNormCast` taking BF16/FP32 `g` directly (eliminating
    /// `g.asType(.float32)`, FP32 intermediate `[rows, hidden]`, and `rmsNormCast` dispatch).
    /// 0-ULP bit-identical to `messageGate` + `rmsNormCast`.
    static func messageGateNormCast(
        _ g: MLXArray, wf: MLXArray, wg: MLXArray, h: MLXArray, m: MLXArray,
        norm: Inkling2RMSNorm, dtype: DType
    ) -> MLXArray? {
        guard active, messageGateNormFuseEnabled, rmsNormCastFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active,
            wf.ndim == 2, wg.ndim == 2, wf.shape == wg.shape,
            floatTypes.contains(g.dtype), h.dtype == .float32, m.dtype == .float32,
            h.shape == m.shape, floatTypes.contains(dtype),
            norm.weight.ndim == 1, floatTypes.contains(norm.weight.dtype)
        else { return nil }
        let hidden = wf.dim(0)
        let rank = wf.dim(1)
        let rows = h.size / max(h.dim(-1), 1)
        guard hidden > 1024, hidden <= 4096, hidden % 128 == 0,
            norm.weight.dim(0) == hidden, h.dim(-1) == hidden, g.dim(-1) == rank,
            rank > 0, rank <= 128, rank % 4 == 0, rows > 0, g.size == rows * rank,
            norm.weight.strides == [1]
        else { return nil }
        let ng = hidden / 128
        let simds = (ng % 9 == 0 && ng <= 36) ? 9 : (ng <= 8 ? ng : 8)
        guard ng % simds == 0 else { return nil }
        let wfe = Inkling2ExactFP32.exactWeight(wf)
        let wge = Inkling2ExactFP32.exactWeight(wg)
        guard wfe.dtype == wge.dtype, wfe.dtype == .bfloat16 || wfe.dtype == .float32,
            wfe.strides == [rank, 1], wge.strides == [rank, 1]
        else { return nil }
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let g2 = view2D(g, cols: rank)
        let h2 = view2D(h, cols: hidden)
        let m2 = view2D(m, cols: hidden)
        guard g2.strides[1] == 1, h2.strides[1] == 1, m2.strides[1] == 1 else { return nil }
        if rows >= 32, rank == 64, g2.dtype == .bfloat16, wfe.dtype == .bfloat16,
            g2.strides == [64, 1]
        {
            let s1Key = Key(kind: 6, types: [.bfloat16], values: [rows, hidden])
            let s1Launch = launches.launch(s1Key) {
                messageGateStagedKernel.prepare(
                    template: [("C", hidden)],
                    grid: (((hidden + 31) / 32) * 32, ((rows + 31) / 32) * 8, 1),
                    threadGroup: (32, 8, 1), outputShapes: [[rows, hidden]],
                    outputDTypes: [.float32])
            }
            let tmp = s1Launch([g2, wfe, wge, h2, m2])[0]
            return rmsNormCast(norm, tmp.reshaped(1, rows, hidden), dtype: dtype).reshaped(h.shape)
        }
        let bm = 4
        let tg = simds * 32
        let (epsB, invB) = (bits(norm.eps), bits(Float(1.0 / Double(hidden))))
        let key = Key(
            kind: 5, types: [g2.dtype, wfe.dtype, norm.weight.dtype, dtype],
            values: [rows, hidden, rank, epsB, simds])
        let launch = launches.launch(key) {
            messageGateNormKernel.prepare(
                template: [
                    ("GT", g2.dtype), ("WT", wfe.dtype), ("NW", norm.weight.dtype), ("Y", dtype),
                    ("C", hidden), ("K", rank), ("BM", bm), ("SIMDS", simds),
                    ("INV_C", invB), ("EPS", epsB),
                ],
                grid: (tg, (rows + bm - 1) / bm, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [dtype])
        }
        return launch([g2, wfe, wge, h2, m2, norm.weight])[0].reshaped(h.shape)
    }

    /// Fused 3-gate attention `messageGate` + `rmsNormCast` for prefill (`q, k, v` in 2 launches
    /// instead of 3, reading shared `h` / `messages` with zero strided slices, 0-ULP exact).
    static func messageGateNormCast3(
        _ g0: MLXArray, _ g1: MLXArray, _ g2: MLXArray,
        gates: (Inkling2MessageGate, Inkling2MessageGate, Inkling2MessageGate),
        h: MLXArray, sharedH: Bool, messages: MLXArray,
        norms: (Inkling2RMSNorm, Inkling2RMSNorm, Inkling2RMSNorm),
        dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard active, messageGateNormFuseEnabled, rmsNormCastFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active,
            messages.ndim == 4, messages.dim(0) == 1, messages.dim(2) >= 3,
            messages.dtype == .float32, messages.strides[3] == 1,
            h.dtype == .float32, floatTypes.contains(dtype)
        else { return nil }
        let rows = messages.dim(1)
        let hidden = messages.dim(3)
        guard rows >= 32, hidden > 1024, hidden <= 4096, hidden % 128 == 0 else { return nil }
        let ng = hidden / 128
        let simds =
            (rmsNormSimds18 && ng <= 18) ? ng : ((ng % 9 == 0 && ng <= 36) ? 9 : (ng <= 8 ? ng : 8))
        guard ng % simds == 0 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == rows, h.dim(2) == hidden,
                h.strides[2] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == rows, h.dim(2) >= 3, h.dim(3) == hidden,
                h.strides[3] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        }
        func gView(_ g: MLXArray) -> MLXArray? {
            guard g.dtype == .bfloat16, g.dim(-1) == 64, g.size == rows * 64 else { return nil }
            let v =
                (g.ndim == 2)
                ? g : ((g.ndim == 3 && g.dim(0) == 1) ? g.squeezed(axis: 0) : g.reshaped(rows, 64))
            return v.strides == [64, 1] ? v : nil
        }
        guard let gv0 = gView(g0), let gv1 = gView(g1), let gv2 = gView(g2) else { return nil }
        let wf0 = Inkling2ExactFP32.exactWeight(gates.0.forget)
        let wg0 = Inkling2ExactFP32.exactWeight(gates.0.gain)
        let wf1 = Inkling2ExactFP32.exactWeight(gates.1.forget)
        let wg1 = Inkling2ExactFP32.exactWeight(gates.1.gain)
        let wf2 = Inkling2ExactFP32.exactWeight(gates.2.forget)
        let wg2 = Inkling2ExactFP32.exactWeight(gates.2.gain)
        let ws = [wf0, wg0, wf1, wg1, wf2, wg2]
        guard
            ws.allSatisfy({
                $0.dtype == .bfloat16 && $0.shape == [hidden, 64] && $0.strides == [64, 1]
            })
        else { return nil }
        let w0 = norms.0.weight
        let w1 = norms.1.weight
        let w2 = norms.2.weight
        let eps = norms.0.eps
        guard norms.1.eps == eps, norms.2.eps == eps,
            floatTypes.contains(w0.dtype), w1.dtype == w0.dtype, w2.dtype == w0.dtype,
            w0.shape == [hidden], w1.shape == [hidden], w2.shape == [hidden],
            w0.strides == [1], w1.strides == [1], w2.strides == [1]
        else { return nil }
        let mView = messages.squeezed(axis: 0)
        let s1Key = Key(kind: 7, types: [.bfloat16], values: [rows, hidden, sharedH ? 1 : 0])
        let s1Launch = launches.launch(s1Key) {
            messageGateStaged3Kernel.prepare(
                template: [("C", hidden), ("SHARED_H", sharedH)],
                grid: (((hidden + 31) / 32) * 32, ((rows + 31) / 32) * 8, 1),
                threadGroup: (32, 8, 1),
                outputShapes: [[rows, hidden], [rows, hidden], [rows, hidden]],
                outputDTypes: [.float32, .float32, .float32])
        }
        let tmp = s1Launch([gv0, gv1, gv2, wf0, wg0, wf1, wg1, wf2, wg2, hView, mView])
        let (epsB, invB) = (bits(eps), bits(Float(1.0 / Double(hidden))))
        let s2Key = Key(kind: 8, types: [w0.dtype, dtype], values: [rows, hidden, epsB, simds])
        let s2Launch = launches.launch(s2Key) {
            rmsNormCast3Kernel.prepare(
                template: [
                    ("W", w0.dtype), ("Y", dtype), ("C", hidden), ("SIMDS", simds),
                    ("INV_C", invB), ("EPS", epsB),
                ],
                grid: (simds * 32, 3 * rows, 1), threadGroup: (simds * 32, 1, 1),
                outputShapes: [[rows, hidden], [rows, hidden], [rows, hidden]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let out = s2Launch([tmp[0], tmp[1], tmp[2], w0, w1, w2])
        return (
            out[0].reshaped(1, rows, hidden), out[1].reshaped(1, rows, hidden),
            out[2].reshaped(1, rows, hidden)
        )
    }

    /// Factored 1-gate (MLP) `messageGate` + `rmsNormCast` reading `(s0, s1, inv0, inv1, mw)` directly
    /// (0-ULP bit-identical `BM=64, BN=32` staged kernel on all GPUs).
    static func messageGateNormCastFactored(
        _ g: MLXArray, wf: MLXArray, wg: MLXArray, h: MLXArray,
        messages f: Inkling2FactoredMessages, qIndex: Int,
        norm: Inkling2RMSNorm, dtype: DType
    ) -> MLXArray? {
        guard active, messageGateNormFuseEnabled, rmsNormCastFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active,
            h.dtype == .float32, floatTypes.contains(dtype),
            g.dtype == .bfloat16, g.dim(-1) == 64,
            norm.weight.ndim == 1, norm.weight.strides == [1],
            floatTypes.contains(norm.weight.dtype)
        else { return nil }
        let rows = f.s0.dim(0)
        let hidden = f.s0.dim(1)
        guard rows >= 32, hidden == 2304, h.size == rows * hidden, g.size == rows * 64,
            norm.weight.dim(0) == hidden
        else { return nil }
        let wfe = Inkling2ExactFP32.exactWeight(wf)
        let wge = Inkling2ExactFP32.exactWeight(wg)
        guard wfe.dtype == .bfloat16, wge.dtype == .bfloat16,
            wfe.shape == [hidden, 64], wge.shape == [hidden, 64],
            wfe.strides == [64, 1], wge.strides == [64, 1]
        else { return nil }
        let g2 =
            (g.ndim == 2)
            ? g : ((g.ndim == 3 && g.dim(0) == 1) ? g.squeezed(axis: 0) : g.reshaped(rows, 64))
        let h2 =
            (h.ndim == 2)
            ? h : ((h.ndim == 3 && h.dim(0) == 1) ? h.squeezed(axis: 0) : h.reshaped(rows, hidden))
        let s1Key = Key(kind: 9, types: [.bfloat16], values: [rows, hidden, qIndex])
        let s1Launch = launches.launch(s1Key) {
            messageGateFactored1Kernel.prepare(
                template: [("C", hidden), ("QIDX", qIndex)],
                grid: (((hidden + 31) / 32) * 16, ((rows + 63) / 64) * 16, 1),
                threadGroup: (16, 16, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [.float32])
        }
        let tmp = s1Launch([g2, wfe, wge, h2, f.s0, f.s1, f.inv0, f.inv1, f.weights])[0]
        return rmsNormCast(norm, tmp.reshaped(1, rows, hidden), dtype: dtype).reshaped(h.shape)
    }

    /// Factored 3-gate (Q/K/V) `messageGate` + `rmsNormCast` reading `(s0, s1, inv0, inv1, mw)` directly
    /// with `grid.z = 3` parallelism (0-ULP bit-identical `BM=64, BN=32` staged kernel on all GPUs).
    static func messageGateNormCast3Factored(
        _ g0: MLXArray, _ g1: MLXArray, _ g2: MLXArray,
        gates: (Inkling2MessageGate, Inkling2MessageGate, Inkling2MessageGate),
        h: MLXArray, sharedH: Bool, messages f: Inkling2FactoredMessages,
        norms: (Inkling2RMSNorm, Inkling2RMSNorm, Inkling2RMSNorm),
        dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard active, messageGateNormFuseEnabled, rmsNormCastFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active,
            h.dtype == .float32, floatTypes.contains(dtype)
        else { return nil }
        let rows = f.s0.dim(0)
        let hidden = f.s0.dim(1)
        guard rows >= 32, hidden == 2304 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == rows, h.dim(2) == hidden else {
                return nil
            }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == rows, h.dim(2) == 3, h.dim(3) == hidden
            else { return nil }
            hView = h.squeezed(axis: 0)
        }
        func gView(_ g: MLXArray) -> MLXArray? {
            guard g.dtype == .bfloat16, g.dim(-1) == 64, g.size == rows * 64 else { return nil }
            return (g.ndim == 2)
                ? g : ((g.ndim == 3 && g.dim(0) == 1) ? g.squeezed(axis: 0) : g.reshaped(rows, 64))
        }
        guard let gv0 = gView(g0), let gv1 = gView(g1), let gv2 = gView(g2) else { return nil }
        let wf0 = Inkling2ExactFP32.exactWeight(gates.0.forget)
        let wg0 = Inkling2ExactFP32.exactWeight(gates.0.gain)
        let wf1 = Inkling2ExactFP32.exactWeight(gates.1.forget)
        let wg1 = Inkling2ExactFP32.exactWeight(gates.1.gain)
        let wf2 = Inkling2ExactFP32.exactWeight(gates.2.forget)
        let wg2 = Inkling2ExactFP32.exactWeight(gates.2.gain)
        let ws = [wf0, wg0, wf1, wg1, wf2, wg2]
        guard
            ws.allSatisfy({
                $0.dtype == .bfloat16 && $0.shape == [hidden, 64] && $0.strides == [64, 1]
            })
        else { return nil }
        let w0 = norms.0.weight
        let w1 = norms.1.weight
        let w2 = norms.2.weight
        let eps = norms.0.eps
        guard norms.1.eps == eps, norms.2.eps == eps,
            floatTypes.contains(w0.dtype), w1.dtype == w0.dtype, w2.dtype == w0.dtype,
            w0.shape == [hidden], w1.shape == [hidden], w2.shape == [hidden],
            w0.strides == [1], w1.strides == [1], w2.strides == [1]
        else { return nil }
        let qFast = msgGateQFastEnabled
        let nTiles = (hidden + 31) / 32
        let s1Key = Key(
            kind: 10, types: [.bfloat16],
            values: [rows, hidden, (sharedH ? 1 : 0) | (qFast ? 2 : 0)])
        let s1Launch = launches.launch(s1Key) {
            messageGateFactored3Kernel.prepare(
                template: [("C", hidden), ("SHARED_H", sharedH), ("QFAST", qFast)],
                grid: (
                    qFast ? (nTiles * 3 * 16) : (nTiles * 16), ((rows + 63) / 64) * 16,
                    qFast ? 1 : 3
                ),
                threadGroup: (16, 16, 1),
                outputShapes: [[rows, hidden], [rows, hidden], [rows, hidden]],
                outputDTypes: [.float32, .float32, .float32])
        }
        let tmp = s1Launch([
            gv0, gv1, gv2, wf0, wg0, wf1, wg1, wf2, wg2, hView, f.s0, f.s1, f.inv0, f.inv1,
            f.weights,
        ])
        let (epsB, invB) = (bits(eps), bits(Float(1.0 / Double(hidden))))
        let simds = rmsNormSimds18 ? 18 : 9
        let s2Key = Key(kind: 8, types: [w0.dtype, dtype], values: [rows, hidden, epsB, simds])
        let s2Launch = launches.launch(s2Key) {
            rmsNormCast3Kernel.prepare(
                template: [
                    ("W", w0.dtype), ("Y", dtype), ("C", hidden), ("SIMDS", simds),
                    ("INV_C", invB), ("EPS", epsB),
                ],
                grid: (simds * 32, 3 * rows, 1), threadGroup: (simds * 32, 1, 1),
                outputShapes: [[rows, hidden], [rows, hidden], [rows, hidden]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let out = s2Launch([tmp[0], tmp[1], tmp[2], w0, w1, w2])
        return (
            out[0].reshaped(1, rows, hidden), out[1].reshaped(1, rows, hidden),
            out[2].reshaped(1, rows, hidden)
        )
    }

    static func bits(_ value: Float) -> Int { Int(Int32(bitPattern: value.bitPattern)) }

    // MARK: - Launches

    struct Key: Hashable {
        let kind: Int
        let types: [DType]
        let values: [Int]
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        /// Chunk lengths vary; start over rather than keep every one.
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
    }

    static let launches = Launches()

    final class Constants: @unchecked Sendable {
        // Eight elements: smaller inputs bind in the constant address space.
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

    /// Static short convolution of `prev ++ x` (taps `[C, K]`) rounded to `T`,
    /// then tail (0: FP32, 1: `float(other)+v`, 2: `(other+v) as Y`). Slides a
    /// K-token register window over `TPT` tokens x 4 channels.
    static let convolutionKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
            #pragma clang fp contract(off)
            const int L=x_shape[1], C=x_shape[2], strips=(L+TPT-1)/TPT;
            const int sy=int(thread_position_in_grid.y), c0=int(thread_position_in_grid.x)*4;
            if (sy>=x_shape[0]*strips || c0>=C) return;
            const int b=sy/strips, t0=(sy-b*strips)*TPT, t1=min(L,t0+TPT);
            const int64_t xb=int64_t(b)*x_strides[0], xs1=x_strides[1], xs2=x_strides[2];
            const int64_t pb=HAS_PREV?int64_t(b)*prev_strides[0]:0, ps1=HAS_PREV?prev_strides[1]:0, ps2=HAS_PREV?prev_strides[2]:0;
            const int64_t ob=TAIL?int64_t(b)*other_strides[0]:0, os1=TAIL?other_strides[1]:0, os2=TAIL?other_strides[2]:0;
            const float div=as_type<float>(DIV);
            float tap[4][K]; T win[4][K];
            _Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
            const int c=c0+i; if (c<C) {
            _Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) tap[i][j]=static_cast<float>(taps[c*taps_strides[0]+j*taps_strides[2]]);
            _Pragma("clang loop unroll(full)") for (int j=0; j<K-1; ++j) {
            const int r=t0+j;
            win[i][j]=r<K-1?(HAS_PREV?prev[pb+r*ps1+c*ps2]:T(0)):x[xb+int64_t(r-(K-1))*xs1+c*xs2];
            }
            }
            }
            for (int t=t0; t<t1; ++t) {
            const int64_t xt=xb+int64_t(t)*xs1, ot=ob+int64_t(t)*os1, yt=(int64_t(b)*L+t)*C;
            _Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
            const int c=c0+i; if (c<C) {
            const T cur=x[xt+c*xs2]; win[i][K-1]=cur; float acc=0.0f;
            _Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) { const float term=static_cast<float>(win[i][j])*tap[i][j]; acc=j==0?term:acc+term; }
            float value=static_cast<float>(static_cast<T>((acc+static_cast<float>(cur))/div));
            if (TAIL!=0) value=static_cast<float>(other[ot+c*os2])+value;
            y[yt+c]=static_cast<Y>(value);
            if (t==L-1) { _Pragma("clang loop unroll(full)") for (int r=0; r<K-1; ++r) next[(int64_t(b)*(K-1)+r)*C+c]=win[i][r+1]; }
            _Pragma("clang loop unroll(full)") for (int j=0; j<K-1; ++j) win[i][j]=win[i][j+1];
            }
            }
            }
            """#,
        ensureRowContiguous: false)

    /// Streaming prefill short conv (`L >= 16, C >= 8, C % 4 == 0, K <= 8`, bit-identical).
    static let convolutionPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution_prefill",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
            #pragma clang fp contract(off)
            const int B=x_shape[0], L=x_shape[1], C=x_shape[2], c0=int(thread_position_in_grid.x)*4;
            if (c0>=C) return;
            const int chunks=(L+BT-1)/BT, cy=int(threadgroup_position_in_grid.y), b=cy/chunks, chunk=cy-b*chunks;
            if (b>=B) return;
            const int t0=chunk*BT, tEnd=min(L,t0+BT); constexpr int HM=K-1; const float div=as_type<float>(DIV);
            // Four channels per lane. A multiple of eight keeps both lanes of each pair active.
            const bool first=(thread_index_in_simdgroup & 1u)==0;
            const bool pairX=\#(convPrefillPairExpr) && metal::is_same_v<T,bfloat> && (C & 7)==0 && (reinterpret_cast<ulong>(x)&15ul)==0ul;
            const bool pairY=\#(convPrefillPairExpr) && metal::is_same_v<Y,bfloat> && (C & 7)==0 && (reinterpret_cast<ulong>(y)&15ul)==0ul;
            float4 tap[K];
            if (K==4 && ((reinterpret_cast<ulong>(taps)&(sizeof(vec<TW,4>)-1ul))==0ul)) {
            const vec<TW,4> t0v=*(const device vec<TW,4>*)(taps+(c0+0)*4), t1v=*(const device vec<TW,4>*)(taps+(c0+1)*4);
            const vec<TW,4> t2v=*(const device vec<TW,4>*)(taps+(c0+2)*4), t3v=*(const device vec<TW,4>*)(taps+(c0+3)*4);
            tap[0]=float4(float(t0v[0]),float(t1v[0]),float(t2v[0]),float(t3v[0]));
            tap[1]=float4(float(t0v[1]),float(t1v[1]),float(t2v[1]),float(t3v[1]));
            tap[2]=float4(float(t0v[2]),float(t1v[2]),float(t2v[2]),float(t3v[2]));
            tap[3]=float4(float(t0v[3]),float(t1v[3]),float(t2v[3]),float(t3v[3]));
            } else {
            _Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) tap[j]=float4(float(taps[(c0+0)*K+j]),float(taps[(c0+1)*K+j]),float(taps[(c0+2)*K+j]),float(taps[(c0+3)*K+j]));
            }
            vec<T,4> win[HM];
            _Pragma("clang loop unroll(full)") for (int h=0; h<HM; ++h) {
            const int r=t0+h;
            win[h]=r<HM?(HAS_PREV?*(const device vec<T,4>*)(prev+size_t(b*HM+r)*C+c0):vec<T,4>(T(0))):conv_prefill_x4(x+size_t(b*L+(r-HM))*C+c0, pairX, first);
            }
            for (int t=t0; t<tEnd; ++t) {
            const size_t off=size_t(b*L+t)*C+c0;
            const vec<T,4> xv=conv_prefill_x4(x+off, pairX, first);
            const float4 cur=float4(float(xv[0]),float(xv[1]),float(xv[2]),float(xv[3]));
            const vec<T,4> w0v=win[0];
            float4 acc=float4(float(w0v[0]),float(w0v[1]),float(w0v[2]),float(w0v[3]))*tap[0];
            _Pragma("clang loop unroll(full)") for (int j=1; j<HM; ++j) {
            const vec<T,4> wv=win[j];
            acc=acc+(float4(float(wv[0]),float(wv[1]),float(wv[2]),float(wv[3]))*tap[j]);
            }
            acc=acc+(cur*tap[HM]);
            const float4 cv=(acc+cur)/div;
            float4 val=float4(float(static_cast<T>(cv.x)),float(static_cast<T>(cv.y)),float(static_cast<T>(cv.z)),float(static_cast<T>(cv.w)));
            if constexpr (TAIL!=0) {
            const vec<O,4> ov=*(const device vec<O,4>*)(other+off);
            val=float4(float(ov[0]),float(ov[1]),float(ov[2]),float(ov[3]))+val;
            }
            const vec<Y,4> out=vec<Y,4>(static_cast<Y>(val.x),static_cast<Y>(val.y),static_cast<Y>(val.z),static_cast<Y>(val.w));
            conv_prefill_y4(y+off, out, pairY, first);
            _Pragma("clang loop unroll(full)") for (int j=0; j<HM-1; ++j) win[j]=win[j+1];
            win[HM-1]=xv;
            }
            if (tEnd==L) { _Pragma("clang loop unroll(full)") for (int r=0; r<HM; ++r) *(device vec<T,4>*)(next+size_t(b*HM+r)*C+c0)=win[r]; }
            """#,
        header: #"""
            template <typename T>
            inline vec<T,4> conv_prefill_x4(const device T* p, bool paired, bool first) {
                if constexpr (metal::is_same_v<T,bfloat>) {
                    if (paired) {
                        const uint4 words=first ? *reinterpret_cast<const device uint4*>(p) : uint4(0);
                        const uint2 high=simd_shuffle_xor(words.zw, ushort(1));
                        return as_type<vec<T,4>>(first ? words.xy : high);
                    }
                    if ((reinterpret_cast<ulong>(p) & 7ul)!=0ul) return vec<T,4>(p[0],p[1],p[2],p[3]);
                }
                return *reinterpret_cast<const device vec<T,4>*>(p);
            }

            template <typename T>
            inline void conv_prefill_y4(device T* p, vec<T,4> v, bool paired, bool first) {
                if constexpr (metal::is_same_v<T,bfloat>) {
                    if (paired) {
                        const uint2 low=as_type<uint2>(v);
                        const uint2 high=simd_shuffle_xor(low, ushort(1));
                        if (first) *reinterpret_cast<device uint4*>(p)=uint4(low, high);
                        return;
                    }
                }
                *reinterpret_cast<device vec<T,4>*>(p)=v;
            }
            """#,
        ensureRowContiguous: true)

    /// Single-pass `tg = 256/288` vectorized weighted RMSNorm + cast (0-ULP exact).
    static let rmsNormCastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_rmsnorm_cast", inputNames: ["x", "w"], outputNames: ["y"],
        source: rmsNormCastSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let rmsNormCastSource = #"""
        #pragma clang fp contract(off)
        const int L=x_shape[1], row=int(threadgroup_position_in_grid.y);
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (row>=x_shape[0]*L) return;
        constexpr int NG=C/128, ITERS=(NG+SIMDS-1)/SIMDS;
        const int b=row/L, t=row-b*L, lane=int(thread_index_in_simdgroup), simd=int(simdgroup_index_in_threadgroup);
        const int64_t xOff=int64_t(b)*x_strides[0]+int64_t(t)*x_strides[1];
        const bool vecX=((xOff&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul);
        const bool vecW=(reinterpret_cast<ulong>(w)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(y)&(sizeof(vec<Y,4>)-1ul))==0ul;
        alignas(16) threadgroup float sh[32]; float4 xv[ITERS];
        _Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
        const int g=simd+it*SIMDS; if (g<NG) {
        const int c0=g*128+lane*4; float4 v;
        if (vecX) { const vec<T,4> tv=*(const device vec<T,4>*)(x+xOff+c0); v=float4(float(tv[0]),float(tv[1]),float(tv[2]),float(tv[3])); }
        else { const device T* xp=x+xOff+c0; v=float4(float(xp[0]),float(xp[1]),float(xp[2]),float(xp[3])); }
        xv[it]=v; float total=0.0f; total=(v.x*v.x)+total; total=(v.y*v.y)+total; total=(v.z*v.z)+total; total=(v.w*v.w)+total;
        total=simd_sum(total); if (lane==0) sh[g]=total;
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd==0) { const float red=simd_sum(lane<NG?sh[lane]:0.0f); if (lane==0) sh[0]=red; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv=metal::precise::rsqrt(sh[0]*as_type<float>(INV_C)+as_type<float>(EPS));
        const size_t yBase=size_t(row)*C;
        _Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
        const int g=simd+it*SIMDS; if (g<NG) {
        const int c0=g*128+lane*4; const float4 v=xv[it]; float4 wv;
        if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(w+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
        else { const device W* wp=w+c0; wv=float4(float(wp[0]),float(wp[1]),float(wp[2]),float(wp[3])); }
        const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*inv)),static_cast<Y>(wv.y*(v.y*inv)),static_cast<Y>(wv.z*(v.z*inv)),static_cast<Y>(wv.w*(v.w*inv)));
        if (vecY) { *(device vec<Y,4>*)(y+yBase+c0)=ov; }
        else { device Y* yp=y+yBase+c0; yp[0]=ov[0]; yp[1]=ov[1]; yp[2]=ov[2]; yp[3]=ov[3]; }
        }
        }
        threadgroup_clear(uint(simd*32+lane), uint(SIMDS*32), sh);
        """#

    /// Zero-TG BM=32xBN=32 message-gate matmul + exact MLX `tanh` tail.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"], outputNames: ["y"],
        source: messageGateSource,
        ensureRowContiguous: false)

    static var messageGateSource: String {
        return #"""
            #pragma clang fp contract(off)
            const int M=x_shape[0], K=x_shape[1], N=w_shape[0]/2;
            const int tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
            const int m0=int(threadgroup_position_in_grid.y)*32, gn=int(threadgroup_position_in_grid.x)*32+tx;
            if (gn>=N) return;
            const int64_t xs0=x_strides[0], xs1=x_strides[1], ws0=w_strides[0], ws1=w_strides[1];
            const int64_t wfb=int64_t(gn)*ws0, wgb=int64_t(N+gn)*ws0;
            const int64_t xb0=int64_t(min(m0+ty+0,M-1))*xs0, xb1=int64_t(min(m0+ty+8,M-1))*xs0, xb2=int64_t(min(m0+ty+16,M-1))*xs0, xb3=int64_t(min(m0+ty+24,M-1))*xs0;
            float af[4]={0,0,0,0}, ag[4]={0,0,0,0};
            const bool vecOk=(xs1==1&&ws1==1&&(K&3)==0&&(xs0&3)==0&&(ws0&3)==0&&((reinterpret_cast<ulong>(x)&15ul)==0ul)&&((reinterpret_cast<ulong>(w)&(sizeof(vec<WT,4>)-1ul))==0ul));
            if (vecOk) {
            const device WT *wfp=w+wfb, *wgp=w+wgb;
            const device float *xp0=x+xb0, *xp1=x+xb1, *xp2=x+xb2, *xp3=x+xb3;
            for (int k=0; k<K; k+=4) {
            const vec<WT,4> vf=*(const device vec<WT,4>*)(wfp+k), vg=*(const device vec<WT,4>*)(wgp+k);
            const float f0=float(vf[0]),f1=float(vf[1]),f2=float(vf[2]),f3=float(vf[3]), g0=float(vg[0]),g1=float(vg[1]),g2=float(vg[2]),g3=float(vg[3]);
            const float4 x0=*(const device float4*)(xp0+k); af[0]=fma(x0.x,f0,af[0]); ag[0]=fma(x0.x,g0,ag[0]); af[0]=fma(x0.y,f1,af[0]); ag[0]=fma(x0.y,g1,ag[0]); af[0]=fma(x0.z,f2,af[0]); ag[0]=fma(x0.z,g2,ag[0]); af[0]=fma(x0.w,f3,af[0]); ag[0]=fma(x0.w,g3,ag[0]);
            const float4 x1=*(const device float4*)(xp1+k); af[1]=fma(x1.x,f0,af[1]); ag[1]=fma(x1.x,g0,ag[1]); af[1]=fma(x1.y,f1,af[1]); ag[1]=fma(x1.y,g1,ag[1]); af[1]=fma(x1.z,f2,af[1]); ag[1]=fma(x1.z,g2,ag[1]); af[1]=fma(x1.w,f3,af[1]); ag[1]=fma(x1.w,g3,ag[1]);
            const float4 x2=*(const device float4*)(xp2+k); af[2]=fma(x2.x,f0,af[2]); ag[2]=fma(x2.x,g0,ag[2]); af[2]=fma(x2.y,f1,af[2]); ag[2]=fma(x2.y,g1,ag[2]); af[2]=fma(x2.z,f2,af[2]); ag[2]=fma(x2.z,g2,ag[2]); af[2]=fma(x2.w,f3,af[2]); ag[2]=fma(x2.w,g3,ag[2]);
            const float4 x3=*(const device float4*)(xp3+k); af[3]=fma(x3.x,f0,af[3]); ag[3]=fma(x3.x,g0,ag[3]); af[3]=fma(x3.y,f1,af[3]); ag[3]=fma(x3.y,g1,ag[3]); af[3]=fma(x3.z,f2,af[3]); ag[3]=fma(x3.z,g2,ag[3]); af[3]=fma(x3.w,f3,af[3]); ag[3]=fma(x3.w,g3,ag[3]);
            }
            } else {
            for (int k=0; k<K; ++k) {
            const float fv=float(w[wfb+int64_t(k)*ws1]), gv=float(w[wgb+int64_t(k)*ws1]); const int64_t kx=int64_t(k)*xs1;
            af[0]=fma(x[xb0+kx],fv,af[0]); ag[0]=fma(x[xb0+kx],gv,ag[0]); af[1]=fma(x[xb1+kx],fv,af[1]); ag[1]=fma(x[xb1+kx],gv,ag[1]);
            af[2]=fma(x[xb2+kx],fv,af[2]); ag[2]=fma(x[xb2+kx],gv,ag[2]); af[3]=fma(x[xb3+kx],fv,af[3]); ag[3]=fma(x[xb3+kx],gv,ag[3]);
            }
            }
            const int64_t hs0=h_strides[0], hs1=h_strides[1], ms0=m_strides[0], ms1=m_strides[1];
            for (int i=0; i<4; ++i) {
            const int gm=m0+ty+i*8;
            if (gm<M) y[size_t(gm)*N+gn]=(1.0f-metal::precise::tanh(af[i]))*h[int64_t(gm)*hs0+int64_t(gn)*hs1]+metal::precise::tanh(ag[i])*m[int64_t(gm)*ms0+int64_t(gn)*ms1];
            }
            """#
    }

    /// Vectorized coalesced BF16 output gate using the 0-ULP 65,536-entry `sigmoidTable` (0 exp/div).
    static let outputGateLutKernel = MLXFast.metalKernel(
        name: "inkling2_stage_output_gate_lut", inputNames: ["a", "g", "sigLut"],
        outputNames: ["y"],
        source: #"""
            const int L=a_shape[1], C=a_shape[2], token=int(thread_position_in_grid.y);
            if (token>=a_shape[0]*L) return;
            const int b=token/L, t=token-b*L, c0=int(thread_position_in_grid.x)*8;
            if (c0>=C) return;
            const int64_t ab=int64_t(b)*a_strides[0]+int64_t(t)*a_strides[1], gb=int64_t(b)*g_strides[0]+int64_t(t)*g_strides[1], yb=int64_t(token)*C;
            constexpr ulong AM=sizeof(bfloat4)-1ul;
            if (c0+7<C&&((ab&3)==0)&&((gb&3)==0)&&((yb&3)==0)&&((reinterpret_cast<ulong>(a)&AM)==0ul)&&((reinterpret_cast<ulong>(g)&AM)==0ul)&&((reinterpret_cast<ulong>(y)&AM)==0ul)) {
            const bfloat4 a0=*(const device bfloat4*)(a+ab+c0), a1=*(const device bfloat4*)(a+ab+c0+4);
            const bfloat4 g0=*(const device bfloat4*)(g+gb+c0), g1=*(const device bfloat4*)(g+gb+c0+4);
            bfloat4 o0, o1;
            _Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
            o0[i]=static_cast<bfloat>(static_cast<float>(a0[i])*sigLut[as_type<ushort>(g0[i])]);
            o1[i]=static_cast<bfloat>(static_cast<float>(a1[i])*sigLut[as_type<ushort>(g1[i])]);
            }
            *(device bfloat4*)(y+yb+c0)=o0; *(device bfloat4*)(y+yb+c0+4)=o1;
            } else {
            for (int i=0; i<8; ++i) {
            const int c=c0+i; if (c<C) {
            y[yb+c]=static_cast<bfloat>(static_cast<float>(a[ab+c])*sigLut[as_type<ushort>(g[gb+c])]);
            }
            }
            }
            """#,
        ensureRowContiguous: false)

    /// Vectorized coalesced output gate with exact MLX `Sigmoid` bits for strided `g`.
    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_output_gate", inputNames: ["a", "g"], outputNames: ["y"],
        source: #"""
            const int L=a_shape[1], C=a_shape[2], token=int(thread_position_in_grid.y);
            if (token>=a_shape[0]*L) return;
            const int b=token/L, t=token-b*L, c0=int(thread_position_in_grid.x)*8;
            if (c0>=C) return;
            const int64_t ab=int64_t(b)*a_strides[0]+int64_t(t)*a_strides[1], gb=int64_t(b)*g_strides[0]+int64_t(t)*g_strides[1], yb=int64_t(token)*C;
            constexpr ulong AM=sizeof(vec<T,4>)-1ul;
            if (c0+7<C&&((ab&3)==0)&&((gb&3)==0)&&((yb&3)==0)&&((reinterpret_cast<ulong>(a)&AM)==0ul)&&((reinterpret_cast<ulong>(g)&AM)==0ul)&&((reinterpret_cast<ulong>(y)&AM)==0ul)) {
            const vec<T,4> a0=*(const device vec<T,4>*)(a+ab+c0), a1=*(const device vec<T,4>*)(a+ab+c0+4);
            const vec<T,4> g0=*(const device vec<T,4>*)(g+gb+c0), g1=*(const device vec<T,4>*)(g+gb+c0+4);
            vec<T,4> o0, o1;
            _Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
            const float gv0=static_cast<float>(g0[i]), s0=1.0f/(1.0f+metal::precise::exp(metal::abs(gv0)));
            o0[i]=static_cast<T>(static_cast<float>(a0[i])*(gv0<0.0f?s0:1.0f-s0));
            const float gv1=static_cast<float>(g1[i]), s1=1.0f/(1.0f+metal::precise::exp(metal::abs(gv1)));
            o1[i]=static_cast<T>(static_cast<float>(a1[i])*(gv1<0.0f?s1:1.0f-s1));
            }
            *(device vec<T,4>*)(y+yb+c0)=o0; *(device vec<T,4>*)(y+yb+c0+4)=o1;
            } else {
            for (int i=0; i<8; ++i) {
            const int c=c0+i; if (c<C) {
            const float gv=static_cast<float>(g[gb+c]), s=1.0f/(1.0f+metal::precise::exp(metal::abs(gv)));
            y[yb+c]=static_cast<T>(static_cast<float>(a[ab+c])*(gv<0.0f?s:1.0f-s));
            }
            }
            }
            """#,
        ensureRowContiguous: false)

    /// Fused BF16-g messageGate + 128-element-tree weighted RMSNorm + cast (`BM=4, SIMDS=9`, 0-ULP exact).
    static let messageGateNormKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_norm",
        inputNames: ["g", "wf", "wg", "h", "m", "nw"], outputNames: ["y"],
        source: messageGateNormSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let messageGateNormSource = #"""
        #pragma clang fp contract(off)
        constexpr int NG=C/128, ITERS=NG/SIMDS, NT=SIMDS*32, K4=K/4;
        constexpr bool SY_TG=(ITERS==2)&&((BM*SIMDS*128*4+BM*(K+32)*4)<=\#(messageGateNormSyTgLimit));
        const int M=g_shape[0], m0=int(threadgroup_position_in_grid.y)*BM;
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (m0>=M) return;
        const int nRows=min(BM,M-m0), lane=int(thread_index_in_simdgroup), simd=int(simdgroup_index_in_threadgroup), tid=simd*32+lane;
        const int64_t gs0=g_strides[0], hs0=h_strides[0], ms0=m_strides[0];
        const bool vecG=((gs0&3)==0)&&((reinterpret_cast<ulong>(g)&(sizeof(vec<GT,4>)-1ul))==0ul);
        threadgroup float sg[BM][K];
        for (int e=tid; e<nRows*K4; e+=NT) {
        const int r=e/K4, k=(e%K4)<<2; const device GT* gp=g+int64_t(m0+r)*gs0+k;
        if (vecG) { const vec<GT,4> gv=*(const device vec<GT,4>*)gp; sg[r][k]=float(gv[0]); sg[r][k+1]=float(gv[1]); sg[r][k+2]=float(gv[2]); sg[r][k+3]=float(gv[3]); }
        else { sg[r][k]=float(gp[0]); sg[r][k+1]=float(gp[1]); sg[r][k+2]=float(gp[2]); sg[r][k+3]=float(gp[3]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool vecW=((reinterpret_cast<ulong>(wf)&(sizeof(vec<WT,4>)-1ul))==0ul)&&((reinterpret_cast<ulong>(wg)&(sizeof(vec<WT,4>)-1ul))==0ul);
        const bool vecNW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<NW,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(y)&(sizeof(vec<Y,4>)-1ul))==0ul;
        threadgroup float sh[BM][32]; threadgroup float4 sy[SY_TG?(BM*SIMDS*32):1]; float4 yv[BM][SY_TG?1:ITERS];
        for (int it=0; it<ITERS; ++it) {
        const int grp=simd+it*SIMDS, c0=grp*128+lane*4, dst_it=SY_TG?0:it;
        float tot[BM]; for (int r=0; r<BM; ++r) tot[r]=0.0f;
        for (int j=0; j<4; ++j) {
        const int col=c0+j; const device WT *wfp=wf+size_t(col)*K, *wgp=wg+size_t(col)*K;
        float af[BM], ag[BM]; for (int r=0; r<BM; ++r) { af[r]=0.0f; ag[r]=0.0f; }
        _Pragma("clang loop unroll(disable)")
        for (int k=0; k<K; k+=4) {
        float f0,f1,f2,f3,g0,g1,g2,g3;
        if (vecW) {
        const vec<WT,4> vf=*(const device vec<WT,4>*)(wfp+k), vg=*(const device vec<WT,4>*)(wgp+k);
        f0=float(vf[0]); f1=float(vf[1]); f2=float(vf[2]); f3=float(vf[3]);
        g0=float(vg[0]); g1=float(vg[1]); g2=float(vg[2]); g3=float(vg[3]);
        } else {
        f0=float(wfp[k]); f1=float(wfp[k+1]); f2=float(wfp[k+2]); f3=float(wfp[k+3]);
        g0=float(wgp[k]); g1=float(wgp[k+1]); g2=float(wgp[k+2]); g3=float(wgp[k+3]);
        }
        for (int r=0; r<BM; ++r) {
        const float4 x=*(const threadgroup float4*)(&sg[r][k]);
        af[r]=fma(x.x,f0,af[r]); ag[r]=fma(x.x,g0,ag[r]); af[r]=fma(x.y,f1,af[r]); ag[r]=fma(x.y,g1,ag[r]);
        af[r]=fma(x.z,f2,af[r]); ag[r]=fma(x.z,g2,ag[r]); af[r]=fma(x.w,f3,af[r]); ag[r]=fma(x.w,g3,ag[r]);
        }
        }
        for (int r=0; r<BM; ++r) if (r<nRows) {
        const int gm=m0+r;
        const float val=(1.0f-metal::precise::tanh(af[r]))*h[int64_t(gm)*hs0+col]+metal::precise::tanh(ag[r])*m[int64_t(gm)*ms0+col];
        yv[r][dst_it][j]=val; tot[r]=(val*val)+tot[r];
        }
        }
        for (int r=0; r<BM; ++r) if (r<nRows) {
        if constexpr (SY_TG) { if (it==0) sy[(r*SIMDS+simd)*32+lane]=yv[r][0]; }
        const float s=simd_sum(tot[r]); if (lane==0) sh[r][grp]=s;
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd<nRows) { const float red=simd_sum(lane<NG?sh[simd][lane]:0.0f); if (lane==0) sh[simd][0]=metal::precise::rsqrt(red*as_type<float>(INV_C)+as_type<float>(EPS)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it=0; it<ITERS; ++it) {
        const int grp=simd+it*SIMDS, c0=grp*128+lane*4;
        float4 wv;
        if (vecNW) { const vec<NW,4> wt=*(const device vec<NW,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
        else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
        for (int r=0; r<BM; ++r) if (r<nRows) {
        const float inv=sh[r][0]; const float4 v=(SY_TG&&it==0)?sy[(r*SIMDS+simd)*32+lane]:yv[r][SY_TG?0:it];
        const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*inv)),static_cast<Y>(wv.y*(v.y*inv)),static_cast<Y>(wv.z*(v.z*inv)),static_cast<Y>(wv.w*(v.w*inv)));
        if (vecY) { *(device vec<Y,4>*)(y+size_t(m0+r)*C+c0)=ov; }
        else { device Y* yp=y+size_t(m0+r)*C+c0; yp[0]=ov[0]; yp[1]=ov[1]; yp[2]=ov[2]; yp[3]=ov[3]; }
        }
        }
        // SY_TG compares these arrays' exact byte sum with the limit, so they stay
        // unaligned and are zeroed element by element.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup_zero_span(&sg[0][0], uint(BM*K), uint(tid), uint(NT));
        threadgroup_zero_span(&sh[0][0], uint(BM*32), uint(tid), uint(NT));
        threadgroup_zero_span(sy, uint(SY_TG?(BM*SIMDS*32):1), uint(tid), uint(NT));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """#

    /// Transposed-`uint4` TG-staged BF16 message gate (`BM=32, BN=32, RM=4, K=64`, 0-ULP exact, 47 GPR, 0 B spill).
    static let messageGateStagedKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_staged",
        inputNames: ["g", "wf", "wg", "h", "m"], outputNames: ["tmp"],
        source: messageGateStagedSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let messageGateStagedSource = #"""
        #pragma clang fp contract(off)
        constexpr int K=64, K8=8, BM=32, BN=32, RM=4, TX=32, NT=256;
        const int M=g_shape[0], tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
        const int tid=ty*TX+tx, m0=int(threadgroup_position_in_grid.y)*BM, n0=int(threadgroup_position_in_grid.x)*BN, gn=n0+tx;
        alignas(16) threadgroup uint4 sg[BM*K8];
        alignas(16) threadgroup uint4 swf[K8*BN];
        alignas(16) threadgroup uint4 swg[K8*BN];
        const bool u4Ok=((reinterpret_cast<ulong>(g)&15ul)==0ul)&&((reinterpret_cast<ulong>(wf)&15ul)==0ul)&&((reinterpret_cast<ulong>(wg)&15ul)==0ul);
        if (u4Ok) {
        for (int e=tid; e<BM*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, gm=m0+r; sg[r*K8+k8]=gm<M?*(const device uint4*)(g+size_t(gm)*K+(k8<<3)):uint4(0); }
        for (int e=tid; e<BN*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, col=n0+r; swf[k8*BN+r]=col<C?*(const device uint4*)(wf+size_t(col)*K+(k8<<3)):uint4(0); swg[k8*BN+r]=col<C?*(const device uint4*)(wg+size_t(col)*K+(k8<<3)):uint4(0); }
        } else {
        for (int e=tid; e<BM*K8; e+=NT) {
        const int r=e/K8, k8=e-r*K8, gm=m0+r; bfloat4 lo(0), hi(0);
        if (gm<M) { const device bfloat* p=g+size_t(gm)*K+(k8<<3); lo=bfloat4(p[0],p[1],p[2],p[3]); hi=bfloat4(p[4],p[5],p[6],p[7]); }
        sg[r*K8+k8]=uint4(as_type<uint2>(lo),as_type<uint2>(hi));
        }
        for (int e=tid; e<BN*K8; e+=NT) {
        const int r=e/K8, k8=e-r*K8, col=n0+r; bfloat4 fl(0), fh(0), gl(0), gh(0);
        if (col<C) {
        const device bfloat *fp=wf+size_t(col)*K+(k8<<3), *gp=wg+size_t(col)*K+(k8<<3);
        fl=bfloat4(fp[0],fp[1],fp[2],fp[3]); fh=bfloat4(fp[4],fp[5],fp[6],fp[7]);
        gl=bfloat4(gp[0],gp[1],gp[2],gp[3]); gh=bfloat4(gp[4],gp[5],gp[6],gp[7]);
        }
        swf[k8*BN+r]=uint4(as_type<uint2>(fl),as_type<uint2>(fh));
        swg[k8*BN+r]=uint4(as_type<uint2>(gl),as_type<uint2>(gh));
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Columns past C skip the product; every thread reaches the clear.
        if (gn<C) {
        float af[RM]={0,0,0,0}, ag[RM]={0,0,0,0};
        _Pragma("clang loop unroll(disable)")
        for (int k8=0; k8<K8; ++k8) {
        const uint4 fu=swf[k8*BN+tx], gu=swg[k8*BN+tx];
        const float4 flo=float4(as_type<bfloat4>(fu.xy)), fhi=float4(as_type<bfloat4>(fu.zw));
        const float4 glo=float4(as_type<bfloat4>(gu.xy)), ghi=float4(as_type<bfloat4>(gu.zw));
        _Pragma("clang loop unroll(full)")
        for (int i=0; i<RM; ++i) {
        const uint4 xu=sg[(ty*RM+i)*K8+k8];
        const float4 xlo=float4(as_type<bfloat4>(xu.xy)), xhi=float4(as_type<bfloat4>(xu.zw));
        float a=af[i], b=ag[i];
        a=fma(xlo.x,flo.x,a); b=fma(xlo.x,glo.x,b); a=fma(xlo.y,flo.y,a); b=fma(xlo.y,glo.y,b);
        a=fma(xlo.z,flo.z,a); b=fma(xlo.z,glo.z,b); a=fma(xlo.w,flo.w,a); b=fma(xlo.w,glo.w,b);
        a=fma(xhi.x,fhi.x,a); b=fma(xhi.x,ghi.x,b); a=fma(xhi.y,fhi.y,a); b=fma(xhi.y,ghi.y,b);
        a=fma(xhi.z,fhi.z,a); b=fma(xhi.z,ghi.z,b); a=fma(xhi.w,fhi.w,a); b=fma(xhi.w,ghi.w,b);
        af[i]=a; ag[i]=b;
        }
        }
        const int64_t hs0=h_strides[0], ms0=m_strides[0];
        _Pragma("clang loop unroll(full)")
        for (int i=0; i<RM; ++i) {
        const int gm=m0+ty*RM+i;
        if (gm<M) tmp[size_t(gm)*C+gn]=(1.0f-metal::precise::tanh(af[i]))*h[int64_t(gm)*hs0+gn]+metal::precise::tanh(ag[i])*m[int64_t(gm)*ms0+gn];
        }
        }
        threadgroup_clear(uint(tid), uint(NT), sg, swf, swg);
        """#

    /// Fused 3-gate transposed-`uint4` TG-staged BF16 message gate (`BM=32, BN=32, RM=4, K=64`, 0-ULP exact, 48 GPR, 0 B spill).
    static let messageGateStaged3Kernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_staged3",
        inputNames: ["g0", "g1", "g2", "wf0", "wg0", "wf1", "wg1", "wf2", "wg2", "h", "msgs"],
        outputNames: ["t0", "t1", "t2"],
        source: messageGateStaged3Source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let messageGateStaged3Source = #"""
        #pragma clang fp contract(off)
        constexpr int K=64, K8=8, BM=32, BN=32, RM=4, TX=32, NT=256;
        const int M=g0_shape[0], tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
        const int tid=ty*TX+tx, m0=int(threadgroup_position_in_grid.y)*BM, n0=int(threadgroup_position_in_grid.x)*BN, gn=n0+tx;
        alignas(16) threadgroup uint4 sg[BM*K8];
        alignas(16) threadgroup uint4 swf[K8*BN];
        alignas(16) threadgroup uint4 swg[K8*BN];
        const device bfloat* gs[3]={g0,g1,g2};
        const device bfloat* wfs[3]={wf0,wf1,wf2};
        const device bfloat* wgs[3]={wg0,wg1,wg2};
        device float* ts[3]={t0,t1,t2};
        const int64_t hs0=h_strides[0], hs1=SHARED_H?0:h_strides[1], ms0=msgs_strides[0], ms1=msgs_strides[1];
        _Pragma("clang loop unroll(disable)")
        for (int q=0; q<3; ++q) {
        const device bfloat *gq=gs[q], *wf=wfs[q], *wg=wgs[q];
        const bool u4Ok=((reinterpret_cast<ulong>(gq)&15ul)==0ul)&&((reinterpret_cast<ulong>(wf)&15ul)==0ul)&&((reinterpret_cast<ulong>(wg)&15ul)==0ul);
        if (u4Ok) {
        for (int e=tid; e<BM*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, gm=m0+r; sg[r*K8+k8]=gm<M?*(const device uint4*)(gq+size_t(gm)*K+(k8<<3)):uint4(0); }
        for (int e=tid; e<BN*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, col=n0+r; swf[k8*BN+r]=col<C?*(const device uint4*)(wf+size_t(col)*K+(k8<<3)):uint4(0); swg[k8*BN+r]=col<C?*(const device uint4*)(wg+size_t(col)*K+(k8<<3)):uint4(0); }
        } else {
        for (int e=tid; e<BM*K8; e+=NT) {
        const int r=e/K8, k8=e-r*K8, gm=m0+r; bfloat4 lo(0), hi(0);
        if (gm<M) { const device bfloat* p=gq+size_t(gm)*K+(k8<<3); lo=bfloat4(p[0],p[1],p[2],p[3]); hi=bfloat4(p[4],p[5],p[6],p[7]); }
        sg[r*K8+k8]=uint4(as_type<uint2>(lo),as_type<uint2>(hi));
        }
        for (int e=tid; e<BN*K8; e+=NT) {
        const int r=e/K8, k8=e-r*K8, col=n0+r; bfloat4 fl(0), fh(0), gl(0), gh(0);
        if (col<C) {
        const device bfloat *fp=wf+size_t(col)*K+(k8<<3), *gp=wg+size_t(col)*K+(k8<<3);
        fl=bfloat4(fp[0],fp[1],fp[2],fp[3]); fh=bfloat4(fp[4],fp[5],fp[6],fp[7]);
        gl=bfloat4(gp[0],gp[1],gp[2],gp[3]); gh=bfloat4(gp[4],gp[5],gp[6],gp[7]);
        }
        swf[k8*BN+r]=uint4(as_type<uint2>(fl),as_type<uint2>(fh));
        swg[k8*BN+r]=uint4(as_type<uint2>(gl),as_type<uint2>(gh));
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gn<C) {
        float af[RM]={0,0,0,0}, ag[RM]={0,0,0,0};
        _Pragma("clang loop unroll(disable)")
        for (int k8=0; k8<K8; ++k8) {
        const uint4 fu=swf[k8*BN+tx], gu=swg[k8*BN+tx];
        const float4 flo=float4(as_type<bfloat4>(fu.xy)), fhi=float4(as_type<bfloat4>(fu.zw));
        const float4 glo=float4(as_type<bfloat4>(gu.xy)), ghi=float4(as_type<bfloat4>(gu.zw));
        _Pragma("clang loop unroll(full)")
        for (int i=0; i<RM; ++i) {
        const uint4 xu=sg[(ty*RM+i)*K8+k8];
        const float4 xlo=float4(as_type<bfloat4>(xu.xy)), xhi=float4(as_type<bfloat4>(xu.zw));
        float a=af[i], b=ag[i];
        a=fma(xlo.x,flo.x,a); b=fma(xlo.x,glo.x,b); a=fma(xlo.y,flo.y,a); b=fma(xlo.y,glo.y,b);
        a=fma(xlo.z,flo.z,a); b=fma(xlo.z,glo.z,b); a=fma(xlo.w,flo.w,a); b=fma(xlo.w,glo.w,b);
        a=fma(xhi.x,fhi.x,a); b=fma(xhi.x,ghi.x,b); a=fma(xhi.y,fhi.y,a); b=fma(xhi.y,ghi.y,b);
        a=fma(xhi.z,fhi.z,a); b=fma(xhi.z,ghi.z,b); a=fma(xhi.w,fhi.w,a); b=fma(xhi.w,ghi.w,b);
        af[i]=a; ag[i]=b;
        }
        }
        device float* tp=ts[q];
        _Pragma("clang loop unroll(full)")
        for (int i=0; i<RM; ++i) {
        const int gm=m0+ty*RM+i;
        if (gm<M) {
        const float hv=h[int64_t(gm)*hs0+(SHARED_H?0:int64_t(q)*hs1)+gn];
        const float mv=msgs[int64_t(gm)*ms0+int64_t(q)*ms1+gn];
        tp[size_t(gm)*C+gn]=(1.0f-metal::precise::tanh(af[i]))*hv+metal::precise::tanh(ag[i])*mv;
        }
        }
        }
        if (q+1<3) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_clear(uint(tid), uint(NT), sg, swf, swg);
        """#

    /// Fused 3-stream weighted RMSNorm + cast (1 launch instead of 3, 0-ULP exact, 23 GPR, 0 B spill).
    static let rmsNormCast3Kernel = MLXFast.metalKernel(
        name: "inkling2_stage_rmsnorm_cast3",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"], outputNames: ["y0", "y1", "y2"],
        source: rmsNormCast3Source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true)

    static let rmsNormCast3Source = #"""
        #pragma clang fp contract(off)
        const int M=x0_shape[0], idx=int(threadgroup_position_in_grid.y), q=idx/M, row=idx-q*M;
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (q>=3) return;
        const device float* x=(q==0)?x0:((q==1)?x1:x2);
        const device W* w=(q==0)?w0:((q==1)?w1:w2);
        device Y* y=(q==0)?y0:((q==1)?y1:y2);
        constexpr int NG=C/128, ITERS=(NG+SIMDS-1)/SIMDS;
        const int lane=int(thread_index_in_simdgroup), simd=int(simdgroup_index_in_threadgroup);
        const bool vecW=(reinterpret_cast<ulong>(w)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(y)&(sizeof(vec<Y,4>)-1ul))==0ul;
        const size_t base=size_t(row)*C;
        alignas(16) threadgroup float sh[32]; float4 xv[ITERS];
        _Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
        const int g=simd+it*SIMDS; if (g<NG) {
        const int c0=g*128+lane*4;
        const float4 v=*(const device float4*)(x+base+c0);
        xv[it]=v; float total=0.0f; total=(v.x*v.x)+total; total=(v.y*v.y)+total; total=(v.z*v.z)+total; total=(v.w*v.w)+total;
        total=simd_sum(total); if (lane==0) sh[g]=total;
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd==0) { const float red=simd_sum(lane<NG?sh[lane]:0.0f); if (lane==0) sh[0]=red; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv=metal::precise::rsqrt(sh[0]*as_type<float>(INV_C)+as_type<float>(EPS));
        _Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
        const int g=simd+it*SIMDS; if (g<NG) {
        const int c0=g*128+lane*4; const float4 v=xv[it]; float4 wv;
        if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(w+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
        else { const device W* wp=w+c0; wv=float4(float(wp[0]),float(wp[1]),float(wp[2]),float(wp[3])); }
        const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*inv)),static_cast<Y>(wv.y*(v.y*inv)),static_cast<Y>(wv.z*(v.z*inv)),static_cast<Y>(wv.w*(v.w*inv)));
        if (vecY) { *(device vec<Y,4>*)(y+base+c0)=ov; }
        else { device Y* yp=y+base+c0; yp[0]=ov[0]; yp[1]=ov[1]; yp[2]=ov[2]; yp[3]=ov[3]; }
        }
        }
        threadgroup_clear(uint(simd*32+lane), uint(SIMDS*32), sh);
        """#

    static func makeFactoredStagedBody(threeGates: Bool, reindex: Bool = false) -> String {
        let sel =
            threeGates
            ? """
            const int M=g0_shape[0], gx=int(threadgroup_position_in_grid.x);
            const int q=QFAST?(gx%3):int(threadgroup_position_in_grid.z), nblk=QFAST?(gx/3):gx;
            const device bfloat *gq=(q==0)?g0:((q==1)?g1:g2);
            const device bfloat *wfp=(q==0)?wf0:((q==1)?wf1:wf2), *wgp=(q==0)?wg0:((q==1)?wg1:wg2);
            device float *tp=(q==0)?t0:((q==1)?t1:t2);
            const size_t hrow_stride=SHARED_H?size_t(C):size_t(3)*C, hq_off=SHARED_H?0:size_t(q)*C;
            """
            : """
            const int M=g_shape[0], q=QIDX, nblk=int(threadgroup_position_in_grid.x);
            const device bfloat *gq=g, *wfp=wf, *wgp=wg;
            device float *tp=tmp;
            const size_t hrow_stride=size_t(C), hq_off=0;
            """
        let stageSg =
            reindex
            ? "for (int e=tid; e<BM*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, gm=m0+r; sg[k8*BM+r]=gm<M?*(const device uint4*)(gq+size_t(gm)*K+(k8<<3)):uint4(0); }"
            : "for (int e=tid; e<BM*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, gm=m0+r; sg[r*K8+k8]=gm<M?*(const device uint4*)(gq+size_t(gm)*K+(k8<<3)):uint4(0); }"
        let stageW =
            reindex
            ? "for (int e=tid; e<BN*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, col=n0+r, dst=(k8*RN+(r&1))*TX+(r>>1); swf[dst]=col<C?*(const device uint4*)(wfp+size_t(col)*K+(k8<<3)):uint4(0); swg[dst]=col<C?*(const device uint4*)(wgp+size_t(col)*K+(k8<<3)):uint4(0); }"
            : "for (int e=tid; e<BN*K8; e+=NT) { const int r=e/K8, k8=e-r*K8, col=n0+r; swf[k8*BN+r]=col<C?*(const device uint4*)(wfp+size_t(col)*K+(k8<<3)):uint4(0); swg[k8*BN+r]=col<C?*(const device uint4*)(wgp+size_t(col)*K+(k8<<3)):uint4(0); }"
        let loadW =
            reindex
            ? "const uint4 fu=swf[(k8*RN+j)*TX+tx], gu=swg[(k8*RN+j)*TX+tx];"
            : "const uint4 fu=swf[k8*BN+tx*RN+j], gu=swg[k8*BN+tx*RN+j];"
        let loadSg =
            reindex
            ? "const uint4 xu=sg[k8*BM+ty*RM+i];"
            : "const uint4 xu=sg[(ty*RM+i)*K8+k8];"
        return """
            #pragma clang fp contract(off)
            constexpr int K=64, K8=8, BM=64, BN=32, RM=4, RN=2, TX=16, NT=256;
            \(sel)
            const int tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
            const int tid=ty*TX+tx, m0=int(threadgroup_position_in_grid.y)*BM, n0=nblk*BN, gn0=n0+tx*RN;
            alignas(16) threadgroup uint4 sg[BM*K8];
            alignas(16) threadgroup uint4 swf[K8*BN];
            alignas(16) threadgroup uint4 swg[K8*BN];
            \(stageSg)
            \(stageW)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Columns past C skip the product; every thread reaches the clear.
            if (gn0<C) {
            float af[RM][RN]={{0,0},{0,0},{0,0},{0,0}}, ag[RM][RN]={{0,0},{0,0},{0,0},{0,0}};
            _Pragma("clang loop unroll(disable)")
            for (int k8=0; k8<K8; ++k8) {
                float4 flo[RN], fhi[RN], glo[RN], ghi[RN];
                _Pragma("clang loop unroll(full)")
                for (int j=0; j<RN; ++j) {
                    \(loadW)
                    flo[j]=float4(as_type<bfloat4>(fu.xy)); fhi[j]=float4(as_type<bfloat4>(fu.zw));
                    glo[j]=float4(as_type<bfloat4>(gu.xy)); ghi[j]=float4(as_type<bfloat4>(gu.zw));
                }
                _Pragma("clang loop unroll(full)")
                for (int i=0; i<RM; ++i) {
                    \(loadSg)
                    const float4 xlo=float4(as_type<bfloat4>(xu.xy)), xhi=float4(as_type<bfloat4>(xu.zw));
                    _Pragma("clang loop unroll(full)")
                    for (int j=0; j<RN; ++j) {
                        float a=af[i][j], b=ag[i][j];
                        a=fma(xlo.x,flo[j].x,a); b=fma(xlo.x,glo[j].x,b); a=fma(xlo.y,flo[j].y,a); b=fma(xlo.y,glo[j].y,b);
                        a=fma(xlo.z,flo[j].z,a); b=fma(xlo.z,glo[j].z,b); a=fma(xlo.w,flo[j].w,a); b=fma(xlo.w,glo[j].w,b);
                        a=fma(xhi.x,fhi[j].x,a); b=fma(xhi.x,ghi[j].x,b); a=fma(xhi.y,fhi[j].y,a); b=fma(xhi.y,ghi[j].y,b);
                        a=fma(xhi.z,fhi[j].z,a); b=fma(xhi.z,ghi[j].z,b); a=fma(xhi.w,fhi[j].w,a); b=fma(xhi.w,ghi[j].w,b);
                        af[i][j]=a; ag[i][j]=b;
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int i=0; i<RM; ++i) {
                const int gm=m0+ty*RM+i;
                if (gm<M) {
                    const float i0=inv0[gm], i1=inv1[gm];
                    const float w0=mw[(gm*4+q)*2+0], w1=mw[(gm*4+q)*2+1];
                    const size_t base=size_t(gm)*C+gn0;
                    const float2 hv=*(const device float2*)(h+size_t(gm)*hrow_stride+hq_off+gn0);
                    const bfloat2 b0=*(const device bfloat2*)(s0+base), b1=*(const device bfloat2*)(s1+base);
                    *(device float2*)(tp+base)=float2(
                        (1.0f-metal::precise::tanh(af[i][0]))*hv.x+metal::precise::tanh(ag[i][0])*fma(w1,float(b1.x)*i1,w0*(float(b0.x)*i0)),
                        (1.0f-metal::precise::tanh(af[i][1]))*hv.y+metal::precise::tanh(ag[i][1])*fma(w1,float(b1.y)*i1,w0*(float(b0.y)*i0)));
                }
            }
            }
            threadgroup_clear(uint(tid), uint(NT), sg, swf, swg);
            """
    }

    static let messageGateFactored1Kernel = MLXFast.metalKernel(
        name: "inkling2_stage_msggate_fact1",
        inputNames: ["g", "wf", "wg", "h", "s0", "s1", "inv0", "inv1", "mw"],
        outputNames: ["tmp"],
        source: makeFactoredStagedBody(threeGates: false, reindex: mgReindexEnabled),
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true)

    static let messageGateFactored3Kernel = MLXFast.metalKernel(
        name: "inkling2_stage_msggate_fact3",
        inputNames: [
            "g0", "g1", "g2", "wf0", "wg0", "wf1", "wg1", "wf2", "wg2", "h", "s0", "s1", "inv0",
            "inv1", "mw",
        ],
        outputNames: ["t0", "t1", "t2"],
        source: makeFactoredStagedBody(threeGates: true, reindex: mgReindexEnabled),
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true)
}
