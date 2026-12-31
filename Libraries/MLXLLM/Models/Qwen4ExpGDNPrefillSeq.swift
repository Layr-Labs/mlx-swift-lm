// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// The Qwen4 GDN prompt-window recurrence (`gatedDeltaBlockedSeq` of
// MLXLMCommon/Qwen4ExpGDNBlocked.swift) with the value block as a parameter.
// The kernel sources are that file's `gdnBlockedSeqSource` and
// `gdnDeferredSource`, unchanged except for the kernel names.

import Foundation
import MLX
import MLXLMCommon

/// The stepper's prompt windows (one request, T >= 64, Dk == 128, no mask)
/// can run the blocked sequential recurrence with 8 or 16 value rows per
/// threadgroup (one or two rows per SIMD group) instead of 32 (four rows per
/// SIMD group, walked one after another), optionally with each step's y
/// reduction deferred into the next step (`deferY`, the same lane values
/// reduced). Each value row keeps its own 32 lanes, its four contiguous Dk
/// values a lane, the same Kahan dot, the same `simd_sum`s and the same
/// per-step order; only the number of threadgroups over the value rows
/// changes, so y and the state are the DB=32 kernel's bits. That kernel is
/// the stock `gated_delta_step`'s arithmetic, as is the packed prompt kernel
/// (probe-checked against it), so a recurrent state is the same whichever of
/// them ran a window.
///
/// At model load, on this GPU (`prepare`): every variant runs random windows
/// against DB=32, y and state compared bit for bit, and a mismatching variant
/// is dropped. The passing variants and the shared prompt path
/// (`gatedDeltaUpdate`: the packed kernel where its probe passed, else
/// DB=32) are then timed on a 512-token window of the layer geometry and
/// the fastest serves. Every candidate produces the same bits, so the choice
/// changes only time. Kill: DARKBLOOM_QWEN4_GDN_PREFILL_SEQ=0.
/// The winner also faces a register-only paired schedule on full four-step
/// tiles. DARKBLOOM_QWEN4_GDN_PREFILL_PAIR=0 keeps the first choice.
enum Qwen4ExpGDNPrefillSeq {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_SEQ"
    static let threads = 256
    static let minT = 64
    static let keyHeadDim = 128

    struct Variant: Hashable, CustomStringConvertible {
        let valueBlock: Int
        let deferY: Bool
        var description: String { "db\(valueBlock)" + (deferY ? "-dy" : "") }
    }

    static let variants: [Variant] = [
        Variant(valueBlock: 8, deferY: false), Variant(valueBlock: 16, deferY: false),
        Variant(valueBlock: 8, deferY: true), Variant(valueBlock: 16, deferY: true),
    ]

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    struct Geometry: Hashable {
        let dtype: String
        let keyHeads: Int
        let valueHeads: Int
        let valueHeadDim: Int
    }

    private struct PreparedKey: Hashable {
        let batch: Int
        let tokens: Int
        let dtype: String
        let keyDim: Int
        let valueDim: Int
        let keyHeads: Int
        let valueHeads: Int
        let valueBlock: Int
        let deferY: Bool
    }

    private struct PreparedLaunch {
        let launch: MLXFast.MLXFastKernel.Launch
        let tokensScalar: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        [Geometry: (variant: Variant?, paired: Bool, pair2FGates: Bool)] = [:]
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]
    /// Launches bound once per shape (`MLXFastKernel.prepare`): the same
    /// kernel, template, grid and outputs, so the same bits; only the
    /// per-call config rebuild drops. Bounded.
    nonisolated(unsafe) private static var preparedLaunches: [PreparedKey: PreparedLaunch] = [:]
    nonisolated(unsafe) private static var pairLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var pair2FGLaunches: [Int: MLXFast.MLXFastKernel.Launch] =
        [:]
    private static let preparedLaunchLimit = 64

    private static func geometry(q: MLXArray, v: MLXArray) -> Geometry {
        Geometry(
            dtype: String(describing: q.dtype), keyHeads: q.dim(2), valueHeads: v.dim(2),
            valueHeadDim: v.dim(3))
    }

    static func blockT(for dtype: DType) -> Int {
        dtype == .float32 ? 16 : 32
    }

    private static func kernel(blockT: Int, valueBlock: Int, deferY: Bool) -> MLXFast.MLXFastKernel
    {
        lock.lock()
        defer { lock.unlock() }
        let key = blockT * 1000 + valueBlock + (deferY ? 100_000 : 0)
        if let existing = kernels[key] { return existing }
        let name =
            "darkbloom_qwen4_gdn_prefill_seq_tb\(blockT)_db\(valueBlock)" + (deferY ? "_dy" : "")
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
            outputNames: ["y", "state_out"],
            source: deferY
                ? gdnPrefillSeqDeferredSource(blockT: blockT, valueBlock: valueBlock)
                : gdnPrefillSeqSource(blockT: blockT, valueBlock: valueBlock),
            header: gdnPrefillSeqHeader)
        kernels[key] = built
        return built
    }

    private static func cachedPreparedLaunch(
        B: Int, T: Int, dtype: DType, Dk: Int, Dv: Int, Hk: Int, Hv: Int,
        stateShape: [Int], valueBlock: Int, deferY: Bool
    ) -> PreparedLaunch {
        let key = PreparedKey(
            batch: B, tokens: T, dtype: String(describing: dtype), keyDim: Dk, valueDim: Dv,
            keyHeads: Hk, valueHeads: Hv, valueBlock: valueBlock, deferY: deferY)
        if let existing = lock.withLock({ preparedLaunches[key] }) {
            return existing
        }
        let built = kernel(blockT: blockT(for: dtype), valueBlock: valueBlock, deferY: deferY)
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ]
        let grid: (Int, Int, Int) = (threads * (Dv / valueBlock), Hv, B)
        let threadGroup: (Int, Int, Int) = (threads, 1, 1)
        let outputShapes: [[Int]] = [[B, T, Hv, Dv], stateShape]
        let outputDTypes: [DType] = [dtype, .float32]
        let launch: MLXFast.MLXFastKernel.Launch = built.prepare(
            template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes)
        let tokensScalar = MLXArray(T)
        eval(tokensScalar)
        let entry = PreparedLaunch(launch: launch, tokensScalar: tokensScalar)
        lock.withLock {
            if preparedLaunches.count >= preparedLaunchLimit {
                preparedLaunches.removeAll(keepingCapacity: true)
            }
            preparedLaunches[key] = entry
        }
        return entry
    }

    /// The recurrence over `[B, T, H, D]` windows with `valueBlock` rows per
    /// threadgroup; grid `(threads * Dv / valueBlock, Hv, B)`.
    static func run(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray,
        valueBlock: Int, deferY: Bool
    ) -> (MLXArray, MLXArray) {
        let B = q.dim(0)
        let T = q.dim(1)
        let Hv = v.dim(2)
        let Dv = v.dim(3)
        if Qwen4ExpGDNPromptPlan.enabled {
            let prepared = cachedPreparedLaunch(
                B: B, T: T, dtype: q.dtype, Dk: q.dim(3), Dv: Dv, Hk: q.dim(2), Hv: Hv,
                stateShape: state.shape, valueBlock: valueBlock, deferY: deferY)
            let inputs: [MLXArray] = [q, k, v, g, beta, state, prepared.tokensScalar]
            let outputs = prepared.launch(inputs)
            return (outputs[0], outputs[1])
        }
        let built = kernel(blockT: blockT(for: q.dtype), valueBlock: valueBlock, deferY: deferY)
        let outputs = built(
            [q, k, v, g, beta, state, MLXArray(T)],
            template: [
                ("InT", q.dtype),
                ("Dk", q.dim(3)),
                ("Dv", Dv),
                ("Hk", q.dim(2)),
                ("Hv", Hv),
            ],
            grid: (threads * (Dv / valueBlock), Hv, B),
            threadGroup: (threads, 1, 1),
            outputShapes: [[B, T, Hv, Dv], state.shape],
            outputDTypes: [q.dtype, .float32])
        return (outputs[0], outputs[1])
    }

    private static func covers(q: MLXArray, v: MLXArray, valueBlock: Int) -> Bool {
        q.ndim == 4 && v.ndim == 4 && q.dim(1) >= minT && q.dim(3) == keyHeadDim
            && v.dim(3) % 32 == 0 && v.dim(3) % valueBlock == 0 && q.dim(2) > 0
            && v.dim(2) % q.dim(2) == 0
    }

    /// The shared prompt path's choice for these flags (the pipelined
    /// kernel is an inexact opt-in; with it on, or the blocked kernels off,
    /// this module stays out).
    static func sharedPathGate(fusions: Bool, blockedSeq: Bool, pipelined: Bool) -> Bool {
        fusions && blockedSeq && !pipelined
    }
    private static var sharedPathIsExactBlocked: Bool {
        sharedPathGate(
            fusions: Qwen4ExpFusions.isEnabled, blockedSeq: Qwen4ExpGDNBlockedSeq.isEnabled(),
            pipelined: Qwen4ExpGDNPipelined.isEnabled())
    }

    /// `gatedDeltaUpdate(q:k:v:a:b:aLog:dtBias:state:mask: nil,
    /// useBlockedSeq: true)` for a prompt window, or nil where not covered
    /// (kill switch, flags, geometry, or the shared path selected).
    static func update(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray, aLog: MLXArray,
        dtBias: MLXArray, state: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard enabledInProcess, sharedPathIsExactBlocked, q.ndim == 4, v.ndim == 4,
            let plan = lock.withLock({ selected[geometry(q: q, v: v)] }),
            covers(q: q, v: v, valueBlock: plan.variant?.valueBlock ?? 32)
        else { return nil }
        let usePair2FG =
            plan.pair2FGates && pair2FGatesQualified(tokens: q.dim(1))
            && Device.defaultDevice().deviceType == .gpu
        let paired =
            plan.paired && q.dim(1).isMultiple(of: 4)
            && Device.defaultDevice().deviceType == .gpu
        guard usePair2FG || paired || plan.variant != nil else { return nil }
        let state = state.dtype == .float32 ? state : state.asType(.float32)
        if usePair2FG {
            let outputs = pair2FGates(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state)
            if outputs.count == 2 {
                Qwen4PrefillSelectorActivation.note(
                    .gdnPair2FGates,
                    detail: "tokens=\(q.dim(1)) keyHeads=\(q.dim(2))")
                return (outputs[0], outputs[1])
            }
        }
        let (g, beta) = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
        if paired {
            let outputs = pair(Window(q: q, k: k, v: v, g: g, beta: beta, state: state))
            if outputs.count == 2 { return (outputs[0], outputs[1]) }
        }
        guard let variant = plan.variant else { return nil }
        return run(
            q: q, k: k, v: v, g: g, beta: beta, state: state, valueBlock: variant.valueBlock,
            deferY: variant.deferY)
    }

    private struct Window {
        let q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
    }

    private static let pairEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_PAIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let pairKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_pair4",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"], source: gdnPrefillPairSource,
        header: gdnPrefillSeqHeader)

    /// `pairKernel`'s launch for `t` tokens, bound once (see `preparedLaunches`).
    private static func pairLaunch(tokens t: Int) -> MLXFast.MLXFastKernel.Launch {
        if let existing = lock.withLock({ pairLaunches[t] }) {
            return existing
        }
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32),
        ]
        let grid: (Int, Int, Int) = (32, 64, 32)
        let threadGroup: (Int, Int, Int) = (32, 4, 1)
        let outputShapes: [[Int]] = [[1, t, 32, 128], [1, 32, 128, 128]]
        let outputDTypes: [DType] = [.bfloat16, .float32]
        let launch: MLXFast.MLXFastKernel.Launch = pairKernel.prepare(
            template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes)
        lock.withLock {
            if pairLaunches.count >= preparedLaunchLimit {
                pairLaunches.removeAll(keepingCapacity: true)
            }
            pairLaunches[t] = launch
        }
        return launch
    }

    private static func pair(_ w: Window) -> [MLXArray] {
        let t = w.q.dim(1)
        guard t >= minT, t.isMultiple(of: 4), w.q.shape == [1, t, 16, 128],
            w.k.shape == w.q.shape, w.v.shape == [1, t, 32, 128],
            w.q.dtype == .bfloat16, w.k.dtype == .bfloat16, w.v.dtype == .bfloat16,
            w.g.shape == [1, t, 32], w.beta.shape == w.g.shape,
            w.g.dtype == .float32, w.beta.dtype == .float32,
            w.state.shape == [1, 32, 128, 128], w.state.dtype == .float32
        else { return [] }
        // The guard fixes the shapes `pairLaunch` binds: y = v's, state's.
        let inputs: [MLXArray] = [w.q, w.k, w.v, w.g, w.beta, w.state]
        let launch: MLXFast.MLXFastKernel.Launch = pairLaunch(tokens: t)
        let outputs = launch(inputs)
        guard outputs.count == 2, outputs[0].shape == w.v.shape, outputs[0].dtype == .bfloat16,
            outputs[1].shape == w.state.shape, outputs[1].dtype == .float32
        else { return [] }
        return outputs
    }

    /// Strict parser for `DARKBLOOM_QWEN4_GDN_PREFILL_FGATES`:
    /// unset/off -> off; pair2/force -> force; race/1/true/on/yes/auto -> race.
    static func parseMode(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["force", "pair2"].contains(r) { return "force" }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return "race" }
        return "off"
    }
    static let fgatesMode = parseMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_FGATES"])

    static let fgatesHeader = """
        #include <metal_stdlib>
        using namespace metal;
        template <typename U>
        inline U q4_gdn_sigmoid(U x) {
          auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
          return (x < 0) ? y : 1 - y;
        }
        template <typename U>
        inline U q4_gdn_logaddexp(U x, U y) {
          if (metal::isnan(x) || metal::isnan(y)) return metal::numeric_limits<U>::quiet_NaN();
          constexpr U inf = metal::numeric_limits<U>::infinity();
          U maxval = metal::max(x, y), minval = metal::min(x, y);
          return (minval == -inf || maxval == inf) ? maxval : (maxval + log1p(metal::exp(minval - maxval)));
        }

        """

    private static let pair2FGatesKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_pair2_fgates",
        inputNames: ["q", "k", "v", "a", "b", "a_log", "dt_bias", "state_in"],
        outputNames: ["y", "state_out"], source: gdnPrefillPair2FGatesSource,
        header: fgatesHeader, ensureRowContiguous: false, mathMode: .safe)

    static func pair2FGatesLaunch(tokens t: Int) -> MLXFast.MLXFastKernel.Launch {
        if let existing = lock.withLock({ pair2FGLaunches[t] }) { return existing }
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32),
        ]
        let launch: MLXFast.MLXFastKernel.Launch = pair2FGatesKernel.prepare(
            template: template, grid: (32, 64, 32), threadGroup: (32, 4, 1),
            outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
            outputDTypes: [.bfloat16, .float32])
        lock.withLock {
            if pair2FGLaunches.count >= preparedLaunchLimit {
                pair2FGLaunches.removeAll(keepingCapacity: true)
            }
            pair2FGLaunches[t] = launch
        }
        return launch
    }

    static func pair2FGatesQualified(tokens: Int) -> Bool {
        tokens >= minT && tokens.isMultiple(of: 2)
    }

    static func pair2FGates(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, state: MLXArray
    ) -> [MLXArray] {
        let t = q.dim(1)
        guard pair2FGatesQualified(tokens: t), q.shape == [1, t, 16, 128], k.shape == q.shape,
            v.shape == [1, t, 32, 128], q.dtype == .bfloat16, k.dtype == .bfloat16,
            v.dtype == .bfloat16, a.shape == [1, t, 32], b.shape == a.shape,
            a.dtype == .bfloat16, b.dtype == .bfloat16, aLog.shape == [32],
            dtBias.shape == [32], aLog.dtype == .bfloat16, dtBias.dtype == .bfloat16,
            state.shape == [1, 32, 128, 128], state.dtype == .float32
        else { return [] }
        let inputs: [MLXArray] = [
            contiguous(q), contiguous(k), contiguous(v), a, b,
            contiguous(aLog), contiguous(dtBias), contiguous(state),
        ]
        let launch: MLXFast.MLXFastKernel.Launch = pair2FGatesLaunch(tokens: t)
        let outputs = launch(inputs)
        guard outputs.count == 2, outputs[0].shape == v.shape, outputs[0].dtype == .bfloat16,
            outputs[1].shape == state.shape, outputs[1].dtype == .float32
        else { return [] }
        return outputs
    }

    private static func choosePair2FGates(
        _ first: Window, incumbent: (Window) -> (MLXArray, MLXArray)
    ) -> Bool {
        guard fgatesMode != "off", Qwen4ExpGDNPrefill.isEnabled,
            first.q.dtype == .bfloat16, first.q.dim(2) == 16, first.v.dim(2) == 32,
            first.v.dim(3) == 128, Device.defaultDevice().deviceType == .gpu
        else { return false }
        return
            (try? withError { error -> Bool in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                let length = first.q.dim(1)
                let aLog = (MLXRandom.normal([32], key: MLXRandom.key(9301)) * 0.5).asType(
                    .bfloat16)
                let dtBias = (MLXRandom.normal([32], key: MLXRandom.key(9302)) * 0.5).asType(
                    .bfloat16)
                eval(aLog, dtBias)
                var coldProbes = [(w: Window, a: MLXArray, b: MLXArray)]()
                for (i, t) in [length, length, minT, 74].enumerated() {
                    let base = randomWindow(
                        seed: UInt64(9310 + i), T: t, keyHeads: 16, valueHeads: 32, keyDim: 128,
                        valueDim: 128, dtype: .bfloat16)
                    let ab =
                        (MLXRandom.normal([1, t, 64], key: MLXRandom.key(UInt64(9320 + i))) * 0.7)
                        .asType(.bfloat16)
                    let rawA = ab[0..., 0..., 0 ..< 32]
                    let rawB = ab[0..., 0..., 32 ..< 64]
                    let gates = Qwen4ExpFusions.gdnGates(
                        a: rawA, b: rawB, aLog: aLog, dtBias: dtBias)
                    let st = i == 1 ? MLXArray.zeros(base.state.shape, dtype: .float32) : base.state
                    eval(ab, gates.g, gates.beta, st)
                    let w = Window(
                        q: base.q, k: base.k, v: base.v, g: gates.g, beta: gates.beta, state: st)
                    let got = pair2FGates(
                        q: w.q, k: w.k, v: w.v, a: rawA, b: rawB, aLog: aLog, dtBias: dtBias,
                        state: w.state)
                    try error.check()
                    guard got.count == 2 else { return false }
                    let ref = run(
                        q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                        valueBlock: 32,
                        deferY: false)
                    try error.check()
                    guard try Qwen4ExpGDNPrefill.sameBits(got, [ref.0, ref.1]) else { return false }
                    if i < 2 { coldProbes.append((w, rawA, rawB)) }
                }
                if Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: fgatesMode, exact: true, qualified: pair2FGatesQualified(tokens: length)
                ) {
                    return true
                }
                for extra in 0 ..< 4 {
                    let base = randomWindow(
                        seed: UInt64(9340 + extra), T: length, keyHeads: 16, valueHeads: 32,
                        keyDim: 128, valueDim: 128, dtype: .bfloat16)
                    let ab =
                        (MLXRandom.normal(
                            [1, length, 64], key: MLXRandom.key(UInt64(9350 + extra)))
                        * 0.7).asType(.bfloat16)
                    eval(ab)
                    coldProbes.append((base, ab[0..., 0..., 0 ..< 32], ab[0..., 0..., 32 ..< 64]))
                }
                let race = try Qwen4ExpHCPrefillNax.coldRace(
                    "GDN paired prefill gates T=\(length)", pairs: 10, warmup: 2, cutoff: 0.985
                ) { alt in
                    var outs = [MLXArray]()
                    outs.reserveCapacity(coldProbes.count * 2)
                    for p in coldProbes {
                        if alt {
                            let o = pair2FGates(
                                q: p.w.q, k: p.w.k, v: p.w.v, a: p.a, b: p.b,
                                aLog: aLog, dtBias: dtBias, state: p.w.state)
                            outs.append(contentsOf: o)
                        } else {
                            let gates = Qwen4ExpFusions.gdnGates(
                                a: p.a, b: p.b, aLog: aLog, dtBias: dtBias)
                            let ww = Window(
                                q: p.w.q, k: p.w.k, v: p.w.v, g: gates.g, beta: gates.beta,
                                state: p.w.state)
                            let r = incumbent(ww)
                            outs.append(r.0)
                            outs.append(r.1)
                        }
                    }
                    try error.check()
                    return outs
                }
                try error.check()
                return race.won
            }) ?? false
    }

    /// Qualify the paired schedule separately. Misaligned tails and a lost
    /// comparison retain the original tournament's winner, including shared.
    private static func choosePair(
        _ first: Window, incumbent: (Window) -> (MLXArray, MLXArray)
    ) -> Bool {
        guard pairEnabled, Qwen4ExpGDNPrefill.isEnabled, first.q.dtype == .bfloat16,
            first.q.dim(2) == 16, first.v.dim(2) == 32, first.v.dim(3) == 128,
            Device.defaultDevice().deviceType == .gpu
        else { return false }
        return
            (try? withError { error -> Bool in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                let length = first.q.dim(1)
                var inputs = [Window]()
                for (i, t) in [length, length, length, minT, 76].enumerated() {
                    var w =
                        i == 0
                        ? first
                        : randomWindow(
                            seed: UInt64(9200 + i), T: t, keyHeads: 16, valueHeads: 32, keyDim: 128,
                            valueDim: 128, dtype: .bfloat16)
                    if i == 1 {
                        w = Window(
                            q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta,
                            state: MLXArray.zeros(w.state.shape, dtype: .float32))
                    }
                    try error.check()
                    let result = pair(w)
                    try error.check()
                    guard result.count == 2 else { return false }
                    let ref = run(
                        q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                        valueBlock: 32, deferY: false)
                    try error.check()
                    guard try Qwen4ExpGDNPrefill.sameBits(result, [ref.0, ref.1]) else {
                        return false
                    }
                    let (y, state) = incumbent(w)
                    try error.check()
                    guard try Qwen4ExpGDNPrefill.sameBits(result, [y, state]) else { return false }
                    if i < 3 { inputs.append(w) }
                }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "GDN paired prefill", outputs: 2
                ) { alternative, i in
                    if alternative {
                        let result = pair(inputs[i])
                        try error.check()
                        return result
                    }
                    let (y, state) = incumbent(inputs[i])
                    try error.check()
                    return [y, state]
                }
                try error.check()
                return faster
            }) ?? false
    }

    private static func randomWindow(
        seed: UInt64, T: Int, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        dtype: DType
    ) -> Window {
        let key = MLXRandom.split(key: MLXRandom.key(seed), into: 6)
        let rawQ = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[0])
        let rawK = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[1])
        // L2-normalised q and k, as the layer's prework writes them.
        let q =
            (rawQ * rsqrt((rawQ * rawQ).sum(axis: -1, keepDims: true))
            * pow(Float(keyDim), -0.5)).asType(dtype)
        let k = (rawK * rsqrt((rawK * rawK).sum(axis: -1, keepDims: true))).asType(dtype)
        let v = MLXRandom.normal([1, T, valueHeads, valueDim], key: key[2]).asType(dtype)
        let g = MLXRandom.uniform(
            low: Float(0.5), high: Float(1.0), [1, T, valueHeads], key: key[3])
        let beta = MLXRandom.uniform(
            low: Float(0), high: Float(1), [1, T, valueHeads], key: key[4])
        let state = MLXRandom.normal([1, valueHeads, valueDim, keyDim], key: key[5]) * 0.1
        eval(q, k, v, g, beta, state)
        return Window(q: q, k: k, v: v, g: g, beta: beta, state: state)
    }

    /// Load-time check and choice for one layer geometry (see the type).
    static func prepare(
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int, dtype: DType = .bfloat16
    ) {
        guard enabledInProcess, sharedPathIsExactBlocked, keyDim == keyHeadDim,
            valueDim % 32 == 0, keyHeads > 0, valueHeads % keyHeads == 0
        else {
            if enabledInProcess, fgatesMode != "off", !sharedPathIsExactBlocked {
                FileHandle.standardError.write(
                    Data(
                        ("[qwen4-gdn-prefill-fgates] load-time check skipped: "
                            + "sharedPathIsExactBlocked=false (requires FUSIONS, "
                            + "GDN_BLOCKED_SEQ and DARKBLOOM_QWEN4_GDN_PIPELINED=0)\n").utf8))
            }
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        // Bit check: several lengths, a partial last block included.
        var passing = variants.filter { valueDim % $0.valueBlock == 0 }
        for (seed, T) in [(0, 512), (1, 77), (2, 160)] where !passing.isEmpty {
            let w = randomWindow(
                seed: UInt64(9100 + seed), T: T, keyHeads: keyHeads, valueHeads: valueHeads,
                keyDim: keyDim, valueDim: valueDim, dtype: dtype)
            let reference = run(
                q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state, valueBlock: 32,
                deferY: false)
            eval(reference.0, reference.1)
            passing = passing.filter { variant in
                let candidate = run(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                    valueBlock: variant.valueBlock, deferY: variant.deferY)
                let same =
                    arrayEqual(reference.0.view(dtype: .uint16), candidate.0.view(dtype: .uint16))
                    .item(Bool.self)
                    && arrayEqual(
                        reference.1.view(dtype: .uint32), candidate.1.view(dtype: .uint32)
                    ).item(Bool.self)
                return same
            }
        }
        // Timing: the shared path and each passing variant, interleaved,
        // best of several rounds of back-to-back windows.
        let w = randomWindow(
            seed: 9200, T: 512, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim,
            valueDim: valueDim, dtype: dtype)
        let shared: (Window) -> (MLXArray, MLXArray) = { w in
            Qwen4ExpGDNPacked.update(
                q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
                ?? gatedDeltaBlockedSeq(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
        }
        var candidates:
            [(name: String, variant: Variant?, body: (Window) -> (MLXArray, MLXArray))] = [
                ("shared", nil, shared)
            ]
        for variant in passing {
            candidates.append(
                (
                    variant.description, variant,
                    { w in
                        run(
                            q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                            valueBlock: variant.valueBlock, deferY: variant.deferY)
                    }
                ))
        }
        var best = [Double](repeating: .infinity, count: candidates.count)
        let chain = 6
        let answers = candidates.dropFirst().map {
            Qwen4ExpKernelTable.settled("GDN prefill \($0.name) vs shared")
        }
        let raced = answers.contains(where: { $0 == nil })
        for round in 0 ..< (raced ? 6 : 0) {
            for (index, candidate) in candidates.enumerated() {
                Stream().synchronize()
                let t0 = Qwen4ExpKernelTrialClock.now()
                var outputs: [MLXArray] = []
                for _ in 0 ..< chain {
                    let (y, s) = candidate.body(w)
                    outputs.append(y)
                    outputs.append(s)
                }
                eval(outputs)
                Stream().synchronize()
                let ms = Double(Qwen4ExpKernelTrialClock.now() - t0) / 1e6 / Double(chain)
                // Round 0 compiles the pipelines.
                if round > 0 { best[index] = min(best[index], ms) }
            }
        }
        let winner =
            raced
            ? best.indices.min(by: { best[$0] < best[$1] }) ?? 0
            : (answers.firstIndex(of: true) ?? -1) + 1
        let chosen = candidates[winner].variant
        let geometry = Geometry(
            dtype: String(describing: dtype), keyHeads: keyHeads, valueHeads: valueHeads,
            valueHeadDim: valueDim)
        let paired = choosePair(w, incumbent: candidates[winner].body)
        let activeFallback: (Window) -> (MLXArray, MLXArray)
        if paired {
            activeFallback = { win in
                let o = pair(win)
                return o.count == 2 ? (o[0], o[1]) : candidates[winner].body(win)
            }
        } else {
            activeFallback = candidates[winner].body
        }
        let pair2FG = choosePair2FGates(w, incumbent: activeFallback)
        lock.withLock { selected[geometry] = (chosen, paired, pair2FG) }
        // Bind the serving launches now: the split prompt's 256-token halves
        // (`Qwen4ExpGDNPrefill`) and whole 512-token windows.
        for t in [256, 512] {
            if pair2FG { _ = pair2FGatesLaunch(tokens: t) }
            if paired { _ = pairLaunch(tokens: t) }
            if Qwen4ExpGDNPromptPlan.enabled, let chosen {
                _ = cachedPreparedLaunch(
                    B: 1, T: t, dtype: dtype, Dk: keyDim, Dv: valueDim, Hk: keyHeads,
                    Hv: valueHeads, stateShape: [1, valueHeads, valueDim, keyDim],
                    valueBlock: chosen.valueBlock, deferY: chosen.deferY)
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let timings = candidates.indices.map {
            "\(candidates[$0].name)=\(raced ? String(format: "%.3f", best[$0]) + "ms" : "table")"
        }.joined(separator: " ")
        let message =
            "[qwen4-gdn-prefill-seq] load-time self-check: \(passing.count)/"
            + "\(variants.count) variants exact; T=512 \(timings); "
            + "fallback=\(candidates[winner].name), paired tiles=\(paired), "
            + "pair2_fgates=\(pair2FG), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpGDNPrefillSeq`'s load-time check and choice (one GDN layer's
    /// geometry covers every GDN layer), so serving never syncs on it.
    func prepareGDNPrefillSeqSelfCheck() {
        let gdnLayers = model.layers.compactMap(\.linearAttn)
        guard let gdn = gdnLayers.first else { return }
        Qwen4ExpGDNPrefillSeq.prepare(
            keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
            valueDim: gdn.headVDim)
        Qwen4ExpGDNPrefillPrework.prepareSliding(gdn)
        for layer in gdnLayers { layer.qwen4PromptNormStream = nil }
        if configuration.modelType.hasPrefix("qwen4_moe"), Qwen4ExpGDNPrefill.isEnabled,
            Qwen4ExpInexactOptIn.onM5Ultra(
                "DARKBLOOM_QWEN4_GDN_WIDE_GATED_NORM", modelType: configuration.modelType,
                environment: Qwen4ExpEnvironment.snapshot),
            case .sigmoid = gdn.norm.gateActivation, gdn.headVDim == 128,
            Qwen4ExpGDNGatedNorm.preCheckPrompt(
                weight: gdn.norm.weight, eps: gdn.norm.eps, valueHeads: gdn.numVHeads)
        {
            for layer in gdnLayers where layer.norm.eps == gdn.norm.eps {
                layer.qwen4PromptNormStream = StreamOrDevice.default
            }
        }
        Qwen4ExpGDNPrefill.preCheckSplit(gdnLayers)
    }
}

private let gdnPrefillSeqHeader = """
    #include <metal_stdlib>
    using namespace metal;
    """

private func gdnPrefillSeqSource(blockT: Int, valueBlock: Int) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        // Preserve the canonical gated_delta_step reduction exactly: one
        // 32-lane SIMD group per value row, with each lane owning four
        // contiguous Dk values. Eight SIMD groups cover DB / 8 value rows
        // each.
        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        alignas(16) threadgroup InT k_s[TB][Dk + 8];
        alignas(16) threadgroup InT q_s[TB][Dk + 8];
        alignas(16) threadgroup InT v_s[TB][DB + 8];
        alignas(16) threadgroup float g_s[TB];
        alignas(16) threadgroup float b_s[TB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    out = simd_sum(out);
                    if (lane == 0) {
                        y_base[(size_t)(t0 + t) * Hv * Dv + dv] =
                            (InT)out;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
    \(KernelScratch.clear("k_s q_s v_s g_s b_s"))
    """
}

private func gdnPrefillSeqDeferredSource(blockT: Int, valueBlock: Int) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        alignas(16) threadgroup InT k_s[TB][Dk + 8];
        alignas(16) threadgroup InT q_s[TB][Dk + 8];
        alignas(16) threadgroup InT v_s[TB][DB + 8];
        alignas(16) threadgroup float g_s[TB];
        alignas(16) threadgroup float b_s[TB];
        alignas(16) threadgroup InT y_s[TB][DB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float pend[DV_PER_SIMD];
            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    // The previous step's y reduction, off the recurrence's
                    // critical path (the same lane values, so the same sum).
                    if (t > 0) {
                        const float yprev = simd_sum(pend[j]);
                        if (lane == 0) {
                            y_s[t - 1][dv] = (InT)yprev;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    pend[j] = out;
                }
            }
            for (int j = 0; j < DV_PER_SIMD; ++j) {
                const float ylast = simd_sum(pend[j]);
                if (lane == 0) {
                    y_s[tt - 1][simd * DV_PER_SIMD + j] = (InT)ylast;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, c = p % DB;
                y_base[(size_t)(t0 + r) * Hv * Dv + c] = y_s[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
    \(KernelScratch.clear("k_s q_s v_s g_s b_s y_s"))
    """
}

/// Each SIMD group owns two adjacent value rows. A four-step tile delays
/// only the independent y reductions. There is no threadgroup exchange.
private let gdnPrefillPairSource = """
    using Four = metal::vec<InT, 4>;
    using Two = metal::vec<InT, 2>;
    const int lane = thread_index_in_simdgroup;
    const int dv = 2 * thread_position_in_grid.y;
    const int hv = thread_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int T = q_shape[1];
    const int d0 = lane * 4;
    const size_t base = (hv * Dv + dv) * Dk + d0;
    const bool wide = ((reinterpret_cast<ulong>(q) | reinterpret_cast<ulong>(k)) & 7ul) == 0;
    float st[2][4];
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) st[j][i] = state_in[base + j * Dk + i];
    }
    for (int t0 = 0; t0 < T; t0 += 4) {
        float pending[4][2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const size_t t = size_t(t0 + r);
            const size_t off = (t * Hk + hk) * Dk + d0;
            const size_t h = t * Hv + hv;
            const float gt = g[h], bt = beta[h];
            Four kt, qt;
            if (wide) {
                kt = *(const device Four*)(k + off);
                qt = *(const device Four*)(q + off);
            } else {
                for (int i = 0; i < 4; ++i) {
                    kt[i] = k[off + i];
                    qt[i] = q[off + i];
                }
            }

            float kv[2];
            for (int j = 0; j < 2; ++j) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float sum = 0.0f;
                float compensation = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] * gt;
                    const float product = st[j][i] * (float)kt[i];
                    const float corrected = product - compensation;
                    const float next = sum + corrected;
                    compensation = (next - sum) - corrected;
                    sum = next;
                }
                kv[j] = sum;
            }
            for (int j = 0; j < 2; ++j) {
                const float mem = simd_sum(kv[j]);
                const float delta = ((float)v[h * Dv + dv + j] - mem) * bt;
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] + (float)kt[i] * delta;
                    out += st[j][i] * (float)qt[i];
                }
                pending[r][j] = out;
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            Two pair;
            for (int j = 0; j < 2; ++j) pair[j] = (InT)simd_sum(pending[r][j]);
            if (lane == 0) {
                const size_t off = (size_t(t0 + r) * Hv + hv) * Dv + dv;
                *(device Two*)(y + off) = pair;
            }
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) state_out[base + j * Dk + i] = st[j][i];
    }
    """

/// 50-GPR 2-step tile with inline exact `gdnGates` (strided `a`/`b`).
private let gdnPrefillPair2FGatesSource = """
    using Four = metal::vec<InT, 4>;
    using Two = metal::vec<InT, 2>;
    const int lane = thread_index_in_simdgroup;
    const int dv = 2 * thread_position_in_grid.y;
    const int hv = thread_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int T = q_shape[1];
    const int d0 = lane * 4;
    const size_t base = (size_t(hv) * Dv + dv) * Dk + d0;
    const int64_t a_s1 = a_strides[1], b_s1 = b_strides[1];
    const device InT* ap = a + int64_t(hv) * a_strides[2];
    const device InT* bp = b + int64_t(hv) * b_strides[2];
    const float decay = -metal::precise::exp(float(a_log[hv]));
    const InT dtb_h = dt_bias[hv];
    float st[2][4];
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) st[j][i] = state_in[base + j * Dk + i];
    }
    for (int t0 = 0; t0 < T; t0 += 2) {
        float pending[2][2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            const size_t t = size_t(t0 + r);
            const size_t off = (t * Hk + hk) * Dk + d0;
            const size_t h = t * Hv + hv;
            const InT sp = q4_gdn_logaddexp(ap[int64_t(t) * a_s1] + dtb_h, InT(0));
            const float gt = metal::precise::exp(decay * float(sp));
            const float bt = float(q4_gdn_sigmoid(bp[int64_t(t) * b_s1]));
            const Four kt = as_type<Four>(ushort4(*(const device packed_ushort4*)(k + off)));
            float kv[2];
            for (int j = 0; j < 2; ++j) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float sum = 0.0f, comp = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] * gt;
                    const float prod = st[j][i] * float(kt[i]);
                    const float corr = prod - comp;
                    const float next = sum + corr;
                    comp = (next - sum) - corr;
                    sum = next;
                }
                kv[j] = sum;
            }
            const Four qt = as_type<Four>(ushort4(*(const device packed_ushort4*)(q + off)));
            for (int j = 0; j < 2; ++j) {
                const float mem = simd_sum(kv[j]);
                const float delta = (float(v[h * Dv + dv + j]) - mem) * bt;
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] + float(kt[i]) * delta;
                    out += st[j][i] * float(qt[i]);
                }
                pending[r][j] = out;
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            Two pair;
            for (int j = 0; j < 2; ++j) pair[j] = InT(simd_sum(pending[r][j]));
            if (lane == 0) {
                const size_t off = (size_t(t0 + r) * Hv + hv) * Dv + dv;
                *(device Two*)(y + off) = pair;
            }
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) state_out[base + j * Dk + i] = st[j][i];
    }
    """
