// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 (`qwen4_moe` / `qwen4_exp`, `qwen4L2`) Gated DeltaNet prompt windows.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// The prompt-window chain of a Qwen4 Gated DeltaNet layer, owned by Qwen4
/// and dispatched from `Qwen4ExpDecoderLayer` for one-request prompt chunks
/// (more than the 16 rows of any MTP verification window). It reads the
/// layer's weights from `Qwen35GatedDeltaNet` (the module Qwen4 loads them
/// into) and computes what `Qwen35GatedDeltaNet.cbv2Recurrent` computes for
/// such a window, op for op: the input projections, the causal depthwise
/// conv and SiLU, the L2 q/k norm, the gated delta recurrence (the
/// packed/blocked prompt kernels), the gated output norm and the output
/// projection, with the same output and recurrent states, and it drops the
/// layer's multirow batched states as that path does. Decode steps,
/// verification windows and multirow rows keep `Qwen35GatedDeltaNet`.
/// Kill: DARKBLOOM_QWEN4_GDN_PREFILL_MODULE=0.
enum Qwen4ExpGDNPrefill {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_MODULE"
    /// Wider than any MTP verification window (at most 16 rows).
    static let minimumTokens = 17

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// A prompt window's staged recurrent states are computed with their
    /// layer: the layer's output `depends` on them (`tie`). Staged, they stay
    /// lazy until the chunk's transaction evaluates them at its end, and until
    /// then the conv state (`contiguous(qkv[.., S-3..., ..])`) keeps the
    /// layer's whole qkv: 32 MiB a GDN layer for A3B at a 2,048-token chunk,
    /// about 0.94 GiB by the last of its 30 GDN layers (PROVIDER's census:
    /// +0.15 GiB per QSA interval, freed at the next chunk). The same kernels
    /// in another order: the same output and state bits, and no sync. The
    /// PLE layer's staged state is tied the same way
    /// (`Qwen4ExpPLELayer.cbv2Forward(tieState:)`). `qwen4_moe` by default;
    /// an on word extends it to Flash-Next.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_STATE_TIE=0.
    static let stateTieEnvFlag = "DARKBLOOM_QWEN4_PREFILL_STATE_TIE"

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func stateTieApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[stateTieEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// `output`, evaluated only with `states` (see `stateTieEnvFlag`): the
    /// same buffer.
    static func tie(_ output: MLXArray, to states: [MLXArray]) -> MLXArray {
        states.isEmpty ? output : depends(input: output, dependencies: states)
    }

    /// Evaluate bit comparisons together. Rounded y alone can hide a state error.
    static func sameBits(_ values: [MLXArray], _ reference: [MLXArray]) throws -> Bool {
        guard !values.isEmpty, values.count == reference.count else { return false }
        var flags = [MLXArray]()
        for (a, b) in zip(values, reference) {
            guard a.shape == b.shape, a.dtype == b.dtype,
                a.dtype == .bfloat16 || a.dtype == .float32
            else { return false }
            let bits: DType = a.dtype == .bfloat16 ? .uint16 : .uint32
            let flag = arrayEqual(a.view(dtype: bits), b.view(dtype: bits))
            guard flag.size == 1, flag.dtype == .bool else { return false }
            flags.append(flag)
        }
        try checkedEval(flags)
        return flags.allSatisfy { $0.item(Bool.self) }
    }

    static func applies(_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray) -> Bool {
        isEnabled && gdn.qkNormalization == .qwen4L2 && inputs.ndim == 3
            && inputs.dim(0) == 1 && inputs.dim(1) >= minimumTokens
            && !(gdn.inProjQKV is HadamardQuantizedLinear)
    }

    /// `gdn.cbv2Recurrent(inputs, states:)` for a one-request prompt window;
    /// nil where `applies` does not hold.
    static func recurrent(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
        tieStates: Bool = false
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        guard applies(gdn, inputs), states.count == 1 else { return nil }
        typealias P = Qwen4ExpDecodeProfile
        let S = inputs.dim(1)
        let keep = { (x: MLXArray) in Qwen4ExpActivation.keep(x) }
        if splitOverride ?? (splitRows && splitVerified),
            let split = splitRecurrent(gdn, inputs, states: states, tieStates: tieStates)
        {
            return split
        }

        let (qkv, z, b, a) = P.substage(
            "gdn.proj", { gdn.projectInputs(inputs, B: 1, S: S) },
            arrays: { [$0.0, $0.1, $0.2, $0.3] })
        // GDNPromptPlan (918cc1fa-7de2-4204-9525-f7de9d1df4ed): shared zeros on cold windows.
        let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
        let convState =
            states[0]?.conv
            ?? coldStates?.conv
            ?? MLXArray.zeros([1, gdn.convKernelSize - 1, gdn.convDim], dtype: inputs.dtype)
        let ssmState =
            states[0]?.ssm
            ?? coldStates?.ssm
            ?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)

        let nKeep = gdn.convKernelSize - 1
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        let newConvState: MLXArray
        if let prework = P.substage(
            "gdn.qk",
            {
                Qwen4ExpGDNPrefillPrework.applyWithConvState(
                    convState: convState, qkv: qkv, weight: gdn.conv1d.weight,
                    bias: gdn.conv1d.bias, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads,
                    keyDim: gdn.headKDim, valueDim: gdn.headVDim)
            },
            arrays: { p in
                guard let p else { return [] }
                return p.convState.map { [p.q, p.k, p.v, $0] } ?? [p.q, p.k, p.v]
            })
        {
            (q, k, v) = (prework.q, prework.k, prework.v)
            // The last K-1 rows of [conv state; window]: the window's own.
            newConvState = prework.convState ?? contiguous(qkv[0..., (S - nKeep)..., 0...])
        } else {
            // Causal depthwise conv over [conv state; window], then SiLU.
            let convInput = concatenated([keep(convState), keep(qkv)], axis: 1)
            newConvState = keep(convInput[0..., (convInput.dim(1) - nKeep)...])
            let conv = gdn.conv1d(convInput)
            let convOut = keep(
                Qwen4ExpFusions.isEnabled ? Qwen4ExpFusions.silu(conv) : silu(conv))
            let convSplit = MLX.split(convOut, indices: [gdn.keyDim, 2 * gdn.keyDim], axis: -1)
            v = keep(convSplit[2].reshaped(1, S, gdn.numVHeads, gdn.headVDim))
            (q, k) = P.substage(
                "gdn.qk",
                {
                    l2QK(
                        q: convSplit[0].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
                        k: convSplit[1].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
                        headDim: gdn.headKDim)
                }, arrays: { [$0.0, $0.1, v] })
        }

        let (out, newSsmState) = P.substage(
            "gdn.recur",
            {
                gatedDeltaUpdate(
                    q: q, k: k, v: v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                    state: ssmState, mask: nil, useBlockedSeq: true,
                    inexactPrefill: gdn.inexactPrefill)
            }, arrays: { [$0.0, $0.1] })
        // As the shared prompt path: a one-request window drops the last
        // multirow step's batched states (they would stay resident).
        gdn.qwen4ClearRowBatch()

        let normedOut = P.substage("gdn.norm") { () -> MLXArray in
            if gdn.qwen4PromptNormStream == StreamOrDevice.default,
                case .sigmoid = gdn.norm.gateActivation,
                let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
                    out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
            {
                return fused
            }
            return gdn.gatedOutputNorm(out, gate: z)
        }
        let output = P.substage("gdn.out_proj") {
            Qwen4ExpAffineQMM.apply(gdn.outProj, normedOut.reshaped(1, S, -1))
        }
        return (
            tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
            [CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
        )
    }

    /// SPLIT_ROWS: rows 0 ..< S/2 (A) and S/2 ..< S (B) of one prompt window.
    /// in(A); prework(A); rec(A) with in(B) encoded right after it (no buffer
    /// shared, so MLX puts them in one barrier epoch); prework(B) with A's last
    /// three qkv rows as its conv history; rec(B) from A's state; the gated norm
    /// per half (row-wise), one concatenation, the whole-window out-projection.
    /// Same arithmetic per row and per step, checked at load
    /// (`preCheckSplit`). `DARKBLOOM_QWEN4_GDN_SPLIT_ROWS` -> `splitRows`, read
    /// per window.
    nonisolated(unsafe) static var splitRows: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_ROWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var splitVerified = false
    @TaskLocal static var splitOverride: Bool?
    /// Full form: out(A) on `Qwen4ExpGDNHalfOut` beside rec(B), norm(A) beside
    /// prework(B). `DARKBLOOM_QWEN4_GDN_SPLIT_FULL` -> `splitFull`, read per
    /// window; needs `Qwen4ExpGDNHalfOut.verified`.
    nonisolated(unsafe) static var splitFull: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_FULL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var splitFullOverride: Bool?

    private static func splitRecurrent(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
        tieStates: Bool
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        let S = inputs.dim(1)
        let h = S / 2
        let nKeep = gdn.convKernelSize - 1
        guard S >= 256, S % 8 == 0, h >= Qwen4ExpGDNPrefillSeq.minT, h > nKeep else { return nil }
        let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
        let convState =
            states[0]?.conv
            ?? coldStates?.conv
            ?? MLXArray.zeros([1, nKeep, gdn.convDim], dtype: inputs.dtype)
        let ssmState =
            states[0]?.ssm
            ?? coldStates?.ssm
            ?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)
        func prework(_ conv: MLXArray, _ qkv: MLXArray)
            -> (q: MLXArray, k: MLXArray, v: MLXArray, convState: MLXArray?)?
        {
            Qwen4ExpGDNPrefillPrework.applyWithConvState(
                convState: conv, qkv: qkv, weight: gdn.conv1d.weight, bias: gdn.conv1d.bias,
                keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
                valueDim: gdn.headVDim)
        }
        func recur(
            _ p: (q: MLXArray, k: MLXArray, v: MLXArray), a: MLXArray, b: MLXArray,
            state: MLXArray
        ) -> (MLXArray, MLXArray)? {
            PromptDelta(q: p.q, k: p.k, v: p.v, a: a, b: b, state: state).update(gdn)
        }
        // The whole-window path's own choice, per half (row-wise).
        func norm(_ out: MLXArray, _ z: MLXArray) -> MLXArray? {
            if gdn.qwen4PromptNormStream == StreamOrDevice.default,
                case .sigmoid = gdn.norm.gateActivation,
                let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
                    out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
            {
                return fused
            }
            return gdn.gatedOutputNorm(out, gate: z)
        }
        let a0 = gdn.projectInputs(inputs[0..., ..<h, 0...], B: 1, S: h)
        guard let preA = prework(convState, a0.qkv),
            let recA = recur((preA.q, preA.k, preA.v), a: a0.a, b: a0.b, state: ssmState)
        else { return nil }
        // Encode in(B) after rec(A): an order-only dependency, no shared buffer.
        // Full form: A's gate rows are made contiguous here (the copy the gated
        // norm makes anyway), so norm(A) needs no barrier of its own later.
        let fullForm =
            (splitFullOverride ?? (splitFull && Qwen4ExpGDNHalfOut.verified))
            && Qwen4ExpGDNHalfOut.supports(gdn.outProj) != nil
        // With the strided-gate norm (dadon's 2df37386) there is no copy to place.
        let zCopy = fullForm && !Qwen4ExpGDNGatedNorm.promptZStridedEnabled
        let zA = zCopy ? contiguous(a0.z) : a0.z
        let b0 = gdn.projectInputs(
            depends(
                input: inputs[0..., h..., 0...], dependencies: zCopy ? [recA.0, zA] : [recA.0]),
            B: 1, S: h)
        guard let preB = prework(contiguous(a0.qkv[0..., (h - nKeep)..., 0...]), b0.qkv)
        else { return nil }
        let output: MLXArray
        let recB: (MLXArray, MLXArray)
        if fullForm, let half = Qwen4ExpGDNHalfOut.supports(gdn.outProj) {
            // [prework(B), norm(A)] then [rec(B), out(A)]: order-only dependencies.
            guard let normA = norm(depends(input: recA.0, dependencies: [preB.q]), zA),
                let rB = recur(
                    (depends(input: preB.q, dependencies: [normA]), preB.k, preB.v), a: b0.a,
                    b: b0.b, state: recA.1),
                case let outA = Qwen4ExpGDNHalfOut.dispatch(
                    depends(input: normA.reshaped([h, -1]), dependencies: [rB.0]), half),
                let normB = norm(depends(input: rB.0, dependencies: [outA]), b0.z)
            else { return nil }
            recB = rB
            let inputB = normB.reshaped([h, -1])
            let joined =
                Qwen4ExpGDNHalfOut.launchJoined(first: outA, inputB, half)
                ?? concatenated([outA, Qwen4ExpGDNHalfOut.dispatch(inputB, half)], axis: 0)
            output = joined.reshaped(1, S, -1)
        } else {
            guard let rB = recur((preB.q, preB.k, preB.v), a: b0.a, b: b0.b, state: recA.1),
                let normA = norm(recA.0, a0.z), let normB = norm(rB.0, b0.z)
            else { return nil }
            recB = rB
            let normed = concatenated([normA, normB], axis: 1)
            output = Qwen4ExpAffineQMM.apply(gdn.outProj, normed.reshaped(1, S, -1))
        }
        gdn.qwen4ClearRowBatch()
        let newConvState = preB.convState ?? contiguous(b0.qkv[0..., (h - nKeep)..., 0...])
        let newSsmState = recB.1
        return (
            tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
            [CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
        )
    }

    /// Load check of SPLIT_ROWS on the first GDN layer: output and both
    /// states, split against whole, bit for bit, cold and warm states.
    static func preCheckSplit(_ gdn: Qwen35GatedDeltaNet?) {
        guard let gdn else { return }
        preCheckSplit([gdn])
    }

    /// True when the whole-window path takes the inexact pipelined kernel,
    /// which the exact blocked split kernels cannot match bit for bit. Kept
    /// separate for the parser/precondition unit test.
    static func splitCheckSkippedForPipelined(
        inexactPrefill: Bool, pipelined: Bool, geometry: Bool
    ) -> Bool {
        inexactPrefill && pipelined && geometry
    }

    static func preCheckSplit(_ layers: [Qwen35GatedDeltaNet]) {
        guard let gdn = layers.first else { return }
        if splitCheckSkippedForPipelined(
            inexactPrefill: gdn.inexactPrefill,
            pipelined: Qwen4ExpGDNPipelined.isEnabled(),
            geometry: Qwen4ExpGDNPipelined.matchesGeometry(
                keyHeadDim: gdn.headKDim, valueHeadDim: gdn.headVDim))
        {
            splitVerified = false
            if Qwen4ExpGDNHalfOut.v2Mode != "off" { Qwen4ExpGDNHalfOut.useV2 = false }
            Qwen4ExpGDNHalfOut.joinVerified = false
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-gdn-split-rows] load-time check skipped: whole path uses the inexact "
                        + "pipelined GDN kernel (DARKBLOOM_QWEN4_GDN_PIPELINED=0 required for "
                        + "SPLIT_ROWS / HALF_OUT_V2 / HALF_OUT_JOIN)\n").utf8))
            return
        }
        PromptDelta.reset()
        let start = DispatchTime.now().uptimeNanoseconds
        let allLayers =
            Qwen4ExpGDNHalfOut.v2Mode != "off" ? layers.map(\.outProj) : []
        Qwen4ExpGDNHalfOut.preCheck(gdn.outProj, allLayers: allLayers)
        if Qwen4ExpGDNHalfOut.v2Mode != "off", !Qwen4ExpGDNHalfOut.verified {
            Qwen4ExpGDNHalfOut.useV2 = false
        }
        if Qwen4ExpGDNHalfOut.joinEnabled { Qwen4ExpGDNHalfOut.preCheckJoin(gdn.outProj) }
        var lines = [String]()
        let ok =
            (try? withError { error -> Bool in
                for (i, warm) in [false, true].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, 512, gdn.hiddenSize], key: MLXRandom.key(UInt64(6100 + i))) * 0.5)
                        .asType(.bfloat16)
                    var states: [CBv2RecurrentLayerState?] = [nil]
                    if warm {
                        let conv =
                            (MLXRandom.normal(
                                [1, gdn.convKernelSize - 1, gdn.convDim], key: MLXRandom.key(6200))
                            * 0.5).asType(.bfloat16)
                        let ssm =
                            MLXRandom.normal(
                                [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim],
                                key: MLXRandom.key(6201)) * 0.1
                        states = [CBv2RecurrentLayerState(conv: conv, ssm: ssm)]
                    }
                    guard
                        let whole = $splitOverride.withValue(
                            false, operation: { recurrent(gdn, x, states: states) }),
                        let wc = whole.states.first?.conv, let ws = whole.states.first?.ssm
                    else {
                        lines.append("warm=\(warm): unavailable")
                        return false
                    }
                    // In-only form, and the full form where its out kernel passed.
                    for full in Qwen4ExpGDNHalfOut.verified ? [false, true] : [false] {
                        guard
                            let split = $splitFullOverride.withValue(
                                full,
                                operation: {
                                    splitRecurrent(gdn, x, states: states, tieStates: false)
                                }),
                            let sc = split.states.first?.conv, let ss = split.states.first?.ssm
                        else {
                            lines.append("warm=\(warm) full=\(full): unavailable")
                            return false
                        }
                        try error.check()
                        var same = try sameBits([split.output, sc, ss], [whole.output, wc, ws])
                        if !same, full, Qwen4ExpGDNHalfOut.joinVerified {
                            Qwen4ExpGDNHalfOut.joinVerified = false
                            lines.append("warm=\(warm) full=true join: DIFFERENT, join off")
                            if let again = $splitFullOverride.withValue(
                                true,
                                operation: {
                                    splitRecurrent(gdn, x, states: states, tieStates: false)
                                }),
                                let againConv = again.states.first?.conv,
                                let againSsm = again.states.first?.ssm
                            {
                                try error.check()
                                same = try sameBits(
                                    [again.output, againConv, againSsm], [whole.output, wc, ws])
                            }
                        }
                        lines.append("warm=\(warm) full=\(full): " + (same ? "same" : "DIFFERENT"))
                        if !same {
                            if full {
                                Qwen4ExpGDNHalfOut.verified = false
                                continue
                            }
                            return false
                        }
                    }
                }
                return true
            }) ?? false
        splitVerified = ok
        if !Qwen4ExpGDNHalfOut.verified {
            if Qwen4ExpGDNHalfOut.v2Mode != "off" { Qwen4ExpGDNHalfOut.useV2 = false }
            Qwen4ExpGDNHalfOut.joinVerified = false
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-gdn-split-rows] load-time check against the whole window: "
                    + (ok ? "ok" : "failed, off") + "; " + lines.joined(separator: "; ")
                    + "; full form \(Qwen4ExpGDNHalfOut.verified ? "on" : "off")"
                    + "; join \(Qwen4ExpGDNHalfOut.joinVerified ? "on" : "off")"
                    + String(format: "; %.0f ms", ms)
                    + "; switches \(splitRows ? "on" : "off")/\(splitFull ? "on" : "off")\n").utf8))
        if ok { PromptDelta.prepare(gdn) }
    }

    /// The `qwen4L2` q/k normalization of `Qwen35GatedDeltaNet.normalizedQK`.
    private static func l2QK(q: MLXArray, k: MLXArray, headDim: Int) -> (MLXArray, MLXArray) {
        let dtype = q.dtype
        let scale = MLXArray(pow(Float(headDim), -0.5)).asType(dtype)
        if Qwen4ExpFusions.isEnabled {
            let (qNormed, kNormed) = Qwen4ExpFusions.l2QK(q: q, k: k, scale: scale)
            return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
        }
        let qNormed = q * rsqrt(q.square().sum(axis: -1, keepDims: true) + 1e-6) * scale
        let kNormed = k * rsqrt(k.square().sum(axis: -1, keepDims: true) + 1e-6)
        return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
    }
}

/// The prompt-window prework of a Qwen4 GDN layer in one launch: the causal
/// depthwise conv over [conv state; window], SiLU, the L2 norm of every q and
/// k head and the q scale, writing contiguous q, k and v. One simdgroup per
/// (row, 128-channel head), four channels a lane. Each channel's conv is the
/// unfused ops' arithmetic (`GatedDeltaConvolution`: the four taps
/// accumulated in fp32 in order, rounded once, then SiLU with MLX's precise
/// `Sigmoid` at the activation dtype); each head's norm is MLX's per-row
/// reduction order (`Qwen4ExpGDNL2QK`: the squares at the activation dtype,
/// four consecutive values a lane added in order, `simd_sum` widened to fp32
/// and rounded once, then the compiled elementwise tail). Both are the
/// launches the decode path already folds and the earlier prefill fold
/// proved bit-identical at prompt widths, here in one launch with no conv
/// input or conv output materialized. Kill: DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK=0.
enum Qwen4ExpGDNPrefillPrework {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK"
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Emit `newConvState` `[1, 3, C]` in the same prework launch, eliminating
    /// 30 separate copy kernels per prefill. Kill: `DARKBLOOM_QWEN4_GDN_PREFILL_CS=0`.
    static let fuseConvStateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_CS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let steps: Int
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let sliding: Int
    }
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]
    nonisolated(unsafe) private static var scale128Cached: MLXArray?

    private static func scale128() -> MLXArray {
        launchLock.withLock {
            if let s = scale128Cached { return s }
            let s = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
            eval(s)
            scale128Cached = s
            return s
        }
    }

    /// `(q, k, v, convState?)` `[1, S, H, 128]` + optional `[1, 3, C]`.
    static func applyWithConvState(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, convState: MLXArray?)? {
        if fuseConvStateEnabled, !Qwen4ExpGDNPrefillPreworkSliding.isEnabled,
            qkv.ndim == 3, qkv.dim(1) >= 3
        {
            let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
            guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
                GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
                ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
                bias == nil, keyDim == 128, valueDim == 128,
                qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
                convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
                convState.dim(2) == channels, convState.dtype == .bfloat16,
                weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4,
                weight.dim(2) == 1, weight.dtype == .bfloat16
            else { return nil }
            let outputs = csOutputs(
                [convState, qkv, weight, scale128()], keyHeads: keyHeads, valueHeads: valueHeads)
            guard outputs.count == 4 else { return nil }
            return (outputs[0], outputs[1], outputs[2], outputs[3])
        }
        guard
            let base = apply(
                convState: convState, qkv: qkv, weight: weight, bias: bias,
                keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        else { return nil }
        return (base.q, base.k, base.v, nil)
    }

    /// DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE=0 keeps one output row per SIMD group.
    private static let slideEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Low-GPR row-streamed `slide4_vec`; strict default off: `race|1|true|on|yes|auto`, `force`.
    static let slideV2Mode = Qwen4ExpGDNHalfOut.parseMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_V2"])
    nonisolated(unsafe) private static var useSliding = false
    nonisolated(unsafe) private static var useSlidingV2 = false

    /// Check all four outputs, including raw conv history, on strided fused
    /// projection views. The timing samples use distinct, evaluated inputs.
    static func prepareSliding(_ gdn: Qwen35GatedDeltaNet) {
        guard slideEnabled, isEnabled, fuseConvStateEnabled, Qwen4ExpGDNPrefill.isEnabled,
            Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
            GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            gdn.numKHeads == 16, gdn.numVHeads == 32, gdn.headKDim == 128, gdn.headVDim == 128,
            gdn.conv1d.bias == nil, gdn.conv1d.weight.shape == [8192, 4, 1],
            gdn.conv1d.weight.dtype == .bfloat16
        else { return }
        let passed =
            (try? withError { error -> Bool in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                let scale = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
                var inputs = [[MLXArray]]()
                for (i, t) in [512, 512, 512, 68].enumerated() {
                    let key = MLXRandom.split(key: MLXRandom.key(UInt64(9320 + i)), into: 2)
                    let fused = MLXRandom.normal([1, t, 12_352], key: key[0]).asType(.bfloat16)
                    let st =
                        i == 0
                        ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
                        : MLXRandom.normal([1, 3, 8192], key: key[1]).asType(.bfloat16)
                    let args = [st, fused[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale]
                    try error.check()
                    try checkedEval(args)
                    let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: 0)
                    let got = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: 1)
                    try error.check()
                    guard ref.count == 4, try Qwen4ExpGDNPrefill.sameBits(got, ref) else {
                        return false
                    }
                    if t == 512 { inputs.append(args) }
                }
                try error.check()
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "GDN sliding prework", outputs: 4
                ) { sliding, i in
                    let result = csOutputs(
                        inputs[i], keyHeads: 16, valueHeads: 32, probe: sliding ? 1 : 0)
                    try error.check()
                    return result
                }
                try error.check()
                return faster
            }) ?? false
        var wonV2 = false
        var v2Note = ""
        if slideV2Mode != "off" {
            // Same four probes as the base sliding check: zero and warm states
            // at 512 rows plus a short 68-row window.
            let v2Exact =
                (try? withError { error -> Bool in
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    let sc = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
                    for (i, t) in [512, 512, 512, 68].enumerated() {
                        let ks = MLXRandom.split(key: MLXRandom.key(UInt64(9350 + i)), into: 2)
                        let f = MLXRandom.normal([1, t, 12_352], key: ks[0]).asType(.bfloat16)
                        let st =
                            i == 0
                            ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
                            : MLXRandom.normal([1, 3, 8192], key: ks[1]).asType(.bfloat16)
                        let a = [st, f[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, sc]
                        try error.check()
                        try checkedEval(a)
                        let r = csOutputs(a, keyHeads: 16, valueHeads: 32, probe: 0)
                        let g = csOutputs(a, keyHeads: 16, valueHeads: 32, probe: 2)
                        try error.check()
                        guard r.count == 4, try Qwen4ExpGDNPrefill.sameBits(g, r) else {
                            return false
                        }
                    }
                    return true
                }) ?? false
            if Qwen4PrefillSelectorActivation.deterministicSelection(
                mode: slideV2Mode, exact: v2Exact, qualified: true
            ) {
                wonV2 = true
                v2Note = "forced"
            } else if v2Exact {
                let sc = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
                var cold = [[MLXArray]]()
                cold.reserveCapacity(8)
                for li in 0 ..< 8 {
                    let k = MLXRandom.split(key: MLXRandom.key(UInt64(9400 + li)), into: 2)
                    let f = MLXRandom.normal([1, 512, 12_352], key: k[0]).asType(.bfloat16)
                    let st = MLXRandom.normal([1, 3, 8192], key: k[1]).asType(.bfloat16)
                    let a = [st, f[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, sc]
                    let _ = try? checkedEval(a)
                    cold.append(a)
                }
                let bm = passed ? 1 : 0
                if let res = try? withError({ err -> Qwen4ExpColdRace in
                    let r = try Qwen4ExpHCPrefillNax.coldRace(
                        "GDN prompt conv split v2", pairs: 12, warmup: 2, cutoff: 0.985
                    ) { alt in
                        var outs = [MLXArray]()
                        outs.reserveCapacity(cold.count * 4)
                        for a in cold {
                            outs.append(
                                contentsOf: csOutputs(
                                    a, keyHeads: 16, valueHeads: 32, probe: alt ? 2 : bm))
                        }
                        try err.check()
                        return outs
                    }
                    try err.check()
                    return r
                }) {
                    wonV2 = res.won
                    v2Note = "\(res.won ? "on" : "off")(8 cold, \(res.text))"
                }
            } else {
                v2Note = "DIFFERENT"
            }
        }
        launchLock.withLock {
            useSliding = passed || wonV2
            useSlidingV2 = wonV2
        }
        if !v2Note.isEmpty {
            FileHandle.standardError.write(Data("[qwen4-gdn-slide4-v2] \(v2Note)\n".utf8))
        }
    }

    /// Shape qualification for the sliding prework kernels.
    static func slidingQualified(keyHeads: Int, valueHeads: Int, steps: Int) -> Bool {
        keyHeads == 16 && valueHeads == 32 && steps >= 64 && steps.isMultiple(of: 4)
    }

    private static func csOutputs(
        _ args: [MLXArray], keyHeads: Int, valueHeads: Int, probe: Int? = nil
    ) -> [MLXArray] {
        let steps = args[1].dim(1)
        let channels = args[1].dim(2)
        let eligible = slidingQualified(keyHeads: keyHeads, valueHeads: valueHeads, steps: steps)
        guard (probe ?? 0) == 0 || eligible else { return [] }
        let (launch, mode) = launchLock.withLock { () -> (MLXFast.MLXFastKernel.Launch, Int) in
            let mode = eligible ? (probe ?? (useSlidingV2 ? 2 : (useSliding ? 1 : 0))) : 0
            let key = LaunchKey(
                steps: steps, keyHeads: keyHeads, valueHeads: valueHeads, channels: channels,
                sliding: mode)
            if let cached = launchCache[key] { return (cached, mode) }
            let kObj = mode == 2 ? slidingVecLowGPRKernel : (mode == 1 ? slidingKernel : csKernel)
            let built = kObj.prepare(
                template: [("T", DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads)],
                grid: (32, mode > 0 ? steps / 4 : steps, 2 * keyHeads + valueHeads),
                threadGroup: (32, 1, 1),
                outputShapes: [
                    [1, steps, keyHeads, 128], [1, steps, keyHeads, 128],
                    [1, steps, valueHeads, 128], [1, 3, channels],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            if launchCache.count < 64 { launchCache[key] = built }
            return (built, mode)
        }
        let outputs = launch(args)
        guard outputs.count == 4, outputs.allSatisfy({ $0.dtype == .bfloat16 }),
            outputs[0].shape == [1, steps, keyHeads, 128], outputs[1].shape == outputs[0].shape,
            outputs[2].shape == [1, steps, valueHeads, 128], outputs[3].shape == [1, 3, channels]
        else {
            guard probe == nil, mode > 0 else { return [] }
            return csOutputs(args, keyHeads: keyHeads, valueHeads: valueHeads, probe: 0)
        }
        if mode == 2, probe == nil {
            Qwen4PrefillSelectorActivation.note(
                .gdnSlideV2, detail: "steps=\(steps) channels=\(channels)")
        }
        return outputs
    }

    private static let csKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_prework_cs",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn", "cs"],
        source: """
            constexpr int D = 128;
            constexpr int KEPT = 3;
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;
            const uint head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]);
            const uint C = uint(2 * HK + HV) * D;
            if (t >= S || head >= uint(2 * HK + HV)) { return; }
            const uint c0 = head * D + lane * 4;
            const bool write_cs = (t + KEPT >= S);
            const size_t cs_row = write_cs ? size_t(t + KEPT - S) : 0;
            T x[4];
            for (int i = 0; i < 4; i++) {
                const uint c = c0 + uint(i);
                float acc = 0.0;
                for (int j = 0; j < KEPT + 1; ++j) {
                    const int r = int(t) + j;
                    const T value = r < KEPT
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
                    if (write_cs && j == KEPT) {
                        cs[cs_row * C + c] = value;
                    }
                    acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4PreworkSigmoid()(conv);
                x[i] = conv * sig;
            }
            const size_t row = size_t(t);
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                return;
            }
            \(qkStore)
            """,
        header: csHeader, ensureRowContiguous: false)

    // Four consecutive outputs share seven input rows and four weights.
    // The final tile saves raw QKV rows 4, 5 and 6 of its seven-row window.
    // `slidingVecEnabled` swaps in `slidingVecKernel`.
    private static let slidingKernel =
        (slidingVecEnabled ? slidingVecKernel : nil) ?? slidingScalarKernel

    private static let slidingScalarKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_slide4",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn", "cs"],
        source: slidingSource,
        header: csHeader, ensureRowContiguous: false)

    private static let slidingSource = """
        constexpr int D = 128;
        const uint lane = thread_index_in_simdgroup;
        const uint t0 = 4 * threadgroup_position_in_grid.y;
        const uint head = threadgroup_position_in_grid.z;
        const uint S = uint(xin_shape[1]);
        const uint C = uint(2 * HK + HV) * D;
        const uint c0 = head * D + lane * 4;
        T tile[4][4];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint c = c0 + uint(i);
            T rows[7], taps[4];
            for (int j = 0; j < 4; ++j) {
                taps[j] = w[c * w_strides[0] + j * w_strides[1]];
            }
            for (int j = 0; j < 7; ++j) {
                const uint r = t0 + uint(j);
                rows[j] = r < 3
                    ? st[r * st_strides[1] + c * st_strides[2]]
                    : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
            }
            if (t0 + 4 == S) {
                for (int j = 0; j < 3; ++j) cs[j * C + c] = rows[4 + j];
            }
            for (int u = 0; u < 4; ++u) {
                float acc = 0.0;
                for (int j = 0; j < 4; ++j) {
                    acc += static_cast<float>(rows[u + j]) * taps[j];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4PreworkSigmoid()(conv);
                tile[u][i] = conv * sig;
            }
        }
        #pragma clang loop unroll(full)
        for (int u = 0; u < 4; ++u) {
            const size_t row = size_t(t0 + uint(u));
            const thread T* x = tile[u];
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                continue;
            }
            \(qkStore)
        }
        """

    /// VEC: tiles past the first (the only one that reads the conv state)
    /// load each window row's four channels and each channel's four taps as
    /// one vector where the views are unit-stride, instead of 28 + 16 scalar
    /// loads; the stride test runs once per tile, not per load. The same
    /// values reach the same fp32 conv sums, so the bits are the scalar
    /// kernel's (`prepareSliding` checks them against the unfused prework).
    /// M5 Max bench, 512 rows: 42.6 -> 30.1 us.
    /// `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC=0` keeps the scalar loads.
    private static let slidingVecEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let slidingVecKernel: MLXFast.MLXFastKernel? = {
        let loads = """
            T tile[4][4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i);
                T rows[7], taps[4];
                for (int j = 0; j < 4; ++j) {
                    taps[j] = w[c * w_strides[0] + j * w_strides[1]];
                }
                for (int j = 0; j < 7; ++j) {
                    const uint r = t0 + uint(j);
                    rows[j] = r < 3
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
                }
            """
        let vecLoads = """
            T tile[4][4];
            T rows4[4][7], taps4[4][4];
            if (t0 != 0 && xin_strides[2] == 1 && w_strides[1] == 1
                && (xin_strides[1] & 3) == 0 && (w_strides[0] & 3) == 0) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 7; ++j) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(
                        xin + (t0 + uint(j) - 3) * xin_strides[1] + c0);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) rows4[i][j] = v[i];
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const vec<T, 4> v =
                        *(const device vec<T, 4>*)(w + (c0 + uint(i)) * w_strides[0]);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) taps4[i][j] = v[j];
                }
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const uint c = c0 + uint(i);
                    for (int j = 0; j < 4; ++j) {
                        taps4[i][j] = w[c * w_strides[0] + j * w_strides[1]];
                    }
                    for (int j = 0; j < 7; ++j) {
                        const uint r = t0 + uint(j);
                        rows4[i][j] = r < 3
                            ? st[r * st_strides[1] + c * st_strides[2]]
                            : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i);
                thread const T* rows = rows4[i];
                thread const T* taps = taps4[i];
            """
        guard slidingSource.components(separatedBy: loads).count == 2 else { return nil }
        return MLXFast.metalKernel(
            name: "darkbloom_qwen4_gdn_prefill_slide4_vec",
            inputNames: ["st", "xin", "w", "qs"],
            outputNames: ["qn", "kn", "vn", "cs"],
            source: slidingSource.replacingOccurrences(of: loads, with: vecLoads),
            header: csHeader, ensureRowContiguous: false)
    }()

    /// Low-GPR row-streamed `slide4_vec`; 0-ULP exact (checked at load).
    private static let slidingVecLowGPRKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_slide4_vec_lg",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn", "cs"],
        source: """
            constexpr int D = 128;
            const uint lane = thread_index_in_simdgroup, t0 = 4 * threadgroup_position_in_grid.y, head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]), C = uint(2 * HK + HV) * D, c0 = head * D + lane * 4;
            const bool fast = (t0 != 0 && xin_strides[2] == 1 && w_strides[1] == 1 && (xin_strides[1] & 3) == 0 && (w_strides[0] & 3) == 0);
            const int64_t xs1 = xin_strides[1], ws0 = w_strides[0];
            if (t0 + 4 == S) {
              #pragma clang loop unroll(disable)
              for (int j = 0; j < 3; ++j) {
                if (fast) { *(device vec<T, 4>*)(cs + size_t(j) * C + c0) = *(const device vec<T, 4>*)(xin + (t0 + uint(j) + 1) * xs1 + c0); }
                else for (int i = 0; i < 4; ++i) {
                  const uint c = c0 + uint(i), r = t0 + uint(j) + 4;
                  cs[size_t(j) * C + c] = r < 3 ? st[r * st_strides[1] + c * st_strides[2]] : xin[(r - 3) * xs1 + c * xin_strides[2]];
                }
              }
            }
            const T scale = qs[0];
            #pragma clang loop unroll(disable)
            for (int u = 0; u < 4; ++u) {
              T x[4];
              #pragma clang loop unroll(disable)
              for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i); float acc = 0.0f;
                if (fast) {
                  const vec<T, 4> tv = *(const device vec<T, 4>*)(w + c * ws0);
                  const device T* xp = xin + (t0 + uint(u) - 3) * xs1 + c;
                  acc += static_cast<float>(xp[0]) * tv[0]; acc += static_cast<float>(xp[xs1]) * tv[1];
                  acc += static_cast<float>(xp[2 * xs1]) * tv[2]; acc += static_cast<float>(xp[3 * xs1]) * tv[3];
                } else for (int j = 0; j < 4; ++j) {
                  const uint r = t0 + uint(u + j);
                  const T rv = r < 3 ? st[r * st_strides[1] + c * st_strides[2]] : xin[(r - 3) * xs1 + c * xin_strides[2]];
                  acc += static_cast<float>(rv) * w[c * ws0 + j * w_strides[1]];
                }
                const T conv = static_cast<T>(acc); x[i] = conv * Qwen4PreworkSigmoid()(conv);
              }
              const size_t row = size_t(t0 + uint(u));
              if (head >= uint(2 * HK)) { *(device vec<T, 4>*)(vn + (row * HV + (head - 2 * HK)) * D + lane * 4) = vec<T, 4>(x[0], x[1], x[2], x[3]); continue; }
              T total = static_cast<T>(0);
              for (int i = 0; i < 4; i++) { const T sq = x[i] * x[i]; total = sq + total; }
              total = static_cast<T>(simd_sum(static_cast<float>(total))); total = static_cast<T>(0) + total;
              const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(total + static_cast<T>(1e-6f))));
              const bool is_q = head < uint(HK); vec<T, 4> out;
              for (int i = 0; i < 4; i++) { T y = x[i] * inv; if (is_q) y = y * scale; out[i] = y; }
              *(device vec<T, 4>*)((is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4) = out;
            }
            """,
        header: csHeader, ensureRowContiguous: false)

    private static let csHeader = """
        struct Qwen4PreworkSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let qkStore = """
        T total = static_cast<T>(0);
        for (int i = 0; i < 4; i++) {
            const T squared = x[i] * x[i];
            total = squared + total;
        }
        total = static_cast<T>(simd_sum(static_cast<float>(total)));
        total = static_cast<T>(0) + total;
        const T shifted = total + static_cast<T>(1e-6f);
        const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
        const bool is_q = head < uint(HK);
        const T scale = qs[0];
        device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
        for (int i = 0; i < 4; i++) {
            T y = x[i] * inv;
            if (is_q) { y = y * scale; }
            dst[i] = y;
        }
        """

    /// `(q, k, v)` `[1, S, H, 128]` from `qkv` `[1, S, 2·Hk·128 + Hv·128]`
    /// and the conv state `[1, K-1, C]`; nil where not covered.
    static func apply(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
        guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
            GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            bias == nil, keyDim == 128, valueDim == 128,
            qkv.ndim == 3, qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
            convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
            convState.dim(2) == channels, convState.dtype == .bfloat16,
            weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4, weight.dim(2) == 1,
            weight.dtype == .bfloat16
        else { return nil }
        let scale = MLXArray(pow(Float(keyDim), -0.5)).asType(.bfloat16).reshaped([1])
        let outputs: [MLXArray]
        if Qwen4ExpGDNPrefillPreworkSliding.isEnabled,
            Qwen4ExpGDNPrefillPreworkSliding.selected(
                keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        {
            Qwen4ExpGDNPrefillPreworkSliding.recordInvocation()
            outputs = Qwen4ExpGDNPrefillPreworkSliding.launch(
                convState: convState, qkv: qkv, weight: weight, scale: scale,
                keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        } else {
            outputs = legacyLaunch(
                convState: convState, qkv: qkv, weight: weight, scale: scale,
                keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        }
        return (outputs[0], outputs[1], outputs[2])
    }

    /// The parent single-launch prework kernel (also the sliding kernel's
    /// probe reference).
    static func legacyLaunch(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, scale: MLXArray,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> [MLXArray] {
        let steps = qkv.dim(1)
        return kernel(
            [convState, qkv, weight, scale],
            template: [("T", qkv.dtype), ("HK", keyHeads), ("HV", valueHeads)],
            grid: (32, steps, 2 * keyHeads + valueHeads), threadGroup: (32, 1, 1),
            outputShapes: [
                [1, steps, keyHeads, keyDim], [1, steps, keyHeads, keyDim],
                [1, steps, valueHeads, valueDim],
            ],
            outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_prework",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn"],
        source: """
            constexpr int D = 128;
            constexpr int KEPT = 3;
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;
            const uint head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]);
            if (t >= S || head >= uint(2 * HK + HV)) { return; }
            // Channels of this head: q heads, then k heads, then v heads.
            const uint c0 = head * D + lane * 4;
            T x[4];
            for (int i = 0; i < 4; i++) {
                const uint c = c0 + uint(i);
                // `GatedDeltaConvolution`: rows t ..< t + 4 of [state; window].
                float acc = 0.0;
                for (int j = 0; j < KEPT + 1; ++j) {
                    const int r = int(t) + j;
                    const T value = r < KEPT
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
                    acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4PreworkSigmoid()(conv);
                x[i] = conv * sig;
            }
            const size_t row = size_t(t);
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                return;
            }
            // `Qwen4ExpGDNL2QK`: `Square` at T, the lane total in order, then
            // `Sum::simd_reduce` over bfloat16_t and the compiled tail.
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; i++) {
                const T squared = x[i] * x[i];
                total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const bool is_q = head < uint(HK);
            const T scale = qs[0];
            device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
            for (int i = 0; i < 4; i++) {
                T y = x[i] * inv;
                if (is_q) { y = y * scale; }
                dst[i] = y;
            }
            """,
        header: """
            // MLX's `Sigmoid` functor exactly (`metal::precise::exp`).
            struct Qwen4PreworkSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: false)
}

// A prompt recurrence only. The existing sequence selector (including its
// shared fallback) is the opponent and remains the default on any failure.
private struct PromptDelta {
    let q, k, v, a, b, state: MLXArray

    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_XOR")
    private static let lock = NSLock()
    nonisolated(unsafe) private static var prepared: (Device, [Int: Launch])?

    static func reset() {
        lock.withLock { prepared = nil }
    }

    private func incumbent(_ layer: Qwen35GatedDeltaNet) -> (MLXArray, MLXArray) {
        Qwen4ExpGDNPrefillSeq.update(
            q: q, k: k, v: v, a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias, state: state)
            ?? gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias,
                state: state, mask: nil, useBlockedSeq: true)
    }

    private func matches(_ t: Int) -> Bool {
        q.shape == [1, t, 16, 128] && k.shape == q.shape && v.shape == [1, t, 32, 128]
            && a.shape == [1, t, 32] && b.shape == a.shape
            && q.dtype == .bfloat16 && k.dtype == .bfloat16 && v.dtype == .bfloat16
            && a.dtype == .bfloat16 && b.dtype == .bfloat16
            && state.shape == [1, 32, 128, 128] && state.dtype == .float32
    }

    private func run(_ layer: Qwen35GatedDeltaNet, _ launch: Launch) -> [MLXArray] {
        let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias)
        guard gates.g.dtype == .float32, gates.beta.dtype == .float32,
            gates.g.shape == a.shape, gates.beta.shape == b.shape
        else { return [] }
        return launch([q, k, v, gates.g, gates.beta, state])
    }

    func update(_ layer: Qwen35GatedDeltaNet) -> (MLXArray, MLXArray) {
        let t = q.dim(1)
        if Self.enabled, t == 256 || t == 512,
            let (device, winners) = Self.lock.withLock({ Self.prepared }),
            let launch = winners[t], device == Device.defaultDevice(), matches(t)
        {
            let out = run(layer, launch)
            if out.count == 2 { return (out[0], out[1]) }
        }
        return incumbent(layer)
    }

    // Run after the ordinary split/whole parity check, never while building
    // a request. Each token length must qualify on its own device.
    static func prepare(_ layer: Qwen35GatedDeltaNet) {
        let device = Device.defaultDevice()
        guard enabled, device.deviceType == .gpu, Qwen4ExpGDNPrefill.isEnabled,
            Qwen4ExpGDNPrefillSeq.enabledInProcess, Qwen4ExpFusions.isEnabled,
            Qwen4ExpGDNBlockedSeq.isEnabled(), Qwen4ExpGDNPacked.isEnabled(),
            !Qwen4ExpGDNPipelined.isEnabled(), layer.hasFusedInputProjection,
            layer.numKHeads == 16, layer.numVHeads == 32, layer.headKDim == 128,
            layer.headVDim == 128, layer.convDim == 8192, layer.convKernelSize == 4,
            layer.hiddenSize == 2048
        else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        var winners = [Int: Launch]()
        for t in [256, 512] {
            guard
                let probes = try? withError({ error in
                    try samples(layer, t, error)
                }), probes.count == 3
            else { continue }
            var prior = "incumbent"
            for lanes in [8, 16] {
                do {
                    let winner = try withError { error -> Launch? in
                        let launch = kernel.prepare(
                            template: [("T", DType.bfloat16), ("STEPS", t), ("LANES", lanes)],
                            grid: (32, 4 * lanes, 32), threadGroup: (32, 4, 1),
                            outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
                            outputDTypes: [.bfloat16, .float32])
                        try error.check()
                        for (i, probe) in probes.enumerated() {
                            let got = probe.input.run(layer, launch)
                            try error.check()
                            guard got.count == 2 else { return nil }
                            try checkedEval(got)
                            // Always compare to the unmodified recurrence, even for the second trial.
                            guard try Qwen4ExpGDNPrefill.sameBits(got, probe.reference) else {
                                let msg = "T=\(t) lanes=\(lanes) probe=\(i) mismatch, off"
                                FileHandle.standardError.write(
                                    Data("[qwen4-gdn-prompt-xor] \(msg)\n".utf8))
                                return nil
                            }
                        }
                        let faster = try Qwen4ExpKernelChoice.preferAlternative(
                            "GDN prompt XOR T=\(t) lanes=\(lanes) vs \(prior)",
                            outputs: 2, timeGraphConstruction: false
                        ) { alternative, i in
                            let w = probes[i].input
                            let result: [MLXArray]
                            if let selected = alternative ? launch : winners[t] {
                                result = w.run(layer, selected)
                            } else {
                                let ref = w.incumbent(layer)
                                result = [ref.0, ref.1]
                            }
                            try error.check()
                            return result
                        }
                        try error.check()
                        return faster ? launch : nil
                    }
                    if let winner {
                        winners[t] = winner
                        prior = "\(lanes)"
                    }
                } catch {
                    let msg = "T=\(t) lanes=\(lanes) load check failed, off"
                    FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] \(msg)\n".utf8))
                }
            }
        }
        lock.withLock { prepared = (device, winners) }
    }

    private typealias Probe = (input: PromptDelta, reference: [MLXArray])

    // Real projection and convolution, then cold, warm and continuation states.
    private static func samples(_ layer: Qwen35GatedDeltaNet, _ t: Int, _ error: ErrorBox) throws
        -> [Probe]
    {
        var probes = [Probe]()
        var continuation: (conv: MLXArray, state: MLXArray)?
        for i in 0 ..< 3 {
            let seed = UInt64(27100 + t * 10 + i * 3)
            let x =
                (MLXRandom.normal([1, t, 2048], key: MLXRandom.key(seed))
                * Float(i + 1) * 0.5).asType(.bfloat16)
            let conv =
                continuation?.conv
                ?? (i == 0
                    ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
                    : MLXRandom.normal([1, 3, 8192], key: MLXRandom.key(seed + 1)).asType(.bfloat16))
            let state =
                continuation?.state
                ?? (i == 0
                    ? MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
                    : MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(seed + 2)) * 0.1)
            let p = layer.projectInputs(x, B: 1, S: t)
            guard
                let z = Qwen4ExpGDNPrefillPrework.applyWithConvState(
                    convState: conv, qkv: p.qkv, weight: layer.conv1d.weight,
                    bias: layer.conv1d.bias, keyHeads: 16, valueHeads: 32,
                    keyDim: 128, valueDim: 128)
            else { return [] }
            let w = PromptDelta(q: z.q, k: z.k, v: z.v, a: p.a, b: p.b, state: state)
            try error.check()
            guard w.matches(t) else { return [] }
            try checkedEval(w.q, w.k, w.v, w.a, w.b, w.state)
            let ref = w.incumbent(layer)
            try error.check()
            try checkedEval(ref.0, ref.1)
            if i == 1 {
                let history = z.convState ?? contiguous(p.qkv[0..., (t - 3)..., 0...])
                try checkedEval(history)
                continuation = (history, ref.1)
            }
            probes.append((w, [ref.0, ref.1]))
        }
        return probes
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_prompt_xor",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"], source: source,
        header: "#include <metal_stdlib>\nusing namespace metal;\n",
        ensureRowContiguous: true, mathMode: .safe)

    // Two or four contiguous four-element Kahan chains per lane.
    // Carry only the prior local output dot. Its shuffle levels can issue
    // beside the current memory dot, outside the state feedback chain.
    private static let source = """
        static_assert(STEPS == 256 || STEPS == 512, "prompt geometry");
        static_assert(alignof(packed_ushort4) == 2, "unaligned BF16 views");
        static_assert(LANES == 8 || LANES == 16, "row geometry");
        constexpr uint chains = 32 / LANES;
        const uint lane = thread_index_in_simdgroup;
        const uint hv = thread_position_in_grid.z;
        const uint dv = thread_position_in_grid.y * chains + lane / LANES;
        const uint d = (lane % LANES) * (4 * chains);
        const uint row = hv * 128 + dv;
        const uint base = row * 128 + d;
        const uint qk = (hv / 2) * 128 + d;
        float4 s[chains];
        #pragma clang loop unroll(full)
        for (int c = 0; c < chains; ++c) {
            for (int j = 0; j < 4; ++j) s[c][j] = state_in[base + c * 4 + j];
        }
        float pending = 0.0f;
        #pragma clang loop unroll_count(2)
        for (uint t = 0; t < STEPS; ++t) {
            const uint off = t * 2048 + qk;
            const float gt = g[t * 32 + hv];
            const float bt = beta[t * 32 + hv];
            const float vt = float(v[t * 4096 + row]);
            const device packed_ushort4* kp = (const device packed_ushort4*)(k + off);
            const device packed_ushort4* qp = (const device packed_ushort4*)(q + off);
            vec<T, 4> key[chains], query[chains];
            #pragma clang loop unroll(full)
            for (int c = 0; c < chains; ++c) {
                key[c] = as_type<vec<T, 4>>(ushort4(kp[c]));
                query[c] = as_type<vec<T, 4>>(ushort4(qp[c]));
            }
            float sums[4];
            #pragma clang loop unroll(full)
            for (int c = 0; c < chains; ++c) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float sum = 0.0f;
                float correction = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    s[c][j] = s[c][j] * gt;
                    const float product = s[c][j] * float(key[c][j]);
                    const float corrected = product - correction;
                    const float next = sum + corrected;
                    correction = (next - sum) - corrected;
                    sum = next;
                }
                sums[c] = sum;
            }
            float mem = sums[0] + sums[1];
            if constexpr (LANES == 8) mem += sums[2] + sums[3];
            #pragma clang loop unroll(full)
            for (ushort mask = 1; mask < LANES; mask *= 2) {
                mem += simd_shuffle_xor(mem, mask);
                pending += simd_shuffle_xor(pending, mask);
            }
            const float delta = (vt - mem) * bt;
            if (t != 0 && lane % LANES == 0) y[(t - 1) * 4096 + row] = T(pending);
            float out[4];
            #pragma clang loop unroll(full)
            for (int c = 0; c < chains; ++c) {
                float sum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    s[c][j] = s[c][j] + float(key[c][j]) * delta;
                    sum += s[c][j] * float(query[c][j]);
                }
                out[c] = sum;
            }
            pending = out[0] + out[1];
            if constexpr (LANES == 8) pending += out[2] + out[3];
        }
        pending += simd_shuffle_xor(pending, 1);
        pending += simd_shuffle_xor(pending, 2);
        pending += simd_shuffle_xor(pending, 4);
        if constexpr (LANES == 16) pending += simd_shuffle_xor(pending, 8);
        if (lane % LANES == 0) y[(STEPS - 1) * 4096 + row] = T(pending);
        #pragma clang loop unroll(full)
        for (int c = 0; c < chains; ++c) {
            for (int j = 0; j < 4; ++j) state_out[base + c * 4 + j] = s[c][j];
        }
        """
}
