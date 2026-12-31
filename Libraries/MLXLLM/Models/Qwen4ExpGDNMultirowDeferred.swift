// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Multirow (exact multi-request cohort, 2...8 decode rows) deferred GDN state
// stack for captured verify windows. The single-row path
// (`Qwen4ExpGDNDeferred`) writes only the final FP32 state and a compact tape
// of the per-position recurrence inputs, and replays a strictly accepted
// prefix lazily in registers (`stepWithPrevReplay`) or through `fold`. The
// captured verify branch for several rows runs the stacked rows kernel and
// writes the full S-position state stack per row per layer, though only one
// position is committed.
//
// When `DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED` is on, each row runs the
// already verified single-row deferred kernels (`step` /
// `stepWithPrevReplay`) on its slice of the batched projection and stages its
// own compact prefix replay, so each row writes one FP32 state plus its small
// tape per layer instead of S states. The kernels and their arithmetic are
// unchanged from the single-row path: BIT-IDENTICAL to the stacked rows launch
// for every row and every acceptance prefix (the load-time deferred self-check
// and the tests compare them bitwise). The batched output projection stays one
// launch. Default off: unset or any other value runs the parent path byte for
// byte, with no prechecks or warm-ups. Shape guards: `qwen4L2` GDN, rows
// 2...8, positions 2...16, verified GPU family and verified deferred kernels;
// any miss returns nil before staging anything, and the parent stacked branch
// runs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpGDNMultirowDeferred {
    static let environmentKey = "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"
    static let maximumRows = 8

    // Emit once per shape, after every row has staged successfully. Restrict
    // the diagnostic to the first layer of accounting-enabled probes.
    private static let accounting =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_CBV2_MTP_ACCOUNTING"] == "1"
    private static let receiptLock = NSLock()
    nonisolated(unsafe) private static var reportedShapes: Set<Int> = []

    static func recordStaging(rows: Int, steps: Int, layer: Int) {
        guard layer == 0, accounting,
            receiptLock.withLock({ reportedShapes.insert(rows * 32 + steps).inserted })
        else { return }
        let line =
            "[qwen4-gdn-multirow-deferred] staged rows=\(rows) steps=\(steps) layer=0 lever=on\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    private static let processEnabled = enabled(environment: Qwen4ExpEnvironment.processSnapshot)
    static var enabledByEnvironment: Bool {
        Qwen4ExpEnvironment.modelSnapshot?.multirowDeferred ?? processEnabled
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    // Per-layer misses must not switch a transaction back to captured stacks.
    static func compactStaging(rows: Int, steps: Int) -> Bool {
        guard isEnabled, covers(rows: rows, steps: steps) else { return false }
        return Qwen4GDNRowBatch.fusedStep && Qwen4ExpGDNDeferred.active(positions: steps)
            && Qwen4ExpGDNStackedVerify.isEnabled() && Qwen4ExpGDNFusedStep.isVerifyEnabled
            && Qwen4ExpFusions.isEnabled && Device.defaultDevice().deviceType == .gpu
            && ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    static func covers(rows: Int, steps: Int) -> Bool {
        (2 ... maximumRows).contains(rows) && (2 ... 16).contains(steps)
    }
}

private struct Qwen4MultirowDeferredRow {
    let fused: Qwen4ExpGDNDeferred.Step
    let pending: CBv2RecurrentLayerState.PendingReplay?
    let ssmState: MLXArray
    let convStack: MLXArray
    let tape: MLXArray
    let tapeGB: MLXArray
    let useFusedReplay: Bool
}

extension Qwen35GatedDeltaNet {
    /// Multirow captured verify window through the per-row deferred GDN state
    /// path. Computes every row's step before staging any row, so a guard or
    /// kernel miss on any row leaves the transaction untouched and the caller
    /// falls back to the parent stacked launch. Returns the window's gated
    /// output `[B, S, numVHeads * headVDim]` (the batched projection input),
    /// or nil where not covered.
    func qwen4MultirowDeferredVerify(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        modelLayerIndex: Int, recurrentState: [CBv2RecurrentStateEvaluation],
        preferCapturedStacks: Bool, whole: MLXArray? = nil
    ) -> MLXArray? {
        let B = qkv.dim(0)
        let S = qkv.dim(1)
        guard Qwen4ExpGDNMultirowDeferred.compactStaging(rows: B, steps: S),
            preferCapturedStacks || S < 3,
            Qwen4GDNRowBatch.fusedStep,
            recurrentState.count == B,
            qkNormalization == .qwen4L2,
            Qwen4ExpGDNDeferred.active(positions: S),
            Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled,
            Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear),
            Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            convKernelSize == 4, headVDim == 128, headKDim == 128,
            qkv.ndim == 3, qkv.dtype == .bfloat16, qkv.dim(2) == convDim,
            z.ndim == 4, z.dtype == .bfloat16,
            z.shape == [B, S, numVHeads, headVDim],
            a.ndim == 3, b.ndim == 3, a.dtype == .bfloat16, b.dtype == .bfloat16,
            a.shape == [B, S, numVHeads], b.shape == [B, S, numVHeads],
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv[0 ..< 1], z: z[0 ..< 1], a: a[0 ..< 1], b: b[0 ..< 1],
                convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias,
                qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                normWeight: norm.weight, keyHeads: numKHeads, valueHeads: numVHeads)
        else { return nil }
        let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
        let vec = Qwen4ExpGDNVecState.scope
        let options =
            vec
            ? Qwen4ExpGDNDeferred.options(
                hk: numKHeads, hv: numVHeads, channels: convDim, steps: S)
            : (replay: false, packed: Set<Int>())
        let useFusedReplay = options.replay
        let zerosConv = MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: qkv.dtype)
        let zerosSSM = MLXArray.zeros([1, numVHeads, headVDim, headKDim], dtype: .float32)

        var prepared: [Qwen4MultirowDeferredRow] = []
        prepared.reserveCapacity(B)
        for row in 0 ..< B {
            let qkvRow = qkv[row ..< row + 1]
            let zRow = z[row ..< row + 1]
            let aRow = a[row ..< row + 1]
            let bRow = b[row ..< row + 1]
            let wholeRow = Qwen4ExpSpacing.stepServes ? whole.map { $0[row ..< row + 1] } : nil
            let state = recurrentState[row].inputState(modelLayerIndex: modelLayerIndex)
            let rowConv = state?.conv ?? zerosConv
            let ssmState = state?.ssm ?? zerosSSM
            guard rowConv.shape == [1, convKernelSize - 1, convDim],
                rowConv.dtype == qkv.dtype,
                ssmState.shape == [1, numVHeads, headVDim, headKDim],
                ssmState.dtype == .float32
            else { return nil }
            let candidate = useFusedReplay ? state?.pendingReplay : nil
            var fused: Qwen4ExpGDNDeferred.Step?
            if let pending = candidate {
                func replay(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                    Qwen4ExpGDNDeferred.stepWithPrevReplay(
                        qkv: qkvRow, z: zRow, a: aRow, b: bRow, convState: rowConv,
                        convWeight: conv1d.weight, baseSSM: pending.base,
                        prevTape: pending.tape, prevTapeGB: pending.tapeGB,
                        prevKeep: pending.keep, aLog: aLog, dtBias: dtBias,
                        qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                        keyHeads: numKHeads, valueHeads: numVHeads, vec: vec,
                        packed: packed, row: wholeRow)
                }
                if options.packed.contains(pending.keep) { fused = replay(true) }
                if fused == nil { fused = replay(false) }
            }
            let pending = fused == nil ? nil : candidate
            if fused == nil {
                func ordinary(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                    Qwen4ExpGDNDeferred.step(
                        qkv: qkvRow, z: zRow, a: aRow, b: bRow, convState: rowConv,
                        convWeight: conv1d.weight, ssm: ssmState, aLog: aLog,
                        dtBias: dtBias, qScale: qScale, normWeight: norm.weight,
                        eps: norm.eps, keyHeads: numKHeads, valueHeads: numVHeads,
                        vec: vec, packed: packed, row: wholeRow)
                }
                if options.packed.contains(0) { fused = ordinary(true) }
                if fused == nil { fused = ordinary(false) }
            }
            guard let fused else { return nil }
            let convStack = fused.convStack.reshaped(S, convKernelSize - 1, convDim)
            guard convStack.shape == [S, convKernelSize - 1, convDim],
                fused.stateFinal.shape == [1, numVHeads, headVDim, headKDim],
                fused.tape.ndim == 5, fused.tape.dim(0) == 1, fused.tape.dim(1) >= S,
                fused.tape.dim(2) == 3, fused.tape.dim(3) == numVHeads,
                fused.tape.dim(4) == headVDim,
                fused.tapeGB.ndim == 4, fused.tapeGB.dim(0) == 1,
                fused.tapeGB.dim(1) >= S, fused.tapeGB.dim(2) == numVHeads,
                fused.tapeGB.dim(3) == 2,
                fused.normed.shape == [1, S, numVHeads, headVDim]
            else { return nil }
            prepared.append(
                Qwen4MultirowDeferredRow(
                    fused: fused, pending: pending, ssmState: ssmState,
                    convStack: convStack, tape: fused.tape, tapeGB: fused.tapeGB,
                    useFusedReplay: useFusedReplay))
        }

        var normedRows: [MLXArray] = []
        normedRows.reserveCapacity(B)
        let valueHeads = numVHeads
        for (row, evaluation) in recurrentState.enumerated() {
            let item = prepared[row]
            let fused = item.fused
            let pending = item.pending
            let convStack = item.convStack
            let tape = item.tape
            let tapeGB = item.tapeGB
            let carried = pending != nil && tape.dim(1) > S
            let kept = [convStack, tape, tapeGB]
            let materialized = ([fused.stateFinal] + kept).reduce(0) { $0 + $1.nbytes }
            let strictRoots: [MLXArray] =
                pending.map { kept + [$0.base, $0.tape, $0.tapeGB, item.ssmState] }
                ?? (kept + [item.ssmState])
            let prefixBytes =
                pending.map {
                    !carried && $0.keep < Qwen4ExpGDNDeferred.maxFusedReplayKeep
                        ? ($0.keep + S) * (tape.nbytes + tapeGB.nbytes) / S : 0
                } ?? 0
            let strictBytes = strictRoots.reduce(prefixBytes) { $0 + $1.nbytes }
            do {
                try evaluation.stagePrefixReplay(
                    modelLayerIndex: modelLayerIndex, positions: S,
                    finalConv: convStack[(S - 1) ..< S], finalSSM: fused.stateFinal,
                    materializedByteCount: materialized, evaluationRoots: kept,
                    strictReplayRetainedByteCount: strictBytes,
                    strictReplayRetainedRoots: strictRoots,
                    fullAcceptanceRetainedByteCount: convStack.nbytes,
                    fullAcceptanceRetainedRoots: [convStack],
                    deferFinalSSM: false,
                    replay: { keep in
                        var nextReplay: CBv2RecurrentLayerState.PendingReplay?
                        let nextSSM: MLXArray
                        if item.useFusedReplay, let pending,
                            pending.keep + keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                        {
                            let combinedTape =
                                carried
                                ? tape
                                : contiguous(
                                    concatenated(
                                        [pending.tape[0..., 0 ..< pending.keep], tape], axis: 1))
                            let combinedGB =
                                carried
                                ? tapeGB
                                : contiguous(
                                    concatenated(
                                        [pending.tapeGB[0..., 0 ..< pending.keep], tapeGB],
                                        axis: 1))
                            let totalKeep = pending.keep + keep
                            nextSSM = Qwen4ExpGDNDeferred.fold(
                                base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                                keep: totalKeep, valueHeads: valueHeads)
                            nextReplay = .init(
                                base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                                keep: totalKeep)
                        } else {
                            nextSSM = Qwen4ExpGDNDeferred.fold(
                                base: item.ssmState, tape: tape, tapeGB: tapeGB, keep: keep,
                                valueHeads: valueHeads)
                            if item.useFusedReplay,
                                keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                            {
                                nextReplay = .init(
                                    base: item.ssmState, tape: tape, tapeGB: tapeGB, keep: keep)
                            }
                        }
                        return CBv2RecurrentLayerState(
                            conv: convStack[(keep - 1) ..< keep],
                            ssm: nextSSM, pendingReplay: nextReplay)
                    })
            } catch {
                preconditionFailure(
                    "Qwen4 multirow deferred GDN replay stage failed at layer "
                        + "\(modelLayerIndex): \(error)")
            }
            normedRows.append(fused.normed)
        }
        Qwen4ExpGDNMultirowDeferred.recordStaging(rows: B, steps: S, layer: modelLayerIndex)
        return concatenated(normedRows, axis: 0).reshaped(B, S, -1)
    }
}
