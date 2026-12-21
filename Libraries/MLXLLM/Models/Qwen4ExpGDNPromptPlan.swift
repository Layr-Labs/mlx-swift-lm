// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// GDNPromptPlan, ported from benbuschmann's submission
/// 918cc1fa-7de2-4204-9525-f7de9d1df4ed (PR 113; the note credits dadon's
/// PR 103). A cold prompt chunk (`states[0] == nil`) of every GDN layer reads
/// one pair of zero initial states made and evaluated at load, instead of
/// filling fresh zeros each layer (about 64 MB and 60 launches a prompt). The
/// arrays stay referenced here, so MLX never donates them to an output.
/// Load check (the author's, plus a conv-state check and a 4-aligned window
/// for the paired recurrence): the prompt recurrence and prework give the same
/// bits on the shared zeros as on fresh zeros, and leave the shared zeros zero.
/// Switch: `DARKBLOOM_QWEN4_GDN_PROMPT_PLAN` (default on) -> `enabled`, read
/// per layer call; `prepare` runs whatever it says.
enum Qwen4ExpGDNPromptPlan {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PROMPT_PLAN"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Read per call; a lab process may flip it after load.
    nonisolated(unsafe) static var enabled = enabledByEnvironment

    private struct Geometry: Hashable {
        let convHistory: Int
        let convDim: Int
        let numVHeads: Int
        let headVDim: Int
        let headKDim: Int
        let dtype: String
    }

    struct ColdStates {
        let conv: MLXArray
        let ssm: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache: [Geometry: ColdStates] = [:]

    private static func geometry(_ gdn: Qwen35GatedDeltaNet, _ dtype: DType) -> Geometry {
        Geometry(
            convHistory: gdn.convKernelSize - 1, convDim: gdn.convDim,
            numVHeads: gdn.numVHeads, headVDim: gdn.headVDim, headKDim: gdn.headKDim,
            dtype: String(describing: dtype))
    }

    /// The shared zero `(conv, ssm)` states for a cold window of `gdn`, or nil.
    static func coldStates(for gdn: Qwen35GatedDeltaNet, dtype: DType) -> ColdStates? {
        guard enabled else { return nil }
        let key = geometry(gdn, dtype)
        return lock.withLock { cache[key] }
    }

    /// Makes, evaluates and checks the shared zero states for `gdn` at load.
    static func prepare(_ gdn: Qwen35GatedDeltaNet?, dtype: DType = .bfloat16) {
        guard let gdn else { return }
        let key = geometry(gdn, dtype)
        if lock.withLock({ cache[key] != nil }) { return }
        let zeroConv = MLXArray.zeros([1, key.convHistory, key.convDim], dtype: dtype)
        let zeroSSM = MLXArray.zeros(
            [1, key.numVHeads, key.headVDim, key.headKDim], dtype: .float32)
        eval(zeroConv, zeroSSM)

        func recur(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ a: MLXArray, _ b: MLXArray,
            _ state: MLXArray
        ) -> (MLXArray, MLXArray) {
            Qwen4ExpGDNPrefillSeq.update(
                q: q, k: k, v: v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias, state: state)
                ?? gatedDeltaUpdate(
                    q: q, k: k, v: v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                    state: state, mask: nil, useBlockedSeq: true)
        }
        func prework(_ qkv: MLXArray, _ conv: MLXArray) -> [MLXArray] {
            guard
                let p = Qwen4ExpGDNPrefillPrework.applyWithConvState(
                    convState: conv, qkv: qkv, weight: gdn.conv1d.weight, bias: gdn.conv1d.bias,
                    keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
                    valueDim: gdn.headVDim)
            else { return [] }
            return [p.q, p.k, p.v] + (p.convState.map { [$0] } ?? [])
        }

        // 17 rows (the author's probe) and 32 (a multiple of 4, which the
        // paired recurrence needs).
        let ok: Bool =
            (try? withError { error -> Bool in
                for (i, probeT) in [Qwen4ExpGDNPrefill.minimumTokens, 32].enumerated() {
                    let keys = MLXRandom.split(key: MLXRandom.key(UInt64(77_401 + i)), into: 6)
                    let q = (MLXRandom.normal(
                        [1, probeT, gdn.numKHeads, gdn.headKDim], key: keys[0]) * 0.2).asType(dtype)
                    let k = (MLXRandom.normal(
                        [1, probeT, gdn.numKHeads, gdn.headKDim], key: keys[1]) * 0.2).asType(dtype)
                    let v = (MLXRandom.normal(
                        [1, probeT, gdn.numVHeads, gdn.headVDim], key: keys[2]) * 0.2).asType(dtype)
                    let a = (MLXRandom.normal([1, probeT, gdn.numVHeads], key: keys[3]) * 0.1)
                        .asType(dtype)
                    let b = (MLXRandom.normal([1, probeT, gdn.numVHeads], key: keys[4]) * 0.1)
                        .asType(dtype)
                    let qkv = (MLXRandom.normal([1, probeT, key.convDim], key: keys[5]) * 0.5)
                        .asType(dtype)
                    let freshSSM = MLXArray.zeros(
                        [1, key.numVHeads, key.headVDim, key.headKDim], dtype: .float32)
                    let freshConv = MLXArray.zeros([1, key.convHistory, key.convDim], dtype: dtype)
                    eval(q, k, v, a, b, qkv, freshSSM, freshConv)

                    let shared = recur(q, k, v, a, b, zeroSSM)
                    let fresh = recur(q, k, v, a, b, freshSSM)
                    let sharedPre = prework(qkv, zeroConv)
                    let freshPre = prework(qkv, freshConv)
                    try error.check()
                    guard sharedPre.count == freshPre.count,
                        try Qwen4ExpGDNPrefill.sameBits(
                            [shared.0, shared.1] + sharedPre, [fresh.0, fresh.1] + freshPre)
                    else { return false }
                    let untouched =
                        zeroSSM.view(dtype: .uint32).max().item(UInt32.self) == 0
                        && zeroConv.view(dtype: .uint16).max().item(UInt16.self) == 0
                    guard untouched else { return false }
                }
                return true
            }) ?? false
        guard ok else {
            FileHandle.standardError.write(
                Data("[qwen4-gdn-prompt-plan] load-time self-check: mismatched (off)\n".utf8))
            return
        }
        lock.withLock { cache[key] = ColdStates(conv: zeroConv, ssm: zeroSSM) }
        FileHandle.standardError.write(
            Data(
                "[qwen4-gdn-prompt-plan] load-time self-check: ok (resident zero states; switch \(enabled ? "on" : "off"))\n"
                    .utf8))
    }
}
