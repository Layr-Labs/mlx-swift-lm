// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A full context-copy streak can evaluate the assistant's cache writes
/// without evaluating its attention result. Keep the wide query projection
/// off the cache graph. The original query graph remains available on a miss.
struct Qwen4ExpCopyCache {
    typealias Rows = (keys: MLXArray, values: MLXArray, index: MLXArray)

    private static let enabled =
        Qwen4ExpInlineMTPAssistant.cacheOnlyOnCopy
        && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LAZY_COPY_QUERY")
        && !Qwen4ExpMTPDraftProfile.enabled
    private var widths = Set<Int>()
    private var stream: StreamOrDevice?

    func project(_ layer: Qwen4ExpAttention, _ x: MLXArray, offsets: MLXArray) -> Rows? {
        guard x.ndim == 3, widths.contains(x.dim(1)), stream == StreamOrDevice.default,
            x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let key = layer.indexer.denseKeyOnlyLinear()
        else { return nil }
        return Self.project(layer, x, key: key, offsets: offsets, split: true)
    }

    private static func project(
        _ layer: Qwen4ExpAttention, _ x: MLXArray, key: Linear, offsets: MLXArray, split: Bool
    ) -> Rows? {
        let w = x.dim(1)
        let q, k, v, index: MLXArray
        if split {
            guard let p = Qwen4ExpQSAProjectionFold.project(x, [layer.kProj, layer.vProj, key]),
                p.count == 3
            else { return nil }
            k = p[0].reshaped(1, w, 2, 256)
            v = p[1]
            index = p[2]
            // Each head of the fused norm/RoPE kernel is independent. Reuse
            // the two key heads for its unused Q output, with no Q weights.
            q = k
        } else {
            let banks = [layer.qProj, layer.kProj, layer.vProj, key]
            let result = w <= 2
                ? Qwen4ExpQSAProjectionFold.project(x, banks, tile: true)
                : Qwen4ExpLocalTileFold.project(x, banks, tile: true)
            guard let p = result, p.count == 4 else { return nil }
            let halves = p[0].reshaped(1, w, 16, 512).split(parts: 2, axis: -1)
            guard halves.count == 2 else { return nil }
            q = halves[0]
            k = p[1].reshaped(1, w, 2, 256)
            v = p[2]
            index = p[3]
        }
        guard let rotated = Qwen4ExpQSAQKKernel.apply(
            q: q, k: k, qWeight: split ? layer.kNorm.weight : layer.qNorm.weight,
            kWeight: layer.kNorm.weight, eps: layer.qNorm.eps, offsets: offsets,
            rotaryDim: layer.ropeDims, base: layer.ropeBase)
        else { return nil }
        return (rotated.keys, v, index)
    }

    static func prepare(_ layer: Qwen4ExpAttention) -> Self {
        var result = Self()
        guard enabled, Device.defaultDevice().deviceType == .gpu, layer.tileProjectionFold,
            layer.rope is RoPE, layer.attentionHeads == 16, layer.kvHeads == 2,
            layer.headDim == 256, layer.indexer.kvHeads == 1, layer.indexer.headDim == 128,
            Qwen4ExpDenseIndexKeyOnly.isEnabled, Qwen4ExpQSAQKKernel.isEnabled,
            let key = layer.indexer.denseKeyOnlyLinear(),
            [layer.qProj, layer.kProj, layer.vProj, key].map({ $0.weight.dim(0) })
                == [8192, 512, 512, 128]
        else { return result }
        result.stream = .default
        for width in 2 ... 4 {
            if preferSplit(layer, key: key, width: width) { result.widths.insert(width) }
        }
        return result
    }

    private static func preferSplit(_ layer: Qwen4ExpAttention, key: Linear, width: Int) -> Bool {
        (try? withError { fault -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let probes = try [0, 113, 1_023].enumerated().map { i, offset in
                let seed = MLXRandom.key(UInt64(0x514b_5600 + 4 * width + i))
                let x = MLXRandom.normal([1, width, 2048], key: seed).asType(.bfloat16)
                let position = MLXArray([Int32(offset)])
                try fault.check()
                return (x, position)
            }
            func outputs(_ split: Bool, _ i: Int) throws -> [MLXArray] {
                let (x, position) = probes[i]
                guard let p = project(layer, x, key: key, offsets: position, split: split) else {
                    return []
                }
                try fault.check()
                return [p.keys, p.values, p.index]
            }
            for i in probes.indices {
                let stock = try outputs(false, i)
                let other = try outputs(true, i)
                guard stock.count == 3, other.count == 3 else { return false }
                try checkedEval(stock, other)
                for (a, b) in zip(stock, other) {
                    guard Qwen4ExpPrefillMoE.sameBits(a, b) else { return false }
                }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "copy KV and raw index width=\(width)", outputs: 3
            ) { alternative, i in
                // The ordinary projection graph is built even on a hit. It is
                // only evaluated if the next round actually needs the draft.
                let original = try outputs(false, i)
                guard original.count == 3 else { return [] }
                return alternative ? try outputs(true, i) : original
            }
            try fault.check()
            return faster
        }) ?? false
    }
}

/// Prompt prime-ahead (`primeObservedPromptHistory`) evaluates only the
/// assistant's cache arrays, never its attention output. The Q projection
/// reaches those arrays only through the fused q/k norm/RoPE launch, whose
/// key rows read only k. Inside the prime, the attention passes `q = k` to
/// that launch (as `Qwen4ExpCopyCache.project` does) and a zero query view
/// downstream. The 512 x 2048 -> 8192 Q matmul and 16 of 18 head rows drop.
/// It applies only where the stock call would also take the fused launch
/// (`covers`). Load check: `preCheck` compares the keys bit for bit with real
/// queries (L 16 / 511 / 512 / 2048, offsets 0 / 37, lanes off / on,
/// NaN / Inf / -0 / denormal rows) and warms the HQ = 2 pipelines.
/// Kill: `DARKBLOOM_QWEN4_MTP_PRIME_QUERY_FREE=0`.
enum Qwen4ExpPrimeQueryFree {
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PRIME_QUERY_FREE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var verified = false
    static var enabled: Bool { enabledByEnvironment && verified }
    /// Set only around the prime-ahead's `moduleForward`.
    @TaskLocal static var active = false

    /// The fused q/k launch's row cap with `heads` = HQ + HK of the stock call.
    static func covers(length: Int, heads: Int) -> Bool {
        let cap =
            Qwen4ExpQSAQKKernel.prefillWideEnabled
            ? Qwen4ExpQSAQKKernel.prefillMaxRows : Qwen4ExpRMSNormKernel.maxRows
        return length * heads <= cap
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }

    static func preCheck(_ layer: Qwen4ExpAttention?) {
        verified = false
        guard enabledByEnvironment, let layer, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpQSAQKKernel.isEnabled, layer.rope is RoPE
        else { return }
        let hq = layer.attentionHeads
        let hk = layer.kvHeads
        let d = layer.headDim
        var checked = 0
        var differ = 0
        let ok = (try? withError { error -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            func poison(_ a: MLXArray, _ rows: [(Int, Int, [UInt16])]) -> MLXArray {
                let (heads, width) = (a.dim(2), a.dim(3))
                var bits = a.view(dtype: .uint16).asArray(UInt16.self)
                for (l, h, values) in rows {
                    for (e, v) in values.enumerated() { bits[(l * heads + h) * width + e] = v }
                }
                return MLXArray(bits).reshaped(a.shape).view(dtype: .bfloat16)
            }
            let denormal: [UInt16] = (0 ..< d).map { idx -> UInt16 in
                let mag = UInt16(idx % 127 + 1)
                return (idx & 1 == 0) ? mag : (mag | 0x8000)
            }
            for length in [16, 511, 512, 2048] {
                for offset in [0, 37] {
                    let seed = UInt64(0x5146_0000 + length * 4 + offset)
                    // The stock call's q is a split view of the gated projection.
                    let wide = MLXRandom.normal([1, length, hq, 2 * d], key: MLXRandom.key(seed))
                        .asType(.bfloat16)
                    let q = poison(wide, [(1, 0, [0x7fc1]), (2, hq - 1, [0x7f80])])
                        .split(parts: 2, axis: -1)[0]
                    let k = poison(
                        MLXRandom.normal([1, length, hk, d], key: MLXRandom.key(seed + 1))
                            .asType(.bfloat16),
                        [
                            (1, 0, [0x7fc1, 0xffe5]), (2, hk - 1, [0, 0, 0, 0x7f80]),
                            (3, 0, [0xff80]), (4, hk - 1, [UInt16](repeating: 0x8000, count: d)),
                            (5, 0, denormal),
                        ])
                    let offsets = MLXArray([Int32(offset)])
                    try error.check()
                    for lanes in [false, true] {
                        func keys(_ q: MLXArray, _ qWeight: MLXArray) -> MLXArray? {
                            Qwen4ExpQSAQKLanes.$override.withValue(lanes) {
                                Qwen4ExpQSAQKKernel.apply(
                                    q: q, k: k, qWeight: qWeight, kWeight: layer.kNorm.weight,
                                    eps: layer.qNorm.eps, offsets: offsets,
                                    rotaryDim: layer.ropeDims, base: layer.ropeBase)?.keys
                            }
                        }
                        let ref = keys(q, layer.qNorm.weight)
                        // Where the stock call declines, the prime must too.
                        guard (ref != nil) == covers(length: length, heads: hq + hk) else {
                            return false
                        }
                        guard let ref else { continue }
                        guard let got = keys(k, layer.kNorm.weight) else { return false }
                        try error.check()
                        try checkedEval(ref, got)
                        guard ref.shape == got.shape, ref.dtype == got.dtype else { return false }
                        differ += notEqual(ref.view(dtype: .uint16), got.view(dtype: .uint16))
                            .asType(.int32).sum().item(Int.self)
                        try error.check()
                        checked += 1
                    }
                }
            }
            return checked > 0 && differ == 0
        }) ?? false
        verified = ok
        FileHandle.standardError.write(
            Data(
                ("[qwen4-mtp-prime-query-free] load-time self-check: \(checked) probes, "
                    + "\(differ) differ, " + (ok ? "selected" : "keeping the query projection")
                    + "\n").utf8))
    }
}
