// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Weight warm-up for decode and verify windows: while a launch that leaves GPU
// cores idle runs, a second small launch reads the first bytes of the weight
// bank the NEXT projection streams, so that projection can find them in the
// system-level cache instead of DRAM.
//
// No arithmetic. The launch XORs one word per 128-byte line into a small
// output nobody reads. `depends` orders it before the projection without
// making the projection read that output, and its only other input is an input
// of the launch it runs beside, so MLX's hazard tracking adds no barrier
// between the two. Every value the model computes is unchanged.
//
// The pattern is dadon's `slcTouchKernel` from the Inkling2 challenge
// (3b2d3c45, extended in 10446747 and d07cb223), applied to this model.
//
// Windows, by the launch they run beside:
//   1 DeltaNet in-projection / attention q projection, beside the HC launch
//   2 DeltaNet out-projection, beside the window step
//   4 shared expert gate/up, beside the HC launch
//   8 attention out-projection, beside the attention
//  16 MLP mixer up-projection, beside its down projection (captured verify)
//  32 attention mixer up-projection, combined with in-projection on four rows
// Four rows combine the mixer with the existing shared-expert / in-projection
// touch. For two and three rows keep the previous window mask to avoid another
// launch.
// `DARKBLOOM_QWEN4_WEIGHT_WARM`: their mask for windows of up to three rows
// (`0`: off at every width). `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR`: the mask for
// four rows, where the attention already fills the cores.
// `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR_ONLY=1`: windows of one to three rows read
// nothing ahead, whatever their mask says; four rows keep theirs.
// `DARKBLOOM_QWEN4_WEIGHT_WARM_KB`: bytes read per window.
// `DARKBLOOM_QWEN4_WARM_ONCE`: warm packed `lm_head` payload (8 MiB) and PLE
// `key_proj` (4 MiB) once per verify round when self-qualified at load (`0`: off).

import Cmlx
import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

enum Qwen4ExpWeightWarm {
    struct Window: OptionSet {
        let rawValue: Int
        static let inProjection = Window(rawValue: 1)
        static let recurrentOut = Window(rawValue: 2)
        static let sharedExpert = Window(rawValue: 4)
        static let attentionOut = Window(rawValue: 8)
        static let mixerUp = Window(rawValue: 16)
        static let attnMixerUp = Window(rawValue: 32)
    }

    private static func mask(_ key: String, _ fallback: Int) -> Window {
        let raw =
            Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["off", "false", "no"].contains(raw) { return [] }
        return Window(rawValue: Int(raw) ?? fallback)
    }

    /// Windows of one to three rows, and of four. Read once.
    static let windows = mask("DARKBLOOM_QWEN4_WEIGHT_WARM", 11)
    static let fourRowWindows: Window =
        windows.isEmpty ? [] : mask("DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR", 55)

    static let fourRowsOnlyRequested =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR_ONLY"] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var fourRowsOnlyOverride: Bool?
    static var fourRowsOnly: Bool { fourRowsOnlyOverride ?? fourRowsOnlyRequested }

    static func selected(rows: Int) -> Window {
        rows == 4 ? fourRowWindows : fourRowsOnly ? [] : windows
    }

    /// Counts a served window whose reads are left out. Its attention output calls
    /// this, not `before`, which `Qwen4ExpFirstUse` also calls while loading.
    static func countLeftOut(rows: Int) {
        guard (1 ... 3).contains(rows), fourRowsOnly, !windows.isEmpty else { return }
        CBv2WayCounts.took(.weightReadsLeftOut, rows)
    }

    static let warmOnceEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WARM_ONCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let maximumBytes: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WEIGHT_WARM_KB"]
        return max(128, raw.flatMap { Int($0.trimmingCharacters(in: .whitespaces)) } ?? 4096) << 10
    }()

    static let lineBytes = 128
    /// Threadgroups per window, shared by its banks (the size the Inkling2
    /// entries found best on an M5 Max).
    static let groups = 16
    static let threadsPerGroup = 256

    // The configuration depends on the number of lines, never on a buffer,
    // a request, or the execution stream. The launch resolves its stream
    // when it is called. Retain only the small number of active geometries.
    private struct Span: Hashable {
        let first: Int
        let second: Int
        let checkLayoutOnDevice: Bool
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [Span: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var attnMixerUpSelected = false
    nonisolated(unsafe) private static var warmPackedHeadSelected = false
    nonisolated(unsafe) private static var warmPLEKeyProjSelected = false

    private static func launch(_ span: Span) -> MLXFast.MLXFastKernel.Launch {
        lock.withLock {
            if let hit = launches[span] { return hit }
            var template: [(String, any KernelTemplateArg)] = [("LINES0", span.first)]
            if span.second > 0 { template.append(("LINES1", span.second)) }
            let threads = groups * threadsPerGroup
            let source =
                span.checkLayoutOnDevice ? viewKernel : (span.second > 0 ? pairKernel : kernel)
            let built = source.prepare(
                template: template, grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
                outputShapes: [[threads / 32]], outputDTypes: [.uint32])
            if launches.count < 8 { launches[span] = built }
            return built
        }
    }

    private static func lines(_ bank: MLXArray, budget: Int, checkedByKernel: Bool = false) -> Int {
        guard bank.dtype == .uint32 else { return 0 }
        if !checkedByKernel {
            var ready = false
            var contiguous = false
            guard _mlx_array_is_available(&ready, bank.ctx) == 0, ready,
                _mlx_array_is_row_contiguous(&contiguous, bank.ctx) == 0, contiguous
            else { return 0 }
        }
        // The Metal address is line * 32u in uint32 words.
        return min(budget / lineBytes, bank.nbytes / lineBytes, Int(UInt32.max) / 32)
    }

    /// One layer of two paired windows: the second window's MLP mixer runs
    /// beside the first one's and needs the same banks. It waits for the first
    /// window's read and does not issue the same 4 MiB again.
    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_WARM=0`.
    final class PairTouch: @unchecked Sendable {
        static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_WARM")
        fileprivate var weight: MLXArray?
        fileprivate var sink: MLXArray?
    }
    @TaskLocal static var pairTouch: PairTouch?

    // At A3B geometry the entire HC up bank fits in 2 MiB. Share a single
    // 4 MiB read with the two 1 MiB shared banks when that window is active.
    // A smaller budget keeps the previous schedule, including its byte cap.
    static func beforeMLP(
        _ input: MLXArray, mixerUp: MLXArray?, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        func original() -> MLXArray {
            before(input, .sharedExpert, weights: weights, anchor: anchor)
        }
        guard let mixerUp, input.ndim == 3, input.dim(0) == 1, input.dim(2) == 2048,
            (2 ... 4).contains(input.dim(1)), input.dtype == .bfloat16,
            anchor.ndim == 3, anchor.shape3 == input.shape3, anchor.dtype == input.dtype
        else { return original() }
        let mask = selected(rows: input.dim(1))
        let shared = mask.contains(.sharedExpert)
        guard mask.contains(.mixerUp), maximumBytes >= (shared ? 4 : 2) * 1_048_576,
            Device.defaultDevice().deviceType == .gpu, ready(mixerUp, 8192, 64),
            !shared || (weights.count == 2 && weights.allSatisfy { ready($0, 512, 512) })
        else { return original() }
        // Both windows have four rows, so both take the same mask and banks.
        let pair = input.dim(1) == 4 ? pairTouch : nil
        if let pair, let sink = pair.sink, pair.weight === mixerUp {
            return depends(input: input, dependencies: [sink])
        }
        let args = shared ? [mixerUp, weights[0], weights[1], anchor] : [mixerUp, anchor]
        guard let touch = (shared ? jointMixer : soloMixer)(args).first else { return original() }
        pair?.weight = mixerUp
        pair?.sink = touch
        return depends(input: input, dependencies: [touch])
    }

    // Never force an eval or a contiguous copy for a speculative read.
    private static func ready(_ weight: MLXArray, _ rows: Int, _ cols: Int) -> Bool {
        var available = false
        var contiguous = false
        return weight.dtype == .uint32 && weight.ndim == 2 && weight.shape2 == (rows, cols)
            && _mlx_array_is_available(&available, weight.ctx) == 0 && available
            && _mlx_array_is_row_contiguous(&contiguous, weight.ctx) == 0 && contiguous
    }

    private static let soloMixer = mixerLaunch(shared: false)
    private static let jointMixer = mixerLaunch(shared: true)
    private static let attnJointMixer: MLXFast.MLXFastKernel.Launch = {
        let threads = groups * threadsPerGroup
        return MLXFast.metalKernel(
            name: "qwen4_weight_warm_attn_hc_up",
            inputNames: ["weight0", "weight1", "anchor"],
            outputNames: ["sink"], source: source(banks: 2), ensureRowContiguous: true
        ).prepare(
            template: [
                ("LINES0", 16384 as any KernelTemplateArg),
                ("LINES1", 16384 as any KernelTemplateArg),
            ],
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])
    }()
    private static let warmHead8MB: MLXFast.MLXFastKernel.Launch = {
        let threads = groups * threadsPerGroup
        return kernel.prepare(
            template: [("LINES0", 65536 as any KernelTemplateArg)],
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])
    }()
    private static let warmPLE4MB: MLXFast.MLXFastKernel.Launch = {
        let threads = groups * threadsPerGroup
        return kernel.prepare(
            template: [("LINES0", 32768 as any KernelTemplateArg)],
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])
    }()

    /// Combined four-row warm for the attention HC's 2 MiB up bank plus the
    /// following in-projection bank (zero extra launches). Falls back to
    /// `before(..., .inProjection, ...)` unless self-qualified and enabled.
    static func beforeAttnIn(
        _ input: MLXArray, mixerUp: MLXArray?, weights: [MLXArray], anchor: MLXArray,
        forceProbe: Bool = false
    ) -> MLXArray {
        func original() -> MLXArray {
            before(input, .inProjection, weights: weights, anchor: anchor)
        }
        guard let mixerUp, input.ndim == 3, input.dim(0) == 1, input.dim(1) == 4,
            input.dim(2) == 2048, input.dtype == .bfloat16,
            weights.count == 1,
            forceProbe || lock.withLock({ attnMixerUpSelected }),
            fourRowWindows.contains(.attnMixerUp),
            Device.defaultDevice().deviceType == .gpu,
            ready(mixerUp, 8192, 64)
        else { return original() }
        let includeInProj = fourRowWindows.contains(.inProjection)
        let neededBytes = (includeInProj ? 4 : 2) * 1_048_576
        guard maximumBytes >= neededBytes else { return original() }
        if includeInProj {
            let projLines = lines(weights[0], budget: 2 * 1_048_576, checkedByKernel: true)
            guard projLines >= 16384 else { return original() }
            guard let touch = attnJointMixer([mixerUp, weights[0], anchor]).first else {
                return original()
            }
            return depends(input: input, dependencies: [touch])
        }
        guard let touch = soloMixer([mixerUp, anchor]).first else { return original() }
        return depends(input: input, dependencies: [touch])
    }

    /// Warm the first 8 MiB of the packed 6-bit `lm_head` payload anchored on
    /// the final residual right before `final_hc` -> `lm_head`.
    static func warmPackedHead(
        _ input: MLXArray, payload: MLXArray, anchor: MLXArray, forceProbe: Bool = false
    ) -> MLXArray {
        guard warmOnceEnabled, forceProbe || lock.withLock({ warmPackedHeadSelected }),
            Device.defaultDevice().deviceType == .gpu,
            payload.dtype == .uint32, payload.nbytes >= 8 * 1_048_576
        else { return input }
        var available = false
        var contiguous = false
        guard _mlx_array_is_available(&available, payload.ctx) == 0, available,
            _mlx_array_is_row_contiguous(&contiguous, payload.ctx) == 0, contiguous,
            let touch = warmHead8MB([payload, anchor]).first
        else { return input }
        return depends(input: input, dependencies: [touch])
    }

    /// Warm the first 4 MiB of PLE's `key_proj` weight bank anchored on the
    /// PLE input hidden tensor beside the n-gram gather.
    static func warmPLEKeyProj(
        _ input: MLXArray, weight: MLXArray, anchor: MLXArray, forceProbe: Bool = false
    ) -> MLXArray {
        guard warmOnceEnabled, forceProbe || lock.withLock({ warmPLEKeyProjSelected }),
            Device.defaultDevice().deviceType == .gpu,
            weight.dtype == .uint32, weight.nbytes >= 4 * 1_048_576
        else { return input }
        var available = false
        var contiguous = false
        guard _mlx_array_is_available(&available, weight.ctx) == 0, available,
            _mlx_array_is_row_contiguous(&contiguous, weight.ctx) == 0, contiguous,
            let touch = warmPLE4MB([weight, anchor]).first
        else { return input }
        return depends(input: input, dependencies: [touch])
    }

    /// Self-qualify the combined attention-mixer-up + in-projection touch on
    /// distinct layers' banks at load time so it activates only when faster.
    static func prepareAttnMixerUp(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock { attnMixerUpSelected = false }
        guard fourRowWindows.contains(.attnMixerUp),
            maximumBytes >= (fourRowWindows.contains(.inProjection) ? 4 : 2) * 1_048_576,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        var candidates: [(hc: Qwen4ExpGatedResidual, up: MLXArray, proj: Linear)] = []
        for layer in layers {
            guard layer.ple == nil, layer.isLinear, let gdn = layer.linearAttn,
                let upQ = layer.attnHyperConnection.inputMixWeightUp as? QuantizedLinear,
                ready(upQ.weight, 8192, 64),
                lines(gdn.inProjQKV.weight, budget: 2 * 1_048_576, checkedByKernel: true) >= 16384
            else { continue }
            candidates.append((layer.attnHyperConnection, upQ.weight, gdn.inProjQKV))
            if candidates.count >= 6 { break }
        }
        guard candidates.count >= 3 else { return }
        let selected =
            (try? withError { error -> Bool in
                var inputs: [(branch: MLXArray, hyper: MLXArray, injection: MLXArray)] = []
                for i in 0 ..< candidates.count {
                    let b =
                        (MLXRandom.normal(
                            [1, 4, 2048], key: MLXRandom.key(UInt64(0x5741_0000 + i)))
                        * 0.5).asType(.bfloat16)
                    let h =
                        (MLXRandom.normal(
                            [1, 4, 8192], key: MLXRandom.key(UInt64(0x5741_0100 + i)))
                        * 0.5).asType(.bfloat16)
                    let inj =
                        (MLXRandom.normal([1, 4, 4], key: MLXRandom.key(UInt64(0x5741_0200 + i)))
                        * 0.5).asType(.bfloat16)
                    inputs.append((b, h, inj))
                }
                try checkedEval(inputs.flatMap { [$0.branch, $0.hyper, $0.injection] })
                var offset = 0
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "attn mixer up warm (W=4)", outputs: 1, timeGraphConstruction: false
                ) { alt, i in
                    let idx = (offset + i) % candidates.count
                    if i == 2 { offset = (offset + 3) % candidates.count }
                    let c = candidates[idx]
                    let inp = inputs[idx]
                    guard
                        c.hc.canInjectThenProject(
                            branch: inp.branch, hyper: inp.hyper, injection: inp.injection)
                    else { return [] }
                    let (_, mixed, _) = c.hc.injectThenProject(
                        branch: inp.branch, hyper: inp.hyper, injection: inp.injection)
                    let warmed =
                        alt
                        ? beforeAttnIn(
                            mixed, mixerUp: c.up, weights: [c.proj.weight], anchor: inp.branch,
                            forceProbe: true)
                        : before(mixed, .inProjection, weights: [c.proj.weight], anchor: inp.branch)
                    return [Qwen4ExpAffineQMM.apply(c.proj, warmed)]
                }
                try error.check()
                return wins
            }) ?? false
        lock.withLock { attnMixerUpSelected = selected }
        FileHandle.standardError.write(
            Data(
                "[qwen4-weight-warm] attn-mixer-up self-check: \(selected ? "selected" : "kept original")\n"
                    .utf8))
    }

    /// Self-qualify one-shot `lm_head` packed payload (8 MiB) and PLE
    /// `key_proj` (4 MiB) touches at load time.
    static func prepareWarmOnce(
        packedHead: Qwen4ExpPackedHead, lmHead: Linear?, mixer: Qwen4ExpGatedResidual,
        pleLayer: Qwen4ExpDecoderLayer?
    ) {
        lock.withLock {
            warmPackedHeadSelected = false
            warmPLEKeyProjSelected = false
        }
        guard warmOnceEnabled, Device.defaultDevice().deviceType == .gpu else { return }
        if let headQ = lmHead as? QuantizedLinear, let biases = headQ.biases,
            let payload = packedHead.warmablePayload(for: lmHead, rows: 4)
        {
            let headSelected =
                (try? withError { error -> Bool in
                    let res = (0 ..< 3).map { i in
                        (MLXRandom.normal(
                            [1, 4, 8192], key: MLXRandom.key(UInt64(0x5742_0000 + i))) * 0.5)
                            .asType(.bfloat16)
                    }
                    try checkedEval(res)
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "warm packed head (8MB, W=4)", outputs: 1, timeGraphConstruction: false
                    ) { alt, i in
                        let r = res[i]
                        let mixed = mixer.mix(r)
                        let inp =
                            alt
                            ? warmPackedHead(mixed, payload: payload, anchor: r, forceProbe: true)
                            : mixed
                        guard let out = packedHead.apply(headQ, x: inp, biases: biases) else {
                            return []
                        }
                        return [out]
                    }
                    try error.check()
                    return wins
                }) ?? false
            lock.withLock { warmPackedHeadSelected = headSelected }
            FileHandle.standardError.write(
                Data(
                    "[qwen4-weight-warm] packed-head-8mb self-check: \(headSelected ? "selected" : "kept original")\n"
                        .utf8))
        }
        if let ple = pleLayer?.ple,
            ple.keyProj.weight.dtype == .uint32,
            ple.keyProj.weight.nbytes >= 4 * 1_048_576
        {
            let pleSelected =
                (try? withError { error -> Bool in
                    let inDim =
                        (ple.keyProj as? QuantizedLinear).map { $0.weight.dim(1) * 32 / $0.bits }
                        ?? ple.keyProj.weight.dim(1)
                    let h = (0 ..< 3).map { i in
                        (MLXRandom.normal(
                            [1, 4, 8192], key: MLXRandom.key(UInt64(0x5743_0000 + i))) * 0.5)
                            .asType(.bfloat16)
                    }
                    let emb = (0 ..< 3).map { i in
                        (MLXRandom.normal(
                            [1, 4, inDim], key: MLXRandom.key(UInt64(0x5743_0100 + i))) * 0.5)
                            .asType(.bfloat16)
                    }
                    try checkedEval(h + emb)
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "warm ple key_proj (4MB, W=4)", outputs: 1, timeGraphConstruction: false
                    ) { alt, i in
                        let x =
                            alt
                            ? warmPLEKeyProj(
                                emb[i], weight: ple.keyProj.weight, anchor: h[i], forceProbe: true)
                            : emb[i]
                        return [Qwen4ExpAffineQMM.apply(ple.keyProj, x)]
                    }
                    try error.check()
                    return wins
                }) ?? false
            lock.withLock { warmPLEKeyProjSelected = pleSelected }
            FileHandle.standardError.write(
                Data(
                    "[qwen4-weight-warm] ple-key-proj-4mb self-check: \(pleSelected ? "selected" : "kept original")\n"
                        .utf8))
        }
    }

    private static func mixerLaunch(shared: Bool) -> MLXFast.MLXFastKernel.Launch {
        let lines: [(String, any KernelTemplateArg)] =
            shared
            ? [("LINES0", 16384), ("LINES1", 8192), ("LINES2", 8192)] : [("LINES0", 16384)]
        let threads = groups * threadsPerGroup
        return MLXFast.metalKernel(
            name: shared ? "qwen4_weight_warm_hc_up_shared" : "qwen4_weight_warm_hc_up",
            inputNames: lines.indices.map { "weight\($0)" } + ["anchor"],
            outputNames: ["sink"], source: source(banks: lines.count), ensureRowContiguous: false
        ).prepare(
            template: lines,
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])
    }

    /// `input`, ordered after a read of the first bytes of `weights` that may
    /// start as soon as `anchor` exists. `input` itself where not covered.
    static func before(
        _ input: MLXArray, _ window: Window, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        guard input.ndim == 3, input.dim(0) == 1, (1 ... 4).contains(input.dim(1)),
            selected(rows: input.dim(1)).contains(window),
            (1 ... 2).contains(weights.count), Device.defaultDevice().deviceType == .gpu
        else { return input }
        let threads = groups * threadsPerGroup
        let budget = maximumBytes / weights.count
        // The named QKV bank is a lazy leading view of the fused allocation.
        // Let MLX check its final strides when encoding the launch. This also
        // avoids forcing or copying a 16 MiB slice merely to inspect its flags.
        let view = weights.count == 1 && window == .inProjection
        let first = lines(weights[0], budget: budget, checkedByKernel: view)
        let second = weights.count == 2 ? lines(weights[1], budget: budget) : 0
        guard first >= threads, weights.count == 1 || second >= threads else { return input }
        let plan = launch(Span(first: first, second: second, checkLayoutOnDevice: view))
        let outputs =
            weights.count == 1
            ? plan([weights[0], anchor]) : plan([weights[0], weights[1], anchor])
        guard outputs.count == 1 else { return input }
        return depends(input: input, dependencies: outputs)
    }

    private static func source(banks: Int) -> String {
        """
        const uint threads = threads_per_grid.x;
        const uint tid = thread_position_in_grid.x;
        uint folded = 0;
        """
            + (0 ..< banks).map { bank in
                """

                const device uint* words\(bank) = (const device uint*)weight\(bank);
                for (uint line = tid; line < uint(LINES\(bank)); line += threads) {
                  folded ^= words\(bank)[line * 32u];
                }
                """
            }.joined()
                + """

                folded = simd_xor(folded);
                if (simd_is_first()) {
                  sink[tid / 32u] = folded;
                }
                """
    }

    private static let viewKernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm_projection", inputNames: ["weight0", "anchor"],
        outputNames: ["sink"], source: source(banks: 1), ensureRowContiguous: true)
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm", inputNames: ["weight0", "anchor"], outputNames: ["sink"],
        source: source(banks: 1), ensureRowContiguous: false)
    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm_pair", inputNames: ["weight0", "weight1", "anchor"],
        outputNames: ["sink"], source: source(banks: 2), ensureRowContiguous: false)
}
