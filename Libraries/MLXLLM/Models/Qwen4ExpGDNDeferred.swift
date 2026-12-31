// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Deferred GDN state stack + one-kernel replay fold for the MTP verify window.
//
// The stacked verify launch (`Qwen4ExpGDNFusedStep`) writes the fp32 recurrent
// state after EVERY window position (S x 2 MiB a layer, 30 layers), of which
// finalize keeps one. Here the verify launch writes only the state after the
// last position, plus a small "tape" of the per-position values the recurrence
// consumed (conv+SiLU+L2-normed q/k, v at the types the kernel keeps them,
// decay and beta; about 3 KiB a head). Full acceptance commits the last state
// as is. A strict accepted prefix `keep < S` commits `fold(base, tape, keep)`:
// ONE kernel per layer that replays the first `keep` positions in registers
// with the verify kernel's own recurrence (Kahan kv_mem, same simd_sum order)
// and writes only the new base state (read 2 MiB, write 2 MiB). The fold is
// lazy: it runs inside the next round's graph, with no extra sync.
// Values are bit-identical to the stacked kernel's state at position keep-1
// for every keep; `Qwen4ExpGDNDeferred.selfCheck` proves it on the model's own
// GDN parameters at load time (all keep, S = 2...8, both state-load kernels)
// and any ordinary mismatch keeps the stacked path. Short vector windows
// also probe a packed alternative against each verified stock launch.
// Kill: DARKBLOOM_QWEN4_GDN_DEFERRED_STATE=0 (judge sets nothing: default on).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpGDNDeferred {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_DEFERRED_STATE"
    static var enabledByEnvironment: Bool {
        Qwen4ExpEnvironment.modelSnapshot?.deferredState ?? processEnabled
    }
    private static let processEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.processSnapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    struct ReplayKey: Equatable, Sendable {
        let hk: Int
        let hv: Int
        let channels: Int
        let rps: Int
        let device = Device.defaultDevice()
    }

    // Publish only decisions. A keep of zero means the ordinary window.
    struct Selection: Sendable {
        let key: ReplayKey
        let replay: Bool
        let packed: [Int: Set<Int>]
        /// Two four-row windows may take one step launch (`pairStep`).
        let pair: Bool
    }

    // An unverified window must stay unverified even if a probe finishes mid-forward.
    private struct Window: Sendable { let selection: Selection? }
    @TaskLocal private static var window: Window?

    final class Readiness: @unchecked Sendable {
        private let lock = NSLock()
        private var result: Selection?

        func publish(_ value: Selection?) { lock.withLock { result = value } }
        fileprivate var snapshot: Selection? { lock.withLock { result } }

        func withWindow<T>(_ body: () throws -> T) rethrows -> T {
            try Qwen4ExpGDNDeferred.$window.withValue(Window(selection: snapshot), operation: body)
        }
    }

    // Direct layer probes have no owning model. Model preparation never writes here.
    private static let standalone = Readiness()
    private static var selection: Selection? {
        if let window { return window.selection }
        return standalone.snapshot
    }
    static var verified: Bool { selection != nil }
    static var fusedReplayVerified: Bool { selection?.replay == true }
    static var pairVerified: Bool { selection?.pair == true }
    static var packedCount: Int {
        selection?.packed.values.reduce(0) { $0 + $1.count } ?? 0
    }

    static func options(hk: Int, hv: Int, channels: Int, steps: Int)
        -> (replay: Bool, packed: Set<Int>)
    {
        let key = ReplayKey(
            hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        guard let selection, selection.key == key else { return (false, []) }
        return (selection.replay && (2 ... 8).contains(steps), selection.packed[steps] ?? [])
    }

    /// Kill: `DARKBLOOM_QWEN4_GDN_FUSED_REPLAY=0`.
    static let fusedReplayEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_REPLAY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Maximum cumulative previous accepted steps replayed in registers inside
    /// `stepWithPrevReplay` before materializing a standalone `fold` flush.
    static let maxFusedReplayKeep = 6

    /// One mode for every recurrent layer of a verify transaction.
    static func active(positions: Int) -> Bool {
        enabledByEnvironment && verified && positions >= 2 && positions <= 16
    }

    // Decide staging from the window, never from a layer's kernel eligibility.
    // A singleton may pass ordinary verification even with stacked verify off.
    static func replayWindow(rows: Int, positions: Int) -> Bool {
        rows == 1
            ? active(positions: positions)
            : Qwen4ExpGDNMultirowDeferred.compactStaging(rows: rows, steps: positions)
    }

    // MARK: kernels

    struct Step {
        let normed: MLXArray
        /// [1, S, 3, C]
        let convStack: MLXArray
        /// [1, HV, 128, 128] fp32: the state after the last position.
        let stateFinal: MLXArray
        /// [1, P+S, 3, HV, 128] bf16: q (scaled), k, v after conv/SiLU/L2.
        /// P is zero unless the previous accepted prefix was prepended.
        let tape: MLXArray
        /// [1, P+S, HV, 2] fp32: decay, beta.
        let tapeGB: MLXArray
        /// Lazy seam state from a paired 8-step launch: skip from eager roots.
        var deferFinalSSM: Bool = false
        /// Paired 8-step window B folds strict prefixes directly from step-0 `base + tape8`.
        var pairBase: (base: MLXArray, tape8: MLXArray, tapeGB8: MLXArray)? = nil

        var outputs: [MLXArray] { [normed, convStack, stateFinal, tape, tapeGB] }
    }

    static func deferredSource(vec: Bool) -> String? {
        var out =
            vec
            ? Qwen4ExpGDNFusedStep.vecStateSource(Qwen4ExpGDNFusedStep.source, rows: false)
            : Qwen4ExpGDNFusedStep.source
        let declKey = "device float* o_state = state_stack"
        guard out.components(separatedBy: declKey).count == 2,
            let start = out.range(of: declKey),
            let semi = out.range(of: ";", range: start.upperBound ..< out.endIndex)
        else { return nil }
        out.replaceSubrange(
            start.lowerBound ..< semi.upperBound,
            with: "device float* o_state = state_final + (size_t(bb) * HV + hv) * D * D "
                + "+ size_t(dv_idx) * D;\n              if (s == S - 1)")
        let anchor = "const uint dk_idx = lane;"
        guard out.components(separatedBy: anchor).count == 2 else { return nil }
        let tape = """
            {
              // Deferred state: the per-position recurrence inputs, for the fold.
              const uint tid = sg * 32u + lane;
              for (uint e = tid; e < uint(S * D); e += 32u * NSG) {
                const uint s_ = e / uint(D);
                const uint d_ = e % uint(D);
                const size_t o = (size_t(bb) * S + s_) * 3 * HV * D + size_t(hv) * D + d_;
                tape[o] = tq[e];
                tape[o + size_t(HV) * D] = tk[e];
                tape[o + 2 * size_t(HV) * D] = tv[e];
              }
              if (tid < uint(S)) {
                const size_t o = ((size_t(bb) * S + tid) * HV + hv) * 2;
                tape_gb[o] = tg_g[tid];
                tape_gb[o + 1] = tg_beta[tid];
              }
            }

            """
        out = out.replacingOccurrences(of: anchor, with: tape + anchor)
        return out
    }

    private static func makeStepKernel(
        vec: Bool, replay: Bool = false, packed: Bool = false, carry: Bool = false,
        row: Bool = false
    ) -> MLXFast.MLXFastKernel? {
        let source =
            packed
            ? Qwen4ExpGDNPackedWindow.source(carry: carry) : deferredSource(vec: vec)
        guard let source,
            var src = replay ? deferredReplaySource(source, packed: packed) : source
        else { return nil }
        if packed { src = Qwen4ExpGDNPackedWindow.laneSummed(src) }
        if row {
            guard packed, let spaced = Qwen4ExpSpacing.stepSource(src) else { return nil }
            src = spaced
        }
        let suffix =
            (packed ? (carry ? "_packed_prefix" : "_packed") : (vec ? "_vec" : ""))
            + (row ? "_spaced" : "")
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred" + (replay ? "_replay" : "") + suffix,
            inputNames: (row ? ["fused"] : ["qkv", "zg", "ga", "gb"]) + [
                "st", "cw", "state_in", "alog", "dtb", "qs", "nw", "eps",
            ] + (replay ? ["prev_tape", "prev_gb"] : [])
                + (replay && packed ? ["PREV_KEEP"] : []),
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: src,
            header: packed ? Qwen4ExpGDNPackedWindow.header : Qwen4ExpGDNFusedStep.header,
            ensureRowContiguous: row)
    }

    private static let stepKernel = makeStepKernel(vec: false)
    private static let stepKernelVec = makeStepKernel(vec: true)
    private static let stepKernelPacked = makeStepKernel(vec: true, packed: true)
    private static let stepReplayKernel = makeStepKernel(vec: false, replay: true)
    private static let stepReplayKernelVec = makeStepKernel(vec: true, replay: true)
    private static let stepReplayKernelPacked = makeStepKernel(
        vec: true, replay: true, packed: true)
    private static let stepReplayKernelPrefix = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true)
    // The packed three on the projection's own rows (`Qwen4ExpSpacing`).
    private static let stepKernelSpaced = makeStepKernel(vec: true, packed: true, row: true)
    private static let stepReplayKernelSpaced = makeStepKernel(
        vec: true, replay: true, packed: true, row: true)
    private static let stepReplayKernelPrefixSpaced = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true, row: true)

    private struct StepLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let steps: Int
        let rowsPerSimdgroup: Int
        let prevKeep: Int
    }

    private struct FoldLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let valueHeads: Int
        let rowsPerSimdgroup: Int
        let keep: Int
    }

    // 14 ordinary and 42 replay descriptors, plus 21 packed probes.
    // Leave room for both ordinary kernels at widths 9 through 16.
    private static let stepLaunchCacheLimit = 128
    private static let foldLaunchCacheLimit = 64
    private static let launchCacheLock = NSLock()
    nonisolated(unsafe) private static var stepLaunchCache:
        [StepLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var foldLaunchCache:
        [FoldLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedStepLaunch(
        for key: StepLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = stepLaunchCache[key] { return cached }
            let launch = build()
            if stepLaunchCache.count < stepLaunchCacheLimit {
                stepLaunchCache[key] = launch
            }
            return launch
        }
    }

    private static func cachedFoldLaunch(
        for key: FoldLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = foldLaunchCache[key] { return cached }
            let launch = build()
            if foldLaunchCache.count < foldLaunchCacheLimit {
                foldLaunchCache[key] = launch
            }
            return launch
        }
    }

    static func deferredReplaySource(_ source: String, packed: Bool) -> String? {
        let anchor =
            packed
            ? "threadgroup_barrier(mem_flags::mem_threadgroup); // inputs ready"
            : "for (int s = 0; s < S; ++s) {"
        guard source.components(separatedBy: anchor).count == 2 else { return nil }
        let row = packed ? "sg * RPS + uint(r)" : "sg + NSG * uint(r)"
        let replayLoop = """
            // Fused previous-round prefix replay in registers (eliminates
            // standalone fold DRAM write + reload on partial-acceptance rounds).
            for (int ps = 0; ps < PREV_KEEP; ++ps) {
              const float g_v = prev_gb[(size_t(ps) * HV + hv) * 2];
              const float beta_v = prev_gb[(size_t(ps) * HV + hv) * 2 + 1];
              const device T* k_ = prev_tape + ((size_t(ps) * 3 + 1) * HV + hv) * D;
              const device T* v_ = prev_tape + ((size_t(ps) * 3 + 2) * HV + hv) * D;
              const device T* keys = k_ + 4 * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_reg[i];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = \(row);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            """
        return source.replacingOccurrences(of: anchor, with: replayLoop + "\n" + anchor)
    }

    // A runtime scalar lets the packed replay share one pipeline across
    // keeps of the same width and carry mode. The launch still keys on keep
    // because a prepended tape changes the bound output shapes.
    nonisolated(unsafe) private static let keepScalars = (1 ... maxFusedReplayKeep).map {
        MLXArray(Int32($0))
    }

    /// B == 1 verify window fusing a previous partial-acceptance prefix replay
    /// directly in registers before stepping the new window; nil where not covered.
    static func stepWithPrevReplay(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, baseSSM: MLXArray,
        prevTape: MLXArray, prevTapeGB: MLXArray, prevKeep: Int,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false, row: MLXArray? = nil
    ) -> Step? {
        guard prevKeep >= 1, prevKeep <= maxFusedReplayKeep,
            qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
            convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(2) == qkv.dim(2), convState.dim(1) == 3,
            baseSSM.shape == [1, valueHeads, 128, 128], baseSSM.dtype == .float32,
            prevTape.ndim == 5, prevTape.dim(0) == 1, prevTape.dim(1) >= prevKeep,
            prevTape.dim(2) == 3, prevTape.dim(3) == valueHeads, prevTape.dim(4) == 128,
            prevTape.dtype == .bfloat16,
            prevTapeGB.ndim == 4, prevTapeGB.dim(0) == 1, prevTapeGB.dim(1) >= prevKeep,
            prevTapeGB.dim(2) == valueHeads, prevTapeGB.dim(3) == 2,
            prevTapeGB.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads)
        else { return nil }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let usePacked =
            packed && vec && (2 ... 4).contains(steps)
            && Qwen4ExpGDNPackedWindow.covers(hk: keyHeads, hv: valueHeads, rps: rps)
        let carry = usePacked && Qwen4ExpGDNPackedWindow.canCarry(steps: steps, previous: prevKeep)
        let tapeSteps = steps + (carry ? prevKeep : 0)
        let spaced =
            usePacked
            && Qwen4ExpSpacing.takesStep(
                row, steps: steps, keyHeads: keyHeads, valueHeads: valueHeads, channels: channels)
        guard
            let kernel = spaced
                ? (carry ? stepReplayKernelPrefixSpaced : stepReplayKernelSpaced)
                : usePacked
                    ? (carry ? stepReplayKernelPrefix : stepReplayKernelPacked)
                    : (vec ? stepReplayKernelVec : stepReplayKernel)
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel),
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                channels: channels,
                steps: steps,
                rowsPerSimdgroup: rps, prevKeep: prevKeep)
        ) {
            var args: [(String, any KernelTemplateArg)] = [
                ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                ("C", channels), ("S", steps), ("RPS", rps),
            ]
            if !usePacked { args.append(("PREV_KEEP", prevKeep)) }
            // Same SIMD indices. A flat group permits the Metal backend's
            // required-thread-count retry for high register pressure.
            return kernel.prepare(
                template: args,
                grid: usePacked ? (1024, 1, valueHeads) : (32, 128 / rps, valueHeads),
                threadGroup: usePacked ? (1024, 1, 1) : (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, valueHeads, 128, 128], [1, tapeSteps, 3, valueHeads, 128],
                    [1, tapeSteps, valueHeads, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
        }
        var inputs =
            (spaced ? [row!] : [qkv, z, a, b]) + [
                convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon, contiguous(prevTape), contiguous(prevTapeGB),
            ]
        if spaced { CBv2WayCounts.took(.spacedStep, steps) }
        if usePacked { inputs.append(keepScalars[prevKeep - 1]) }
        let o = launch(inputs)
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    /// B == 1 verify window with the deferred state; nil where not covered.
    static func step(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false, row: MLXArray? = nil
    ) -> Step? {
        guard qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
            convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(2) == qkv.dim(2), convState.dim(1) == 3,
            ssm.ndim == 4, ssm.dim(0) == 1, ssm.dim(1) == valueHeads,
            ssm.dim(2) == 128, ssm.dim(3) == 128, ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads)
        else { return nil }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let usePacked =
            packed && vec && (2 ... 4).contains(steps)
            && Qwen4ExpGDNPackedWindow.covers(hk: keyHeads, hv: valueHeads, rps: rps)
        let spaced =
            usePacked
            && Qwen4ExpSpacing.takesStep(
                row, steps: steps, keyHeads: keyHeads, valueHeads: valueHeads, channels: channels)
        guard
            let kernel = spaced
                ? stepKernelSpaced
                : usePacked ? stepKernelPacked : (vec ? stepKernelVec : stepKernel)
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel),
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                channels: channels,
                steps: steps,
                rowsPerSimdgroup: rps, prevKeep: 0)
        ) {
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                    ("C", channels), ("S", steps), ("RPS", rps),
                ],
                grid: usePacked ? (1024, 1, valueHeads) : (32, 128 / rps, valueHeads),
                threadGroup: usePacked ? (1024, 1, 1) : (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, valueHeads, 128, 128], [1, steps, 3, valueHeads, 128],
                    [1, steps, valueHeads, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
        }
        if spaced { CBv2WayCounts.took(.spacedStep, steps) }
        let o = launch(
            (spaced ? [row!] : [qkv, z, a, b]) + [
                convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]), normWeight, epsilon,
            ])
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    private static let foldKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold",
        inputNames: ["base", "tape", "gb"],
        outputNames: ["o"],
        source: """
            constexpr int D = 128;
            constexpr int n_per_t = D / 32;
            constexpr uint NSG = uint(D / RPS);
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint dk_idx = lane;
            float state[RPS][n_per_t];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              for (int i = 0; i < n_per_t; ++i) {
                state[r][i] = base[(size_t(hv) * D + dv_row) * D + n_per_t * dk_idx + i];
              }
            }
            for (int s = 0; s < KEEP; ++s) {
              const float g_v = gb[(size_t(s) * HV + hv) * 2];
              const float beta_v = gb[(size_t(s) * HV + hv) * 2 + 1];
              const device T* k_ = tape + ((size_t(s) * 3 + 1) * HV + hv) * D;
              const device T* v_ = tape + ((size_t(s) * 3 + 2) * HV + hv) * D;
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    auto s_idx = n_per_t * dk_idx + i;
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_[s_idx];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[r][i] = state[r][i] + k_[s_idx] * delta;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              for (int i = 0; i < n_per_t; ++i) {
                o[(size_t(hv) * D + dv_row) * D + n_per_t * dk_idx + i] = state[r][i];
              }
            }
            """,
        ensureRowContiguous: true)

    /// Kill: `DARKBLOOM_QWEN4_GDN_FOLD_VEC=0`.
    static let foldVecEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FOLD_VEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Tuning: `DARKBLOOM_QWEN4_GDN_FOLD_RPS=4|8` (default `8`).
    static let foldRPS: Int = {
        if let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FOLD_RPS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v == 4 || v == 8
        {
            return v
        }
        return 8
    }()

    private static let foldVecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold_vec",
        inputNames: ["base", "tape", "gb"],
        outputNames: ["o"],
        source: """
            constexpr int D = 128;
            constexpr int n_per_t = D / 32;
            constexpr uint NSG = uint(D / RPS);
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint dk_idx = lane;
            float state[RPS][n_per_t];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              const device float* row = base + (size_t(hv) * D + dv_row) * D + 4 * dk_idx;
              if ((reinterpret_cast<ulong>(row) & 15ul) == 0) {
                const float4 sv = *(const device float4*)row;
                for (int i = 0; i < 4; ++i) state[r][i] = sv[i];
              } else {
                for (int i = 0; i < 4; ++i) state[r][i] = row[i];
              }
            }
            for (int s = 0; s < KEEP; ++s) {
              const float g_v = gb[(size_t(s) * HV + hv) * 2];
              const float beta_v = gb[(size_t(s) * HV + hv) * 2 + 1];
              const device T* k_ = tape + ((size_t(s) * 3 + 1) * HV + hv) * D;
              const device T* v_ = tape + ((size_t(s) * 3 + 2) * HV + hv) * D;
              const device T* keys = k_ + 4 * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_reg[i];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              device float* dst = o + (size_t(hv) * D + dv_row) * D + 4 * dk_idx;
              if ((reinterpret_cast<ulong>(dst) & 15ul) == 0) {
                *(device float4*)dst = float4(state[r][0], state[r][1], state[r][2], state[r][3]);
              } else {
                for (int i = 0; i < 4; ++i) dst[i] = state[r][i];
              }
            }
            """,
        ensureRowContiguous: true)

    /// The state after the first `keep` window positions, from the base state
    /// the window started from.
    static func fold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int, valueHeads: Int
    ) -> MLXArray {
        let rps = foldRPS
        let k = foldVecEnabled ? foldVecKernel : foldKernel
        let launch = cachedFoldLaunch(
            for: FoldLaunchKey(
                kernel: ObjectIdentifier(k), valueHeads: valueHeads,
                rowsPerSimdgroup: rps, keep: keep)
        ) {
            k.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HV", valueHeads), ("RPS", rps), ("KEEP", keep),
                ],
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [[1, valueHeads, 128, 128]],
                outputDTypes: [.float32])
        }
        return launch([base.reshaped(valueHeads, 128, 128), tape, tapeGB])[0]
    }

    // MARK: two windows in one launch

    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_STEP=0` keeps one step launch a window.
    static let pairEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_STEP")

    struct PairStep {
        /// [1, 8, HV, 128]: both windows' gated outputs, contiguous.
        let normed: MLXArray
        /// [8 * HV * 16] float32: exact 8-element lane sums matching VerifyTile8; nil unless QSA_PAIR8_SDPA opt-in.
        let normedSums: MLXArray?
        let first: Step
        let second: Step
    }

    private static let pairKernel: MLXFast.MLXFastKernel? = {
        guard let source = Qwen4ExpGDNPackedWindow.pairSource() else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_pair",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps",
            ],
            outputNames: Qwen4ExpWave6Gates.pair8SDPA
                ? ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"]
                : ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: source, header: Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    /// Eight rows as two four-row windows: only `state_final` (after step 8)
    /// is written to DRAM; `first.stateFinal` is a lazy `fold(keep: 4)` graph
    /// skipped from eager roots (`deferFinalSSM = true`).
    static func pairStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray
    ) -> PairStep? {
        let hk = gdn.numKHeads
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard pairEnabled, let kernel = pairKernel,
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps),
            qkv.shape == [1, 8, channels],
            convState.shape == [1, 3, channels], convState.dtype == .bfloat16,
            ssm.shape == [1, hv, 128, 128], ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                keyHeads: hk, valueHeads: hv)
        else { return nil }
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel), keyHeads: hk, valueHeads: hv,
                channels: channels, steps: 8, rowsPerSimdgroup: rps, prevKeep: 0)
        ) {
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv),
                    ("C", channels), ("S", 8), ("RPS", rps),
                ],
                grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, hv, 128], [1, 8, 3, channels], [1, hv, 128, 128],
                    [1, 8, 3, hv, 128], [1, 8, hv, 2],
                ] + (Qwen4ExpWave6Gates.pair8SDPA ? [[8 * hv * 16]] : []),
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32]
                    + (Qwen4ExpWave6Gates.pair8SDPA ? [.float32] : []))
        }
        let o = launch([
            qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
            qScale.reshaped([1]), gdn.norm.weight,
            ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps),
        ])
        let useSums = Qwen4ExpWave6Gates.pair8SDPA
        guard o.count == (useSums ? 6 : 5) else { return nil }
        let tapeA = o[3][0..., 0 ..< 4]
        let tapeGBA = o[4][0..., 0 ..< 4]
        let lazyMid = fold(base: ssm, tape: tapeA, tapeGB: tapeGBA, keep: 4, valueHeads: hv)
        let first = Step(
            normed: o[0][0..., 0 ..< 4], convStack: o[1][0..., 0 ..< 4], stateFinal: lazyMid,
            tape: tapeA, tapeGB: tapeGBA, deferFinalSSM: true)
        let second = Step(
            normed: o[0][0..., 4 ..< 8], convStack: o[1][0..., 4 ..< 8], stateFinal: o[2],
            tape: o[3][0..., 4 ..< 8], tapeGB: o[4][0..., 4 ..< 8],
            pairBase: (ssm, o[3], o[4]))
        return PairStep(
            normed: o[0], normedSums: useSums ? o[5] : nil, first: first, second: second)
    }

    /// Every output of `pairStep`, bit for bit, against two ordinary four-row
    /// launches on this model's own parameters: the projection laid out as
    /// `projectInputs` returns it, three input and state scales.
    private static func pairSelfCheck(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        return
            (try? withError { error -> Bool in
                let scales: [(input: Float, state: Float)] = [(1, 0.1), (4, 1), (0.05, 0)]
                for (i, scale) in scales.enumerated() {
                    func rnd(_ shape: [Int], _ k: Int, _ factor: Float) -> MLXArray {
                        let key: MLXArray = MLXRandom.key(UInt64(0x5053_0000 + i * 16 + k))
                        let noise: MLXArray = MLXRandom.normal(shape, key: key)
                        return noise * factor
                    }
                    let end = channels + hv * 128
                    let projection = rnd([1, 8, end + 2 * hv], 1, scale.input).asType(.bfloat16)
                    let conv = rnd([1, 3, channels], 2, scale.input).asType(.bfloat16)
                    let state = rnd([1, hv, 128, 128], 3, scale.state).asType(.float32)
                    try checkedEval([projection, conv, state])
                    let qkv = projection[0..., 0..., 0 ..< channels]
                    let z = projection[0..., 0..., channels ..< end].reshaped(1, 8, hv, 128)
                    let b = projection[0..., 0..., end ..< (end + hv)]
                    let a = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                    func single(_ rows: Range<Int>, _ conv: MLXArray, _ state: MLXArray) -> Step? {
                        step(
                            qkv: qkv[0..., rows], z: z[0..., rows], a: a[0..., rows],
                            b: b[0..., rows], convState: conv, convWeight: gdn.conv1d.weight,
                            ssm: state, aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: gdn.numKHeads, valueHeads: hv, vec: true)
                    }
                    guard let first = single(0 ..< 4, conv, state),
                        let second = single(
                            4 ..< 8, first.convStack.reshaped(4, 3, channels)[3 ..< 4],
                            first.stateFinal),
                        let pair = pairStep(
                            gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state)
                    else { return false }
                    try error.check()
                    var expected = first.outputs + second.outputs
                    var actual = pair.first.outputs + pair.second.outputs
                    if let sums = pair.normedSums {
                        guard
                            let refSums = Qwen4ExpVerifyTile8.referenceLaneSums(
                                pair.normed.reshaped(1, 8, -1))
                        else { return false }
                        expected.append(refSums)
                        actual.append(sums)
                    }
                    if let pb = pair.second.pairBase {
                        for keep in 1 ... 3 {
                            expected.append(
                                fold(
                                    base: first.stateFinal, tape: second.tape,
                                    tapeGB: second.tapeGB, keep: keep, valueHeads: hv))
                            actual.append(
                                fold(
                                    base: pb.base, tape: pb.tape8,
                                    tapeGB: pb.tapeGB8, keep: 4 + keep, valueHeads: hv))
                        }
                    }
                    guard bitEqual(expected, actual) else { return false }
                }
                return true
            }) ?? false
    }

    // MARK: staging

    private static func bytes(_ arrays: [MLXArray]) -> Int {
        arrays.reduce(0) { $0 + $1.nbytes }
    }

    /// PLE (and any layer holding captured stacks) staged in the replay mode
    /// the GDN layers use: the last position is final, the others a slice.
    static func stageAsReplay(
        _ evaluation: CBv2RecurrentStateEvaluation, modelLayerIndex: Int, positions: Int,
        convStack: MLXArray, ssmStack: MLXArray
    ) throws {
        let all = [convStack, ssmStack]
        let size = bytes(all)
        try evaluation.stagePrefixReplay(
            modelLayerIndex: modelLayerIndex, positions: positions,
            finalConv: convStack[(positions - 1) ..< positions],
            finalSSM: ssmStack[(positions - 1) ..< positions],
            materializedByteCount: size, evaluationRoots: all,
            strictReplayRetainedByteCount: size, strictReplayRetainedRoots: all,
            fullAcceptanceRetainedByteCount: size, fullAcceptanceRetainedRoots: all,
            replay: { keep in
                CBv2RecurrentLayerState(
                    conv: convStack[(keep - 1) ..< keep], ssm: ssmStack[(keep - 1) ..< keep])
            })
    }

    // MARK: load-time self-check

    // Compare every element as an integer word. Schedule the predicates
    // together so a probe needs one GPU wait instead of one per array.
    private static func bitEqual(_ lhs: [MLXArray], _ rhs: [MLXArray]) -> Bool {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return false }
        return
            (try? withError { error -> Bool in
                var checks = [MLXArray]()
                for (x, y) in zip(lhs, rhs) {
                    guard x.shape == y.shape, x.dtype == y.dtype else { return false }
                    let word: DType = x.dtype.size == 4 ? .uint32 : .uint16
                    checks.append(arrayEqual(x.view(dtype: word), y.view(dtype: word)))
                }
                try error.check()
                try checkedEval(checks)
                return checks.allSatisfy { $0.item(Bool.self) }
            }) ?? false
    }

    // Both timed paths see projectInputs' fused [qkv, z, b, a] strides,
    // the same real weights and three distinct, already computed states.
    private static func preferPacked(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        conv: MLXArray, states: [MLXArray], scale: MLXArray, reference: Step,
        previous: Step? = nil, keep: Int = 0
    ) -> Bool {
        let s = qkv.dim(1)
        let c = qkv.dim(2)
        let hv = gdn.numVHeads
        let carry = Qwen4ExpGDNPackedWindow.canCarry(steps: s, previous: keep)
        return
            (try? withError { error -> Bool in
                let projection = concatenated([qkv, z.reshaped(1, s, hv * 128), b, a], axis: 2)
                try error.check()
                let end = c + hv * 128
                let qkvView = projection[0..., 0..., 0 ..< c]
                let zView = projection[0..., 0..., c ..< end].reshaped(1, s, hv, 128)
                let bView = projection[0..., 0..., end ..< (end + hv)]
                let aView = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                try error.check()

                func run(_ packed: Bool, _ i: Int, row: MLXArray? = nil) -> Step? {
                    guard states.indices.contains(i) else { return nil }
                    if let previous {
                        return stepWithPrevReplay(
                            qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                            convWeight: gdn.conv1d.weight, baseSSM: states[i],
                            prevTape: previous.tape, prevTapeGB: previous.tapeGB, prevKeep: keep,
                            aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: packed,
                            row: row)
                    }
                    return step(
                        qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                        convWeight: gdn.conv1d.weight, ssm: states[i], aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: hv,
                        vec: true, packed: packed, row: row)
                }

                // Release the warm outputs before sampling. The first state
                // also has a reference with separate inputs.
                do {
                    var expected = reference.outputs
                    var actual = [MLXArray]()
                    for i in states.indices {
                        guard let original = run(false, i), let candidate = run(true, i) else {
                            return false
                        }
                        try error.check()
                        if i == 0 { actual += original.outputs }
                        if carry, let previous {
                            expected += [
                                original.normed, original.convStack, original.stateFinal,
                                concatenated(
                                    [previous.tape[0..., 0 ..< keep], original.tape], axis: 1),
                                concatenated(
                                    [previous.tapeGB[0..., 0 ..< keep], original.tapeGB], axis: 1),
                            ]
                        } else {
                            expected += original.outputs
                        }
                        actual += candidate.outputs
                    }
                    try error.check()
                    guard bitEqual(expected, actual) else { return false }
                }
                if Qwen4ExpSpacing.stepAsked {
                    // A failure in here drops the new form only, never the step it replaces.
                    let same =
                        (try? withError { error -> Bool in
                            var pairs = (present: [MLXArray](), spaced: [MLXArray]())
                            for i in states.indices {
                                guard let present = run(true, i),
                                    let spaced = Qwen4ExpSpacing.$checking.withValue(
                                        true, operation: { run(true, i, row: projection) })
                                else { return false }
                                pairs.present += present.outputs
                                pairs.spaced += spaced.outputs
                            }
                            try error.check()
                            return bitEqual(pairs.present, pairs.spaced)
                        }) ?? false
                    Qwen4ExpSpacing.noteStep(same)
                }

                // Full acceptance needs no concatenation. Give stock that cheaper
                // case even when the candidate always pays to prepend the prefix.
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "packed GDN width=\(s) keep=\(keep) carry=\(carry)", outputs: 5
                ) { packed, i in
                    let result = run(packed, i)
                    try error.check()
                    return result?.outputs ?? []
                }
            }) ?? false
    }

    /// Compares, on this model's own GDN parameters and random inputs, the
    /// stacked launch against the deferred launch + fold: outputs, conv stack,
    /// the last state and the fold for every keep, S = 2...8, both state-load
    /// kernels. Sets `verified`.
    static func selfCheck(
        _ gdn: Qwen35GatedDeltaNet, vectorState: Bool = true, readiness: Readiness = standalone
    ) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            gdn.qkNormalization == .qwen4L2, gdn.conv1d.bias == nil
        else {
            readiness.publish(nil)
            return (0, 0)
        }
        let hv = gdn.numVHeads
        let hk = gdn.numKHeads
        let channels = gdn.convDim
        let scale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        let key = ReplayKey(
            hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        let probePacked: Bool = {
            guard vectorState, Qwen4ExpGDNPackedWindow.enabled,
                Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: key.rps),
                gdn.headKDim == 128, gdn.headVDim == 128, gdn.convKernelSize == 4,
                Qwen4ExpGDNStackedVerify.isEnabled(), Qwen4ExpGDNFusedStep.isVerifyEnabled,
                Qwen4ExpFusions.isEnabled, case .sigmoid = gdn.norm.gateActivation,
                !(gdn.inProjQKV is HadamardQuantizedLinear)
            else { return false }
            return true
        }()
        var packed = [Int: Set<Int>]()
        var checked = 0
        var failed = 0
        for vec in [false, true] {
            for s in 2 ... 8 {
                let seed = UInt64(100 + s)
                func rnd(_ shape: [Int], _ k: UInt64, _ mul: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape, key: MLXRandom.key(seed &* 16 &+ k)) * mul)
                }
                let qkv = rnd([1, s, channels], 1).asType(.bfloat16)
                let z = rnd([1, s, hv, 128], 2).asType(.bfloat16)
                let a = rnd([1, s, hv], 3).asType(.bfloat16)
                let b = rnd([1, s, hv], 4).asType(.bfloat16)
                let conv = rnd([1, 3, channels], 5).asType(.bfloat16)
                let base = rnd([1, hv, 128, 128], 6, 0.1).asType(.float32)
                eval(qkv, z, a, b, conv, base)
                let reference = Qwen4ExpGDNVecState.$scope.withValue(vec) {
                    Qwen4ExpGDNFusedStep.apply(
                        qkv: qkv, z: z, a: a, b: b, convState: conv,
                        convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv)
                }
                let deferred = step(
                    qkv: qkv, z: z, a: a, b: b, convState: conv,
                    convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: vec)
                checked += 1
                guard let reference, let deferred else {
                    failed += 1
                    continue
                }
                var folds: [MLXArray] = []
                for keep in 1 ..< s {
                    folds.append(
                        fold(
                            base: base, tape: deferred.tape, tapeGB: deferred.tapeGB, keep: keep,
                            valueHeads: hv))
                }
                let expected =
                    [reference.normed, reference.convStack]
                    + (1 ... s).map { keep in
                        reference.stateStack[0..., (keep - 1) ..< keep].reshaped(1, hv, 128, 128)
                    }
                let actual = [deferred.normed, deferred.convStack] + folds + [deferred.stateFinal]
                if !bitEqual(expected, actual) { failed += 1 }
                if probePacked, vec, s <= 4, failed == 0,
                    preferPacked(
                        gdn, qkv: qkv, z: z, a: a, b: b, conv: conv,
                        states: [base, deferred.stateFinal, folds[0]], scale: scale,
                        reference: deferred)
                {
                    packed[s, default: []].insert(0)
                }
            }
        }
        let ordinaryOK = failed == 0 && checked > 0
        var replayOK = ordinaryOK && fusedReplayEnabled
        if replayOK {
            let qkvPrev = (MLXRandom.normal([1, 6, channels], key: MLXRandom.key(7771)))
                .asType(.bfloat16)
            let zPrev = (MLXRandom.normal([1, 6, hv, 128], key: MLXRandom.key(7772)))
                .asType(.bfloat16)
            let aPrev = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(7773))).asType(.bfloat16)
            let bPrev = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(7774))).asType(.bfloat16)
            let convPrev = (MLXRandom.normal([1, 3, channels], key: MLXRandom.key(7775)))
                .asType(.bfloat16)
            let basePrev = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(7776)) * 0.1)
                .asType(.float32)
            eval(qkvPrev, zPrev, aPrev, bPrev, convPrev, basePrev)
            if let prevStep = step(
                qkv: qkvPrev, z: zPrev, a: aPrev, b: bPrev, convState: convPrev,
                convWeight: gdn.conv1d.weight, ssm: basePrev, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true)
            {
                let chainTape = prevStep.tape
                let chainGB = prevStep.tapeGB
                eval(chainTape, chainGB)
                for s in 2 ... 8 {
                    let qkv2 =
                        (MLXRandom.normal([1, s, channels], key: MLXRandom.key(UInt64(8800 + s))))
                        .asType(.bfloat16)
                    let z2 =
                        (MLXRandom.normal([1, s, hv, 128], key: MLXRandom.key(UInt64(8810 + s))))
                        .asType(.bfloat16)
                    let a2 = (MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(8820 + s))))
                        .asType(.bfloat16)
                    let b2 = (MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(8830 + s))))
                        .asType(.bfloat16)
                    eval(qkv2, z2, a2, b2)
                    for prevKeep in 1 ... maxFusedReplayKeep {
                        let conv2 = prevStep.convStack[0..., (prevKeep - 1) ..< prevKeep]
                            .reshaped(1, 3, channels)
                        let foldedBase = fold(
                            base: basePrev, tape: chainTape, tapeGB: chainGB,
                            keep: prevKeep, valueHeads: hv)
                        guard
                            let refStep = step(
                                qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                                convWeight: gdn.conv1d.weight, ssm: foldedBase, aLog: gdn.aLog,
                                dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                                eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true),
                            let fusedStep = stepWithPrevReplay(
                                qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                                convWeight: gdn.conv1d.weight, baseSSM: basePrev,
                                prevTape: chainTape, prevTapeGB: chainGB, prevKeep: prevKeep,
                                aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                                normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                keyHeads: hk, valueHeads: hv, vec: true)
                        else {
                            replayOK = false
                            break
                        }
                        if !bitEqual(refStep.outputs, fusedStep.outputs) {
                            replayOK = false
                            break
                        }
                        if probePacked, s <= 4,
                            preferPacked(
                                gdn, qkv: qkv2, z: z2, a: a2, b: b2, conv: conv2,
                                states: [basePrev, foldedBase, fusedStep.stateFinal], scale: scale,
                                reference: refStep, previous: prevStep, keep: prevKeep)
                        {
                            packed[s, default: []].insert(prevKeep)
                        }
                    }
                    if !replayOK { break }
                }
            } else {
                replayOK = false
            }
        }
        if fusedReplayEnabled && !replayOK { packed.removeAll() }
        let pairOK =
            ordinaryOK && probePacked && pairEnabled
            && Qwen4ExpCopyPrefix.adjacentLayers > 0 && pairSelfCheck(gdn)
        readiness.publish(
            ordinaryOK
                ? Selection(key: key, replay: replayOK, packed: packed, pair: pairOK) : nil)
        return (checked, failed)
    }
}

extension Qwen4ExpTextModel {
    /// The deferred GDN state's load-time self-check (one GDN layer's
    /// parameters cover every layer's shapes).
    func prepareGDNDeferredSelfCheck() {
        guard Qwen4ExpGDNDeferred.enabledByEnvironment,
            let layer = model.layers.first(where: { $0.linearAttn != nil }),
            let gdn = layer.linearAttn
        else {
            gdnReadiness.publish(nil)
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = Qwen4ExpGDNDeferred.selfCheck(
            gdn, vectorState: layer.vecGDNState, readiness: gdnReadiness)
        let decision = gdnReadiness.snapshot
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-gdn-deferred] load-time self-check: \(result.checked) probes, "
            + "\(result.checked - result.failed) ok, \(result.failed) mismatched "
            + "replay=\(decision?.replay == true), "
            + "packed=\(decision?.packed.values.reduce(0) { $0 + $1.count } ?? 0), "
            + "pair=\(decision?.pair == true), "
            + (Qwen4ExpSpacing.stepAsked ? "spaced=\(Qwen4ExpSpacing.stepServes), " : "")
            + "(any ordinary mismatch keeps the stacked path), active=\(decision != nil), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

extension Qwen35GatedDeltaNet {
    typealias PairedProjection = (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray)

    /// Each window's input projection, and both as the one array they share.
    func pairedInputs(_ first: MLXArray, _ second: MLXArray, precomputedSums: MLXArray? = nil)
        -> (PairedProjection, PairedProjection, both: PairedProjection)?
    {
        guard qwen4Tile, hasFusedInputProjection, convDim == 8192,
            valueDim == 4096, numVHeads == 32, headVDim == 128,
            first.shape == [1, 4, 2048], second.shape == first.shape,
            first.dtype == .bfloat16, second.dtype == first.dtype,
            let launch = Qwen4ExpVerifyTile8.window?.pairedInput
        else { return nil }
        // With the two-input launch this join only names the call. It is
        // never evaluated.
        let joined = concatenated([first, second], axis: 1)
        let ticket = Qwen4ExpVerifyTile8.PairTicket(
            joined, launch, split: Qwen4ExpVerifyTile8.window?.pairedInputSplit,
            parts: (first, second), precomputedSums: precomputedSums)
        let p = Qwen4ExpVerifyTile8.$pair.withValue(ticket) {
            projectInputs(joined, B: 1, S: 8)
        }
        guard ticket.used else { return nil }
        func slice(_ rows: Range<Int>) -> PairedProjection {
            (
                p.qkv[0..., rows, 0...], p.z[0..., rows, 0..., 0...],
                p.b[0..., rows, 0...], p.a[0..., rows, 0...]
            )
        }
        let left = slice(0 ..< 4)
        let right = slice(4 ..< 8)
        if Qwen4ExpCopyPrefix.checkEnabled {
            // Validate both *live* inputs, including the current target.
            for (x, got) in [(first, left), (second, right)] {
                let ref = projectInputs(x, B: 1, S: 4)
                let checks = zip([got.qkv, got.z, got.b, got.a], [ref.qkv, ref.z, ref.b, ref.a])
                    .map { all($0.0.view(dtype: .uint16) .== $0.1.view(dtype: .uint16)) }
                eval(checks)
                precondition(checks.allSatisfy { $0.item(Bool.self) }, "paired GDN input mismatch")
            }
        }
        return (left, right, both: p)
    }

    /// Both windows' recurrent steps in one launch, from the state the first
    /// window starts with; nil where that state still has a replay pending or
    /// the launch was not verified at load.
    func qwen4PairStep(
        _ projected: PairedProjection, modelLayerIndex: Int,
        recurrentState: CBv2RecurrentStateEvaluation
    ) -> Qwen4ExpGDNDeferred.PairStep? {
        guard Qwen4ExpGDNDeferred.pairVerified, Qwen4ExpGDNVecState.scope,
            qkNormalization == .qwen4L2,
            let state = recurrentState.inputState(modelLayerIndex: modelLayerIndex),
            state.pendingReplay == nil, let conv = state.conv, let ssm = state.ssm
        else { return nil }
        return Qwen4ExpGDNDeferred.pairStep(
            self, qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
            convState: conv, ssm: ssm)
    }

    /// The output projection `qwen4DeferredVerify` ends with.
    func qwen4VerifyOutput(_ normed: MLXArray) -> MLXArray {
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(outProj, normed, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(outProj, normed, tile: qwen4Tile ? true : nil)
    }

    /// The MTP verify window of one row with the deferred state stack: the
    /// stacked verify launch's values (`cbv2ForwardCaptured`'s fused branch),
    /// staged as a compact prefix replay. nil (nothing staged) where the mode
    /// is not active or the layer is not covered.
    func qwen4DeferredVerify(
        _ inputs: MLXArray, modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation],
        projected: PairedProjection? = nil,
        computed: Qwen4ExpGDNDeferred.Step? = nil,
        beforeOutput: Bool = false
    ) -> MLXArray? {
        let B = inputs.dim(0)
        let S = inputs.dim(1)
        guard B == 1, recurrentState.count == 1, Qwen4ExpGDNDeferred.active(positions: S),
            qkNormalization == .qwen4L2, Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled, Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear)
        else { return nil }
        let projectionInput = Qwen4ExpStageRepeat.chained("gdn.vin", inputs) {
            self.projectInputs($0, B: B, S: S).qkv
        }
        let whole = projected.map { ($0, nil) } ?? projectInputsWhole(projectionInput, B: B, S: S)
        let (qkv, z, b, a) = whole.0
        let state = recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
        let convState =
            state?.conv
            ?? MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: inputs.dtype)
        let ssmState =
            state?.ssm ?? MLXArray.zeros([1, numVHeads, headVDim, headKDim], dtype: .float32)
        let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
        let vec = Qwen4ExpGDNVecState.scope
        let options =
            vec
            ? Qwen4ExpGDNDeferred.options(
                hk: numKHeads, hv: numVHeads, channels: convDim, steps: S)
            : (replay: false, packed: Set<Int>())
        let useFusedReplay = options.replay
        let candidate = useFusedReplay ? state?.pendingReplay : nil
        // `computed` (`qwen4PairStep`) started from this very state.
        var fused = state?.pendingReplay == nil ? computed : nil
        if fused == nil, let pending = candidate {
            func replay(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.stepWithPrevReplay(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, baseSSM: pending.base,
                    prevTape: pending.tape, prevTapeGB: pending.tapeGB, prevKeep: pending.keep,
                    aLog: aLog, dtBias: dtBias, qScale: qScale,
                    normWeight: norm.weight, eps: norm.eps, keyHeads: numKHeads,
                    valueHeads: numVHeads, vec: vec, packed: packed, row: whole.1)
            }
            if options.packed.contains(pending.keep) { fused = replay(true) }
            if fused == nil { fused = replay(false) }
        }
        // A replay guard miss must use the committed lazy fold for both step and commit.
        let pending = fused == nil ? nil : candidate
        if fused == nil {
            func ordinary(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.step(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmState, aLog: aLog, dtBias: dtBias,
                    qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads, vec: vec, packed: packed,
                    row: whole.1)
            }
            if options.packed.contains(0) { fused = ordinary(true) }
            if fused == nil { fused = ordinary(false) }
        }
        guard let fused else { return nil }
        let convStack = fused.convStack.reshaped(S, convKernelSize - 1, convDim)
        let tape = fused.tape
        let tapeGB = fused.tapeGB
        let carried = pending != nil && tape.dim(1) > S
        let valueHeads = numVHeads
        let pairBase = fused.pairBase
        let deferSSM = fused.deferFinalSSM
        let kept = pairBase.map { [convStack, $0.tape8, $0.tapeGB8] } ?? [convStack, tape, tapeGB]
        let materialized = (deferSSM ? kept : [fused.stateFinal] + kept).reduce(0) {
            $0 + $1.nbytes
        }
        let strictRoots: [MLXArray] =
            if let pending {
                kept + [pending.base, pending.tape, pending.tapeGB, ssmState]
            } else if let pairBase {
                kept + [pairBase.base]
            } else {
                kept + [ssmState]
            }
        // A prepended prefix is already charged in the materialized tape.
        let prefixBytes =
            pending.map {
                !carried && $0.keep < Qwen4ExpGDNDeferred.maxFusedReplayKeep
                    ? ($0.keep + S) * (tape.nbytes + tapeGB.nbytes) / S : 0
            } ?? 0
        let strictBytes = strictRoots.reduce(prefixBytes) { $0 + $1.nbytes }
        let fullRetainedRoots = deferSSM ? strictRoots : [convStack]
        let fullRetainedBytes = deferSSM ? strictBytes : convStack.nbytes
        do {
            try recurrentState[0].stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: convStack[(S - 1) ..< S], finalSSM: fused.stateFinal,
                materializedByteCount: materialized, evaluationRoots: kept,
                strictReplayRetainedByteCount: strictBytes,
                strictReplayRetainedRoots: strictRoots,
                fullAcceptanceRetainedByteCount: fullRetainedBytes,
                fullAcceptanceRetainedRoots: fullRetainedRoots,
                deferFinalSSM: deferSSM,
                replay: { keep in
                    var nextReplay: CBv2RecurrentLayerState.PendingReplay?
                    let nextSSM: MLXArray
                    if let pairBase {
                        let totalKeep = 4 + keep
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: pairBase.base, tape: pairBase.tape8, tapeGB: pairBase.tapeGB8,
                            keep: totalKeep, valueHeads: valueHeads)
                        if useFusedReplay, totalKeep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: pairBase.base, tape: pairBase.tape8,
                                tapeGB: pairBase.tapeGB8, keep: totalKeep)
                        }
                    } else if useFusedReplay, let pending,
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
                                    [pending.tapeGB[0..., 0 ..< pending.keep], tapeGB], axis: 1))
                        let totalKeep = pending.keep + keep
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                            keep: totalKeep, valueHeads: valueHeads)
                        nextReplay = .init(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                            keep: totalKeep)
                    } else {
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep,
                            valueHeads: valueHeads)
                        if useFusedReplay, keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep)
                        }
                    }
                    return CBv2RecurrentLayerState(
                        conv: convStack[(keep - 1) ..< keep],
                        ssm: nextSSM, pendingReplay: nextReplay)
                })
        } catch {
            preconditionFailure(
                "Qwen4 deferred GDN replay stage failed at layer \(modelLayerIndex): \(error)")
        }
        // The caller projects this window together with the next one.
        if beforeOutput { return fused.normed.reshaped(B, S, -1) }
        // `out_proj`'s first weights, read beside the window step.
        let projectionOutInput = Qwen4ExpWeightWarm.before(
            fused.normed.reshaped(B, S, -1), .recurrentOut, weights: [outProj.weight],
            anchor: qkv)
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(
                outProj, projectionOutInput, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(outProj, projectionOutInput, tile: qwen4Tile ? true : nil)
    }
}
