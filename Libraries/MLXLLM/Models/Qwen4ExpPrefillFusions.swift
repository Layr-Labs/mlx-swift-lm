import Foundation
import MLX
import MLXLMCommon

private func qwen4Shot4Off(_ key: String) -> Bool {
    let raw = Qwen4ExpEnvironment.snapshot[key]?
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return ["0", "false", "off", "no"].contains(raw ?? "")
}

private func qwen4Shot4Log(_ message: String) {
    FileHandle.standardError.write(Data("[qwen4-shot4] \(message)\n".utf8))
}

/// Count of differing 16-bit words; -1 when shape or dtype differ.
private func qwen4Shot4Mismatches(_ got: MLXArray, _ want: MLXArray) -> Int {
    guard got.shape == want.shape, got.dtype == want.dtype, got.dtype.size == 2 else { return -1 }
    return notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
        .asType(.int32).sum().item(Int.self)
}

private func qwen4Shot4Noise(_ shape: [Int], seed: UInt64, scale: Float) -> MLXArray {
    (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale).asType(.bfloat16)
}

/// `weightedExpertUnsort` and `Qwen4ExpFusions.sharedExpertCombine` in one
/// launch for prompt windows: the routed rows' slot-order BF16 weighted sum
/// read through the inverse permutation, then `+ sigmoid(gate) * shared`.
/// Removes one launch and the `[T, 2048]` intermediate per MoE block.
/// Kill: `DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE=0`.
enum Qwen4ExpMoEPrefillCombine {
    static let flag = "DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE"
    static let enabledByEnvironment = !qwen4Shot4Off(flag)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedFlag = false
    nonisolated(unsafe) private static var useVec8 = false
    /// Strict parser: off unless race/1/true/on/yes/auto or force.
    static func parseMode(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return "force" }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return "race" }
        return "off"
    }
    /// `DARKBLOOM_QWEN4_MOE_COMBINE_VEC8=0|race|force` (default 0/off).
    static let vec8Mode = parseMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_COMBINE_VEC8"])
    /// Set by `preCheck` only.
    static var verified: Bool { lock.withLock { verifiedFlag } }

    /// `sortedOutputs [T*K, H]`, `inverseOrder [T*K]` uint32, `weights [T, K]`,
    /// `sharedGate` T values, `sharedY` T*H values, all BF16; nil where not covered.
    /// `partial`: `inverseOrder` holds one prompt window's part of an order over
    /// several (`Qwen4ExpSparseMoePrefill.applyPair`), so `sortedOutputs` has
    /// more rows than this window reads.
    static func apply(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, outputShape: [Int], partial: Bool = false
    ) -> MLXArray? {
        guard enabledByEnvironment, verified,
            covers(
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
                sharedGate: sharedGate, sharedY: sharedY, partial: partial)
        else { return nil }
        return launch(
            sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
            sharedGate: sharedGate, sharedY: sharedY
        ).reshaped(outputShape)
    }

    /// `weightedExpertUnsort`'s preconditions, plus the shared inputs.
    private static func covers(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, partial: Bool = false
    ) -> Bool {
        guard Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            sortedOutputs.ndim == 2, sortedOutputs.dtype == .bfloat16,
            sortedOutputs.dim(1) % 64 == 0,
            inverseOrder.ndim == 1, inverseOrder.dtype == .uint32,
            weights.ndim == 2, weights.dim(1) >= 1, weights.size >= 64,
            weights.dtype == .bfloat16,
            partial
                ? sortedOutputs.dim(0) > weights.size : sortedOutputs.dim(0) == weights.size,
            inverseOrder.size == weights.size,
            sharedGate.dtype == .bfloat16, sharedGate.size == weights.dim(0),
            sharedY.dtype == .bfloat16, sharedY.size == weights.dim(0) * sortedOutputs.dim(1)
        else { return false }
        return true
    }

    private static func launch(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, vec8: Bool? = nil
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        let topK = weights.dim(1)
        let v8 = (vec8 ?? lock.withLock { useVec8 }) && topK == 8
        let kObj = v8 ? kernelVec8 : kernel
        let y = kObj(
            [
                sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
                sharedY.reshaped([tokens, hidden]),
            ],
            template: [("T", sortedOutputs.dtype), ("K", topK)],
            grid: (v8 ? hidden / 8 : hidden, tokens, 1), threadGroup: (64, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
        if v8, vec8 == nil {
            Qwen4PrefillSelectorActivation.note(
                .moeCombineVec8, detail: "tokens=\(tokens) hidden=\(hidden) topK=\(topK)")
        }
        return y
    }

    /// Bit check against the two-launch path at T = 17, 128 and 512 (K = 8,
    /// H = 2048), three magnitudes. One mismatch keeps today's path.
    @discardableResult
    static func preCheck(hidden: Int = 2_048, topK: Int = 8) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
            Qwen4WeightedExpertUnsort.isEnabled()
        else { return (0, 0) }
        var checked = 0
        var failed = 0
        var vec8Failed = 0
        for (index, tokens) in [17, 128, 512].enumerated() {
            for (m, magnitude) in [Float(0.05), 1, 30].enumerated() {
                let seed = UInt64(12_000 + index * 10 + m)
                let assignments = tokens * topK
                let sorted = qwen4Shot4Noise([assignments, hidden], seed: seed, scale: magnitude)
                let inverse = argSort(
                    MLXRandom.normal([assignments], key: MLXRandom.key(seed + 1))
                ).asType(.uint32)
                let weights = MLX.softmax(
                    MLXRandom.normal([tokens, topK], key: MLXRandom.key(seed + 2)), axis: -1
                ).asType(.bfloat16)
                let gate = qwen4Shot4Noise([1, tokens, 1], seed: seed + 3, scale: 4)
                let shared = qwen4Shot4Noise([1, tokens, hidden], seed: seed + 4, scale: magnitude)
                guard
                    covers(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                        sharedGate: gate, sharedY: shared)
                else { return (checked, checked) }
                let got = launch(
                    sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                    sharedGate: gate, sharedY: shared, vec8: false
                ).reshaped([1, tokens, hidden])
                let want = Qwen4ExpFusions.sharedExpertCombine(
                    weightedExpertUnsort(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights
                    ).reshaped([1, tokens, hidden]), gate, shared)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                if topK == 8 && vec8Mode != "off" {
                    let gotV8 = launch(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                        sharedGate: gate, sharedY: shared, vec8: true
                    ).reshaped([1, tokens, hidden])
                    eval(got, gotV8, want)
                    if qwen4Shot4Mismatches(gotV8, want) != 0 { vec8Failed += 1 }
                } else {
                    eval(got, want)
                }
                checked += 1
                if qwen4Shot4Mismatches(got, want) != 0 { failed += 1 }
            }
        }
        var wonVec8 = false
        var v8Note = ""
        if checked > 0 && failed == 0 && topK == 8 && vec8Mode != "off" {
            if vec8Failed != 0 {
                v8Note = ", vec8=DIFFERENT(\(vec8Failed))"
            } else if Qwen4PrefillSelectorActivation.deterministicSelection(
                mode: vec8Mode, exact: checked > 0 && failed == 0, qualified: topK == 8
            ) {
                wonVec8 = true
                v8Note = ", vec8=forced"
            } else {
                let tokens = 512
                let n = tokens * topK
                var ps = [(so: MLXArray, inv: MLXArray, w: MLXArray, g: MLXArray, sh: MLXArray)]()
                ps.reserveCapacity(8)
                for li in 0 ..< 8 {
                    let s = UInt64(12_500 + li * 10)
                    let so = qwen4Shot4Noise([n, hidden], seed: s, scale: 1)
                    let inv = argSort(MLXRandom.normal([n], key: MLXRandom.key(s + 1)))
                        .asType(.uint32)
                    let w = MLX.softmax(
                        MLXRandom.normal([tokens, topK], key: MLXRandom.key(s + 2)), axis: -1
                    ).asType(.bfloat16)
                    let g = qwen4Shot4Noise([1, tokens, 1], seed: s + 3, scale: 4)
                    let sh = qwen4Shot4Noise([1, tokens, hidden], seed: s + 4, scale: 1)
                    ps.append((so, inv, w, g, sh))
                    let _ = try? checkedEval(so, inv, w, g, sh)
                }
                if let res = try? withError({ err -> Qwen4ExpColdRace in
                    let r = try Qwen4ExpHCPrefillNax.coldRace(
                        "prompt expert combine vec8", pairs: 12, warmup: 2, cutoff: 0.985
                    ) { alt in
                        var outs = [MLXArray]()
                        outs.reserveCapacity(ps.count)
                        for p in ps {
                            outs.append(
                                launch(
                                    sortedOutputs: p.so, inverseOrder: p.inv, weights: p.w,
                                    sharedGate: p.g, sharedY: p.sh, vec8: alt))
                        }
                        try err.check()
                        return outs
                    }
                    try err.check()
                    return r
                }) {
                    wonVec8 = res.won
                    v8Note = ", vec8=\(res.won ? "on" : "off")(8 cold, \(res.text))"
                }
            }
        }
        lock.withLock {
            verifiedFlag = checked > 0 && failed == 0
            useVec8 = wonVec8
        }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched"
                + (failed == 0 ? "" : " (keeps the two-launch path)") + v8Note)
        return (checked, failed)
    }

    // Lines 1-13: `weighted_expert_unsort` (SwitchLayers.swift). Tail:
    // `qwen4_a3b_combine_shared_bf16_exact` (Qwen4ExpMoEDecodeFusions.swift).
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            uint feature = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;

            T accumulator = (T)0;
            const uint assignment_base = token * (uint)K;
            for (uint slot = 0; slot < (uint)K; ++slot) {
                const uint assignment = assignment_base + slot;
                const uint sorted_row = (uint)inverse_order[assignment];
                const T weighted = (T)(
                    (float)sorted_outputs[sorted_row * threads_per_grid.x + feature]
                    * (float)weights[assignment]);
                accumulator = accumulator + weighted;
            }
            const T g = gate[token];
            const T s = Qwen4PrefillCombineSigmoid()(g);
            const T weighted_shared = s * shared[token * threads_per_grid.x + feature];
            output[token * threads_per_grid.x + feature] = accumulator + weighted_shared;
            """,
        header: combineSigmoidHeader,
        ensureRowContiguous: true)

    /// `uint4` 8x BF16/thread, 8x MLP gather issue, 0-ULP split FMA.
    private static let kernelVec8 = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_vec8",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            const uint vi = thread_position_in_grid.x, tok = thread_position_in_grid.y, H8 = threads_per_grid.x, ab = tok * (uint)K;
            const device uint4* so4 = (const device uint4*)sorted_outputs;
            uint sr[K]; float w[K]; uint4 raw[K];
            #pragma clang loop unroll(full)
            for (uint s = 0; s < (uint)K; ++s) { sr[s] = (uint)inverse_order[ab + s]; w[s] = (float)weights[ab + s]; }
            #pragma clang loop unroll(full)
            for (uint s = 0; s < (uint)K; ++s) raw[s] = so4[size_t(sr[s]) * H8 + vi];
            vec<T, 8> acc = vec<T, 8>((T)0);
            #pragma clang loop unroll(full)
            for (uint s = 0; s < (uint)K; ++s) {
              const vec<T, 8> v = as_type<vec<T, 8>>(raw[s]); const float ws = w[s];
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 8u; ++i) { const T wt = (T)((float)v[i] * ws); acc[i] = acc[i] + wt; }
            }
            const T g = Qwen4PrefillCombineSigmoid()(gate[tok]);
            const vec<T, 8> sh = as_type<vec<T, 8>>(((const device uint4*)shared)[size_t(tok) * H8 + vi]);
            vec<T, 8> out;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) { const T wg = g * sh[i]; out[i] = acc[i] + wg; }
            ((device uint4*)output)[size_t(tok) * H8 + vi] = as_type<uint4>(out);
            """,
        header: combineSigmoidHeader,
        ensureRowContiguous: true)

    private static let combineSigmoidHeader = """
        struct Qwen4PrefillCombineSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """
}
