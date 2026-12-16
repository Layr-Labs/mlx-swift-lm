import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// `Qwen4ExpQSASparseSplitVStage`: the GQA 8 prefill split kernel with
    /// values staged key-major in 32-dimension chunks, opt-in and off by
    /// default. The switch and source checks need no GPU; the parity and probe
    /// tests run the production dispatch site.
    @Suite(.serialized)
    struct Qwen4ExpQSASparseSplitVStageTests {
        typealias Support = Qwen4ExpKernelSupport
        typealias Base = Qwen4ExpSparseGQATests

        @Test func switchIsOffByDefaultAndAcceptsOnlyOnWords() {
            #expect(!Qwen4ExpQSASparseSplitVStage.isEnabled)
            for value in ["0", "false", "off", "no", "", " maybe "] {
                #expect(
                    !Qwen4ExpQSASparseSplitVStage.enabled(
                        environment: [Qwen4ExpQSASparseSplitVStage.envFlag: value]),
                    "\(value)")
            }
            for value in ["1", "true", "yes", "on", " TRUE "] {
                #expect(
                    Qwen4ExpQSASparseSplitVStage.enabled(
                        environment: [Qwen4ExpQSASparseSplitVStage.envFlag: value]),
                    "\(value)")
            }
            #expect(Qwen4ExpQSASparseSplit.isEnabled)
        }

        @Test func sourceStagesValuesAndLeavesParentSourceUnchanged() {
            let staged = Qwen4ExpQSASparseSplitVStage.source(keyMode: 0)
            let stagedDirect = Qwen4ExpQSASparseSplitVStage.source(keyMode: 1)
            let parent = Qwen4ExpQSASparseSplit.source(keyMode: 0)
            #expect(staged.contains("threadgroup T Vs[2 * BK * LDVS]"))
            #expect(staged.contains("const bool v_words"))
            #expect(stagedDirect.contains("threadgroup T Vs[2 * BK * LDVS]"))
            #expect(!parent.contains("Vmine"))
            #expect(!parent.contains("LDVS"))
            #expect(staged != stagedDirect)
            #expect(staged.contains("qsa_load_raw_kv_bits(v_base"))
            #expect(staged.contains("threadgroup T* Vmine = Vs + g * (BK * LDVS);"))
        }

        /// Off: `attend` returns nil before any kernel lookup and the parent
        /// split path keeps the bits. On: the new kernel serves the call, the
        /// parent split does not, and every bit matches the parent kernel.
        @Test func vStageKeepsParentBitsAndSwitchOffRestoresParent() throws {
            let cases: [(Int, Int, DType, Bool)] = [
                (64, 2101, .bfloat16, false), (300, 4103, .bfloat16, true),
                (40, 1200, .bfloat16, false), (64, 2101, .float16, true),
                (96, 17000, .bfloat16, true),
            ]
            for (width, keyTokens, dtype, randomSelection) in cases {
                var w = Base.window(
                    width: width, keyTokens: keyTokens, dtype: dtype,
                    seed: UInt64(9780 + width + keyTokens))
                if randomSelection {
                    var rng = UInt64(0x51_9A_7E) &+ UInt64(keyTokens) &+ 0x70
                    let selected = (0 ..< width).flatMap { column -> [Int32] in
                        let complete = (w.offset + column + 1) / 4
                        var picked = Set<Int32>()
                        while picked.count < Swift.min(512, complete) {
                            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                            picked.insert(Int32((rng >> 33) % UInt64(complete)))
                        }
                        let sorted = picked.sorted()
                        return sorted
                            + [Int32](repeating: sorted.last ?? 0, count: 512 - sorted.count)
                    }
                    let blocks = MLXArray(selected, [1, width, 512])
                    eval(blocks)
                    w = Base.Window(
                        queries16: w.queries16, queries24: w.queries24, keys: w.keys,
                        values: w.values, blocks: blocks, offset: w.offset)
                }
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 24, 256], dtype: dtype)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 24, 256], dtype: dtype)], axis: 2)
                eval(spareKeys, spareValues)
                let viewKeys = spareKeys[0..., 0..., 0 ..< keyTokens, 0...]
                let viewValues = spareValues[0..., 0..., 0 ..< keyTokens, 0...]
                for strided in [false, true] {
                    let label = "S=\(width) keys=\(keyTokens) \(dtype) strided=\(strided)"
                    let keys = strided ? viewKeys : w.keys
                    let values = strided ? viewValues : w.values
                    let parent = try Support.withEnvironment([
                        Qwen4ExpQSASparseSplitVStage.envFlag: "0"
                    ]) {
                        let before = Qwen4ExpQSASparseSplitInvocation.snapshot()
                        let newBefore = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                        let output = try Base.attend(
                            w.queries16, w, keys: keys, values: values, preserveKVStrides: strided)
                        let after = Qwen4ExpQSASparseSplitInvocation.snapshot()
                        let newAfter = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                        #expect(newAfter.staged == newBefore.staged, "\(label) off")
                        #expect(newAfter.direct == newBefore.direct, "\(label) off")
                        #expect(
                            after.staged + after.direct == before.staged + before.direct + 1,
                            "\(label) parent split expected")
                        return output
                    }
                    for mode in ["direct", nil] as [String?] {
                        let direct = mode == "direct"
                        var environment: [String: String?] = [
                            Qwen4ExpQSASparseSplitVStage.envFlag: "1"
                        ]
                        if let mode { environment[Qwen4ExpQSASparseSplit.keyModeEnvFlag] = mode }
                        let staged = try Support.withEnvironment(environment) {
                            let before = Qwen4ExpQSASparseSplitInvocation.snapshot()
                            let newBefore = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                            let output = try Base.attend(
                                w.queries16, w, keys: keys, values: values,
                                preserveKVStrides: strided)
                            let after = Qwen4ExpQSASparseSplitInvocation.snapshot()
                            let newAfter = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                            let tag = "\(label) \(mode ?? "staged")"
                            #expect(after.staged == before.staged, "\(tag) parent staged")
                            #expect(after.direct == before.direct, "\(tag) parent direct")
                            #expect(
                                newAfter.staged - newBefore.staged == (direct ? 0 : 1), "\(tag)")
                            #expect(
                                newAfter.direct - newBefore.direct == (direct ? 1 : 0), "\(tag)")
                            return output
                        }
                        #expect(
                            Support.bitPatterns(staged) == Support.bitPatterns(parent),
                            "\(label) \(mode ?? "staged")")
                    }
                }
            }
        }

        /// Parent kill switch `DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT=0` disables the
        /// staged variant too, so the key-major Steel kernel runs (the same bits).
        @Test func parentSplitKillSwitchBeatsVStage() throws {
            let w = Base.window(
                width: 64, keyTokens: 2101, dtype: .bfloat16, seed: 9731)
            let steel = try Support.withEnvironment([
                Qwen4ExpNativeSparseGQA.keyMajorEnvFlag: "0"
            ]) {
                try Base.attend(w.queries16, w)
            }
            #expect(
                Qwen4ExpQSASparseSplitVStage.enabled(environment: [
                    Qwen4ExpQSASparseSplitVStage.envFlag: "1"
                ]))
            let output = try Support.withEnvironment([
                Qwen4ExpQSASparseSplitVStage.envFlag: "1",
                Qwen4ExpQSASparseSplit.envFlag: "0",
                Qwen4ExpNativeSparseGQA.keyMajorEnvFlag: "1",
            ]) {
                let newBefore = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                let out = try Base.attend(w.queries16, w)
                let newAfter = Qwen4ExpQSASparseSplitVStageInvocation.snapshot()
                #expect(newAfter.staged == newBefore.staged)
                #expect(newAfter.direct == newBefore.direct)
                return out
            }
            #expect(Support.bitPatterns(output) == Support.bitPatterns(steel))
        }

        /// Kernel probe for an assigned hardware lane: set
        /// `DARKBLOOM_QWEN4_QSA_SPARSE_PROBE=1` and run this suite filtered.
        /// Not run by default.
        @Test func vStageParityAndTimingProbe() throws {
            guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_SPARSE_PROBE"] == "1"
            else { return }
            for (width, keyTokens) in [(64, 2101), (300, 4103), (256, 17000)] {
                let w = Base.window(
                    width: width, keyTokens: keyTokens, dtype: .bfloat16,
                    seed: UInt64(9880 + width))
                let parent = try Support.withEnvironment([
                    Qwen4ExpQSASparseSplitVStage.envFlag: "0"
                ]) {
                    try Base.attend(w.queries16, w)
                }
                let staged = try Support.withEnvironment([
                    Qwen4ExpQSASparseSplitVStage.envFlag: "1"
                ]) {
                    try Base.attend(w.queries16, w)
                }
                #expect(Support.bitPatterns(parent) == Support.bitPatterns(staged))
                func measure(_ env: [String: String?]) -> Double {
                    Support.withEnvironment(env) {
                        var samples: [Double] = []
                        for iteration in 0 ..< 12 {
                            let start = DispatchTime.now().uptimeNanoseconds
                            let output = try! Base.attend(w.queries16, w)
                            eval(output)
                            let elapsed =
                                Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                            if iteration >= 2 { samples.append(elapsed) }
                        }
                        samples.sort()
                        return samples[samples.count / 2]
                    }
                }
                let parentMs = measure([Qwen4ExpQSASparseSplitVStage.envFlag: "0"])
                let stagedMs = measure([Qwen4ExpQSASparseSplitVStage.envFlag: "1"])
                print(
                    "W2-70 probe S=\(width) keys=\(keyTokens) parent_ms=\(parentMs) "
                        + "vstage_ms=\(stagedMs) ratio=\(parentMs / max(stagedMs, 1e-9))")
            }
        }
    }
}
