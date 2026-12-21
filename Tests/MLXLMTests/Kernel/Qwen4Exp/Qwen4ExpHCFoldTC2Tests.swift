// Copyright © 2026 Eigen Labs.
//
// `DARKBLOOM_QWEN4_HC_DOWN_TC2`: the folded wide HC launch at 4 down rows a
// threadgroup with two tokens paired in each threadgroup. Every token's hidden,
// normed, combined (and act) must equal the parent 4-row fold launch bit for
// bit for windows of 2...6 tokens, with and without a pending injection and the
// act writer. Off by default; the gate accepts only its on words on
// `qwen4_moe`; the override off arm is the parent path with no pair launches.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests.Qwen4ExpHCFusedTests {
    /// The switch is opt-in: an on word on `qwen4_moe` only; off for unset,
    /// other words and other models. The mixer carries it into its plans.
    @Test func tc2SwitchIsOptIn() throws {
        let key = Qwen4ExpHCFoldTC2.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_HC_DOWN_TC2")
        #expect(Qwen4ExpHCFoldTC2.downRows == 4 && Qwen4ExpHCFoldTC2.tokenPair == 2)
        #expect(Qwen4ExpHCFoldTC2.injectRowsPerGroup == 1 && Qwen4ExpHCFoldTC2.maxTokens == 6)
        #expect(Qwen4ExpHCFoldTC2.stagedBytes == 32_256)
        #expect(!Qwen4ExpHCFoldTC2.applies(modelType: "qwen4_moe", environment: [:]))
        for off in ["0", "false", "no", "off", "auto", "2", "onx"] {
            #expect(!Qwen4ExpHCFoldTC2.applies(modelType: "qwen4_moe", environment: [key: off]))
        }
        for on in ["1", "true", "yes", "on", " ON "] {
            #expect(Qwen4ExpHCFoldTC2.applies(modelType: "qwen4_moe", environment: [key: on]))
            #expect(Qwen4ExpHCFoldTC2.applies(modelType: "qwen4_moe_text", environment: [key: on]))
            #expect(!Qwen4ExpHCFoldTC2.applies(modelType: "qwen4_exp", environment: [key: on]))
            #expect(!Qwen4ExpHCFoldTC2.applies(modelType: "qwen3_moe", environment: [key: on]))
            #expect(!Qwen4ExpHCFoldTC2.applies(modelType: nil, environment: [key: on]))
        }
        // The A3B bank at split 16 fills the staged budget exactly; other
        // shapes, splits and bits do not.
        #expect(
            Qwen4ExpHCFoldTC2.fits(
                hidden: 2048, width: 8192, bankRows: 256, split: 16, staged: 240))
        for (hidden, width, rows, split, staged) in [
            (2048, 8192, 256, 32, 240), (2560, 10240, 256, 16, 240),
            (2048, 8192, 128, 16, 240), (2048, 8192, 256, 16, 239),
        ] {
            #expect(
                !Qwen4ExpHCFoldTC2.fits(
                    hidden: hidden, width: width, bankRows: rows, split: split, staged: staged),
                "hidden=\(hidden) width=\(width) rows=\(rows) split=\(split) staged=\(staged)")
        }
        let c = Self.cases[0]
        let on = Qwen4ExpHCFoldTC2.$enabledOverride.withValue(true) {
            Self.mixer(c, seed: 9_800, modelType: "qwen4_moe")
        }
        let off = Qwen4ExpHCFoldTC2.$enabledOverride.withValue(false) {
            Self.mixer(c, seed: 9_800, modelType: "qwen4_moe")
        }
        #expect(on.hcFoldTC2 && !off.hcFoldTC2)
        let hyper = Support.input([1, 5, 4 * c.hidden], seed: 9_801)
        let onPlan = try #require(on.fusedPlan(hyper))
        let offPlan = try #require(off.fusedPlan(hyper))
        #expect(onPlan.foldTC2 && !offPlan.foldTC2)
    }

    /// An opted-in A3B mixer: never prepared, every window keeps the parent
    /// route; its load-time self-check gives its kinds a verdict, then windows
    /// of 2...6 tokens take the token-pair launch (one a call) and windows of
    /// 7/8 keep the parent route, all with the bits of a mixer without the
    /// switch (hidden, mixed, injection), with and without a pending injection.
    /// A failed check keeps the parent route.
    @Test func tc2MixerSelfCheckAndBits() throws {
        let c = Self.cases[0]
        func build(_ tc2: Bool) -> Qwen4ExpGatedResidual {
            Qwen4ExpHCFold.$enabledOverride.withValue(true) {
                Qwen4ExpHCFoldRPT8.$enabledOverride.withValue(false) {
                    Qwen4ExpHCFoldTC2.$enabledOverride.withValue(tc2) {
                        Self.mixer(c, seed: 9_810, modelType: "qwen4_moe")
                    }
                }
            }
        }
        let paired = build(true)
        let today = build(false)
        #expect(paired.hcFold && paired.hcFoldTC2 && today.hcFold && !today.hcFoldTC2)
        let pairedInject = try #require(paired.blockInjectWeight)
        let todayInject = try #require(today.blockInjectWeight)
        Qwen4ExpHCFoldTC2.resetVerdictsForTesting()
        defer { Qwen4ExpHCFoldTC2.resetVerdictsForTesting() }
        let bits = Support.bitPatterns
        func check(_ tokens: Int, _ label: String) throws -> Int {
            let folded = tokens > Qwen4ExpHCFused.maxTokens
            let hyper = Support.input([1, tokens, 4 * c.hidden], seed: UInt64(9_811 + tokens))
            let branch = Support.input([1, tokens, c.hidden], seed: UInt64(9_812 + tokens))
            let injection = (sigmoid(Support.input([1, tokens, 4], seed: 9_813)) * 2)
                .asType(.bfloat16)
            let a = try #require(
                paired.fusedPlan(hyper, foldedRows: folded), Comment(rawValue: label))
            let b = try #require(
                today.fusedPlan(hyper, foldedRows: folded), Comment(rawValue: label))
            #expect(a.foldTC2 && !b.foldTC2, Comment(rawValue: label))
            var took = 0
            for pending in [true, false] {
                let before = Qwen4ExpHCFoldTC2Invocation.snapshot()
                let x = try #require(
                    Qwen4ExpHCFused.apply(
                        a, hyper: hyper, pending: pending ? (branch, injection) : nil,
                        norm: paired.hcNorm, down: paired.inputMixWeightDown,
                        injection: pairedInject), Comment(rawValue: label))
                let y = try #require(
                    Qwen4ExpHCFused.apply(
                        b, hyper: hyper, pending: pending ? (branch, injection) : nil,
                        norm: today.hcNorm, down: today.inputMixWeightDown,
                        injection: todayInject), Comment(rawValue: label))
                took += Qwen4ExpHCFoldTC2Invocation.snapshot() - before
                eval(x.0, x.1, x.2, y.0, y.1, y.2)
                #expect(bits(x.0) == bits(y.0), "\(label) pending=\(pending) hidden")
                #expect(bits(x.1) == bits(y.1), "\(label) pending=\(pending) mixed")
                #expect(bits(x.2) == bits(y.2), "\(label) pending=\(pending) injection")
            }
            return took
        }
        for tokens in [2, 3, 5, 6] {
            let took = try check(tokens, "unchecked T=\(tokens)")
            #expect(took == 0, "T=\(tokens): no verdict keeps the parent route (took \(took))")
        }
        let probes = paired.hcActOnce ? 20 : 10
        let pre = paired.preCheckFoldTC2()
        #expect(pre.checked == probes && pre.failed == 0, "\(pre)")
        let none = today.preCheckFoldTC2()
        #expect(none.checked == 0, "\(none)")
        for tokens in [2, 3, 4, 5, 6, 7, 8] {
            let took = try check(tokens, "T=\(tokens)")
            let expected = tokens <= Qwen4ExpHCFoldTC2.maxTokens ? 2 : 0
            #expect(took == expected, "T=\(tokens): pair launches \(took), expected \(expected)")
        }
        // A failed self-check keeps the parent route, same bits.
        Qwen4ExpHCFoldTC2.resetVerdictsForTesting()
        let failed = Qwen4ExpHCFoldTC2.$failSelfCheckForTesting.withValue(true) {
            paired.preCheckFoldTC2()
        }
        #expect(failed.checked == probes && failed.failed == probes, "\(failed)")
        let fallback = try check(6, "failed T=6")
        #expect(fallback == 0, "a failed kind keeps the parent route (took \(fallback))")
        Memory.clearCache()
    }

    /// The pair launch against the parent 4-row fold at T = float32 (no BF16
    /// rounding to hide a one-ulp difference): hidden, normed, combined and
    /// act bit for bit at T = 2, 3, 4, 5, 6 with and without a pending
    /// injection and the act writer, on the A3B banks at split 16.
    @Test func tc2KeepsTheFoldBitsAtFloat32() throws {
        let c = Self.cases[0]
        let mixer = Qwen4ExpHCFold.$enabledOverride.withValue(true) {
            Qwen4ExpHCFoldRPT8.$enabledOverride.withValue(false) {
                Self.mixer(c, seed: 9_820, modelType: "qwen4_moe")
            }
        }
        let injectBank = try #require(mixer.blockInjectWeight)
        let bank = try #require(
            Qwen4ExpHCHybrid.compatible(down: mixer.inputMixWeightDown, injection: injectBank))
        let width = 4 * c.hidden
        let f32 = { (a: MLXArray) in a.asType(.float32) }
        let eps = MLXArray([mixer.hcNorm.eps])
        let inverse = MLXArray([Float(1.0 / Double(c.hidden))])
        let bits = Support.bitPatterns
        let staged = 240
        #expect(
            Qwen4ExpHCFoldTC2.fits(
                hidden: c.hidden, width: width, bankRows: bank.rows, split: 16, staged: staged))
        for tokens in [2, 3, 4, 5, 6] {
            let seed = UInt64(9_830 + tokens * 7)
            let hyper = (Support.input([1, tokens, width], seed: seed) * 3).asType(.float32)
            let branch = (Support.input([1, tokens, c.hidden], seed: seed + 1) * 2)
                .asType(.float32)
            let inject = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                .asType(.float32)
            eval(hyper, branch, inject)
            let inputs = [
                hyper, branch, inject, mixer.hcNorm.weight, eps, inverse, bank.down.weight,
                f32(bank.down.scales), f32(bank.down.biases!), bank.injection.weight,
                f32(bank.injection.scales), f32(bank.injection.biases!),
                MLXArray(Int32(tokens)),
            ]
            let lanes = 32 * 16
            let threadGroup: (Int, Int, Int) = (lanes, 1, 1)
            for residual in [false, true] {
                for act in [false, true] {
                    let label = "\(c) T=\(tokens) residual=\(residual) act=\(act)"
                    let kernel = Qwen4ExpHCFused.normHybridFoldTC2Kernel(
                        rows: bank.rows, act: act)
                    let shapes: [[Int]] =
                        [
                            residual ? [1, tokens, width] : [1], [1, tokens, width],
                            [1, tokens, bank.rows + 4],
                        ] + (act ? [[1, tokens, bank.rows]] : [])
                    let dtypes = [MLX.DType](repeating: .float32, count: act ? 4 : 3)
                    let launch = kernel(
                        inputs,
                        template: [
                            ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                            ("H", c.hidden), ("RESIDUAL", residual),
                            ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                            ("K", width), ("STAGED", staged), ("SPLIT", 16), ("IRPT", 1),
                            ("RPT", 4),
                        ],
                        grid: (lanes, bank.rows / 4 + 4, (tokens + 1) / 2),
                        threadGroup: threadGroup, outputShapes: shapes, outputDTypes: dtypes)
                    let parent = try #require(
                        Qwen4ExpHCFused.normHybridFoldKernel(
                            rows: bank.rows, tokenMinor: false, act: act),
                        Comment(rawValue: label))
                    let parentInputs = Array(inputs.dropLast())
                    let ref = parent(
                        parentInputs,
                        template: [
                            ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                            ("H", c.hidden), ("RESIDUAL", residual),
                            ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                            ("K", width), ("STAGED", staged), ("WARM", false), ("SPLIT", 16),
                            ("IRPT", 4), ("RPT", 4), ("PFW", false),
                        ],
                        grid: (lanes, bank.rows / 4 + 1, tokens), threadGroup: threadGroup,
                        outputShapes: shapes, outputDTypes: dtypes)
                    eval(launch + ref)
                    #expect(bits(launch[1]) == bits(ref[1]), "\(label) normed")
                    #expect(bits(launch[2]) == bits(ref[2]), "\(label) combined")
                    if residual {
                        #expect(bits(launch[0]) == bits(ref[0]), "\(label) hidden")
                    }
                    if act {
                        #expect(bits(launch[3]) == bits(ref[3]), "\(label) act")
                    }
                }
            }
        }
        Memory.clearCache()
    }
}
