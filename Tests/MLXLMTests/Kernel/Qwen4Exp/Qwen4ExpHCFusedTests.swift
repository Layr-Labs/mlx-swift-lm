import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the three-launch hyper-connection mixer in
    /// `Qwen4ExpHCFused.swift`. Its outputs must be the bits of the mixer's
    /// compiled trace (the reference, with `DARKBLOOM_QWEN4_HC_FUSED=0`) and of
    /// the uncompiled canonical graph, at Flash-Next and A3B geometry, for
    /// the decode width and every verify width it serves (T ≤ 7), with and
    /// without a pending injection.
    @Suite(.serialized)
    struct Qwen4ExpHCFusedTests {
        typealias Support = Qwen4ExpKernelSupport

        struct Case: CustomStringConvertible, Sendable {
            let hidden: Int
            let lowRank: Int
            let downBits: Int
            let injectBits: Int
            let upBits: Int

            var description: String {
                "hidden=\(hidden) rows=\(lowRank) bits=\(downBits)/\(injectBits)/\(upBits)"
            }
        }

        static let cases: [Case] = [
            Case(hidden: 2048, lowRank: 256, downBits: 8, injectBits: 8, upBits: 8),
            Case(hidden: 2048, lowRank: 256, downBits: 4, injectBits: 5, upBits: 4),
            Case(hidden: 2560, lowRank: 320, downBits: 8, injectBits: 8, upBits: 8),
            Case(hidden: 2560, lowRank: 320, downBits: 4, injectBits: 5, upBits: 4),
        ]

        static func mixer(
            _ c: Case, seed: UInt64, useCombine: Bool = true, modelType: String? = nil
        ) -> Qwen4ExpGatedResidual {
            var config = Qwen4ExpTextConfiguration()
            if let modelType { config.modelType = modelType }
            config.hiddenSize = c.hidden
            config.hcCount = 4
            config.hcLowrank = c.lowRank
            let mixer = Qwen4ExpGatedResidual(config, useCombine: useCombine)
            let width = 4 * c.hidden
            func bank(_ rows: Int, _ inputs: Int, _ bits: Int, _ seed: UInt64) -> QuantizedLinear {
                let packed = Support.packed([rows, inputs], bits: bits, groupSize: 64, seed: seed)
                return QuantizedLinear(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    groupSize: 64, bits: bits)
            }
            var modules: [(String, Module)] = [
                ("input_mix_weight_down", bank(c.lowRank, width, c.downBits, seed)),
                ("input_mix_weight_up", bank(width, c.lowRank, c.upBits, seed + 1)),
            ]
            if useCombine {
                modules.append(("block_inject_weight", bank(4, width, c.injectBits, seed + 2)))
            }
            mixer.update(modules: ModuleChildren.unflattened(modules))
            let norm = (MLXRandom.normal([width], key: MLXRandom.key(seed + 3)) * 0.1)
                .asType(.bfloat16)
            mixer.update(parameters: ModuleParameters.unflattened([("hc_norm.weight", norm)]))
            eval(mixer)
            return mixer
        }

        @Test func foldedB3RequiresOriginalRowsAndExplicitWidth() {
            typealias F = Qwen4ExpHCFused
            let valid = [
                "MLXFAST_QWEN4_HC_PAIRS": "1", "DARKBLOOM_PREFIX_CACHE": "0",
                "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
                "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
                "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH": "3",
            ]
            let allowed = F.requestedFoldedWidth
            #expect(allowed(valid, "Apple M5 Ultra", "applegpu_g17d") == nil)
            for width in [3, 6] {
                var env = valid
                env[F.foldedWidthKey] = String(width)
                #expect(allowed(env, "Apple M5 Ultra", "applegpu_g17d") == width)
                #expect(allowed(env, "Apple M5 Max", "applegpu_g17s") == nil)
                #expect(allowed(env, "Apple M5 Ultra", "unknown") == nil)
                for b in 1 ... 8 {
                    for t in 1 ... 8 {
                        let ok = F.foldedShape(batch: b, columns: t, width: width)
                        #expect(ok == (b == 3 && t * b == width))
                    }
                }
                for k in [
                    "DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS", "DARKBLOOM_QWEN4_MTP_HEAD6",
                    "DARKBLOOM_QWEN4_MTP_ACCEPT3", "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED",
                ] {
                    var other = env
                    other[k] = "0"
                    #expect(allowed(other, "Apple M5 Ultra", "applegpu_g17d") == nil)
                }
                if width == 6 {
                    var other = env
                    other["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] = "2"
                    #expect(allowed(other, "Apple M5 Ultra", "applegpu_g17d") == nil)
                }
                for s in ["03", " 3", "6 ", "1", "0", "true", "8"] {
                    env[F.foldedWidthKey] = s
                    #expect(allowed(env, "Apple M5 Ultra", "applegpu_g17d") == nil)
                }
            }
        }

        #if DEBUG
        @Test(
            .enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_FOLD3_DEVICE_TEST"] == "1"))
        func foldedB3BothResidualFormsMatch() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
            try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
            Qwen4ExpHCFused.resetActVerdictsForTesting()
            defer { Qwen4ExpHCFused.resetActVerdictsForTesting() }
            let mixers = (0 ..< 3).map {
                Self.mixer(Self.cases[0], seed: UInt64(87_100 + $0 * 8), modelType: "qwen4_moe")
            }
            for m in mixers {
                let checks = m.preCheckActOnce()
                try #require(checks.checked > 0 && checks.failed == 0)
            }
            for width in [3, 6] {
                let matched = try Qwen4ExpHCFused.compareFoldedForTesting(mixers, width: width)
                #expect(matched)
            }
            let invalid = try Qwen4ExpHCFused.compareFoldedForTesting(mixers, width: 4)
            #expect(!invalid)
            #expect(mixers.allSatisfy { $0.foldedUpmix == nil })
        }
        #endif

        @Test(arguments: cases)
        func fusedMixerMatchesTheCompiledTrace(_ c: Case) throws {
            let mixer = Self.mixer(c, seed: UInt64(9400 + c.hidden + c.downBits + c.upBits))
            for tokens in 1 ... Qwen4ExpHCFused.maxTokens {
                let seed = UInt64(9500 + c.hidden + tokens)
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: seed)
                let branch = Support.input([1, tokens, c.hidden], seed: seed + 1)
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                let label = "\(c) T=\(tokens)"
                try #require(mixer.fusedPlan(hyper) != nil, "\(label)")

                let before = Qwen4ExpHCFusedInvocation.snapshot()
                let fused = mixer.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                let fusedPlain = mixer(hyper)
                eval(fused.0, fused.1, fused.2, fusedPlain.0, fusedPlain.2)
                #expect(Qwen4ExpHCFusedInvocation.snapshot() == before + 2, "\(label)")

                let reference = Support.withEnvironment([Qwen4ExpHCFused.envFlag: "0"]) {
                    let folded = mixer.injectThenProject(
                        branch: branch, hyper: hyper, injection: injection)
                    let plain = mixer(hyper)
                    eval(folded.0, folded.1, folded.2, plain.0, plain.2)
                    return (folded, plain)
                }
                let canonical = mixer.projectCanonical(
                    Qwen4ExpGatedResidual.hyperInjectionGraph(
                        branch: branch, hyper: hyper, injection: injection))
                eval(canonical.mixed, canonical.injection)

                let bits = Support.bitPatterns
                #expect(bits(fused.0) == bits(reference.0.0), "\(label) hidden")
                #expect(bits(fused.1) == bits(reference.0.1), "\(label) mixed")
                #expect(bits(fused.2) == bits(reference.0.2), "\(label) injection")
                #expect(bits(fused.1) == bits(canonical.mixed), "\(label) canonical mixed")
                #expect(
                    bits(fused.2) == bits(canonical.injection), "\(label) canonical injection")
                #expect(bits(fusedPlain.0) == bits(reference.1.0), "\(label) plain mixed")
                #expect(bits(fusedPlain.2) == bits(reference.1.2), "\(label) plain injection")
            }
            Memory.clearCache()
        }

        /// The two-launch mixer (norm folded into the hybrid projection)
        /// against the three-launch mixer: hidden, mixed and injection bit
        /// for bit, with and without a pending injection, every verify width
        /// with the token-grouped kernels on and off, and a folded window of
        /// multirow decode rows.
        @Test(arguments: cases)
        func twoLaunchMixerMatchesThreeLaunches(_ c: Case) throws {
            let mixer = Self.mixer(c, seed: UInt64(9700 + c.hidden + c.downBits + c.upBits))
            let bits = Support.bitPatterns
            for (tokens, foldedRows) in (1 ... Qwen4ExpHCFused.maxTokens).map({ ($0, false) })
                + [(12, true)]
            {
                let seed = UInt64(9800 + c.hidden + tokens)
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: seed)
                let branch = Support.input([1, tokens, c.hidden], seed: seed + 1)
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                let plan = try #require(mixer.fusedPlan(hyper, foldedRows: foldedRows))
                let inject = try #require(mixer.blockInjectWeight)
                for grouped in [false, true] {
                    for pending in [false, true] {
                        let label = "\(c) T=\(tokens) grouped=\(grouped) pending=\(pending)"
                        func run(_ two: Bool) throws -> (MLXArray, MLXArray, MLXArray) {
                            try #require(
                                Qwen4ExpHCFused.$twoLaunchOverride.withValue(two) {
                                    Qwen4ExpHCFused.apply(
                                        plan, hyper: hyper,
                                        pending: pending ? (branch, injection) : nil,
                                        norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                                        injection: inject, tokenGrouped: grouped)
                                }, "\(label)")
                        }
                        let two = try run(true)
                        let four = try Qwen4ExpHCFused.$wideSplitOverride.withValue(false) {
                            try run(true)
                        }
                        // The wide launch at 32 SIMD groups (A3B's default).
                        let wide32 = try Qwen4ExpHCFused.$hcSplitOverride.withValue(32) {
                            try run(true)
                        }
                        let three = try run(false)
                        eval(two.0, two.1, two.2, four.0, four.1, four.2, three.0, three.1, three.2)
                        eval(wide32.0, wide32.1, wide32.2)
                        #expect(bits(two.0) == bits(three.0), "\(label) hidden")
                        #expect(bits(two.1) == bits(three.1), "\(label) mixed")
                        #expect(bits(two.2) == bits(three.2), "\(label) injection")
                        #expect(bits(four.1) == bits(three.1), "\(label) four-way mixed")
                        #expect(bits(four.2) == bits(three.2), "\(label) four-way injection")
                        #expect(bits(wide32.0) == bits(three.0), "\(label) split-32 hidden")
                        #expect(bits(wide32.1) == bits(three.1), "\(label) split-32 mixed")
                        #expect(bits(wide32.2) == bits(three.2), "\(label) split-32 injection")
                    }
                }
            }
            Memory.clearCache()
        }

        /// Act once: launch A writing the up-mix input once and the up-mix
        /// reading it, against the recomputing launches: hidden, mixed and
        /// injection bit for bit, with and without a pending injection, every
        /// verify width (the grouped up-mix on and off) and folded multirow
        /// rows at and past the grouped limit (8, 9, 12: tokens on grid z past
        /// it). The act path runs wherever the wide launch A does.
        @Test(arguments: cases)
        func actOnceKeepsTheMixersBits(_ c: Case) throws {
            #expect(Qwen4ExpHCFused.actKernelsAvailable)
            let mixer = Self.mixer(c, seed: UInt64(9900 + c.hidden + c.downBits + c.upBits))
            let bits = Support.bitPatterns
            let inject = try #require(mixer.blockInjectWeight)
            for (tokens, foldedRows) in (2 ... Qwen4ExpHCFused.maxTokens).map({ ($0, false) })
                + [(8, true), (9, true), (12, true)]
            {
                let seed = UInt64(9950 + c.hidden + tokens)
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: seed)
                let branch = Support.input([1, tokens, c.hidden], seed: seed + 1)
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                let plan = try #require(mixer.fusedPlan(hyper, foldedRows: foldedRows))
                let wide =
                    Qwen4ExpHCFused.wideStagedBlocks(
                        hidden: c.hidden, width: 4 * c.hidden, downBits: c.downBits,
                        injectBits: c.injectBits,
                        split: Qwen4ExpHCFused.hcSplit(for: plan, tokens: tokens)) != nil
                for grouped in [false, true] {
                    for pending in [false, true] {
                        let label =
                            "\(c) T=\(tokens) folded=\(foldedRows) grouped=\(grouped) pending=\(pending)"
                        func run(_ once: Bool) throws -> (MLXArray, MLXArray, MLXArray) {
                            try #require(
                                Qwen4ExpHCFused.$actOnceOverride.withValue(once) {
                                    Qwen4ExpHCFused.apply(
                                        plan, hyper: hyper,
                                        pending: pending ? (branch, injection) : nil,
                                        norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                                        injection: inject, tokenGrouped: grouped)
                                }, "\(label)")
                        }
                        let before = Qwen4ExpHCFusedInvocation.actSnapshot()
                        let once = try run(true)
                        let took = Qwen4ExpHCFusedInvocation.actSnapshot() - before
                        let recomputed = try run(false)
                        eval(once.0, once.1, once.2, recomputed.0, recomputed.1, recomputed.2)
                        #expect(took == (wide ? 1 : 0), "\(label): act path")
                        #expect(bits(once.0) == bits(recomputed.0), "\(label) hidden")
                        #expect(bits(once.1) == bits(recomputed.1), "\(label) mixed")
                        #expect(bits(once.2) == bits(recomputed.2), "\(label) injection")
                    }
                }
            }
            Memory.clearCache()
        }

        /// Act once's reach: `qwen4_moe` only, on unless switched off, never
        /// for one-row calls; the load-time self-check gives the grouped and
        /// tokens-on-z grids a verdict (3 probes) for its mixer's shapes only
        /// (a mixer of other banks keeps recomputing until checked itself),
        /// and a failed check keeps the recomputing launches with the same
        /// bits.
        @Test
        func actOnceReachAndSelfCheck() throws {
            let key = Qwen4ExpHCFused.actOnceEnvironmentKey
            #expect(key == "DARKBLOOM_QWEN4_HC_ACT_ONCE")
            #expect(Qwen4ExpHCFused.actOnceEnabled(environment: [:]))
            for off in ["0", "false", "no", "off"] {
                #expect(!Qwen4ExpHCFused.actOnceEnabled(environment: [key: off]))
            }
            #expect(Qwen4ExpHCFused.actOnceApplies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpHCFused.actOnceApplies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpHCFused.actOnceApplies(modelType: "qwen4_exp", enabled: true))
            let c = Self.cases[0]
            let other = Self.mixer(c, seed: 9_970)
            #expect(!other.hcActOnce)
            let mixer = Self.mixer(c, seed: 9_971, modelType: "qwen4_moe")
            #expect(mixer.hcActOnce == Qwen4ExpHCFused.actOnceEnabledInProcess)
            guard mixer.hcActOnce else { return }
            let inject = try #require(mixer.blockInjectWeight)
            Qwen4ExpHCFused.resetActVerdictsForTesting()
            defer { Qwen4ExpHCFused.resetActVerdictsForTesting() }
            let pre = mixer.preCheckActOnce()
            #expect(pre.checked == 3 && pre.failed == 0, "\(pre)")
            #expect(Qwen4ExpHCFused.actVerdict(.grouped) == true)
            #expect(Qwen4ExpHCFused.actVerdict(.tokensOnZ) == true)
            func call(_ tokens: Int, on m: Qwen4ExpGatedResidual? = nil) throws
                -> (took: Int, out: (MLXArray, MLXArray, MLXArray))
            {
                let m = m ?? mixer
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: UInt64(9_980 + tokens))
                let branch = Support.input([1, tokens, c.hidden], seed: UInt64(9_990 + tokens))
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: 9_999)) * 2)
                    .asType(.bfloat16)
                let plan = try #require(m.fusedPlan(hyper))
                #expect(plan.actOnce)
                let mInject = try #require(m.blockInjectWeight)
                let before = Qwen4ExpHCFusedInvocation.actSnapshot()
                let out = try #require(
                    Qwen4ExpHCFused.apply(
                        plan, hyper: hyper, pending: (branch, injection), norm: m.hcNorm,
                        down: m.inputMixWeightDown, injection: mInject))
                eval(out.0, out.1, out.2)
                return (Qwen4ExpHCFusedInvocation.actSnapshot() - before, out)
            }
            let single = try call(1)
            #expect(single.took == 0, "one-row calls keep today's launches")
            let three = try call(3)
            #expect(three.took == 1, "three rows read launch A's activations")
            // Shape B (other bank bits, same hidden and rows): A's verdict does
            // not enable it; its own load-time check does.
            let shapeB = Self.mixer(Self.cases[1], seed: 9_972, modelType: "qwen4_moe")
            #expect(Self.cases[1].downBits != c.downBits)
            let unchecked = try call(3, on: shapeB)
            #expect(unchecked.took == 0, "shape B without its own verdict recomputes")
            let preB = shapeB.preCheckActOnce()
            #expect(preB.checked == 3 && preB.failed == 0, "\(preB)")
            let checkedB = try call(3, on: shapeB)
            #expect(checkedB.took == 1, "shape B after its own check reads the activations")
            let bits = Support.bitPatterns
            #expect(bits(checkedB.out.1) == bits(unchecked.out.1), "shape B mixed")
            #expect(bits(checkedB.out.2) == bits(unchecked.out.2), "shape B injection")
            // A failed self-check keeps the recomputing launches, same bits.
            Qwen4ExpHCFused.resetActVerdictsForTesting()
            let failed = Qwen4ExpHCFused.$failActSelfCheckForTesting.withValue(true) {
                mixer.preCheckActOnce()
            }
            #expect(failed.checked == 3 && failed.failed == 3, "\(failed)")
            let fallback = try call(3)
            #expect(fallback.took == 0, "a failed grid recomputes")
            #expect(bits(fallback.out.1) == bits(three.out.1))
            #expect(bits(fallback.out.2) == bits(three.out.2))
            // Sources without the expected reads give no act kernels.
            #expect(qwen4HCUpmixActDerived("xb[i] = hcu_input(mix, col + i);") == nil)
            #expect(qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: false) != nil)
            #expect(qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: true) != nil)
            Memory.clearCache()
        }

        /// The 32-way wide launch is the A3B default for one-token calls only;
        /// several tokens (folded multirow rows, verify windows) keep 16.
        @Test
        func wideSplitDefaultsToThirtyTwoForOneTokenOnly() {
            #expect(Qwen4ExpHCFused.defaultSplit(modelSplit: 32, tokens: 1) == 32)
            #expect(Qwen4ExpHCFused.defaultSplit(modelSplit: 32, tokens: 2) == 16)
            #expect(Qwen4ExpHCFused.defaultSplit(modelSplit: 32, tokens: 8) == 16)
            #expect(Qwen4ExpHCFused.defaultSplit(modelSplit: 16, tokens: 1) == 16)
        }

        /// The folded wide launch (`Qwen4ExpHCFold`, `DARKBLOOM_QWEN4_HC_FOLD`)
        /// against today's wide launch, at T = float32 (no BF16 rounding to
        /// hide a one-ulp difference): hidden, normed and combined (down rows
        /// and the inject threadgroups' rows) bit for bit at T = 1...4, split
        /// 16 and 32, 2 and 4 down rows a threadgroup with and without the
        /// weight prefetch, token-major and token-minor, with and without a
        /// pending injection, and the act writer's outputs too. Banks it does
        /// not cover (4-bit down / 5-bit inject, hidden 2560) decline.
        @Test(arguments: cases)
        func foldKeepsTheWideLaunchBits(_ c: Case) throws {
            let mixer = Self.mixer(c, seed: UInt64(9_870 + c.hidden + c.downBits))
            let injectBank = try #require(mixer.blockInjectWeight)
            let bank = try #require(
                Qwen4ExpHCHybrid.compatible(down: mixer.inputMixWeightDown, injection: injectBank))
            let width = 4 * c.hidden
            let f32 = { (a: MLXArray) in a.asType(.float32) }
            let downS = f32(bank.down.scales)
            let downB = f32(bank.down.biases!)
            let injS = f32(bank.injection.scales)
            let injB = f32(bank.injection.biases!)
            let eps = MLXArray([mixer.hcNorm.eps])
            let inverse = MLXArray([Float(1.0 / Double(c.hidden))])
            let bits = Support.bitPatterns
            var covered = 0
            for split in [16, 32] {
                let irpt = Qwen4ExpHCFused.injectRowsPerGroup(split: split)
                guard
                    let staged = Qwen4ExpHCFused.$wideSplitOverride.withValue(
                        true,
                        operation: {
                            Qwen4ExpHCFused.wideStagedBlocks(
                                hidden: c.hidden, width: width, downBits: c.downBits,
                                injectBits: c.injectBits, split: split)
                        })
                else { continue }
                for (rows, prefetch) in [(2, true), (4, false), (4, true), (2, false)] {
                    guard
                        Qwen4ExpHCFold.covers(
                            hidden: c.hidden, width: width, rows: bank.rows,
                            downBits: c.downBits, injectBits: c.injectBits, split: split,
                            groupRows: rows)
                    else {
                        #expect(c.downBits != 8 || c.injectBits != 8, "\(c) should be covered")
                        continue
                    }
                    covered += 1
                    for tokens in 1 ... 4 {
                        let seed = UInt64(9_880 + c.hidden + tokens * 7 + split)
                        let hyper = (Support.input([1, tokens, width], seed: seed) * 3)
                            .asType(.float32)
                        let branch = (Support.input([1, tokens, c.hidden], seed: seed + 1) * 2)
                            .asType(.float32)
                        let inject = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                            .asType(.float32)
                        eval(hyper, branch, inject)
                        for residual in [false, true] {
                            for minor in [false, true] {
                                for act in [false, true] {
                                    let label =
                                        "\(c) T=\(tokens) split=\(split) rows=\(rows) "
                                        + "prefetch=\(prefetch) residual=\(residual) "
                                        + "minor=\(minor) act=\(act)"
                                    let inputs = [
                                        hyper, branch, inject, mixer.hcNorm.weight, eps, inverse,
                                        bank.down.weight, downS, downB, bank.injection.weight, injS,
                                        injB,
                                    ]
                                    let template: [(String, any KernelTemplateArg)] = [
                                        ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                                        ("H", c.hidden), ("RESIDUAL", residual),
                                        ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                                        ("K", width), ("STAGED", staged), ("WARM", false),
                                        ("SPLIT", split), ("IRPT", irpt),
                                    ]
                                    let shapes: [[Int]] =
                                        [
                                            residual ? [1, tokens, width] : [1],
                                            [1, tokens, width],
                                            [1, tokens, bank.rows + 4],
                                        ] + (act ? [[1, tokens, bank.rows]] : [])
                                    let dtypes = [MLX.DType](
                                        repeating: .float32, count: act ? 4 : 3)
                                    var todayKernel = Qwen4ExpHCFused.normHybridWideKernel(
                                        rows: bank.rows, tokenMinor: minor)
                                    if act {
                                        todayKernel = try #require(
                                            Qwen4ExpHCFused.normHybridWideActKernel(
                                                rows: bank.rows, tokenMinor: minor),
                                            Comment(rawValue: label))
                                    }
                                    let lanes: Int = 32 * split
                                    let todayGroups: Int = bank.rows / 4 + 4 / irpt
                                    let foldGroups: Int = bank.rows / rows + 4 / irpt
                                    let todayGrid: (Int, Int, Int) =
                                        minor
                                        ? (lanes, tokens, todayGroups)
                                        : (lanes, todayGroups, tokens)
                                    let foldGrid: (Int, Int, Int) =
                                        minor
                                        ? (lanes, tokens, foldGroups) : (lanes, foldGroups, tokens)
                                    let threadGroup: (Int, Int, Int) = (lanes, 1, 1)
                                    let foldTemplate: [(String, any KernelTemplateArg)] =
                                        template + [("RPT", rows), ("PFW", prefetch)]
                                    let today: [MLXArray] = todayKernel(
                                        inputs, template: template, grid: todayGrid,
                                        threadGroup: threadGroup, outputShapes: shapes,
                                        outputDTypes: dtypes)
                                    let foldKernel = try #require(
                                        Qwen4ExpHCFused.normHybridFoldKernel(
                                            rows: bank.rows, tokenMinor: minor, act: act),
                                        Comment(rawValue: label))
                                    let folded: [MLXArray] = foldKernel(
                                        inputs, template: foldTemplate, grid: foldGrid,
                                        threadGroup: threadGroup, outputShapes: shapes,
                                        outputDTypes: dtypes)
                                    eval(today + folded)
                                    #expect(bits(folded[1]) == bits(today[1]), "\(label) normed")
                                    #expect(bits(folded[2]) == bits(today[2]), "\(label) combined")
                                    if residual {
                                        #expect(
                                            bits(folded[0]) == bits(today[0]), "\(label) hidden")
                                    }
                                    if act {
                                        #expect(bits(folded[3]) == bits(today[3]), "\(label) act")
                                    }
                                }
                            }
                        }
                    }
                }
            }
            #expect((covered > 0) == (c.downBits == 8 && c.injectBits == 8 && c.hidden == 2048))
            Memory.clearCache()
        }

        /// An A3B mixer with the fold (`Qwen4ExpHCFold`) gives the quads'
        /// bits (hidden, mixed, injection) at T = 1...4 with and without a
        /// pending injection, and takes the folded launch; the switch words.
        @Test
        func foldMixerKeepsTheBits() throws {
            #expect(Qwen4ExpHCFold.environmentKey == "DARKBLOOM_QWEN4_HC_FOLD")
            #expect(Qwen4ExpHCFold.applies(modelType: "qwen4_moe", environment: [:]))
            #expect(!Qwen4ExpHCFold.applies(modelType: "qwen4_exp", environment: [:]))
            #expect(
                Qwen4ExpHCFold.applies(
                    modelType: "qwen4_exp", environment: [Qwen4ExpHCFold.environmentKey: "on"]))
            for off in ["0", "false", "no", "off"] {
                #expect(
                    !Qwen4ExpHCFold.applies(
                        modelType: "qwen4_moe", environment: [Qwen4ExpHCFold.environmentKey: off]))
            }
            #expect(
                Qwen4ExpHCFold.foldRows(tokens: 1) == 2 && Qwen4ExpHCFold.foldRows(tokens: 3) == 4)
            #expect(Qwen4ExpHCFold.prefetch(tokens: 1) && !Qwen4ExpHCFold.prefetch(tokens: 2))
            let c = Self.cases[0]
            let folded = Qwen4ExpHCFold.$enabledOverride.withValue(true) {
                Self.mixer(c, seed: 9_890, modelType: "qwen4_moe")
            }
            let today = Qwen4ExpHCFold.$enabledOverride.withValue(false) {
                Self.mixer(c, seed: 9_890, modelType: "qwen4_moe")
            }
            #expect(folded.hcFold && !today.hcFold)
            let foldedInject = try #require(folded.blockInjectWeight)
            let todayInject = try #require(today.blockInjectWeight)
            let bits = Support.bitPatterns
            for tokens in 1 ... 4 {
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: UInt64(9_891 + tokens))
                let branch = Support.input([1, tokens, c.hidden], seed: UInt64(9_895 + tokens))
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: 9_899)) * 2)
                    .asType(.bfloat16)
                let a = try #require(folded.fusedPlan(hyper))
                let b = try #require(today.fusedPlan(hyper))
                #expect(a.fold && !b.fold)
                for pending in [true, false] {
                    let label = "T=\(tokens) pending=\(pending)"
                    let before = Qwen4ExpHCFoldInvocation.snapshot()
                    let x = try #require(
                        Qwen4ExpHCFused.apply(
                            a, hyper: hyper, pending: pending ? (branch, injection) : nil,
                            norm: folded.hcNorm, down: folded.inputMixWeightDown,
                            injection: foldedInject), Comment(rawValue: label))
                    let took = Qwen4ExpHCFoldInvocation.snapshot() - before
                    let y = try #require(
                        Qwen4ExpHCFused.apply(
                            b, hyper: hyper, pending: pending ? (branch, injection) : nil,
                            norm: today.hcNorm, down: today.inputMixWeightDown,
                            injection: todayInject), Comment(rawValue: label))
                    #expect(Qwen4ExpHCFoldInvocation.snapshot() - before == took, "\(label) off")
                    #expect(took >= 1, "\(label): the folded launch ran")
                    eval(x.0, x.1, x.2, y.0, y.1, y.2)
                    #expect(bits(x.0) == bits(y.0), "\(label) hidden")
                    #expect(bits(x.1) == bits(y.1), "\(label) mixed")
                    #expect(bits(x.2) == bits(y.2), "\(label) injection")
                }
            }
            Memory.clearCache()
        }

        /// The split launch's float lane chains, without the final BF16
        /// rounding that could hide a one-ulp difference: both paths run at
        /// T = float32 (the projections' scales and biases widened exactly),
        /// and the down/inject outputs and normed streams must match the
        /// norm launch + hybrid launch bit for bit. Random inputs, mixed-sign
        /// effective weights and per-group scales; with and without a pending
        /// injection; one and three tokens.
        @Test(arguments: cases)
        func splitChainsKeepTheFloatChainBits(_ c: Case) throws {
            let mixer = Self.mixer(c, seed: UInt64(9750 + c.hidden + c.downBits + c.injectBits))
            let injectBank = try #require(mixer.blockInjectWeight)
            let bank = try #require(
                Qwen4ExpHCHybrid.compatible(down: mixer.inputMixWeightDown, injection: injectBank))
            let width = 4 * c.hidden
            // Geometries the split launch does not take keep three launches.
            guard
                let staged = Qwen4ExpHCFused.stagedBlocks(
                    hidden: c.hidden, width: width, downBits: c.downBits,
                    injectBits: c.injectBits)
            else { return }
            let f32 = { (a: MLXArray) in a.asType(.float32) }
            let downS = f32(bank.down.scales)
            let downB = f32(bank.down.biases!)
            let injS = f32(bank.injection.scales)
            let injB = f32(bank.injection.biases!)
            let eps = MLXArray([mixer.hcNorm.eps])
            let inverse = MLXArray([Float(1.0 / Double(c.hidden))])
            let bits = Support.bitPatterns
            for tokens in [1, 3, 8] {
                let seed = UInt64(9760 + c.hidden + tokens)
                let hyper = (Support.input([1, tokens, width], seed: seed) * 3).asType(.float32)
                let branch = (Support.input([1, tokens, c.hidden], seed: seed + 1) * 2)
                    .asType(.float32)
                let inject = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.float32)
                eval(hyper, branch, inject)
                for residual in [false, true] {
                    let label = "\(c) T=\(tokens) residual=\(residual)"
                    let norm = Qwen4ExpHCFused.normKernel(
                        [hyper, branch, inject, mixer.hcNorm.weight, eps, inverse],
                        template: [
                            ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                            ("H", c.hidden), ("RESIDUAL", residual),
                        ],
                        grid: (c.hidden / 4, 4, tokens), threadGroup: (c.hidden / 4, 1, 1),
                        outputShapes: [[1, tokens, width], [1, tokens, width]],
                        outputDTypes: [.float32, .float32])
                    let hybrid = Qwen4ExpHCHybrid.kernel(rows: bank.rows)(
                        [
                            norm[1], bank.down.weight, downS, downB, bank.injection.weight, injS,
                            injB,
                        ],
                        template: [
                            ("T", MLX.DType.float32), ("DOWN_BITS", c.downBits),
                            ("INJECT_BITS", c.injectBits), ("K", width),
                        ],
                        grid: (32, 2 * (bank.rows / 8 + 1), tokens), threadGroup: (32, 2, 1),
                        outputShapes: [[1, tokens, bank.rows + 4]], outputDTypes: [.float32])
                    let split = Qwen4ExpHCFused.normHybridKernel(rows: bank.rows)(
                        [
                            hyper, branch, inject, mixer.hcNorm.weight, eps, inverse,
                            bank.down.weight, downS, downB, bank.injection.weight, injS, injB,
                        ],
                        template: [
                            ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                            ("H", c.hidden), ("RESIDUAL", residual), ("DOWN_BITS", c.downBits),
                            ("INJECT_BITS", c.injectBits), ("K", width), ("STAGED", staged),
                        ],
                        grid: (256, bank.rows / 8 + 1, tokens), threadGroup: (256, 1, 1),
                        outputShapes: [
                            residual ? [1, tokens, width] : [1], [1, tokens, width],
                            [1, tokens, bank.rows + 4],
                        ],
                        outputDTypes: [.float32, .float32, .float32])
                    eval(norm[0], norm[1], hybrid[0], split[0], split[1], split[2])
                    #expect(bits(split[1]) == bits(norm[1]), "\(label) normed")
                    #expect(bits(split[2]) == bits(hybrid[0]), "\(label) down/inject chains")
                    if residual {
                        #expect(bits(split[0]) == bits(norm[0]), "\(label) hidden")
                    }
                    // The sixteen- and 32-way splits, where the geometry takes
                    // them, with and without the weight-line touch.
                    for (split, warm) in [(16, false), (16, true), (32, false), (32, true)] {
                        let irpt = Qwen4ExpHCFused.injectRowsPerGroup(split: split)
                        if let wide = Qwen4ExpHCFused.$wideSplitOverride.withValue(
                            true,
                            operation: {
                                Qwen4ExpHCFused.wideStagedBlocks(
                                    hidden: c.hidden, width: width, downBits: c.downBits,
                                    injectBits: c.injectBits, split: split)
                            })
                        {
                            let w16 = Qwen4ExpHCFused.normHybridWideKernel(rows: bank.rows)(
                                [
                                    hyper, branch, inject, mixer.hcNorm.weight, eps, inverse,
                                    bank.down.weight, downS, downB, bank.injection.weight, injS,
                                    injB,
                                ],
                                template: [
                                    ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                                    ("H", c.hidden), ("RESIDUAL", residual),
                                    ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                                    ("K", width), ("STAGED", wide), ("WARM", warm),
                                    ("SPLIT", split), ("IRPT", irpt),
                                ],
                                grid: (32 * split, bank.rows / 4 + 4 / irpt, tokens),
                                threadGroup: (32 * split, 1, 1),
                                outputShapes: [
                                    residual ? [1, tokens, width] : [1], [1, tokens, width],
                                    [1, tokens, bank.rows + 4],
                                ],
                                outputDTypes: [.float32, .float32, .float32])
                            eval(w16[0], w16[1], w16[2])
                            #expect(
                                bits(w16[1]) == bits(norm[1]),
                                "\(label) wide normed split=\(split) warm=\(warm)")
                            #expect(
                                bits(w16[2]) == bits(hybrid[0]),
                                "\(label) wide chains split=\(split) warm=\(warm)")
                            if residual {
                                #expect(
                                    bits(w16[0]) == bits(norm[0]),
                                    "\(label) wide hidden split=\(split) warm=\(warm)")
                            }
                            // Token-minor dispatch order (multirow folded windows):
                            // the same threadgroups, the same bits.
                            let minor = Qwen4ExpHCFused.normHybridWideKernel(
                                rows: bank.rows, tokenMinor: true)(
                                    [
                                        hyper, branch, inject, mixer.hcNorm.weight, eps, inverse,
                                        bank.down.weight, downS, downB, bank.injection.weight, injS,
                                        injB,
                                    ],
                                    template: [
                                        ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                                        ("H", c.hidden), ("RESIDUAL", residual),
                                        ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                                        ("K", width), ("STAGED", wide), ("WARM", warm),
                                        ("SPLIT", split), ("IRPT", irpt),
                                    ],
                                    grid: (32 * split, tokens, bank.rows / 4 + 4 / irpt),
                                    threadGroup: (32 * split, 1, 1),
                                    outputShapes: [
                                        residual ? [1, tokens, width] : [1], [1, tokens, width],
                                        [1, tokens, bank.rows + 4],
                                    ],
                                    outputDTypes: [.float32, .float32, .float32])
                            eval(minor[0], minor[1], minor[2])
                            #expect(
                                bits(minor[1]) == bits(w16[1]),
                                "\(label) token-minor normed warm=\(warm)")
                            #expect(
                                bits(minor[2]) == bits(w16[2]),
                                "\(label) token-minor chains warm=\(warm)")
                            if residual {
                                #expect(
                                    bits(minor[0]) == bits(w16[0]),
                                    "\(label) token-minor hidden warm=\(warm)")
                            }
                        }
                    }
                }
            }
            Memory.clearCache()
        }

        @Test func wideDownWidthsAndSwitch() {
            typealias Down = Qwen4ExpHCPrefillDown
            for rows in 1 ... 2100 {
                let plan = Down.widePlan(rows: rows)
                let want =
                    rows < 449 || rows > 2048
                    ? nil : rows <= 512 ? (4, 32) : rows <= 1024 ? (4, 16) : (2, 8)
                #expect(plan?.down == want?.0 && plan?.inject == want?.1, "\(rows)")
            }
            for model in ["qwen4_moe", "qwen4_moe_text", "qwen4"] {
                for gpu in ["Apple M5 Ultra", "Apple M3 Ultra"] {
                    #expect(
                        Down.wideEnabled(modelType: model, gpu: gpu, environment: [:])
                            == (model != "qwen4" && gpu == "Apple M5 Ultra"))
                    #expect(
                        !Down.wideEnabled(
                            modelType: model, gpu: gpu, environment: [Down.wideFlag: "0"]))
                }
            }
            // Another M5 takes it only when asked to.
            for (value, on) in [(nil, false), ("0", false), ("1", true)] as [(String?, Bool)] {
                #expect(
                    Down.wideEnabled(
                        modelType: "qwen4_moe_text", gpu: "Apple M5 Max",
                        environment: value.map { [Down.wideFlag: $0] } ?? [:]) == on)
            }
        }

        /// Every seventh width a prompt block can have, and the plans' ends.
        @Test func wideDownMatchesBothProjections() throws {
            typealias Down = Qwen4ExpHCPrefillDown
            guard Down.enabled, Qwen4ExpHCPrefillNax.available,
                Qwen4ExpInexactOptIn.qualified(modelType: "qwen4_moe_text")
            else { return }
            let mixer = Self.mixer(Self.cases[0], seed: 9821, modelType: "qwen4_moe_text")
            let down = mixer.inputMixWeightDown
            let inject = try #require(mixer.blockInjectWeight)
            for rows in [480, 512, 1024, 2047, 2048] + Array(stride(from: 449, to: 2048, by: 7)) {
                let x = Down.wideProbe(rows: rows, seed: UInt64(rows))
                guard !(481 ... 512).contains(rows) else { continue }
                #expect(Down.project(x, down: down, inject: inject) == nil)
                let got = try #require(Down.project(x, down: down, inject: inject, wide: true))
                let act = Qwen4ExpHCPrefillNax.scaledSilu(
                    Qwen4ExpAffineQMM.apply(down, x), hcCount: 4)
                let raw = Qwen4ExpAffineQMM.apply(inject, x)
                try checkedEval(got.0, got.1, act, raw)
                #expect(Qwen4ExpPrefillMoE.sameBits(got.0, act), "\(rows)")
                #expect(Qwen4ExpPrefillMoE.sameBits(got.1, raw), "\(rows)")
            }

            let x = Down.wideProbe(rows: 1101, seed: 9822)
            try Support.withEnvironment([Qwen4ExpHCPrefillNax.envFlag: "1"]) {
                let baseline = mixer(x)
                try checkedEval(baseline.0, baseline.2)
                mixer.wideDown = true
                let wide = mixer(x)
                try checkedEval(wide.0, wide.2)
                #expect(Qwen4ExpPrefillMoE.sameBits(wide.0, baseline.0))
                #expect(Qwen4ExpPrefillMoE.sameBits(wide.2, baseline.2))
            }
        }

        /// Prefill chunks wider than the compiled trace: the norm and tail
        /// kernels around the canonical projections give the canonical
        /// graph's bits for the plain call, the call with a pending injection
        /// and the final mixer. 2048 tokens reach `Qwen4ExpAffineQMM` (4-bit
        /// banks) and MLX's qmm (8-bit, below the W8 floor).
        @Test(arguments: cases)
        func prefillMixerMatchesTheCanonicalGraph(_ c: Case) throws {
            for optIn in [false, true] {
                try Support.withEnvironment([Qwen4ExpHCPrefillNax.envFlag: optIn ? "1" : nil]) {
                    #expect(Qwen4ExpHCPrefillNax.isEnabled() == optIn)
                    try checkPrefillMixer(c, optIn: optIn)
                }
            }
        }

        private func checkPrefillMixer(_ c: Case, optIn: Bool) throws {
            let seed = UInt64(9700 + c.hidden + c.downBits + c.upBits)
            let mixer = Self.mixer(c, seed: seed)
            let final = Self.mixer(c, seed: seed, useCombine: false)
            for tokens in [17, 40, 333, 2048] {
                let seed = UInt64(9800 + c.hidden + tokens)
                let hyper = Support.input([1, tokens, 4 * c.hidden], seed: seed)
                let branch = Support.input([1, tokens, c.hidden], seed: seed + 1)
                let injection = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                let label = "\(c) T=\(tokens) NAX opt-in=\(optIn)"
                try #require(mixer.prefillPlan(hyper) != nil, "\(label)")
                #expect(
                    mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))

                let before = Qwen4ExpHCFusedInvocation.prefillSnapshot()
                let naxBefore = Qwen4ExpHCPrefillNaxInvocation.snapshot()
                let folded = mixer.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                let plain = mixer(hyper)
                let finalMixed = final.mix(hyper)
                eval(folded.0, folded.1, folded.2, plain.0, plain.2, finalMixed)
                #expect(Qwen4ExpHCFusedInvocation.prefillSnapshot() == before + 3, "\(label)")
                // The opt-in up projection yields to the affine tile where it applies.
                let affine =
                    Qwen4ExpAffineQMM.isEnabled()
                    && Qwen4ExpAffineQMM.matchesGeometry(
                        tokens: tokens, inputDim: c.lowRank, outputDim: 4 * c.hidden,
                        bits: c.upBits, groupSize: 64)
                let nax =
                    optIn && Qwen4ExpHCPrefillNax.available
                    && NAXKernelEnablement.provenForHost(.qwen4HCPrefillNAX)
                    && tokens >= Qwen4ExpHCPrefillNax.minimumRows && !affine
                #expect(
                    Qwen4ExpHCPrefillNaxInvocation.snapshot() - naxBefore == (nax ? 3 : 0),
                    "\(label)")

                let stream = Qwen4ExpGatedResidual.hyperInjectionGraph(
                    branch: branch, hyper: hyper, injection: injection)
                let canonicalFolded = mixer.projectCanonical(stream)
                let canonicalPlain = mixer.projectCanonical(hyper)
                let canonicalFinal = final.projectCanonical(hyper)
                eval(
                    stream, canonicalFolded.mixed, canonicalFolded.injection,
                    canonicalPlain.mixed, canonicalPlain.injection, canonicalFinal.mixed)

                let bits = Support.bitPatterns
                #expect(bits(folded.0) == bits(stream), "\(label) hidden")
                #expect(bits(folded.1) == bits(canonicalFolded.mixed), "\(label) mixed")
                #expect(bits(folded.2) == bits(canonicalFolded.injection), "\(label) injection")
                #expect(bits(plain.0) == bits(canonicalPlain.mixed), "\(label) plain mixed")
                #expect(
                    bits(plain.2) == bits(canonicalPlain.injection), "\(label) plain injection")
                #expect(bits(finalMixed) == bits(canonicalFinal.mixed), "\(label) final mixed")
            }
            Memory.clearCache()
        }

        /// With the tensor-unit up projection off, the prefill mixer keeps the
        /// same bits.
        @Test func prefillNaxKillSwitchKeepsTheBits() throws {
            let c = Self.cases[2]
            let mixer = Self.mixer(c, seed: 9950)
            let hyper = Support.input([1, 300, 4 * c.hidden], seed: 9951)
            let on = Support.withEnvironment([Qwen4ExpHCPrefillNax.envFlag: "1"]) {
                let on = mixer(hyper)
                eval(on.0, on.2)
                return on
            }
            let off = Support.withEnvironment([Qwen4ExpHCPrefillNax.envFlag: "0"]) {
                #expect(!Qwen4ExpHCPrefillNax.isEnabled())
                let off = mixer(hyper)
                eval(off.0, off.2)
                return off
            }
            #expect(Support.bitPatterns(on.0) == Support.bitPatterns(off.0))
            #expect(Support.bitPatterns(on.2) == Support.bitPatterns(off.2))
        }

        /// Decode and verify widths, other dtypes, B > 1 and the kill switch
        /// keep their paths.
        @Test func prefillPlanCoversOnlyWideB1Chunks() {
            let mixer = Self.mixer(Self.cases[0], seed: 9900)
            #expect(mixer.prefillPlan(Support.input([1, 17, 8192], seed: 9901)) != nil)
            #expect(mixer.prefillPlan(Support.input([1, 16, 8192], seed: 9902)) == nil)
            #expect(mixer.prefillPlan(Support.input([2, 32, 8192], seed: 9903)) == nil)
            #expect(
                mixer.prefillPlan(Support.input([1, 32, 8192], dtype: .float16, seed: 9904)) == nil)
            Support.withEnvironment([Qwen4ExpHCFused.prefillEnvFlag: "0"]) {
                #expect(mixer.prefillPlan(Support.input([1, 32, 8192], seed: 9905)) == nil)
            }
        }

        /// Widths past MLX's looped norm reduction, other dtypes, B > 1 and
        /// the kill switch keep the compiled trace.
        @Test func ineligibleInputsKeepTheCompiledTrace() {
            let mixer = Self.mixer(Self.cases[0], seed: 9600)
            #expect(mixer.fusedPlan(Support.input([1, 7, 8192], seed: 9601)) != nil)
            #expect(mixer.fusedPlan(Support.input([1, 8, 8192], seed: 9602)) == nil)
            #expect(mixer.fusedPlan(Support.input([2, 1, 8192], seed: 9603)) == nil)
            #expect(
                mixer.fusedPlan(Support.input([1, 1, 8192], dtype: .float16, seed: 9604)) == nil)
            Support.withEnvironment([Qwen4ExpHCFused.envFlag: "off"]) {
                #expect(mixer.fusedPlan(Support.input([1, 1, 8192], seed: 9605)) == nil)
            }
            var config = Qwen4ExpTextConfiguration()
            config.hiddenSize = 2048
            config.hcLowrank = 256
            let final = Qwen4ExpGatedResidual(config, useCombine: false)
            #expect(final.fusedPlan(Support.input([1, 1, 8192], seed: 9606)) == nil)
        }
    }
}

// `Qwen4ExpHCFoldRPT8` (`DARKBLOOM_QWEN4_HC_RPT8`): the folded launch at 8 down rows.
extension KernelTests.Qwen4ExpHCFusedTests {
    /// Unset and unrecognized values use the model default. Explicit words
    /// override it only for Qwen4. The mixer and its plans carry the result.
    @Test func rpt8SwitchDefaultsOnForQwen4MoE() throws {
        let key = Qwen4ExpHCFoldRPT8.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_HC_RPT8")
        #expect(Qwen4ExpHCFoldRPT8.downRows == 8 && Qwen4ExpHCFoldRPT8.minTokens == 3)
        for env in [[:], [key: "2"]] {
            #expect(Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_moe", environment: env))
            #expect(Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_moe_text", environment: env))
            #expect(!Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_exp", environment: env))
        }
        for off in ["0", "false", "no", "off", " OFF "] {
            #expect(!Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_moe", environment: [key: off]))
        }
        for on in ["1", "true", "yes", "on", " ON "] {
            #expect(Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_moe", environment: [key: on]))
            #expect(Qwen4ExpHCFoldRPT8.applies(modelType: "qwen4_exp", environment: [key: on]))
            #expect(!Qwen4ExpHCFoldRPT8.applies(modelType: "qwen3_moe", environment: [key: on]))
        }
        #expect(!Qwen4ExpHCFoldRPT8.applies(modelType: nil, environment: [key: "1"]))
        let c = Self.cases[0]
        let on = Qwen4ExpHCFoldRPT8.$enabledOverride.withValue(true) {
            Self.mixer(c, seed: 9_760, modelType: "qwen4_moe")
        }
        let off = Qwen4ExpHCFoldRPT8.$enabledOverride.withValue(false) {
            Self.mixer(c, seed: 9_760, modelType: "qwen4_moe")
        }
        #expect(on.hcFoldRPT8 && !off.hcFoldRPT8)
        let hyper = Support.input([1, 5, 4 * c.hidden], seed: 9_761)
        let onPlan = try #require(on.fusedPlan(hyper))
        let offPlan = try #require(off.fusedPlan(hyper))
        #expect(onPlan.foldRPT8 && !offPlan.foldRPT8)
    }

    /// The folded launch at 8 down rows against 4, at T = float32 (no BF16
    /// rounding to hide a one-ulp difference): hidden, normed, combined and
    /// act bit for bit at T = 2, 3, 4, 5, 8, token-major and token-minor,
    /// with and without a pending injection and the act writer, where 8 rows
    /// fit the staging (A3B banks at split 16). Split 32 and the banks the
    /// fold does not cover decline.
    @Test(arguments: cases)
    func rpt8KeepsTheFoldBits(_ c: Case) throws {
        let mixer = Self.mixer(c, seed: UInt64(9_770 + c.hidden + c.downBits))
        let injectBank = try #require(mixer.blockInjectWeight)
        let bank = try #require(
            Qwen4ExpHCHybrid.compatible(down: mixer.inputMixWeightDown, injection: injectBank))
        let width = 4 * c.hidden
        let f32 = { (a: MLXArray) in a.asType(.float32) }
        let downS = f32(bank.down.scales)
        let downB = f32(bank.down.biases!)
        let injS = f32(bank.injection.scales)
        let injB = f32(bank.injection.biases!)
        let eps = MLXArray([mixer.hcNorm.eps])
        let inverse = MLXArray([Float(1.0 / Double(c.hidden))])
        let bits = Support.bitPatterns
        var covered: [Int] = []
        for split in [16, 32] {
            let irpt = Qwen4ExpHCFused.injectRowsPerGroup(split: split)
            guard
                let staged = Qwen4ExpHCFused.$wideSplitOverride.withValue(
                    true,
                    operation: {
                        Qwen4ExpHCFused.wideStagedBlocks(
                            hidden: c.hidden, width: width, downBits: c.downBits,
                            injectBits: c.injectBits, split: split)
                    })
            else { continue }
            let fits = Qwen4ExpHCFoldRPT8.fits(
                width: width, bankRows: bank.rows, split: split, staged: staged)
            let foldCovers = Qwen4ExpHCFold.covers(
                hidden: c.hidden, width: width, rows: bank.rows, downBits: c.downBits,
                injectBits: c.injectBits, split: split, groupRows: Qwen4ExpHCFoldRPT8.downRows)
            guard fits, foldCovers else { continue }
            covered.append(split)
            let lanes: Int = 32 * split
            let threadGroup: (Int, Int, Int) = (lanes, 1, 1)
            for tokens in [2, 3, 4, 5, 8] {
                let seed = UInt64(9_780 + c.hidden + tokens * 7 + split)
                let hyper = (Support.input([1, tokens, width], seed: seed) * 3).asType(.float32)
                let branch = (Support.input([1, tokens, c.hidden], seed: seed + 1) * 2)
                    .asType(.float32)
                let inject = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                    .asType(.float32)
                eval(hyper, branch, inject)
                let inputs = [
                    hyper, branch, inject, mixer.hcNorm.weight, eps, inverse, bank.down.weight,
                    downS, downB, bank.injection.weight, injS, injB,
                ]
                for residual in [false, true] {
                    for minor in [false, true] {
                        for act in [false, true] {
                            let label =
                                "\(c) T=\(tokens) split=\(split) residual=\(residual) "
                                + "minor=\(minor) act=\(act)"
                            let kernel = try #require(
                                Qwen4ExpHCFused.normHybridFoldKernel(
                                    rows: bank.rows, tokenMinor: minor, act: act),
                                Comment(rawValue: label))
                            let shapes: [[Int]] =
                                [
                                    residual ? [1, tokens, width] : [1], [1, tokens, width],
                                    [1, tokens, bank.rows + 4],
                                ] + (act ? [[1, tokens, bank.rows]] : [])
                            let dtypes = [MLX.DType](repeating: .float32, count: act ? 4 : 3)
                            func launch(_ rpt: Int) -> [MLXArray] {
                                let groups: Int = bank.rows / rpt + 4 / irpt
                                let grid: (Int, Int, Int) =
                                    minor ? (lanes, tokens, groups) : (lanes, groups, tokens)
                                let template: [(String, any KernelTemplateArg)] = [
                                    ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                                    ("H", c.hidden), ("RESIDUAL", residual),
                                    ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                                    ("K", width), ("STAGED", staged), ("WARM", false),
                                    ("SPLIT", split), ("IRPT", irpt), ("RPT", rpt), ("PFW", false),
                                ]
                                return kernel(
                                    inputs, template: template, grid: grid,
                                    threadGroup: threadGroup, outputShapes: shapes,
                                    outputDTypes: dtypes)
                            }
                            let four = launch(4)
                            let eight = launch(Qwen4ExpHCFoldRPT8.downRows)
                            eval(four + eight)
                            #expect(bits(eight[1]) == bits(four[1]), "\(label) normed")
                            #expect(bits(eight[2]) == bits(four[2]), "\(label) combined")
                            if residual {
                                #expect(bits(eight[0]) == bits(four[0]), "\(label) hidden")
                            }
                            if act {
                                #expect(bits(eight[3]) == bits(four[3]), "\(label) act")
                            }
                        }
                    }
                }
            }
        }
        let a3b = c.downBits == 8 && c.injectBits == 8 && c.hidden == 2048
        let expectedSplits: [Int] = a3b ? [16] : []
        #expect(covered == expectedSplits, "\(c): covered splits \(covered)")
        Memory.clearCache()
    }

    /// An opted-in A3B mixer: never prepared, every window keeps 4 rows; its
    /// load-time self-check gives its kinds a verdict, then windows of 3 or
    /// more tokens take the 8-row launch (one a call) and 2 tokens keep 4
    /// rows, verify windows and folded rows, all with the bits of a mixer
    /// without the switch (hidden, mixed, injection), with and without a
    /// pending injection. A failed check keeps 4 rows.
    @Test func rpt8MixerSelfCheckAndBits() throws {
        let c = Self.cases[0]
        func build(_ rpt8: Bool) -> Qwen4ExpGatedResidual {
            Qwen4ExpHCFold.$enabledOverride.withValue(true) {
                Qwen4ExpHCFoldRPT8.$enabledOverride.withValue(rpt8) {
                    Self.mixer(c, seed: 9_790, modelType: "qwen4_moe")
                }
            }
        }
        let eight = build(true)
        let today = build(false)
        #expect(eight.hcFold && eight.hcFoldRPT8 && today.hcFold && !today.hcFoldRPT8)
        let eightInject = try #require(eight.blockInjectWeight)
        let todayInject = try #require(today.blockInjectWeight)
        Qwen4ExpHCFoldRPT8.resetVerdictsForTesting()
        defer { Qwen4ExpHCFoldRPT8.resetVerdictsForTesting() }
        let bits = Support.bitPatterns
        /// Calls of `tokens` rows on both mixers, with and without a pending
        /// injection: the bits are equal; returns the 8-row launches taken.
        func check(_ tokens: Int, _ label: String) throws -> Int {
            let folded = tokens > Qwen4ExpHCFused.maxTokens
            let hyper = Support.input([1, tokens, 4 * c.hidden], seed: UInt64(9_791 + tokens))
            let branch = Support.input([1, tokens, c.hidden], seed: UInt64(9_792 + tokens))
            let injection = (sigmoid(Support.input([1, tokens, 4], seed: 9_793)) * 2)
                .asType(.bfloat16)
            let a = try #require(
                eight.fusedPlan(hyper, foldedRows: folded), Comment(rawValue: label))
            let b = try #require(
                today.fusedPlan(hyper, foldedRows: folded), Comment(rawValue: label))
            #expect(a.foldRPT8 && !b.foldRPT8, Comment(rawValue: label))
            var took = 0
            for pending in [true, false] {
                let before = Qwen4ExpHCFoldRPT8Invocation.snapshot()
                let x = try #require(
                    Qwen4ExpHCFused.apply(
                        a, hyper: hyper, pending: pending ? (branch, injection) : nil,
                        norm: eight.hcNorm, down: eight.inputMixWeightDown,
                        injection: eightInject), Comment(rawValue: label))
                let y = try #require(
                    Qwen4ExpHCFused.apply(
                        b, hyper: hyper, pending: pending ? (branch, injection) : nil,
                        norm: today.hcNorm, down: today.inputMixWeightDown,
                        injection: todayInject), Comment(rawValue: label))
                took += Qwen4ExpHCFoldRPT8Invocation.snapshot() - before
                eval(x.0, x.1, x.2, y.0, y.1, y.2)
                #expect(bits(x.0) == bits(y.0), "\(label) pending=\(pending) hidden")
                #expect(bits(x.1) == bits(y.1), "\(label) pending=\(pending) mixed")
                #expect(bits(x.2) == bits(y.2), "\(label) pending=\(pending) injection")
            }
            return took
        }
        for tokens in [2, 5, 8] {
            let took = try check(tokens, "unchecked T=\(tokens)")
            #expect(took == 0, "T=\(tokens): no verdict keeps 4 rows (took \(took))")
        }
        let probes = eight.hcActOnce ? 8 : 4
        let pre = eight.preCheckFoldRPT8()
        #expect(pre.checked == probes && pre.failed == 0, "\(pre)")
        let none = today.preCheckFoldRPT8()
        #expect(none.checked == 0, "\(none)")
        for tokens in [2, 3, 4, 5, 7, 8, 16] {
            let took = try check(tokens, "T=\(tokens)")
            let expected = tokens >= Qwen4ExpHCFoldRPT8.minTokens ? 2 : 0
            #expect(took == expected, "T=\(tokens): 8-row launches \(took), expected \(expected)")
        }
        // A failed self-check keeps 4 rows, same bits.
        Qwen4ExpHCFoldRPT8.resetVerdictsForTesting()
        let failed = Qwen4ExpHCFoldRPT8.$failSelfCheckForTesting.withValue(true) {
            eight.preCheckFoldRPT8()
        }
        #expect(failed.checked == probes && failed.failed == probes, "\(failed)")
        let fallback = try check(5, "failed T=5")
        #expect(fallback == 0, "a failed kind keeps 4 rows (took \(fallback))")
        Memory.clearCache()
    }
}
