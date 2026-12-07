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

        static func mixer(_ c: Case, seed: UInt64, useCombine: Bool = true)
            -> Qwen4ExpGatedResidual
        {
            var config = Qwen4ExpTextConfiguration()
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
                        let three = try run(false)
                        eval(two.0, two.1, two.2, four.0, four.1, four.2, three.0, three.1, three.2)
                        #expect(bits(two.0) == bits(three.0), "\(label) hidden")
                        #expect(bits(two.1) == bits(three.1), "\(label) mixed")
                        #expect(bits(two.2) == bits(three.2), "\(label) injection")
                        #expect(bits(four.1) == bits(three.1), "\(label) four-way mixed")
                        #expect(bits(four.2) == bits(three.2), "\(label) four-way injection")
                    }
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
                    // The sixteen-way split, where the geometry takes it.
                    if let wide = Qwen4ExpHCFused.$wideSplitOverride.withValue(
                        true,
                        operation: {
                            Qwen4ExpHCFused.wideStagedBlocks(
                                hidden: c.hidden, width: width, downBits: c.downBits,
                                injectBits: c.injectBits)
                        })
                    {
                        let w16 = Qwen4ExpHCFused.normHybridWideKernel(rows: bank.rows)(
                            [
                                hyper, branch, inject, mixer.hcNorm.weight, eps, inverse,
                                bank.down.weight, downS, downB, bank.injection.weight, injS, injB,
                            ],
                            template: [
                                ("T", MLX.DType.float32), ("WT", mixer.hcNorm.weight.dtype),
                                ("H", c.hidden), ("RESIDUAL", residual),
                                ("DOWN_BITS", c.downBits), ("INJECT_BITS", c.injectBits),
                                ("K", width), ("STAGED", wide),
                            ],
                            grid: (512, bank.rows / 4 + 1, tokens), threadGroup: (512, 1, 1),
                            outputShapes: [
                                residual ? [1, tokens, width] : [1], [1, tokens, width],
                                [1, tokens, bank.rows + 4],
                            ],
                            outputDTypes: [.float32, .float32, .float32])
                        eval(w16[0], w16[1], w16[2])
                        #expect(bits(w16[1]) == bits(norm[1]), "\(label) wide normed")
                        #expect(bits(w16[2]) == bits(hybrid[0]), "\(label) wide chains")
                        if residual {
                            #expect(bits(w16[0]) == bits(norm[0]), "\(label) wide hidden")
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
                                    ("K", width), ("STAGED", wide),
                                ],
                                grid: (512, tokens, bank.rows / 4 + 1), threadGroup: (512, 1, 1),
                                outputShapes: [
                                    residual ? [1, tokens, width] : [1], [1, tokens, width],
                                    [1, tokens, bank.rows + 4],
                                ],
                                outputDTypes: [.float32, .float32, .float32])
                        eval(minor[0], minor[1], minor[2])
                        #expect(bits(minor[1]) == bits(w16[1]), "\(label) token-minor normed")
                        #expect(bits(minor[2]) == bits(w16[2]), "\(label) token-minor chains")
                        if residual {
                            #expect(bits(minor[0]) == bits(w16[0]), "\(label) token-minor hidden")
                        }
                    }
                }
            }
            Memory.clearCache()
        }

        /// Prefill chunks wider than the compiled trace: the norm and tail
        /// kernels around the canonical projections give the canonical
        /// graph's bits for the plain call, the call with a pending injection
        /// and the final mixer. 2048 tokens reach `Qwen4ExpAffineQMM` (4-bit
        /// banks) and MLX's qmm (8-bit, below the W8 floor).
        @Test(arguments: cases)
        func prefillMixerMatchesTheCanonicalGraph(_ c: Case) throws {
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
                let label = "\(c) T=\(tokens)"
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
                // The tensor-unit up projection serves rows MLX gives its NAX qmm.
                let nax =
                    Qwen4ExpHCPrefillNax.available && tokens >= Qwen4ExpHCPrefillNax.minimumRows
                    && !Qwen4ExpAffineQMM.matchesGeometry(
                        tokens: tokens, inputDim: c.lowRank, outputDim: 4 * c.hidden,
                        bits: c.upBits, groupSize: 64)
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
            let on = mixer(hyper)
            eval(on.0, on.2)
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
