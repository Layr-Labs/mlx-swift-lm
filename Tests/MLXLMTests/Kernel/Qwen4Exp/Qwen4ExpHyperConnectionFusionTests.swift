import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpGatedResidual.injectThenProject`: the attention
    /// branch's injection and the MLP mixer's projection as one compiled
    /// call. Its three outputs must be the bits of the two separate calls
    /// (`Qwen4ExpFusions.hyperInjection`, then the mixer), at both Qwen4
    /// geometries with 8-bit hyper-connection banks (the one-dispatch hybrid
    /// runs inside), for the decode width and verify widths.
    @Suite(.serialized)
    struct Qwen4ExpHyperConnectionFusionTests {
        typealias Support = Qwen4ExpKernelSupport

        static func mixer(hidden: Int, lowRank: Int, seed: UInt64) -> Qwen4ExpGatedResidual {
            var c = Qwen4ExpTextConfiguration()
            c.hiddenSize = hidden
            c.hcCount = 4
            c.hcLowrank = lowRank
            let mixer = Qwen4ExpGatedResidual(c)
            let width = 4 * hidden
            func bank(_ rows: Int, _ inputs: Int, _ seed: UInt64) -> QuantizedLinear {
                let packed = Support.packed([rows, inputs], bits: 8, groupSize: 64, seed: seed)
                return QuantizedLinear(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    groupSize: 64, bits: 8)
            }
            let modules: [(String, Module)] = [
                ("input_mix_weight_down", bank(lowRank, width, seed)),
                ("input_mix_weight_up", bank(width, lowRank, seed + 1)),
                ("block_inject_weight", bank(4, width, seed + 2)),
            ]
            mixer.update(modules: ModuleChildren.unflattened(modules))
            let norm = (MLXRandom.normal([width], key: MLXRandom.key(seed + 3)) * 0.1)
                .asType(.bfloat16)
            mixer.update(parameters: ModuleParameters.unflattened([("hc_norm.weight", norm)]))
            eval(mixer)
            return mixer
        }

        @Test func fusedCallMatchesTheTwoCallsAtBothGeometries() throws {
            #expect(Qwen4ExpHyperConnectionCompile.residualFusionEnabled(environment: [:]))
            #expect(
                !Qwen4ExpHyperConnectionCompile.residualFusionEnabled(environment: [
                    Qwen4ExpHyperConnectionCompile.residualFusionEnvFlag: "0"
                ]))
            for (hidden, lowRank) in [(2560, 320), (2048, 256)] {
                let mixer = Self.mixer(
                    hidden: hidden, lowRank: lowRank, seed: UInt64(8600 + hidden))
                for tokens in [1, 3, 6] {
                    let seed = UInt64(8700 + hidden + tokens)
                    let hyper = Support.input([1, tokens, 4 * hidden], seed: seed)
                    let branch = Support.input([1, tokens, hidden], seed: seed + 1)
                    let injection = (sigmoid(Support.input([1, tokens, 4], seed: seed + 2)) * 2)
                        .asType(.bfloat16)
                    eval(injection)
                    #expect(
                        mixer.canInjectThenProject(
                            branch: branch, hyper: hyper, injection: injection))
                    let hybrid = Qwen4ExpHCHybridInvocation.snapshot()
                    let fusedBefore = Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot()
                    let fused = mixer.injectThenProject(
                        branch: branch, hyper: hyper, injection: injection)
                    eval(fused.0, fused.1, fused.2)
                    #expect(
                        Qwen4ExpHyperConnectionCompile.fusedResidualSnapshot() == fusedBefore + 1)

                    let hidden2 = Qwen4ExpFusions.hyperInjection(
                        branch: branch, hyper: hyper, injection: injection)
                    let (mixed, hyperOut, inject) = mixer(hidden2)
                    let canonical = mixer.projectCanonical(
                        Qwen4ExpGatedResidual.hyperInjectionGraph(
                            branch: branch, hyper: hyper, injection: injection))
                    eval(hidden2, mixed, inject, canonical.mixed, canonical.injection)
                    // The one-dispatch hybrid ran (traced once per shape).
                    #expect(
                        Qwen4ExpHCHybridInvocation.snapshot().fallback == hybrid.fallback,
                        "hidden=\(hidden) T=\(tokens)")
                    let label = "hidden=\(hidden) T=\(tokens)"
                    #expect(
                        Support.bitPatterns(fused.0) == Support.bitPatterns(hidden2), "\(label)")
                    #expect(
                        Support.bitPatterns(fused.0) == Support.bitPatterns(hyperOut), "\(label)")
                    #expect(Support.bitPatterns(fused.1) == Support.bitPatterns(mixed), "\(label)")
                    #expect(Support.bitPatterns(fused.2) == Support.bitPatterns(inject), "\(label)")
                    #expect(
                        Support.bitPatterns(fused.1) == Support.bitPatterns(canonical.mixed),
                        "\(label) canonical")
                    #expect(
                        Support.bitPatterns(fused.2) == Support.bitPatterns(canonical.injection),
                        "\(label) canonical")
                }
                Memory.clearCache()
            }
        }

        /// Shapes and dtypes the compiled mixer does not serve keep the two
        /// calls; so do the final mixer (no inject bank) and the kill switch.
        @Test func ineligibleCallsKeepTheTwoCalls() throws {
            let mixer = Self.mixer(hidden: 2048, lowRank: 256, seed: 8800)
            let hyper = Support.input([1, 1, 8192], seed: 8801)
            let branch = Support.input([1, 1, 2048], seed: 8802)
            let injection = Support.input([1, 1, 4], seed: 8803)
            #expect(mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
            #expect(
                !mixer.canInjectThenProject(
                    branch: branch.asType(.float32), hyper: hyper, injection: injection))
            // Wider chunks fold through the prefill mixer instead
            // (`Qwen4ExpHCFusedTests`), unless it is off.
            let wide = (
                branch: Support.input([1, 17, 2048], seed: 8804),
                hyper: Support.input([1, 17, 8192], seed: 8805),
                injection: Support.input([1, 17, 4], seed: 8806)
            )
            #expect(
                mixer.canInjectThenProject(
                    branch: wide.branch, hyper: wide.hyper, injection: wide.injection))
            Support.withEnvironment([Qwen4ExpHCFused.prefillEnvFlag: "0"]) {
                #expect(
                    !mixer.canInjectThenProject(
                        branch: wide.branch, hyper: wide.hyper, injection: wide.injection))
            }
            #expect(
                !mixer.canInjectThenProject(
                    branch: Support.input([2, 1, 2048], seed: 8807),
                    hyper: Support.input([2, 1, 8192], seed: 8808),
                    injection: Support.input([2, 1, 4], seed: 8809)))
            var c = Qwen4ExpTextConfiguration()
            c.hiddenSize = 2048
            c.hcLowrank = 256
            let final = Qwen4ExpGatedResidual(c, useCombine: false)
            #expect(!final.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
            Support.withEnvironment([Qwen4ExpHyperConnectionCompile.residualFusionEnvFlag: "0"]) {
                #expect(
                    !mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
            }
        }
    }
}
