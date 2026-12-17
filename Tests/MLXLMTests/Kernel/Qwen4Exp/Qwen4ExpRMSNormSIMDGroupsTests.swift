import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `Qwen4ExpRMSNormKernel`'s `simdGroups` launch (`qwen4_moe`,
    /// `DARKBLOOM_QWEN4_RMSNORM_SG`): rows of 1,024 values or more on the real
    /// SIMD groups of MLX's reduction must give today's one-SIMD-group
    /// launch's bits, and the MLX expression's, for every covered width,
    /// group count, dtype, row count and stride.
    @Suite(.serialized)
    struct Qwen4ExpRMSNormSIMDGroupsTests {

        /// Bit patterns (2-byte types widened, FP32 as is).
        static func bits(_ a: MLXArray) -> [UInt32] {
            eval(a)
            if a.dtype == .float32 {
                return a.view(dtype: .uint32).asArray(UInt32.self)
            }
            return a.view(dtype: .uint16).asArray(UInt16.self).map(UInt32.init)
        }

        /// The x views a norm reads: contiguous, the tail of a wider row (a
        /// split view), a strided head slice, and a transposed layout whose
        /// last axis is strided. `[lead..., width]` each.
        static func views(lead: [Int], width: Int, dtype: DType, magnitude: Float, seed: UInt64)
            -> [(String, MLXArray)]
        {
            let rows = lead.reduce(1, *)
            return withRandomState(MLXRandom.RandomState(seed: seed)) {
                let wide = (MLXRandom.normal(lead + [2 * width + 3]) * magnitude).asType(dtype)
                let heads = (MLXRandom.normal(lead + [3, width]) * magnitude).asType(dtype)
                let transposed = (MLXRandom.normal([width, rows]) * magnitude).asType(dtype)
                    .transposed().reshaped(lead + [width])
                var spread = (MLXRandom.normal(lead + [width]) * magnitude)
                // Values from 1e-6 to 1e4 in one row (1e2 for FP16's range).
                let top = Float(dtype == .float16 ? 2 : 4)
                spread =
                    spread
                    * MLX.pow(
                        MLXArray(Float(10)),
                        MLXRandom.uniform(
                            low: Float(-6), high: top, lead + [width]))
                return [
                    ("contiguous", (MLXRandom.normal(lead + [width]) * magnitude).asType(dtype)),
                    ("split", wide[.ellipsis, (width + 3)...]),
                    ("head slice", heads[.ellipsis, 1, 0...]),
                    ("transposed", transposed),
                    ("spread", spread.asType(dtype)),
                    ("zeros", MLXArray.zeros(lead + [width], dtype: dtype)),
                ]
            }
        }

        /// Every covered width (1,024 to 4,096 take the new launch; 128 to 512
        /// keep one SIMD group), ungrouped and four groups, BF16 / FP16 / FP32,
        /// decode, verify, multirow and long row counts.
        @Test(arguments: [128, 256, 512, 1_024, 2_048, 4_096])
        func simdGroupsKeepTheOneSimdGroupBits(_ dimensions: Int) throws {
            #expect(Qwen4ExpRMSNormKernel.covers(dimensions))
            var mismatches = 0
            var checked = 0
            for groups in [1, 4] {
                let width = groups * dimensions
                for dtype in [DType.bfloat16, .float16, .float32] {
                    let leads: [[Int]] =
                        dtype == .bfloat16
                        ? [[1], [1, 1], [3], [1, 7], [8, 1], [5, 8], [40]]
                        : [[1], [3]]
                    for (l, lead) in leads.enumerated() {
                        let rows = lead.reduce(1, *) * groups
                        guard rows <= Qwen4ExpRMSNormKernel.maxRows else { continue }
                        for magnitude in [Float(1e-3), 1, 60] {
                            let weight = withRandomState(
                                MLXRandom.RandomState(seed: UInt64(5_100 + dimensions + groups))
                            ) { (MLXRandom.normal([width]) * 0.3).asType(.bfloat16) }
                            let seed =
                                UInt64(5_200 + dimensions + 10 * groups + 100 * l)
                                + UInt64(magnitude * 7)
                            for (name, x) in Self.views(
                                lead: lead, width: width, dtype: dtype, magnitude: magnitude,
                                seed: seed)
                            {
                                let label =
                                    "D=\(dimensions) G=\(groups) \(dtype) lead=\(lead) m=\(magnitude) \(name)"
                                let (today, wide) = Qwen4ExpRMSNormKernel.$enabledOverride
                                    .withValue(true) {
                                        (
                                            Qwen4ExpRMSNormKernel.apply(
                                                x, weight: weight, eps: 1e-6,
                                                groupSize: groups > 1 ? dimensions : nil),
                                            Qwen4ExpRMSNormKernel.apply(
                                                x, weight: weight, eps: 1e-6,
                                                groupSize: groups > 1 ? dimensions : nil,
                                                simdGroups: true)
                                        )
                                    }
                                guard let today, let wide else {
                                    mismatches += 1
                                    Issue.record("no launch: \(label)")
                                    continue
                                }
                                checked += 1
                                if wide.shape != today.shape || wide.dtype != today.dtype
                                    || Self.bits(wide) != Self.bits(today)
                                {
                                    mismatches += 1
                                    Issue.record("simd groups != one simd group: \(label)")
                                }
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            #expect(checked > 0)
            #expect(mismatches == 0)
        }

        /// The launch also matches the module's MLX expression (FP32 weights
        /// too), routed through `Qwen4ExpRMSNorm(simdGroups: true)` at the A3B
        /// shapes: the PLE / HC-mixer norms (4 groups of 2,048) and the MTP
        /// hidden-width norm (2,048), decode, verify and 2,048 rows.
        @Test
        func moduleRouteMatchesTheExpression() throws {
            let shapes: [(width: Int, group: Int?)] = [(8_192, 2_048), (2_048, nil)]
            for (index, (width, group)) in shapes.enumerated() {
                for weightType in [DType.bfloat16, .float32] {
                    for lead in [[1, 1], [1, 5], [8, 1], [512, 1]] {
                        let norm = Qwen4ExpRMSNorm(
                            dimensions: width, eps: 1e-6, groupSize: group, simdGroups: true)
                        let (x, weight) = withRandomState(
                            MLXRandom.RandomState(seed: UInt64(5_900 + index * 10 + lead[0]))
                        ) {
                            (
                                (MLXRandom.normal(lead + [width]) * 3).asType(.bfloat16),
                                (MLXRandom.normal([width]) * 0.3).asType(weightType)
                            )
                        }
                        norm.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
                        let routed = Qwen4ExpRMSNormKernel.$enabledOverride.withValue(true) {
                            norm(x)
                        }
                        let reference = norm.expression(x)
                        #expect(
                            Self.bits(routed) == Self.bits(reference),
                            "width \(width) group \(String(describing: group)) \(weightType) lead \(lead)"
                        )
                    }
                }
            }
            Memory.clearCache()
        }

        @Test
        func simdGroupsSwitchAndModelGate() {
            let key = Qwen4ExpRMSNormKernel.simdGroupsEnvironmentKey
            #expect(key == "DARKBLOOM_QWEN4_RMSNORM_SG")
            #expect(Qwen4ExpRMSNormKernel.simdGroupsEnabled(environment: [:]))
            #expect(Qwen4ExpRMSNormKernel.simdGroupsEnabled(environment: [key: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpRMSNormKernel.simdGroupsEnabled(environment: [key: off]), "\(off)")
            }
            for modelType in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(
                    Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: modelType, enabled: true))
                #expect(
                    !Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: modelType, enabled: false))
            }
            for modelType in ["qwen4_exp", "qwen4_exp_text", "qwen3_5_moe", "qwen3_next"] {
                #expect(
                    !Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: modelType, enabled: true))
            }
            #expect(!Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: nil, enabled: true))
            // The default module keeps today's launch.
            #expect(!Qwen4ExpRMSNorm(dimensions: 2_048, eps: 1e-6).simdGroups)
        }
    }
}
