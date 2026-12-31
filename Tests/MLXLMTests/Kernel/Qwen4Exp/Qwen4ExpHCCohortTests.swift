// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// The mixers of six, eight, nine and twelve rows in one pass over the weights.
    @Suite(.serialized)
    struct Qwen4ExpHCCohortTests {
        typealias Support = Qwen4ExpKernelSupport

        @Test func offUnlessAskedFor() {
            #expect(
                Qwen4ExpHCCohort.enabledInProcess
                    == (Qwen4ExpEnvironment.processSnapshot[Qwen4ExpHCCohort.environmentKey] == "1")
            )
            #expect(Qwen4ExpHCCohort.widths.allSatisfy { $0 % Qwen4ExpHCCohort.chunk($0) == 0 })
        }

        /// A load checks no row count the joint windows can't have.
        @Test func checksOnlyTheWindowsInUse() {
            #expect(Qwen4ExpHCCohort.checked(largerWindows: []) == [6, 8, 9, 12])
            #expect(Qwen4ExpHCCohort.checked(largerWindows: [6]) == [6])
            #expect(Qwen4ExpHCCohort.checked(largerWindows: [6, 8, 9]) == [6, 8, 9])
        }

        /// Every request of a group gets the bits it gets alone, from every mixer of four layers,
        /// and the group really took the new launches.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func everyRequestKeepsItsBits() throws {
            let model = try Qwen4ExpTwoRequestTests.madeUpModel()
            let mixers = model.model.layers.flatMap {
                [$0.attnHyperConnection, $0.mlpHyperConnection]
            }
            #expect(mixers.allSatisfy { ($0.cohort != nil) == Qwen4ExpHCCohort.enabledInProcess })
            try Qwen4ExpHCCohort.$override.withValue(true) {
                Qwen4ExpHCCohort.prepare(mixers)
                for mixer in mixers {
                    #expect(mixer.cohort?.launches.keys.sorted() == Qwen4ExpHCCohort.checked())
                }
                for (requests, width) in [(3, 2), (2, 3), (4, 2), (2, 4), (3, 3), (3, 4), (4, 3)] {
                    let tokens = MLXArray.zeros([requests, width], dtype: .int32)
                    for (index, mixer) in mixers.enumerated() {
                        let seed = UInt64(1000 * requests + 100 * width + 3 * index)
                        let hyper = Support.input([requests, width, 8192], seed: seed)
                        let branch = Support.input([requests, width, 2048], seed: seed + 1)
                        let injection =
                            (sigmoid(Support.input([requests, width, 4], seed: seed + 2)) * 2)
                            .asType(.bfloat16)
                        let served = Qwen4ExpHCCohort.servedByRows[requests * width] ?? 0
                        let direct = try #require(
                            mixer.cohort?.apply(
                                mixer, hyper: hyper, branch: branch, inject: injection))
                        let shared = mixer.injectThenProject(
                            branch: branch, hyper: hyper, injection: injection)
                        #expect(
                            (Qwen4ExpHCCohort.servedByRows[requests * width] ?? 0) >= served + 2)
                        eval(direct.0, direct.1, direct.2, shared.0, shared.1, shared.2)
                        for (a, b) in [
                            (direct.0, shared.0), (direct.1, shared.1), (direct.2, shared.2),
                        ] {
                            #expect(Support.bitPatterns(a) == Support.bitPatterns(b))
                        }
                        for row in 0 ..< requests {
                            let r = row ..< row + 1
                            let alone = model.withVerifyWindow(tokens[r]) {
                                let out = mixer.injectThenProject(
                                    branch: branch[r], hyper: hyper[r], injection: injection[r])
                                eval(out.0, out.1, out.2)
                                return out
                            }
                            for (name, a, b) in [
                                ("hidden", shared.0, alone.0), ("mixed", shared.1, alone.1),
                                ("injection", shared.2, alone.2),
                            ] {
                                #expect(
                                    Support.bitPatterns(a[r]) == Support.bitPatterns(b),
                                    "\(name), mixer \(index), request \(row) of \(requests) x \(width)"
                                )
                            }
                        }
                    }
                }
                // Other shapes keep the launches they have.
                let (four, wide) = (
                    Support.input([2, 2, 8192], seed: 5), Support.input([2, 2, 2048], seed: 6)
                )
                #expect(
                    mixers[0].cohort?.apply(
                        mixers[0], hyper: four, branch: wide,
                        inject: MLXArray.ones([2, 2, 4], dtype: .bfloat16)) == nil)
            }
            // Off again: nothing is taken, whatever was prepared.
            let hyper = Support.input([3, 2, 8192], seed: 7)
            #expect(
                Qwen4ExpHCCohort.$override.withValue(false) {
                    mixers[0].cohort?.apply(
                        mixers[0], hyper: hyper, branch: Support.input([3, 2, 2048], seed: 8),
                        inject: MLXArray.ones([3, 2, 4], dtype: .bfloat16)) == nil
                })
            Memory.clearCache()
        }

        /// The check at load refuses a launch that leaves out the pending injection.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func theCheckSeesAWrongLaunch() throws {
            let model = try Qwen4ExpTwoRequestTests.madeUpModel()
            let mixer = model.model.layers[0].mlpHyperConnection
            let right = Qwen4ExpHCCohort.prepare(rows: 6, weightType: mixer.hcNorm.weight.dtype)
            let wrong = Qwen4ExpHCCohort.Launches(
                rows: 6, weightType: right.weightType,
                norm: Qwen4ExpHCFused.normKernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("WT", right.weightType), ("H", 2048),
                        ("RESIDUAL", false),
                    ],
                    grid: (512, 4, 6), threadGroup: (512, 1, 1),
                    outputShapes: [[1, 6, 8192], [1, 6, 8192]],
                    outputDTypes: [.bfloat16, .bfloat16]),
                project: right.project, up: right.up)
            #expect(try withError { try Qwen4ExpHCCohort.agrees(right, mixer, seed: 11, $0) })
            #expect(
                (try? withError { try Qwen4ExpHCCohort.agrees(wrong, mixer, seed: 11, $0) }) != true
            )
            Memory.clearCache()
        }
    }
}
