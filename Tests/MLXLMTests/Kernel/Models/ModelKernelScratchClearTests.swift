import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// The MiMo, DeepseekV4, TurboQuant, ParoQuant and ModelOpt weight-only
    /// kernels zero their threadgroup arrays before the threadgroup exits.
    struct ModelKernelScratchClearTests {
        @Test(arguments: [
            ("MiMo decode add RMS", MiMoV26DecodeKernels.addSource),
            ("MiMo decode combine RMS", MiMoV26DecodeKernels.combineSource),
            ("MiMo decode router", MiMoV26DecodeRouter.source),
            ("MiMo decode rows pass 2", MiMoV26DecodeRowsMetalSources.pass2),
            ("MiMo split-key pass 1", MiMoV26SplitKeyAttentionMetalSources.pass1),
            ("DeepseekV4 HC collapse", deepseekV4HCSinkhornCollapseSource),
            ("Turbo encode", TurboQuantMetalKernels.fusedEncodeSource),
            ("Turbo WHT encode", TurboQuantMetalKernels.fusedEncodeWHTSource),
            ("Turbo scaled pack", TurboQuantMetalKernels.fusedQuantizePackScaledSource),
            ("Turbo flash single pass", TurboQuantMetalKernels.turboFlashSinglePassSource),
            ("Turbo flash pass 2 rotation", TurboQuantMetalKernels.turboFlashPass2FusedRotSource),
            (
                "Paro simdgroup rotation",
                simdgroupMetalSource(
                    rowsPerTile: 4, krot: 8, elementType: "half", elementType4: "half4")
            ),
            (
                "Paro generic rotation",
                genericMetalSource(rowsPerTile: 4, groupSize: 64, krot: 8, elementType: "half")
            ),
            ("ModelOpt weight-only matrix", ModelOptWeightOnlyNVFP4RowExact.matrixSource),
        ])
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, body)
        }

        /// The single-pass flash kernel declares its array inside a branch on a
        /// template constant, so the clear sits inside the same branch.
        @Test func flashSinglePassClearsInsideTheRotationBranch() throws {
            let body = TurboQuantMetalKernels.turboFlashSinglePassSource
            let branch = try #require(body.range(of: "if (ApplyRotation != 0) {"))
            let otherwise = try #require(
                body.range(of: "} else {", range: branch.upperBound ..< body.endIndex))
            let clear = try #require(body.range(of: "threadgroup_clear("))
            #expect(branch.upperBound < clear.lowerBound && clear.upperBound < otherwise.lowerBound)
        }
    }
}
