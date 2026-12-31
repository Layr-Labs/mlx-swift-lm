// Copyright © 2026 Eigen Labs.

import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpWidePromptFusionTests: XCTestCase {
    func testWideSharedPartitions() {
        for (rows, expected) in [(512, 4), (513, 2), (1024, 2)] {
            XCTAssertEqual(
                CBv2Qwen4SharedGateUp.partitions(
                    rows: rows, outputs: 512, inputs: 2048, groupSize: 128), expected)
        }
    }

    func testWideSharedMatchesUnfusedAndResets() throws {
        guard Device.defaultDevice().deviceType == .gpu, Qwen4ExpHCPrefillNax.available,
            Qwen4ExpPrefillShared.fuses, Qwen4ExpFusions.isEnabled,
            Qwen4ExpSharedSwiGLU.enabled()
        else { throw XCTSkip("Shared gate/up requires NAX") }
        let mlp = withRandomState(MLXRandom.RandomState(seed: 43)) {
            Qwen3NextMLP(dimensions: 2048, hiddenDimensions: 512)
        }
        mlp.update(
            parameters: ModuleParameters.unflattened(
                mlp.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: mlp, groupSize: 128, bits: 8)
        let flag = Qwen4ExpPrefillShared.wideFlag
        Qwen4ExpEnvironment.$modelSnapshot.withValue(.init([flag: "1"])) {
            Qwen4ExpPrefillShared.preCheckWide([mlp], modelType: "qwen4_moe_text")
        }
        XCTAssertNotNil(mlp.qwen4WideSharedStream)
        for rows in [512, 1024] + Array(stride(from: 257, to: 1024, by: 7)) {
            let x = Qwen4ExpPromptProbe.rows(
                rows, columns: 2048, key: MLXRandom.key(UInt64(rows)), scale: 1,
                special: true, atEnd: true)
            let got = try XCTUnwrap(Qwen4ExpPrefillShared.act(mlp, x))
            let expected = Qwen35DecodeFusions.siluMultiply(mlp.gateProj(x), mlp.upProj(x))
            XCTAssertTrue(try Qwen4ExpGDNPrefill.sameBits([got], [expected]), "rows=\(rows)")
        }
        Qwen4ExpEnvironment.$modelSnapshot.withValue(.init([flag: "0"])) {
            Qwen4ExpPrefillShared.preCheckWide([mlp], modelType: "qwen4_moe_text")
        }
        XCTAssertNil(mlp.qwen4WideSharedStream)
    }

    func testSpecialRowsPreserveBFloatBits() {
        let x = Qwen4ExpPromptProbe.rows(
            8, columns: 2, key: MLXRandom.key(41), scale: 1, special: true)
        let bits = x.view(dtype: .uint16).asArray(UInt16.self)
        XCTAssertEqual(
            stride(from: 0, to: 14, by: 2).map { bits[$0] },
            [0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1])
    }

    func testPromptNormMatchesRMSAndFloatGate() throws {
        guard Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            Qwen4ExpGDNGatedNorm.promptEnabled, Qwen4ExpFusions.isEnabled
        else { throw XCTSkip("Prompt norm unavailable") }
        let weight = MLXRandom.normal([128], key: MLXRandom.key(42)).asType(.bfloat16)
        guard Qwen4ExpGDNGatedNorm.preCheckPrompt(weight: weight, eps: 1e-6, valueHeads: 32)
        else { return XCTFail("Prompt comparison declined") }
        for rows in [480, 481, 512, 1101, 2048, 2049] {
            let x = MLXRandom.normal([1, rows, 32, 128], key: MLXRandom.key(UInt64(rows)))
                .asType(.bfloat16)
            let result = Qwen4ExpGDNGatedNorm.applyPrompt(
                out: x, gate: x, weight: weight, eps: 1e-6)
            if rows == 480 || rows == 2049 {
                XCTAssertNil(result)
                continue
            }
            let expected = Qwen4ExpFusions.gatedNormFinish(
                MLXFast.rmsNorm(x, weight: weight, eps: 1e-6), x)
            let got = try XCTUnwrap(result)
            XCTAssertTrue(try Qwen4ExpGDNPrefill.sameBits([got], [expected]), "rows=\(rows)")
        }
    }
}
