// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM

final class Qwen4PrefillDenseGeometryTests: XCTestCase {
    private func layer(_ config: Qwen4ExpTextConfiguration, bits: Int) throws -> Qwen35GatedDeltaNet
    {
        let gdn = try withRandomState(MLXRandom.RandomState(seed: 42)) {
            Qwen35GatedDeltaNet(
                try config.qwen35BridgeConfiguration(), qkNormalization: .qwen4L2,
                outputGate: .sigmoid)
        }
        gdn.update(
            parameters: ModuleParameters.unflattened(
                gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: gdn, groupSize: 64, bits: bits)
        gdn.freeze()
        eval(gdn)
        return gdn
    }

    func testFlashNextDeclinesBeforeFusedProjection() throws {
        try XCTSkipUnless(Qwen4ExpPrefillDense.active)
        let config = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self,
            from: Data(Qwen4ExpConfigurationTests.embeddedFlashNextConfig.utf8)
        ).textConfig
        let gdn = try layer(config, bits: 6)
        XCTAssertEqual(gdn.hiddenSize, 2560)
        XCTAssertFalse(gdn.hasFusedInputProjection)
        try withError { error in
            Qwen4ExpPrefillDense.prepare(gdn: [gdn], attention: [])
            try error.check()
        }
        XCTAssertFalse(gdn.hasFusedInputProjection)
        let x = MLXArray.zeros([1, 4, gdn.hiddenSize], dtype: .bfloat16)
        let output = gdn.projectInputs(x, B: 1, S: 4)
        XCTAssertTrue(gdn.hasFusedInputProjection)
        XCTAssertEqual(output.qkv.shape, [1, 4, 10240])
        XCTAssertEqual(output.z.shape, [1, 4, 48, 128])
        XCTAssertEqual(output.b.shape, [1, 4, 48])
        XCTAssertEqual(output.a.shape, [1, 4, 48])
        eval(output.qkv, output.z, output.b, output.a)
    }

    func testMatchingInputWidthAloneDoesNotQualify() throws {
        try XCTSkipUnless(Qwen4ExpPrefillDense.active)
        var config = Qwen4ExpTextConfiguration()
        config.hiddenSize = 2048
        let gdn = try layer(config, bits: 8)
        Qwen4ExpPrefillDense.prepare(gdn: [gdn], attention: [])
        XCTAssertFalse(gdn.hasFusedInputProjection)
    }

    private func a3bConfig() -> Qwen4ExpTextConfiguration {
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        config.hiddenSize = 2048
        config.hiddenLayers = 40
        config.attentionHeads = 16
        config.linearNumValueHeads = 32
        return config
    }

    private func attention(_ config: Qwen4ExpTextConfiguration) -> Qwen4ExpAttention {
        let attention = withRandomState(MLXRandom.RandomState(seed: 43)) {
            Qwen4ExpAttention(config)
        }
        attention.update(
            parameters: ModuleParameters.unflattened(
                attention.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: attention, groupSize: 64, bits: 8)
        eval(attention)
        return attention
    }

    func testA3BServesBitExactDenseBanks() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(Qwen4ExpPrefillDense.active)
        let config = a3bConfig()
        let gdn = try layer(config, bits: 8)
        let attention = attention(config)
        let x = MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(42)).asType(.bfloat16)
        func project(_ layer: Qwen35GatedDeltaNet) -> [MLXArray] {
            let p = layer.projectInputs(x, B: 1, S: 512)
            return [p.qkv, p.z, p.b, p.a, Qwen4ExpAffineQMM.apply(attention.qProj, x)]
        }
        let stock = project(try layer(config, bits: 8))
        eval(stock)
        Qwen4ExpPrefillDense.prepare(gdn: [gdn], attention: [attention])
        defer { Qwen4ExpPrefillDense.prepare(gdn: [], attention: []) }
        XCTAssertTrue(gdn.hasFusedInputProjection)
        XCTAssertNotNil(Qwen4ExpPrefillDense.apply(attention.qProj, x))
        XCTAssertTrue(try Qwen4ExpGDNPrefill.sameBits(project(gdn), stock))
    }

    func testOnlyTheA3BSetsTheSharedKernelChoices() {
        let key = "DARKBLOOM_QWEN4_EXP_SHARED_PREPARE"
        func shared(_ type: String, _ environment: [String: String] = [:]) -> Bool {
            Qwen4ExpTextModel.preparesSharedKernels(modelType: type, environment: environment)
        }
        for value in [nil, "0", "1", "on"] {
            let environment = value.map { [key: $0] } ?? [:]
            XCTAssertTrue(shared("qwen4_moe", environment))
            XCTAssertTrue(shared("qwen4_moe_text", environment))
            XCTAssertEqual(shared("qwen4_exp", environment), value == "1")
            XCTAssertEqual(shared("qwen4_exp_text", environment), value == "1")
        }
    }

    /// A Flash-Next load beside a serving A3B must not take its prompt banks away.
    func testPreparingFlashNextKeepsTheA3BBanks() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(Qwen4ExpPrefillDense.active)
        try XCTSkipIf(Qwen4ExpTextModel.preparesSharedKernels(modelType: "qwen4_exp_text"))
        let config = a3bConfig()
        let gdn = try layer(config, bits: 8)
        let attention = attention(config)
        Qwen4ExpPrefillDense.prepare(gdn: [gdn], attention: [attention])
        defer { Qwen4ExpPrefillDense.prepare(gdn: [], attention: []) }
        let x = MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(42)).asType(.bfloat16)
        let before = try XCTUnwrap(Qwen4ExpPrefillDense.apply(attention.qProj, x))
        eval(before)

        // Tiny weights: what matters is which steps a load of each type runs.
        func prepareTiny(_ modelType: String) throws {
            var c = Qwen4ExpTextConfiguration()
            c.modelType = modelType
            c.hiddenSize = 64
            c.hiddenLayers = 1
            c.attentionHeads = 2
            c.kvHeads = 1
            c.headDim = 32
            c.vocabularySize = 64
            c.maxPositionEmbeddings = 256
            c.fullAttentionInterval = 1
            c.layerTypes = ["qwen_sparse_attention"]
            c.hcCount = 2
            c.hcLowrank = 8
            c.pleLayerIds = []
            c.pleEmbedDim = 64
            c.indexerNHeads = 2
            c.indexerKVHeads = 1
            c.indexerHeadDim = 16
            c.indexerBudget = 16
            c.indexerCompressRatio = 4
            c.numExperts = 1
            c.numExpertsPerTok = 1
            c.sharedExpertIntermediateSize = 64
            c.moeIntermediateSize = 64
            c.mropeSection = [2, 1, 1]
            c.partialRotaryFactor = 0.25
            let model = Qwen4ExpTextModel(c)
            eval(model.parameters())
            try model.prepare()
        }
        try prepareTiny("qwen4_exp_text")
        let after = try XCTUnwrap(Qwen4ExpPrefillDense.apply(attention.qProj, x))
        XCTAssertTrue(try Qwen4ExpGDNPrefill.sameBits([after], [before]))
        // Another A3B load still replaces them.
        try prepareTiny("qwen4_moe_text")
        XCTAssertNil(Qwen4ExpPrefillDense.apply(attention.qProj, x))
    }
}
