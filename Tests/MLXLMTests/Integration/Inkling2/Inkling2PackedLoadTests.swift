// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// The image wrapper builds the coded attention tiles while it loads: what the first answer would
/// otherwise build, under the same keys, and nothing while the switch is off.
@Suite(.serialized, .tags(.integration))
struct Inkling2PackedLoadTests {
    /// Real widths (hidden 2,304), few layers, no vision tower. Not evaluated, as the loader
    /// prepares it.
    static func model() throws -> Inkling2VLM {
        var configuration = Inkling2TinyVLM.configuration
        configuration["vision_config"] = nil
        var text = try #require(configuration["text_config"] as? [String: Any])
        text["hidden_size"] = 2_304
        // Tiles take rows by eights in every part, so the head count is Inkling 2 Mini's.
        text["num_attention_heads"] = 24
        text["num_key_value_heads"] = 24
        text["head_dim"] = 96
        configuration["text_config"] = text
        let model = Inkling2VLM(
            try SyntheticModel.configuration(Inkling2VLMConfiguration.self, configuration))
        SyntheticModel.randomize(model, seed: 21)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map {
                    (
                        $0.0,
                        $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                            ? $0.1.asType(.bfloat16) : $0.1
                    )
                }))
        return model
    }

    private func with<T>(_ tilesOnly: Bool, _ body: () throws -> T) rethrows -> T {
        try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
            try Inkling2BytesProjection.$prefillUnembedOverride.withValue(false) {
                try Inkling2BytesProjection.$tilesOnlyOverride.withValue(tilesOnly, operation: body)
            }
        }
    }

    @Test func loadingBuildsWhatTheFirstAnswerWould() throws {
        let model = try Self.model()
        let layers = model.languageModel.model.layers
        defer { Inkling2BytesProjection.invalidate(model.languageModel.model) }
        let before = Inkling2BytesProjection.residentBytes()
        try with(true) { try model.prepare() }
        let loaded = Inkling2BytesProjection.residentBytes()
        #expect(loaded.tiles > before.tiles)
        #expect(loaded.rows == before.rows && loaded.singles == before.singles)
        #expect(model.languageModel.codedTileBytes == loaded.tiles - before.tiles)
        eval(model)

        for (index, layer) in layers.enumerated() {
            // The order of a step's own segments, written out once more.
            let attention = layer.attention
            var inputs = [
                attention.queryProjection.weight, attention.relativeLinear.weight,
                attention.sinkProjection.weight, attention.outputGate.weight,
                attention.keyProjection.weight,
            ]
            if layer.isFull {
                let keys = try #require(
                    attention.keyConvolution as? Inkling2DynamicShortConvolution)
                let values = try #require(
                    attention.valueConvolution as? Inkling2DynamicShortConvolution)
                inputs += [
                    keys.weightProjection, attention.valueProjection.weight,
                    values.weightProjection,
                ]
            } else {
                inputs.append(attention.valueProjection.weight)
            }
            let output = attention.outputProjection.weight
            try with(true) {
                #expect(Inkling2BytesProjection.hasTilesOnly(inputs), "inputs of layer \(index)")
                #expect(Inkling2BytesProjection.hasTilesOnly([output]), "output of layer \(index)")
                let x =
                    (MLXRandom.normal([2, 2_304], key: MLXRandom.key(UInt64(40 + index))) * 0.5)
                    .asType(.bfloat16)
                let segments = inputs.map { Inkling2Kernels.Segment(input: 0, weight: $0) }
                let coded = try #require(
                    Inkling2BytesProjection.segmentedProduct([x], segments, outType: .bfloat16))
                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        Inkling2Kernels.segmentedProduct([x], segments, outType: .bfloat16)
                    })
                eval(coded, raw)
                #expect(
                    all(coded.view(dtype: .uint16) .== raw.view(dtype: .uint16)).item(Bool.self),
                    "product of layer \(index)")
            }
        }
        // The products found their banks; none was built a second time.
        let used = Inkling2BytesProjection.residentBytes()
        #expect(used.tiles == loaded.tiles && used.rows == loaded.rows)
        #expect(used.singles == loaded.singles)

        try with(true) { try model.prepare() }
        #expect(Inkling2BytesProjection.residentBytes().tiles == loaded.tiles, "prepared twice")
    }

    /// The banks hold the weights they were built from, so they have to go with the model.
    @Test func unloadingFreesTheTiles() throws {
        let before = Inkling2BytesProjection.residentBytes()
        var model: Inkling2VLM? = try Self.model()
        try with(true) { try model?.prepare() }
        #expect(Inkling2BytesProjection.residentBytes().tiles > before.tiles)
        model = nil
        let after = Inkling2BytesProjection.residentBytes()
        #expect(after.tiles == before.tiles && after.rows == before.rows)
    }

    @Test func nothingIsBuiltWithoutTheSwitch() throws {
        let model = try Self.model()
        let before = Inkling2BytesProjection.residentBytes()
        try with(false) { try model.prepare() }
        try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
            try Inkling2BytesProjection.$tilesOnlyOverride.withValue(true) { try model.prepare() }
        }
        let after = Inkling2BytesProjection.residentBytes()
        #expect(after.rows == before.rows && after.tiles == before.tiles)
        #expect(after.singles == before.singles)
        #expect(model.languageModel.codedTileBytes == 0)
    }
}
