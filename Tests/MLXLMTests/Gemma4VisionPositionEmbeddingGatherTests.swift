import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXVLM

@Suite("Gemma 4 vision position embedding gather", .serialized)
struct Gemma4VisionPositionEmbeddingGatherTests {

    private func tinyVisionConfig() throws -> Gemma4VisionConfig {
        let json = """
            {
              "hidden_size": 16,
              "intermediate_size": 32,
              "num_hidden_layers": 1,
              "num_attention_heads": 2,
              "num_key_value_heads": 2,
              "head_dim": 8,
              "rms_norm_eps": 1e-6,
              "patch_size": 2,
              "position_embedding_size": 8,
              "default_output_length": 4,
              "pooling_kernel_size": 2,
              "standardize": false,
              "use_clipped_linears": false,
              "rope_parameters": { "rope_theta": 100.0 }
            }
            """
        return try JSONDecoder().decode(Gemma4VisionConfig.self, from: Data(json.utf8))
    }

    private func oneHot(_ indices: MLXArray, numClasses: Int) -> MLXArray {
        (expandedDimensions(indices, axis: -1) .== MLXArray(0 ..< Int32(numClasses)))
            .asType(.float32)
    }

    private func expectExact(_ actual: MLXArray, _ expected: MLXArray, _ label: String) {
        eval(actual, expected)
        #expect(actual.shape == expected.shape, "\(label): shape")
        #expect(actual.dtype == expected.dtype, "\(label): dtype")
        let equal = allClose(actual, expected, rtol: 0, atol: 0)
        eval(equal)
        #expect(equal.item(Bool.self), "\(label): values")
    }

    @Test("switch defaults on and honors kill-switch")
    func switchParsing() {
        let key = Gemma4VisionPositionEmbeddingGather.environmentKey
        #expect(key == "DARKBLOOM_GEMMA4_VISION_POS_GATHER")
        for word in [nil, "", " ", "1", "true", "TRUE", " yes ", "On"] {
            #expect(Gemma4VisionPositionEmbeddingGather.parse(word))
        }
        for word in ["0", "false", "no", "off", " FALSE ", "Off\n"] {
            #expect(!Gemma4VisionPositionEmbeddingGather.parse(word))
        }
        Gemma4VisionPositionEmbeddingGather.$enabledOverride.withValue(false) {
            #expect(!Gemma4VisionPositionEmbeddingGather.isEnabled)
        }
        Gemma4VisionPositionEmbeddingGather.$enabledOverride.withValue(true) {
            #expect(Gemma4VisionPositionEmbeddingGather.isEnabled)
        }
    }

    @Test("gather equals the one-hot matmul for in-range, out-of-range and padded positions")
    func gatherMatchesOneHotMatmul() {
        let posCount = 11
        let hidden = 16
        let batch = 2
        let patches = 6
        let rawPositions: [Int32] = [
            0, 0, 3, 5, 10, 2, -1, 4, 2, 2, 11, 0,
            7, 10, 1, 1, 4, 9, 10, 10, -1, -1, 0, 3,
        ]
        let padFlags: [Bool] = [
            false, true, false, true, false, false,
            true, false, false, false, false, false,
        ]
        let patchPos = MLXArray(rawPositions).reshaped(batch, patches, 2)
        let padPos = MLXArray(padFlags).reshaped(batch, patches)
        for dtype in [DType.float32, .float16, .bfloat16] {
            let posTable = MLXArray(
                (0 ..< 2 * posCount * hidden).map { Float($0) * 0.0625 - 3.0 }
            )
            .reshaped(2, posCount, hidden)
            .asType(dtype)
            let oh = oneHot(patchPos, numClasses: posCount)
                .transposed(0, 2, 1, 3).asType(posTable.dtype)
            var expected = matmul(oh, posTable).sum(axis: 1)
            expected = MLX.where(
                expandedDimensions(padPos, axis: -1),
                MLXArray(Float(0), dtype: expected.dtype), expected)
            let actual = Gemma4VisionPositionEmbeddingGather.positionEmbedding(
                patchPos: patchPos, padPos: padPos, posTable: posTable)
            expectExact(actual, expected, "\(dtype)")
        }
    }

    @Test("vision tower output is bit-identical with the switch off and on")
    func towerMatchesParentAcrossGrids() throws {
        let config = try tinyVisionConfig()
        MLXRandom.seed(20_261_216)
        let tower = Gemma4VisionTower(config)
        let cases: [(batch: Int, height: Int, width: Int)] = [
            (1, 4, 4),
            (1, 8, 8),
            (2, 4, 4),
        ]
        for item in cases {
            let pixels = MLXArray(
                (0 ..< item.batch * 3 * item.height * item.width).map {
                    Float($0 % 17) / 17.0
                }
            )
            .reshaped(item.batch, 3, item.height, item.width)
            let parent = Gemma4VisionPositionEmbeddingGather.$enabledOverride.withValue(false) {
                tower(pixels)
            }
            let gathered = Gemma4VisionPositionEmbeddingGather.$enabledOverride.withValue(true) {
                tower(pixels)
            }
            expectExact(
                gathered, parent,
                "B=\(item.batch) H=\(item.height) W=\(item.width)")
        }
    }
}
