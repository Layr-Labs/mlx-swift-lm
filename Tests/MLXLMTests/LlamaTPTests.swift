import MLX
import Testing
@testable import MLXLLM

struct LlamaTPTests {
    static let config = LlamaConfiguration(
        hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128,
        attentionHeads: 8, rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 4)

    @Test func partitionsReassemble() throws {
        #expect(throws: LlamaModelTP.Failure.self) { try LlamaModelTP(Self.config, rank: 0, world: 3) }
        let ranks = try (0 ..< 2).map { try LlamaModelTP(Self.config, rank: $0, world: 2) }
        let w = MLXArray(0 ..< 64).reshaped(8, 8)
        for (key, axis) in [("q_proj.weight", 0), ("down_proj.scales", 1), ("o_proj.biases", 1)] {
            let parts = try ranks.map { try $0.shard(key: key, value: w) }
            #expect(concatenated(parts, axis: axis).asArray(Int32.self) == w.asArray(Int32.self))
        }
    }
}
