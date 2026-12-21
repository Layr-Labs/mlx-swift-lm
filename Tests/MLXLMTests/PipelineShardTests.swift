import Testing
@testable import MLXLLM

struct PipelineShardTests {
    @Test func rankMapping() throws {
        #expect(throws: PipelineShardError.self) { try PipelineShardRange(start: 2, end: 2, totalLayers: 4) }
        let tail = try PipelineShardRange(start: 2, end: 4, totalLayers: 4)
        #expect(tail.localKey("model.layers.2.mlp.weight", tied: true) == "layers.0.mlp.weight")
        #expect(tail.localKey("model.layers.1.mlp.weight", tied: true) == nil)
        #expect(tail.localKey("model.embed_tokens.weight", tied: false) == nil)
        #expect(tail.localKey("model.embed_tokens.weight", tied: true) == "embed_tokens.weight")
        #expect(tail.localKey("lm_head.weight", tied: false) == "lm_head.weight")
    }
}
