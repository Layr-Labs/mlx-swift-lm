import MLX
import Testing
@testable import MLXLLM

struct LlamaPartialTests {
    @Test func twoStagesMatchWholeModel() throws {
        let model = LlamaModel(LlamaTPTests.config)
        let ids = MLXArray([Int32(1), 2, 3], [1, 3])
        let h = try model.callPartial(ids, layerRange: 0 ..< 1, applyEmbedding: true,
            applyNorm: false, applyHead: false)
        let out = try model.callPartial(h, layerRange: 1 ..< 2, applyEmbedding: false,
            applyNorm: true, applyHead: true)
        #expect(out.asData(access: .copy).data == model(ids, cache: nil).asData(access: .copy).data)
        #expect(throws: PipelineShardError.self) {
            try model.callPartial(ids, layerRange: 0 ..< 3, applyEmbedding: true,
                applyNorm: true, applyHead: true)
        }
    }
}
