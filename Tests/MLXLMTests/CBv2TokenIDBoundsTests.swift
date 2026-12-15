import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("CBv2 token id bounds", .serialized)
struct CBv2TokenIDBoundsTests {
    private static let rows = 128
    private static let int32Limit = Int(Int32.max) + 1

    private func engine(rows: Int?, model: any CBv2SteppableModel) -> EngineV2 {
        let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
        return EngineV2(
            model: model, layerKinds: layerKinds, backend: CBv2SchedMockBackend(),
            cacheProvider: CBv2SchedMockCacheProvider(layerKinds: layerKinds),
            sampler: CBv2GreedySampler(), admissionConfig: .init(watermarkFraction: 0),
            tokenTableRowCount: rows)
    }

    @Test("the bound is the smallest table, and never past what Int32 holds")
    func limit() throws {
        #expect(CBv2TokenIDBounds.limit(rowCounts: []) == Self.int32Limit)
        #expect(CBv2TokenIDBounds.limit(rowCounts: [262_144, 128]) == 128)
        #expect(CBv2TokenIDBounds.limit(rowCounts: [Int.max]) == Self.int32Limit)
        try CBv2TokenIDBounds.validate([0, Int(Int32.max)], limit: Self.int32Limit)
        #expect(throws: CBv2TokenIDOutOfRange(position: 0, limit: Self.int32Limit)) {
            try CBv2TokenIDBounds.validate([Self.int32Limit], limit: Self.int32Limit)
        }
    }

    @Test(
        "admission refuses an id outside the table before the model runs",
        arguments: [(Optional(128), -1), (128, 128), (nil, Int(Int32.max) + 1)])
    func refusals(rows: Int?, id: Int) async throws {
        let model = CBv2SchedScriptedModel(vocab: Self.rows)
        let engine = engine(rows: rows, model: model)
        let limit = rows ?? Self.int32Limit
        let refusal = CBv2TokenIDOutOfRange(position: 1, limit: limit)
        for maxTokens in [4, 0] {
            #expect(throws: refusal) {
                _ = try engine.submit(
                    CBv2Request(id: .init(1), promptTokens: [5, id], maxTokens: maxTokens))
            }
        }
        await #expect(throws: refusal) {
            _ = try await engine.submit(
                CBv2Request(id: .init(2), promptTokens: [5, id], maxTokens: 4),
                firstTokenDeadline: CBv2FirstTokenDeadlineAdmission(
                    deadline: ContinuousClock.now.advanced(by: .seconds(60)),
                    conservativePrefillTokensPerSecond: 1_000,
                    conservativeDecodeTokensPerSecond: 1_000))
        }
        #expect(model.forwardShapes.isEmpty)
        await engine.shutdown()
    }

    @Test("the last row of the table is admitted and served")
    func lastRowAdmitted() async throws {
        let model = CBv2SchedScriptedModel(vocab: Self.rows)
        let engine = engine(rows: Self.rows, model: model)
        let result = await cbv2SchedCollect(
            try engine.submit(CBv2Request(id: .init(3), promptTokens: [5, 127], maxTokens: 1)))
        #expect(result.finishReason == .length)
        #expect(result.tokens == [0])
        await engine.shutdown()
    }

    @Test("the engine takes the model's own table when it is smaller than the caller's")
    func modelStatedTable() async throws {
        let engine = engine(rows: 128, model: TableStatingModel(rows: 64))
        #expect(engine.tokenIDLimit == 64)
        await engine.shutdown()
    }

    @Test("tables are read by module key: input tables, untied heads, nothing else")
    func readByKey() {
        let untied = TableModule(head: 129)
        #expect(
            CBv2TokenTables.read(from: untied)
                == CBv2TokenTables(directRowCounts: [128], logitsWidth: 129))
        let tied = TableModule(head: nil)
        #expect(CBv2TokenTables.read(from: tied)?.logitsWidth == 128)
        #expect(CBv2TokenTables.read(from: Linear(4, 4)) == nil)
    }

    // MARK: Gemma 4

    @Test("ids outside the per-layer table read its row 0")
    func perLayerClamp() {
        let ids = MLXArray([-1, 0, 5, 63, 64, 1_000] as [Int32]).reshaped(1, 6)
        let mapped = Gemma4TextModelInner.perLayerTokenIDs(ids, rows: 64)
        #expect(mapped.asArray(Int32.self) == [0, 0, 5, 63, 0, 0])
    }

    @Test("a smaller per-layer table serves text and media as row 0 of a full table would")
    func smallerPerLayerTable() throws {
        MLXRandom.seed(0x9E_37)
        let small = Gemma4TextModel(try Self.gemmaConfig(perLayerRows: 64))
        eval(small)
        // The same weights, with every per-layer row past 64 a copy of row 0.
        let full = Gemma4TextModel(try Self.gemmaConfig(perLayerRows: 256))
        var parameters = small.parameters().flattened()
        let key = "model.embed_tokens_per_layer.weight"
        let index = try #require(parameters.firstIndex { $0.0 == key })
        let table = parameters[index].1
        let padding = repeated(table[0 ..< 1], count: 256 - 64, axis: 0)
        parameters[index] = (key, concatenated([table, padding], axis: 0))
        try full.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
        eval(full)

        #expect(small.cbv2TokenTables == CBv2TokenTables(directRowCounts: [256], logitsWidth: 256))
        let tokens = MLXArray([3, 200, 64, 255] as [Int32]).reshaped(1, 4)
        let text = (small(tokens, cache: nil), full(tokens, cache: nil))
        #expect(allClose(text.0, text.1).item(Bool.self))
        // Media: the placeholder (250) keeps its spliced embedding; only its
        // per-layer row changes.
        let placeholder = MLXArray([3, 250, 7] as [Int32]).reshaped(1, 3)
        let embedding = MLXRandom.normal([1, 3, 64])
        let media = (
            small.embeddingForward(placeholder, inputEmbedding: embedding, cache: nil),
            full.embeddingForward(placeholder, inputEmbedding: embedding, cache: nil)
        )
        #expect(allClose(media.0, media.1).item(Bool.self))
    }

    private static func gemmaConfig(perLayerRows: Int) throws -> Gemma4TextConfiguration {
        let json = """
            {"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,
             "intermediate_size":128,"num_attention_heads":2,"head_dim":32,
             "global_head_dim":32,"num_key_value_heads":1,"num_kv_shared_layers":0,
             "layer_types":["sliding_attention","full_attention"],
             "sliding_window":16,"final_logit_softcapping":30.0,"tie_word_embeddings":false,
             "vocab_size":256,"vocab_size_per_layer_input":\(perLayerRows),"rms_norm_eps":1e-6,
             "hidden_size_per_layer_input":8,"use_double_wide_mlp":false}
            """
        return try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(json.utf8))
    }
}

private final class TableModule: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embed_tokens_per_layer") var perLayer: Embedding
    @ModuleInfo(key: "pos_embed") var positions: Embedding
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(head: Int?) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: 128, dimensions: 4)
        _perLayer.wrappedValue = Embedding(embeddingCount: 64, dimensions: 4)
        _positions.wrappedValue = Embedding(embeddingCount: 16, dimensions: 4)
        _lmHead.wrappedValue = head.map { Linear(4, $0, bias: false) }
    }
}

private final class TableStatingModel: CBv2SteppableModel, CBv2TokenTableProviding {
    let cbv2TokenTables: CBv2TokenTables?

    init(rows: Int) {
        cbv2TokenTables = CBv2TokenTables(directRowCounts: [rows], logitsWidth: rows)
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        preconditionFailure("admission-only fixture")
    }
}
