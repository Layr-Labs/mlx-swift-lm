import Foundation
import MLX
import MLXNN

@testable import MLXLLM
@testable import MLXLMCommon

/// Generated miniature checkpoint, with real packed mmap PLE tensors. No
/// external artifact, environment override or production numerical baseline.
enum Qwen4FactoryFixture {
    static func configuration(splitNgramParts: Int = 1) -> Qwen4ExpTextConfiguration {
        var c = Qwen4ExpTextConfiguration()
        c.hiddenSize = 64
        c.hiddenLayers = 2
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 512
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = [1]
        c.pleEmbedDim = 128
        c.pleConvKernelSize = 3
        c.ngramSize = 3
        c.headsPerNgram = 2
        c.ngramVocabSizeBase = 17
        c.makeNgramVocabSizeDivisibleBy = 8
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.eosTokenId = [0]
        c.splitNgramParts = splitNgramParts
        return c
    }

    /// `modelType` is the top-level `model_type`. `quantization` adds a
    /// `quantization` block, which a memory-resident load needs to quantize
    /// the packed n-gram shards (the only tensors with scales).
    static func write(
        to directory: URL, modelType: String = "qwen4_exp", splitNgramParts: Int = 1,
        quantization: Bool = false
    ) throws {
        var c = configuration(splitNgramParts: splitNgramParts)
        // The A3B dense prefill capture projects 2048-wide inputs at load time.
        // Keep the tiny vocabulary and PLE shards for the residency comparison.
        if modelType == "qwen4_moe" { c.hiddenSize = 2048 }
        var config = Qwen4ExpConfiguration(textConfig: c)
        config.modelType = modelType
        MLXRandom.seed(8319)
        let model = Qwen4ExpModel(config, pleResidency: .ssd)
        var weights = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map {
                ($0.0, $0.1.asType(.bfloat16))
            })
        let tables = Qwen4ExpNGramTables(c, pleIndex: 0)
        for (index, rows) in tables.shardSizes.enumerated() {
            let values = MLXRandom.normal([rows, tables.headEmbedDim]).asType(.bfloat16)
            let (weight, scales, biases) = quantized(values, groupSize: 32, bits: 4)
            let prefix =
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.\(index)"
            weights[prefix + ".weight"] = weight
            weights[prefix + ".scales"] = scales
            weights[prefix + ".biases"] = biases
        }
        var json = try jsonObject(JSONEncoder().encode(config))
        if quantization { json["quantization"] = ["group_size": 32, "bits": 4] }
        try JSONSerialization.data(withJSONObject: json)
            .write(to: directory.appendingPathComponent("config.json"))
        let shard = "model.safetensors"
        try save(arrays: weights, url: directory.appendingPathComponent(shard))
        try JSONSerialization.data(withJSONObject: [
            "weight_map":
                Dictionary(uniqueKeysWithValues: weights.keys.map { ($0, shard) })
        ])
        .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        let processor =
            #"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"processor_class":"Qwen3VLProcessor","image_processor_type":"Qwen2VLImageProcessorFast"}"#
        try Data(processor.utf8).write(
            to: directory.appendingPathComponent("preprocessor_config.json"))
    }

    private static func jsonObject(_ data: Data) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CocoaError(.coderReadCorrupt)
        }
        return object
    }

    struct Loader: TokenizerLoader {
        var fail = false
        enum Failure: Error { case tokenizer }
        func load(from directory: URL) async throws -> any Tokenizer {
            if fail { throw Failure.tokenizer }
            return TestTokenizer(vocabularySize: 64)
        }
    }
}
