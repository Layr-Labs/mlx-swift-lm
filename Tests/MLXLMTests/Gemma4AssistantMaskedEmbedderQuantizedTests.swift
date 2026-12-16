// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// Regression pin for the MLXLLM drafter's masked head on a quantized E-series
/// checkpoint: `embed_tokens` is a `QuantizedEmbedding` whose `.weight` is
/// packed `[vocab, hidden*bits/32]`. The head must gather through the embedding
/// module so quantized rows are dequantized before the hidden-state product.
@Suite("Gemma4MaskedEmbedder quantized tied embedding")
struct Gemma4AssistantMaskedEmbedderQuantizedTests {
    private func makeEmbedder(
        hiddenSize: Int, vocabSize: Int, numCentroids: Int, topK: Int
    ) throws -> Gemma4MaskedEmbedder {
        let embedder = Gemma4MaskedEmbedder(
            hiddenSize: hiddenSize,
            numCentroids: numCentroids,
            topK: topK,
            vocabSize: vocabSize
        )
        let tokenOrdering = MLXArray((0 ..< vocabSize).map { Int32($0) })
        let centroidWeight = MLXArray.zeros([numCentroids, hiddenSize])
        eval(tokenOrdering, centroidWeight)
        embedder.setTestWeights(
            centroidsWeight: centroidWeight, tokenOrdering: tokenOrdering)
        return embedder
    }

    @Test("quantized tied embedding gathers through the module")
    func quantizedTiedEmbeddingMatchesDequantizedRows() throws {
        let (h, v, c, k) = (64, 128, 8, 2)
        let vsc = v / c
        let n = k * vsc
        let embedder = try makeEmbedder(
            hiddenSize: h, vocabSize: v, numCentroids: c, topK: k)

        let hidden = (MLXArray(0 ..< h).asType(.float32) * 0.01 - 0.3)
            .reshaped([1, 1, h])
        let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.001 - 0.05)
            .reshaped([v, h])
        let quantized = QuantizedEmbedding(weight: lmHead, groupSize: 64, bits: 4)
        eval(hidden, lmHead, quantized)

        let logits = embedder(hiddenStates: hidden, tiedEmbedding: quantized)
        #expect(logits.shape == [1, 1, v])
        let flat = logits.reshaped([v])

        let dequantized = quantized(MLXArray(0 ..< v))
        let reference = matmul(hidden, dequantized.swappedAxes(-1, -2)).reshaped([v])
        eval(flat, reference)

        let maskValue = flat.min()
        let selected = flat .!= maskValue
        #expect(selected.sum().item(Int.self) == n)
        let agree = MLX.where(selected, abs(flat - reference) .< 1e-3, MLXArray(true))
        #expect(agree.all().item(Bool.self))
    }

    @Test("dense tied embedding matches the dense-weight head")
    func denseTiedEmbeddingMatchesDenseHead() throws {
        let (h, v, c, k) = (64, 128, 8, 2)
        let vsc = v / c
        let n = k * vsc
        let embedder = try makeEmbedder(
            hiddenSize: h, vocabSize: v, numCentroids: c, topK: k)

        let hidden = (MLXArray(0 ..< h).asType(.float32) * 0.01 - 0.3)
            .reshaped([1, 1, h])
        let lmHead = (MLXArray(0 ..< (v * h)).asType(.float32) * 0.001 - 0.05)
            .reshaped([v, h])
        let embedding = Embedding(weight: lmHead)
        eval(hidden, lmHead, embedding)

        let viaModule = embedder(hiddenStates: hidden, tiedEmbedding: embedding)
        let viaWeight = embedder(hiddenStates: hidden, lmHeadWeight: lmHead)
        #expect(viaModule.shape == [1, 1, v])
        #expect(viaModule.shape == viaWeight.shape)
        #expect(viaModule.asData(access: .copy).data == viaWeight.asData(access: .copy).data)

        let reference = matmul(hidden, lmHead.swappedAxes(-1, -2)).reshaped([v])
        let flat = viaModule.reshaped([v])
        let maskValue = flat.min()
        let selected = flat .!= maskValue
        #expect(selected.sum().item(Int.self) == n)
        let agree = MLX.where(selected, abs(flat - reference) .< 1e-4, MLXArray(true))
        #expect(agree.all().item(Bool.self))
    }

    @Test("quantized ordered drafter forward keeps full-vocab logits")
    func quantizedOrderedDrafterForward() throws {
        let json = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 64,
                "use_ordered_embeddings": true,
                "num_centroids": 8,
                "centroid_intermediate_top_k": 2,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "head_dim": 32,
                    "global_head_dim": 32,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 4,
                    "sliding_window": 64,
                    "attention_k_eq_v": false,
                    "final_logit_softcapping": null,
                    "tie_word_embeddings": true,
                    "vocab_size": 64,
                    "vocab_size_per_layer_input": 64,
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false,
                    "layer_types": [
                        "sliding_attention", "sliding_attention",
                        "sliding_attention", "full_attention"
                    ]
                }
            }
            """
        let config = try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(json.utf8))
        let drafter = try Gemma4AssistantDraftModel(config: config)
        let dense = MLXRandom.normal([64, 64], key: MLXRandom.key(7))
        let quantized = QuantizedEmbedding(weight: dense, groupSize: 64, bits: 4)
        #expect(quantized.weight.shape == [64, 8])
        drafter.model.update(
            modules: ModuleChildren.unflattened([("embed_tokens", quantized as Module)]))
        eval(drafter)

        func kv() -> (MLXArray, MLXArray) {
            (
                MLXArray.ones([1, 1, 8, 32], dtype: .float32) * 0.1,
                MLXArray.ones([1, 1, 8, 32], dtype: .float32) * 0.2
            )
        }
        let sharedKV = Gemma4SharedKV(fullAttention: kv(), slidingAttention: kv())
        let inputs = MLXArray.zeros([1, 1, 128], dtype: .float32)
        let (lastHidden, logits) = drafter(
            inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(8))
        #expect(lastHidden.shape == [1, 1, 64])
        #expect(logits.shape == [1, 1, 64])
        #expect(MLX.abs(logits).max().item(Float.self).isFinite)
    }
}
