//
//  Gemma4.swift
//  mlx-swift-lm
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma4.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

/// Configuration for the `"gemma4"` model_type.
/// This is a thin wrapper around `Gemma4TextConfiguration` that handles the
/// nested `text_config` structure from HuggingFace model configs.
public struct Gemma4Configuration: Codable, Sendable {
    var modelType: String = "gemma4"
    var textConfig: Gemma4TextConfiguration
    var vocabSize: Int = 262144

    /// The text tower's configuration with the root's vocabulary size and
    /// quantization merged in, as `Gemma4Model` builds it.
    public var textConfiguration: Gemma4TextConfiguration { textConfig }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case vocabSize = "vocab_size"
    }

    enum QuantizationCodingKeys: String, CodingKey {
        case quantization
        case quantizationConfig = "quantization_config"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let quantizationContainer = try decoder.container(keyedBy: QuantizationCodingKeys.self)
        let rootPerLayerQuantization = (try? BaseConfiguration(from: decoder))?.perLayerQuantization
        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4"
        self.vocabSize = try container.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 262144

        // If text_config is present, decode from it; otherwise treat entire config as text config
        if let textConfig = try container.decodeIfPresent(
            Gemma4TextConfiguration.self, forKey: .textConfig)
        {
            self.textConfig = textConfig
            // Propagate vocab_size into text config
            self.textConfig.vocabSize = self.vocabSize
        } else {
            self.textConfig = try Gemma4TextConfiguration(from: decoder)
        }

        let quantization =
            try quantizationContainer.decodeIfPresent(
                Gemma4WeightQuantizationMetadata.self, forKey: .quantization)
            ?? quantizationContainer.decodeIfPresent(
                Gemma4WeightQuantizationMetadata.self, forKey: .quantizationConfig)
        if let rootPerLayerQuantization {
            self.textConfig.mergeQuantization(rootPerLayerQuantization)
        } else if let quantization {
            self.textConfig.quantizationBits = quantization.bits
            self.textConfig.quantizationGroupSize = quantization.groupSize
            self.textConfig.quantizationMode = quantization.mode ?? .affine
        }
    }
}

// MARK: - Model

public class Gemma4Model: Module, LLMModel, KVCacheDimensionProvider {
    public var vocabularySize: Int { languageModel.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    /// The text model, exposed at `@_spi(GemmaEncoder)` scope.
    ///
    /// This is the type the model factory actually produces for `gemma4_unified`, so an
    /// encoder-style client tap cannot reach `Gemma4TextModel` without it — exposing only
    /// the inner types is not sufficient for a real load path.
    @ModuleInfo(key: "language_model") @_spi(GemmaEncoder) public var languageModel: Gemma4TextModel

    /// Public accessor for the inner text model (needed by MTP speculative
    /// decoding which calls `Gemma4TextModel.forwardForMTP` directly).
    public var textModel: Gemma4TextModel { languageModel }

    public init(_ config: Gemma4Configuration) {
        self._languageModel.wrappedValue = Gemma4TextModel(config.textConfig)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = [String: MLXArray]()
        for (key, value) in weights {
            var k = key

            // Strip "model." prefix
            let startsWithModel = k.hasPrefix("model.")
            k = k.replacingOccurrences(of: "model.", with: "", options: .anchored)

            // Skip vision/audio weights. `vision_embedder` is the gemma4_unified
            // (12B) encoder-free vision module; without it, loading a multimodal
            // gemma4_unified checkpoint (e.g. mlx-community/gemma-4-12B-it-4bit)
            // through the text path fails with `Unhandled keys ["vision_embedder"]`.
            if k.hasPrefix("vision_tower") || k.hasPrefix("multi_modal_projector")
                || k.hasPrefix("audio_tower") || k.hasPrefix("embed_audio")
                || k.hasPrefix("embed_vision") || k.hasPrefix("vision_embedder")
            {
                continue
            }

            if !startsWithModel {
                sanitized[k] = value
                continue
            }

            // Remap language_model keys
            if k.hasPrefix("language_model") {
                k = k.replacingOccurrences(
                    of: "language_model.", with: "language_model.model.", options: .anchored)
            }

            sanitized[k] = value
        }

        return languageModel.sanitize(weights: sanitized)
    }

    public func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        languageModel.newCache(parameters: parameters)
    }
}

// MARK: - LoRA

extension Gemma4Model: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.loraLayers
    }
}

extension Gemma4Model: CBv2HistoricalAttentionCheckpointProviding {
    public var cbv2RequiresHistoricalPrefillGrid: Bool {
        textModel.cbv2RequiresHistoricalPrefillGrid
    }

    public var cbv2SupportsHistoricalAttentionCheckpoint: Bool {
        textModel.cbv2SupportsHistoricalAttentionCheckpoint
    }
}

extension Gemma4Model: CBv2ModelCapabilityProviding {
    public var cbv2Capabilities: CBv2ModelCapabilities { languageModel.cbv2Capabilities }
}

extension Gemma4Model: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool { languageModel.cbv2WakesIdleEngine }
    public var cbv2IdleWakeLongBackoff: Bool { languageModel.cbv2IdleWakeLongBackoff }
    public var cbv2IdleWakeCoalesce: Bool { languageModel.cbv2IdleWakeCoalesce }
}

/// The text-factory `gemma4` wrapper takes certified-token offers through its
/// text tower (`Gemma4TextModel`), whose `applyLMHead` fulfills them.
extension Gemma4Model: CBv2CertifiedTokenModel {
    public var cbv2SupportsCertifiedTokens: Bool { languageModel.cbv2SupportsCertifiedTokens }
    public var cbv2CertifiedVocabularySize: Int { languageModel.cbv2CertifiedVocabularySize }
    public func cbv2WarmCertifiedTokens() { languageModel.cbv2WarmCertifiedTokens() }
}

// MARK: - Chat conventions

extension Gemma4Model {
    public var toolCallFormat: ToolCallFormat? { .gemma4 }
}
