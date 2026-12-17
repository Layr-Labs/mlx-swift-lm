import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Every Qwen4 checkpoint with a vision config loads through the VLM factory
/// as `MLXVLM.Qwen4Exp`; production wraps it, like the text wrappers, in
/// `CBv2SteppableLanguageModelAdapter` and the provider reads some answers off
/// the loaded model itself. Built from one miniature configuration, every
/// wrapper production can serve (`Qwen4ExpModel`, `Qwen4ExpTextModel`, and
/// `MLXVLM.Qwen4Exp` with and without a vision tower) must give the engine and
/// the provider the same answer to every question they ask, and each wrapper's
/// MTP target must be its own text tower. `Qwen4VLMParityGuardTests` checks the
/// conformances themselves from the sources, without a GPU.
final class Qwen4VLMServedParityTests: XCTestCase {

    // MARK: - The wrappers

    /// The miniature GDN + QSA target (`Qwen4NativeCheckpointEngineTests`), without PLE rows.
    private func textConfiguration(modelType: String) -> Qwen4ExpTextConfiguration {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = modelType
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
        c.pleLayerIds = []
        c.pleEmbedDim = 64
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
        c.mtpNumHiddenLayers = 1
        return c
    }

    private func configuration(modelType: String) -> Qwen4ExpConfiguration {
        var c = Qwen4ExpConfiguration(textConfig: textConfiguration(modelType: modelType))
        c.modelType = modelType
        return c
    }

    /// A Qwen3-VL tower whose merger lands on the text hidden size.
    private func vision() throws -> Qwen3VLConfiguration.VisionConfiguration {
        let object: [String: Any] = [
            "model_type": "qwen4_exp", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
            "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "num_position_embeddings": 4,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
        ]
        return try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object))
    }

    /// Every wrapper production serves Qwen4 through, the LLM factory's first.
    private func wrappers(modelType: String) throws -> [(name: String, model: any LanguageModel)] {
        let vlmText = Qwen4ExpVLMConfiguration(text: configuration(modelType: modelType))
        let vlmVision = Qwen4ExpVLMConfiguration(
            text: configuration(modelType: modelType), visionConfiguration: try vision())
        let withTower = MLXVLM.Qwen4Exp(vlmVision)
        XCTAssertTrue(withTower.servesVision)
        return [
            ("MLXLLM.Qwen4ExpModel", Qwen4ExpModel(configuration(modelType: modelType))),
            (
                "MLXLLM.Qwen4ExpTextModel",
                Qwen4ExpTextModel(textConfiguration(modelType: modelType))
            ),
            ("MLXVLM.Qwen4Exp (no tower)", MLXVLM.Qwen4Exp(vlmText)),
            ("MLXVLM.Qwen4Exp (vision tower)", withTower),
        ]
    }

    // MARK: - What the engine reads through the adapter

    struct Auxiliary: Equatable {
        let bytesPerToken: Int, allocationCount: Int, tokenGranularity: Int, tokenPadding: Int
        let partitioned: Bool
    }

    private static func auxiliary(_ specs: [CBv2AuxiliaryAllocationSpec]?) -> [Auxiliary]? {
        specs?.map {
            Auxiliary(
                bytesPerToken: $0.bytesPerToken, allocationCount: $0.allocationCount,
                tokenGranularity: $0.tokenGranularity, tokenPadding: $0.tokenPadding,
                partitioned: $0.partitioned)
        }
    }

    struct EngineAnswers: Equatable {
        var capabilities: CBv2ModelCapabilities
        var recurrentStateSpec: CBv2RecurrentStateSpec?
        var positionAxisCount: Int?
        var supportsPositionedForwarding: Bool
        var supportsPackedPrefill: Bool
        var supportsPackedMultimodalPrefill: Bool
        var causalPositionRequirement: CBv2CausalPositionRequirement
        var supportsMultimodalPrefill: Bool
        var supportsCausalMultimodalPrefill: Bool
        var supportsBidirectionalMultimodalPrefill: Bool
        var deepstackLayerCount: Int
        var mtpCaptureLayers: CBv2MTPCaptureLayers?
        var supportsRequestStatefulMTP: Bool
        var supportsCapturedVerifyWindow: Bool
        var mtpPolicyTopTwoAvailable: Bool
        var requestScopedMediaFallback: Bool
        var supportsCertifiedTokens: Bool
        var certifiedVocabularySize: Int
        var decodeCommandBufferLimits: String?
        var speculativeCommandBufferLimits: String?
        var completeCheckpointKVDTypes: [DType]?
        var qwen4CheckpointGeometries: [CBv2Qwen4CheckpointGeometry]?
        var requiresHistoricalPrefillGrid: Bool
        var supportsHistoricalAttentionCheckpoint: Bool
        var targetAuxiliaryAllocationSpecs: [Auxiliary]?
    }

    private static func engineAnswers(_ adapter: CBv2SteppableLanguageModelAdapter) -> EngineAnswers
    {
        EngineAnswers(
            capabilities: adapter.cbv2Capabilities,
            recurrentStateSpec: adapter.recurrentStateSpec,
            positionAxisCount: adapter.cbv2PositionAxisCount,
            supportsPositionedForwarding: adapter.supportsPositionedForwarding,
            supportsPackedPrefill: adapter.supportsPackedPrefill,
            supportsPackedMultimodalPrefill: adapter.supportsPackedMultimodalPrefill,
            causalPositionRequirement: adapter.causalPositionRequirement,
            supportsMultimodalPrefill: adapter.supportsMultimodalPrefill,
            supportsCausalMultimodalPrefill: adapter.supportsMultimodalPrefill(attention: .causal),
            supportsBidirectionalMultimodalPrefill: adapter.supportsMultimodalPrefill(
                attention: .bidirectionalSpans),
            deepstackLayerCount: adapter.deepstackLayerCount,
            mtpCaptureLayers: adapter.mtpCaptureLayers,
            supportsRequestStatefulMTP: adapter.supportsRequestStatefulMTP,
            supportsCapturedVerifyWindow: adapter.supportsCapturedVerifyWindow,
            mtpPolicyTopTwoAvailable: adapter.cbv2MTPPolicyTopTwoAvailable,
            requestScopedMediaFallback: adapter.supportsRecurrentRequestScopedMediaFallback,
            supportsCertifiedTokens: adapter.cbv2SupportsCertifiedTokens,
            certifiedVocabularySize: adapter.cbv2CertifiedVocabularySize,
            decodeCommandBufferLimits: adapter.decodeCommandBufferLimits.map {
                String(describing: $0)
            },
            speculativeCommandBufferLimits: adapter.speculativeCommandBufferLimits.map {
                String(describing: $0)
            },
            completeCheckpointKVDTypes: adapter.cbv2CompleteCheckpointKVDTypes,
            qwen4CheckpointGeometries: adapter.cbv2Qwen4CheckpointGeometries,
            requiresHistoricalPrefillGrid: adapter.cbv2RequiresHistoricalPrefillGrid,
            supportsHistoricalAttentionCheckpoint: adapter
                .cbv2SupportsHistoricalAttentionCheckpoint,
            targetAuxiliaryAllocationSpecs: auxiliary(adapter.cbv2TargetAuxiliaryAllocationSpecs))
    }

    // MARK: - What the provider and the loaders read off the model

    struct ModelAnswers: Equatable {
        var layerKinds: [CBv2LayerKind]?
        var kvHeads: [Int]?
        var batchedAttentionEnabled: Bool?
        var maximumBatchRows: Int?
        var batchesByDefault: Bool?
        var targetAuxiliaryAllocationSpecs: [Auxiliary]?
        var completeCheckpointKVDTypes: [DType]?
        var pleResidency: Qwen4ExpPLEResidencyMode?
        var needsIncrementalCheckpointMaterialization: Bool?
        var skipWholeShardPrefetch: Bool?
        var genericGenerationRefusal: String?
    }

    /// The concrete dispatch the provider does (`ProductionModelAdapter`,
    /// `SlotSizingSnapshot`), and the casts it and the factories make.
    private static func modelAnswers(_ model: any LanguageModel) -> ModelAnswers {
        let layerKinds: [CBv2LayerKind]? =
            switch model {
            case let qwen as Qwen4ExpModel: qwen.cbv2LayerKinds
            case let qwen as Qwen4ExpTextModel: qwen.cbv2LayerKinds
            case let qwen as MLXVLM.Qwen4Exp: qwen.cbv2LayerKinds
            default: nil
            }
        let batch = model as? any CBv2Qwen4BatchCapabilityConfiguring
        var refusal: String?
        do {
            try (model as? any GenericGenerationValidating)?.validateGenericGeneration()
        } catch {
            refusal = String(describing: error)
        }
        return ModelAnswers(
            layerKinds: layerKinds,
            kvHeads: (model as? any KVCacheDimensionProvider)?.kvHeads,
            batchedAttentionEnabled: batch?.cbv2Qwen4BatchedAttentionEnabled,
            maximumBatchRows: batch?.cbv2Qwen4MaximumBatchRows,
            batchesByDefault: batch?.cbv2Qwen4BatchesByDefault,
            targetAuxiliaryAllocationSpecs: auxiliary(
                (model as? any CBv2TargetAuxiliaryAllocationProviding)?
                    .cbv2TargetAuxiliaryAllocationSpecs),
            completeCheckpointKVDTypes: (model as? any CBv2CompleteCheckpointKVTypeProviding)?
                .cbv2CompleteCheckpointKVDTypes,
            pleResidency: (model as? any Qwen4ExpPLEResidencyReporting)?.pleResidency,
            needsIncrementalCheckpointMaterialization: (model
                as? any IncrementalCheckpointMaterializing)?
                .needsIncrementalCheckpointMaterialization,
            skipWholeShardPrefetch: (model as? any CheckpointWeightLoadFiltering)?
                .skipWholeShardPrefetch,
            genericGenerationRefusal: refusal)
    }

    /// Which of the protocols the engine, the provider and the loaders cast to a wrapper answers.
    private static func conformances(_ model: any LanguageModel) -> [String: Bool] {
        [
            "CBv2ModelCapabilityProviding": model is any CBv2ModelCapabilityProviding,
            "CBv2RecurrentLanguageModelForwardable": model
                is any CBv2RecurrentLanguageModelForwardable,
            "CBv2PositionedRecurrentLanguageModelForwardable":
                model is any CBv2PositionedRecurrentLanguageModelForwardable,
            "CBv2PositionedRecurrentEmbeddingForwardable": model
                is any CBv2PositionedRecurrentEmbeddingForwardable,
            "CBv2EmbeddingForwardable": model is any CBv2EmbeddingForwardable,
            "CBv2RecurrentLanguageModelPrefillForwardable":
                model is any CBv2RecurrentLanguageModelPrefillForwardable,
            "CBv2LanguageModelPrefillForwardable": model is any CBv2LanguageModelPrefillForwardable,
            "CBv2RecurrentMTPForwardable": model is any CBv2RecurrentMTPForwardable,
            "CBv2RecurrentCaptureMTPForwardable": model is any CBv2RecurrentCaptureMTPForwardable,
            "CBv2RecurrentPrefillHiddenForwardable": model
                is any CBv2RecurrentPrefillHiddenForwardable,
            "CBv2RecurrentMTPRequestScopedMediaFallback": model
                is any CBv2RecurrentMTPRequestScopedMediaFallback,
            "CBv2MTPForwardable": model is any CBv2MTPForwardable,
            "CBv2MTPPolicyTopTwoProviding": model is any CBv2MTPPolicyTopTwoProviding,
            "CBv2CertifiedTokenModel": model is any CBv2CertifiedTokenModel,
            "CBv2PositionAxisProviding": model is any CBv2PositionAxisProviding,
            "CBv2DecodeCommandBufferLimitsProviding": model
                is any CBv2DecodeCommandBufferLimitsProviding,
            "CBv2CompleteCheckpointKVTypeProviding": model
                is any CBv2CompleteCheckpointKVTypeProviding,
            "CBv2Qwen4CheckpointGeometryProviding": model
                is any CBv2Qwen4CheckpointGeometryProviding,
            "CBv2HistoricalAttentionCheckpointProviding": model
                is any CBv2HistoricalAttentionCheckpointProviding,
            "CBv2TargetAuxiliaryAllocationProviding": model
                is any CBv2TargetAuxiliaryAllocationProviding,
            "CBv2Qwen4BatchCapabilityConfiguring": model is any CBv2Qwen4BatchCapabilityConfiguring,
            "CBv2CausalPositionRequirementProviding": model
                is any CBv2CausalPositionRequirementProviding,
            "Qwen4ExpMTPTargeting": model is any Qwen4ExpMTPTargeting,
            "Qwen4ExpPLEResidencyReporting": model is any Qwen4ExpPLEResidencyReporting,
            "Qwen4ExpExternalPLEValidating": model is any Qwen4ExpExternalPLEValidating,
            "Qwen4ExpExternalPLEReleasing": model is any Qwen4ExpExternalPLEReleasing,
            "GenericGenerationValidating": model is any GenericGenerationValidating,
            "IncrementalCheckpointMaterializing": model is any IncrementalCheckpointMaterializing,
            "CheckpointWeightLoadFiltering": model is any CheckpointWeightLoadFiltering,
            "QuantizationPolicyReceiving": model is any QuantizationPolicyReceiving,
            "QuantizationPathAliasing": model is any QuantizationPathAliasing,
            "KVCacheDimensionProvider": model is any KVCacheDimensionProvider,
        ]
    }

    // MARK: - Tests

    func testEveryServedWrapperGivesTheTextModelPathsAnswers() throws {
        for modelType in ["qwen4_moe", "qwen4_exp"] {
            let served = try wrappers(modelType: modelType)
            let reference = served[0]
            let referenceEngine = Self.engineAnswers(
                CBv2SteppableLanguageModelAdapter(reference.model))
            let referenceModel = Self.modelAnswers(reference.model)
            let referenceConformances = Self.conformances(reference.model)
            XCTAssertNotNil(referenceModel.layerKinds, modelType)
            XCTAssertTrue(referenceConformances["CBv2RecurrentMTPForwardable"] == true, modelType)
            for wrapper in served.dropFirst() {
                let label = "\(wrapper.name) vs \(reference.name), \(modelType)"
                XCTAssertEqual(
                    Self.engineAnswers(CBv2SteppableLanguageModelAdapter(wrapper.model)),
                    referenceEngine,
                    "engine answers through the adapter: \(label)")
                XCTAssertEqual(
                    Self.modelAnswers(wrapper.model), referenceModel,
                    "provider and loader answers: \(label)")
                let conformances = Self.conformances(wrapper.model)
                for (proto, expected) in referenceConformances.sorted(by: { $0.key < $1.key }) {
                    XCTAssertEqual(conformances[proto], expected, "\(proto): \(label)")
                }
            }
        }
    }

    /// The engine binds the MTP drafter to `mtpTargetIdentity`, and the
    /// provider builds the assistant on `Qwen4ExpMTPTargeting`: both must be
    /// the wrapper's own text tower, never the wrapper.
    func testEachWrappersMTPTargetIsItsOwnTextTower() throws {
        for modelType in ["qwen4_moe", "qwen4_exp"] {
            for wrapper in try wrappers(modelType: modelType) {
                let label = "\(wrapper.name), \(modelType)"
                let targeting = try XCTUnwrap(wrapper.model as? any Qwen4ExpMTPTargeting, label)
                let tower = targeting.qwen4ExpTextTarget
                let adapter = CBv2SteppableLanguageModelAdapter(wrapper.model)
                XCTAssertEqual(adapter.mtpTargetIdentity, ObjectIdentifier(tower), label)
                if !(wrapper.model is Qwen4ExpTextModel) {
                    XCTAssertNotEqual(
                        adapter.mtpTargetIdentity, ObjectIdentifier(wrapper.model as AnyObject),
                        label)
                }
            }
        }
    }
}
