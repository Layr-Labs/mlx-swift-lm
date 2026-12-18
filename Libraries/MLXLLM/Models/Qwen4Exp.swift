// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Native Qwen 3.8 Next / Qwen4-Exp text family (`qwen4_exp` / `qwen4_exp_text`).
// Source of truth: Fusion `mlx_vlm/models/qwen4_exp/` (language.py, config.py).
// This is not a wrap of `qwen3_5`. Instant cache / keepwarm stay out.
// N-gram PLE remains packed on SSD; hardware-tier qualification is separate.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

struct Qwen4CheckpointPolicy {
    let grid: Bool
    let dualTier: Bool
    let tailCodec: Bool
    let trim: Bool
    let shortPrime: Bool
    let restoreHostHistory: Bool

    init(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) {
        let qualified = Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
        func enabled(_ key: String) -> Bool {
            qualified && Qwen4ExpInexactOptIn.isEnabled(key, environment: environment)
        }
        grid = enabled("DARKBLOOM_QWEN4_CHECKPOINT_GRID")
        dualTier = enabled("DARKBLOOM_QWEN4_CHECKPOINT_DUAL_TIER")
        tailCodec = enabled("DARKBLOOM_QWEN4_MTP_TAIL_V2")
        trim = tailCodec && enabled("DARKBLOOM_QWEN4_MTP_TRIM_BACKLOG")
        shortPrime = enabled("DARKBLOOM_QWEN4_MTP_SHORT_PRIME")
        restoreHostHistory = enabled("DARKBLOOM_QWEN4_MTP_RESTORE_HOST")
    }
}

public struct Qwen4ExpTextConfiguration: Codable, Sendable {
    public var modelType: String = "qwen4_exp_text"
    public var hiddenSize: Int = 2560
    public var hiddenLayers: Int = 48
    public var attentionHeads: Int = 24
    public var kvHeads: Int = 2
    public var headDim: Int = 256
    public var linearNumValueHeads: Int = 48
    public var linearNumKeyHeads: Int = 16
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearConvKernelDim: Int = 4
    public var rmsNormEps: Float = 1e-6
    public var vocabularySize: Int = 248_320
    public var maxPositionEmbeddings: Int = 262_144
    public var tieWordEmbeddings: Bool = false
    public var attentionBias: Bool = false
    public var fullAttentionInterval: Int = 4
    public var layerTypes: [String] = []
    public var hcCount: Int = 4
    public var hcLowrank: Int = 320
    public var pleLayerIds: [Int] = []
    public var pleEmbedDim: Int = 2560
    public var pleConvKernelSize: Int = 4
    public var ngramSize: Int = 3
    public var headsPerNgram: Int = 8
    public var ngramVocabSizeBase: Int = 20_000_000
    public var makeNgramVocabSizeDivisibleBy: Int = 128
    public var splitNgramParts: Int = 128
    public var indexerNHeads: Int = 4
    public var indexerKVHeads: Int = 1
    public var indexerHeadDim: Int = 128
    public var indexerBudget: Int = 2048
    public var indexerCompressRatio: Int = 4
    public var outputGateType: String = "sigmoid"
    public var numExperts: Int = 512
    public var numExpertsPerTok: Int = 10
    public var sharedExpertIntermediateSize: Int = 640
    public var moeIntermediateSize: Int = 640
    public var normTopkProb: Bool = true
    public var ropeTheta: Float = 10_000_000
    public var partialRotaryFactor: Float = 0.25
    public var mropeSection: [Int] = [11, 11, 10]
    public var eosTokenId: [Int] = []
    public var mtpNumHiddenLayers: Int = 0
    public var seed: Int = Qwen4ExpNGramGeometry.defaultSeed

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case pleLayerIds = "ple_layer_ids"
        case pleEmbedDim = "ple_embed_dim"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case makeNgramVocabSizeDivisibleBy = "make_ngram_vocab_size_divisible_by"
        case splitNgramParts = "split_ngram_parts"
        case indexerNHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case outputGateType = "output_gate_type"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopkProb = "norm_topk_prob"
        case ropeParameters = "rope_parameters"
        case eosTokenId = "eos_token_id"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case seed
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp_text"
        hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2560
        hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 48
        attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 24
        kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 2
        headDim = try container.decodeIfPresent(Int.self, forKey: .headDim) ?? 256
        linearNumValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 48
        linearNumKeyHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        linearKeyHeadDim = try container.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
        linearValueHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        linearConvKernelDim =
            try container.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 248_320
        maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 262_144
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        hcCount = try container.decodeIfPresent(Int.self, forKey: .hcCount) ?? 4
        hcLowrank = try container.decodeIfPresent(Int.self, forKey: .hcLowrank) ?? 320
        pleLayerIds = try container.decodeIfPresent([Int].self, forKey: .pleLayerIds) ?? []
        pleEmbedDim = try container.decodeIfPresent(Int.self, forKey: .pleEmbedDim) ?? hiddenSize
        pleConvKernelSize = try container.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        ngramSize = try container.decodeIfPresent(Int.self, forKey: .ngramSize) ?? 3
        headsPerNgram = try container.decodeIfPresent(Int.self, forKey: .headsPerNgram) ?? 8
        ngramVocabSizeBase =
            try container.decodeIfPresent(Int.self, forKey: .ngramVocabSizeBase) ?? 20_000_000
        makeNgramVocabSizeDivisibleBy =
            try container.decodeIfPresent(Int.self, forKey: .makeNgramVocabSizeDivisibleBy) ?? 128
        splitNgramParts = try container.decodeIfPresent(Int.self, forKey: .splitNgramParts) ?? 128
        indexerNHeads = try container.decodeIfPresent(Int.self, forKey: .indexerNHeads) ?? 4
        indexerKVHeads = try container.decodeIfPresent(Int.self, forKey: .indexerKVHeads) ?? 1
        indexerHeadDim = try container.decodeIfPresent(Int.self, forKey: .indexerHeadDim) ?? 128
        indexerBudget = try container.decodeIfPresent(Int.self, forKey: .indexerBudget) ?? 2048
        indexerCompressRatio =
            try container.decodeIfPresent(Int.self, forKey: .indexerCompressRatio) ?? 4
        outputGateType =
            try container.decodeIfPresent(String.self, forKey: .outputGateType) ?? "sigmoid"
        _ = try recurrentOutputGate(codingPath: decoder.codingPath)
        numExperts = try container.decodeIfPresent(Int.self, forKey: .numExperts) ?? 512
        numExpertsPerTok = try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 10
        sharedExpertIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 640
        moeIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 640
        normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        mtpNumHiddenLayers =
            try container.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0
        seed =
            try container.decodeIfPresent(Int.self, forKey: .seed)
            ?? Qwen4ExpNGramGeometry.defaultSeed

        if let rope = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)
        {
            ropeTheta = rope["rope_theta"]?.asFloat() ?? 10_000_000
            partialRotaryFactor = rope["partial_rotary_factor"]?.asFloat() ?? 0.25
            mropeSection = rope["mrope_section"]?.asInts() ?? [11, 11, 10]
        }

        if let eos = try container.decodeIfPresent(IntOrIntArray.self, forKey: .eosTokenId) {
            eosTokenId = eos.values
        }

        if layerTypes.isEmpty {
            layerTypes = (0 ..< hiddenLayers).map { index in
                (index + 1) % fullAttentionInterval == 0
                    ? "qwen_sparse_attention" : "linear_attention"
            }
        } else {
            layerTypes = layerTypes.map { kind in
                kind == "full_attention" ? "qwen_sparse_attention" : kind
            }
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(hiddenSize, forKey: .hiddenSize)
        try container.encode(hiddenLayers, forKey: .hiddenLayers)
        try container.encode(attentionHeads, forKey: .attentionHeads)
        try container.encode(kvHeads, forKey: .kvHeads)
        try container.encode(headDim, forKey: .headDim)
        try container.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try container.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads)
        try container.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim)
        try container.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try container.encode(linearConvKernelDim, forKey: .linearConvKernelDim)
        try container.encode(rmsNormEps, forKey: .rmsNormEps)
        try container.encode(vocabularySize, forKey: .vocabularySize)
        try container.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try container.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try container.encode(attentionBias, forKey: .attentionBias)
        try container.encode(fullAttentionInterval, forKey: .fullAttentionInterval)
        try container.encode(layerTypes, forKey: .layerTypes)
        try container.encode(hcCount, forKey: .hcCount)
        try container.encode(hcLowrank, forKey: .hcLowrank)
        try container.encode(pleLayerIds, forKey: .pleLayerIds)
        try container.encode(pleEmbedDim, forKey: .pleEmbedDim)
        try container.encode(pleConvKernelSize, forKey: .pleConvKernelSize)
        try container.encode(ngramSize, forKey: .ngramSize)
        try container.encode(headsPerNgram, forKey: .headsPerNgram)
        try container.encode(ngramVocabSizeBase, forKey: .ngramVocabSizeBase)
        try container.encode(makeNgramVocabSizeDivisibleBy, forKey: .makeNgramVocabSizeDivisibleBy)
        try container.encode(splitNgramParts, forKey: .splitNgramParts)
        try container.encode(indexerNHeads, forKey: .indexerNHeads)
        try container.encode(indexerKVHeads, forKey: .indexerKVHeads)
        try container.encode(indexerHeadDim, forKey: .indexerHeadDim)
        try container.encode(indexerBudget, forKey: .indexerBudget)
        try container.encode(indexerCompressRatio, forKey: .indexerCompressRatio)
        try container.encode(outputGateType, forKey: .outputGateType)
        try container.encode(numExperts, forKey: .numExperts)
        try container.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try container.encode(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try container.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try container.encode(normTopkProb, forKey: .normTopkProb)
        let rope: [String: StringOrNumber] = [
            "rope_theta": .float(ropeTheta),
            "partial_rotary_factor": .float(partialRotaryFactor),
            "mrope_section": .ints(mropeSection),
        ]
        try container.encode(rope, forKey: .ropeParameters)
        try container.encode(eosTokenId, forKey: .eosTokenId)
        try container.encode(mtpNumHiddenLayers, forKey: .mtpNumHiddenLayers)
        try container.encode(seed, forKey: .seed)
    }

    /// QSA / full-attention rows only. GDN stays in recurrent state.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        (0 ..< hiddenLayers).compactMap { modelLayerIndex in
            guard layerTypes[modelLayerIndex] == "qwen_sparse_attention" else { return nil }
            return CBv2LayerKind(
                attention: .full,
                headDim: headDim,
                kvHeads: kvHeads,
                queryHeads: attentionHeads,
                modelLayerIndex: modelLayerIndex,
                extraStorageBytesPerToken: Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
                    indexerHeadDim: indexerHeadDim,
                    compressRatio: indexerCompressRatio),
                qwen4IndexerCompressRatio: indexerCompressRatio)
        }
    }

    public func cbv2RecurrentStateSpec(
        activationDType: DType = .bfloat16
    ) -> CBv2RecurrentStateSpec {
        let keyDim = linearNumKeyHeads * linearKeyHeadDim
        let valueDim = linearNumValueHeads * linearValueHeadDim
        let convDim = 2 * keyDim + valueDim
        var layers: [CBv2RecurrentLayerStateSpec] = (0 ..< hiddenLayers).compactMap { index in
            guard layerTypes[index] == "linear_attention" else { return nil }
            return CBv2RecurrentLayerStateSpec(
                modelLayerIndex: index,
                convShape: [1, max(0, linearConvKernelDim - 1), convDim],
                convDType: activationDType,
                ssmShape: [1, linearNumValueHeads, linearValueHeadDim, linearKeyHeadDim],
                ssmDType: .float32)
        }
        let hcHidden = hcCount * hiddenSize
        let shortConv = max(0, (pleConvKernelSize - 1) * ngramSize)
        let contextLen = max(0, ngramSize - 1)
        for layerIndex in 0 ..< hiddenLayers where pleLayerIds.contains(layerIndex + 1) {
            layers.append(
                CBv2RecurrentLayerStateSpec(
                    modelLayerIndex: Qwen4ExpNGramGeometry.recurrentLayerIndex(layerIndex),
                    convShape: [1, shortConv, hcHidden],
                    convDType: activationDType,
                    ssmShape: [1, 1, 1, contextLen],
                    ssmDType: .float32))
        }
        return CBv2RecurrentStateSpec(layers: layers)
    }

    static let defaultM5MixedPrefillLayers = 0

    var isQwen4A3B: Bool {
        (modelType == "qwen4_moe_text" || modelType == "qwen4_moe")
            && hiddenSize == 2048 && hiddenLayers == CBv2PrefillLayerSlice.a3bLayerCount
            && numExperts == 256
            && numExpertsPerTok == 8
    }

    public var cbv2Capabilities: CBv2ModelCapabilities {
        cbv2Capabilities(gpu: Qwen4ExpInexactOptIn.gpuName)
    }

    func cbv2Capabilities(gpu: String) -> CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        // Lightning MTP is a native CBv2 seam (Fusion Qwen4ExpMTPModule).
        // Compact GDN replay stays off so PLE and GDN share captured stacks.
        capabilities.supportsMTP = true
        capabilities.supportsCompactRecurrentMTPReplay = false
        capabilities.supportsPackedPrefill = false
        capabilities.supportsPrefixReuse = false
        // Complete checkpoints include QSA side-state, GDN/PLE rows and the
        // assistant history; ordinary KV-only prefix reuse remains disabled.
        capabilities.supportsRecurrentCheckpointReuse = true
        capabilities.supportsPagedKV = true
        capabilities.requiresNativePagedKV = true
        // Exact multirow: prefill output depends on the chunk partition, so a
        // row's prompt is cut on one grid whether it runs alone or beside
        // other rows (`Qwen4ExpMultirow`).
        capabilities.prefillPartitionIgnoresCompany =
            Qwen4ExpMultirow.isEnabled(modelType: modelType)
            && Qwen4ExpMultirow.companyInvariantPrefill
        let checkpoints = Qwen4CheckpointPolicy(modelType: modelType, gpu: gpu)
        capabilities.authenticatesCheckpointGrid =
            capabilities.prefillPartitionIgnoresCompany && checkpoints.grid
        capabilities.dualTierCheckpoints = checkpoints.dualTier
        if capabilities.prefillPartitionIgnoresCompany, isQwen4A3B {
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MIXED_PREFILL_LAYERS"]
            let qualified = Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
            let layers =
                raw.map { Int($0) ?? 0 } ?? (qualified ? Self.defaultM5MixedPrefillLayers : 0)
            capabilities.mixedPrefillLayers = (1 ..< hiddenLayers).contains(layers) ? layers : 0
        }
        capabilities.parallelArgMaxSampling = Qwen4ExpSamplerFused.applies(modelType: modelType)
        capabilities.topKFirstDrawVocabulary =
            Qwen4ExpTopKFirstDraw.applies(modelType: modelType) ? vocabularySize : 0
        return capabilities
    }

    public var qsaLayerCount: Int {
        layerTypes.filter { $0 == "qwen_sparse_attention" }.count
    }

    /// Bridge into the existing Qwen3.5 GDN / MoE modules (same kernel shapes).
    func qwen35BridgeConfiguration() throws -> Qwen35TextConfiguration {
        let object: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": hiddenSize,
            "num_hidden_layers": hiddenLayers,
            "num_attention_heads": attentionHeads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "linear_num_value_heads": linearNumValueHeads,
            "linear_num_key_heads": linearNumKeyHeads,
            "linear_key_head_dim": linearKeyHeadDim,
            "linear_value_head_dim": linearValueHeadDim,
            "linear_conv_kernel_dim": linearConvKernelDim,
            "rms_norm_eps": rmsNormEps,
            "vocab_size": vocabularySize,
            "max_position_embeddings": maxPositionEmbeddings,
            "tie_word_embeddings": tieWordEmbeddings,
            "attention_bias": attentionBias,
            "full_attention_interval": fullAttentionInterval,
            "num_experts": numExperts,
            "num_experts_per_tok": numExpertsPerTok,
            "shared_expert_intermediate_size": sharedExpertIntermediateSize,
            "moe_intermediate_size": moeIntermediateSize,
            "norm_topk_prob": normTopkProb,
            "mtp_num_hidden_layers": 0,
            "rope_parameters": [
                "type": "default",
                "mrope_section": mropeSection,
                "rope_theta": ropeTheta,
                "partial_rotary_factor": partialRotaryFactor,
            ] as [String: Any],
        ]
        let data = try JSONSerialization.data(withJSONObject: object)
        return try JSONDecoder().decode(Qwen35TextConfiguration.self, from: data)
    }
}

public struct Qwen4ExpConfiguration: Codable, Sendable {
    public var modelType: String = "qwen4_exp"
    public var textConfig: Qwen4ExpTextConfiguration
    public var imageTokenId: Int?
    public var videoTokenId: Int?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
    }

    public init(textConfig: Qwen4ExpTextConfiguration = Qwen4ExpTextConfiguration()) {
        self.textConfig = textConfig
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        if let text = try container.decodeIfPresent(
            Qwen4ExpTextConfiguration.self, forKey: .textConfig)
        {
            textConfig = text
        } else {
            textConfig = try Qwen4ExpTextConfiguration(from: decoder)
        }
        imageTokenId = try container.decodeIfPresent(Int.self, forKey: .imageTokenId)
        videoTokenId = try container.decodeIfPresent(Int.self, forKey: .videoTokenId)
    }
}

private enum IntOrIntArray: Codable, Sendable {
    case int(Int)
    case ints([Int])

    var values: [Int] {
        switch self {
        case .int(let value): return [value]
        case .ints(let values): return values
        }
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else {
            self = .ints(try container.decode([Int].self))
        }
    }
}

// MARK: - RMSNorm (zero-centered checkpoint, 1 + weight)

final class Qwen4ExpRMSNorm: Module {
    let eps: Float
    let groupSize: Int?
    let dimensions: Int
    /// Rows of 1,024 values or more on the real SIMD groups
    /// (`Qwen4ExpRMSNormKernel.simdGroupsApplies`, `qwen4_moe`).
    let simdGroups: Bool
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(dimensions: Int, eps: Float, groupSize: Int? = nil, simdGroups: Bool = false) {
        self.eps = eps
        self.groupSize = groupSize
        self.dimensions = dimensions
        self.simdGroups = simdGroups
        _weight.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // One launch, the same values (`Qwen4ExpRMSNormKernel`).
        if let y = Qwen4ExpRMSNormKernel.apply(
            x, weight: weight, eps: eps, groupSize: groupSize, simdGroups: simdGroups)
        {
            return y
        }
        return expression(x)
    }

    /// The norm as MLX ops (the kernel's reference).
    func expression(_ x: MLXArray) -> MLXArray {
        let dtype = x.dtype
        var y = x.asType(.float32)
        var scale = weight.asType(.float32)
        if let groupSize {
            let groups = dimensions / groupSize
            y = y.reshaped(y.shape.dropLast() + [groups, groupSize])
            scale = scale.reshaped([groups, groupSize])
        }
        y = y * rsqrt(y.square().mean(axis: -1, keepDims: true) + eps)
        y = y * (1 + scale)
        return y.reshaped(x.shape).asType(dtype)
    }
}

// MARK: - Hyper-connection

/// Gate for the compiled single-token hyper-connection forward (Fusion
/// `compile_hyper_connections`). Same predicate as Fusion's `__call__`:
/// rank-3, `[1, 1, hc·hidden]`, bf16. `DARKBLOOM_QWEN4_HC_COMPILE=0` is a
/// parity kill switch; `MLX_COMPILED_DECODE` (shared with the MoE fusions)
/// is honoured so the M1/M2 + Tahoe opt-out still covers this path.
public enum Qwen4ExpHyperConnectionCompile: Sendable {
    public static let envFlag = "DARKBLOOM_QWEN4_HC_COMPILE"

    public struct Snapshot: Sendable, Equatable {
        public let compiled: Int
        public let canonical: Int
        public init(compiled: Int, canonical: Int) {
            self.compiled = compiled
            self.canonical = canonical
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var compiledCalls = 0
    nonisolated(unsafe) private static var canonicalCalls = 0

    public static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard MLXHardwareInfo.isCompiledDecodeSupported else { return false }
        guard let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// Widest `[1, T, hc·hidden]` shape that runs through the compiled trace.
    /// Covers T=1 decode and every Lightning MTP verify width (1+k ≤ 16);
    /// MLX `compile` keeps one trace per input shape, so this bounds the
    /// cache at 16 traces per mixer. Prefill chunks stay canonical.
    public static let maxCompiledWidth = 16

    static func eligible(_ hyperInput: MLXArray) -> Bool {
        hyperInput.ndim == 3 && hyperInput.dim(0) == 1
            && (1 ... maxCompiledWidth).contains(hyperInput.dim(1))
            && hyperInput.dtype == .bfloat16 && isEnabled()
    }

    /// The attention branch's injection runs inside the MLP mixer's compiled
    /// call. Kill: `DARKBLOOM_QWEN4_HC_FUSE_RESIDUAL=0`.
    public static let residualFusionEnvFlag = "DARKBLOOM_QWEN4_HC_FUSE_RESIDUAL"
    nonisolated(unsafe) private static var fusedResidualCalls = 0

    public static func residualFusionEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard
            let raw = environment[residualFusionEnvFlag]?.trimmingCharacters(in: .whitespaces)
                .lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    static func recordFusedResidual() {
        lock.withLock { fusedResidualCalls += 1 }
    }

    /// Residual injections that ran inside the following mixer's call.
    public static func fusedResidualSnapshot() -> Int {
        lock.withLock { fusedResidualCalls }
    }

    static func recordCompiled() {
        lock.withLock { compiledCalls += 1 }
    }

    static func recordCanonical() {
        lock.withLock { canonicalCalls += 1 }
    }

    public static func snapshot() -> Snapshot {
        lock.withLock { Snapshot(compiled: compiledCalls, canonical: canonicalCalls) }
    }

    public static func resetForTesting() {
        lock.withLock {
            compiledCalls = 0
            canonicalCalls = 0
        }
    }
}

final class Qwen4ExpGatedResidual: Module {
    let hcCount: Int
    let hiddenSize: Int
    let hcLowrank: Int
    let useCombine: Bool
    /// `Qwen4ExpMultirow`: decode rows `[B, 1, W]` keep their one-row bits.
    let exactMultirow: Bool
    /// The wide HC launch's default split for this model (`Qwen4ExpHCFused.Plan`).
    let wideSplit: Int
    /// `qwen4_moe`: mixer calls of two or more token rows compute the up-mix
    /// input once in launch A (`Qwen4ExpHCFused` act once,
    /// `DARKBLOOM_QWEN4_HC_ACT_ONCE`).
    let hcActOnce: Bool
    /// The wide launch folds the norm into its qdot pass (`Qwen4ExpHCFold`,
    /// `DARKBLOOM_QWEN4_HC_FOLD`).
    let hcFold: Bool
    /// Folded windows of 3 or more tokens take 8 down rows a threadgroup where
    /// self-checked (`Qwen4ExpHCFoldRPT8`, `DARKBLOOM_QWEN4_HC_RPT8`, opt-in).
    let hcFoldRPT8: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true) {
        self.hcCount = args.hcCount
        self.hiddenSize = args.hiddenSize
        self.hcLowrank = args.hcLowrank
        self.useCombine = useCombine
        self.exactMultirow = Qwen4ExpMultirow.isEnabled(modelType: args.modelType)
        // A3B (`qwen4_moe`) takes the 32-way wide HC launch by default; the
        // other Qwen4 models keep the 16-way launch's dispatch.
        self.wideSplit = args.modelType.hasPrefix("qwen4_moe") ? 32 : 16
        self.hcActOnce = Qwen4ExpHCFused.actOnceApplies(modelType: args.modelType)
        self.hcFold = Qwen4ExpHCFold.applies(modelType: args.modelType)
        self.hcFoldRPT8 = Qwen4ExpHCFoldRPT8.applies(modelType: args.modelType)
        let hcHidden = args.hcCount * args.hiddenSize
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps, groupSize: args.hiddenSize,
            simdGroups: Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: args.modelType))
        _inputMixWeightDown.wrappedValue = Linear(hcHidden, args.hcLowrank, bias: false)
        _inputMixWeightUp.wrappedValue = Linear(args.hcLowrank, hcHidden, bias: false)
        if useCombine {
            _blockInjectWeight.wrappedValue = Linear(hcHidden, args.hcCount, bias: false)
        }
        super.init()
    }

    /// Fusion `Qwen4ExpGatedResidual._forward`.
    ///
    /// Decoder (`useCombine`): `(mixed_input, hyper_input, 2·σ(inject/hc))`.
    /// Final mixer (`useCombine == false`): call `mix` — it returns only
    /// `[B, T, hidden_size]` and has no `block_inject_weight` in the card.
    func callAsFunction(_ hyperInput: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let projected = project(hyperInput)
        return (projected.mixed, hyperInput, projected.injection)
    }

    func mix(_ hyperInput: MLXArray) -> MLXArray {
        project(hyperInput).mixed
    }

    /// Fusion `compile_hyper_connections` + `Qwen4ExpGatedResidual.__call__`:
    /// B1 bf16 shapes up to `maxCompiledWidth` tokens run through an
    /// `mx.compile` trace of the canonical forward, so the norm / SiLU /
    /// sigmoid / mean chains fuse instead of dispatching ~20 kernels per
    /// mixer per layer. Fusion compiles only T=1; Darkbloom also compiles the
    /// Lightning MTP verify widths because the round is host-encode bound
    /// and 96 canonical mixers per verify cost ~1,300 graph nodes. Fusion is
    /// elementwise-exact at any shape (same per-element ops and dtypes), so
    /// the trace is bit-identical to the canonical graph. Prefill chunks
    /// keep the uncompiled graph. The trace holds the checkpoint banks as
    /// constants (Fusion compiles the bound method the same way); weights
    /// are final before the first decode.
    private let compiledDecodeLock = NSLock()
    private var compiledDecode: (@Sendable ([MLXArray]) -> [MLXArray])?

    #if DEBUG
    private let testPathLock = NSLock()
    private var testCompiledCalls = 0
    private var testCanonicalCalls = 0
    /// Per-instance evidence: process-global counters include other
    /// models and suites, so they cannot prove this module's dispatch.
    var compilationCounts: (compiled: Int, canonical: Int) {
        testPathLock.withLock { (testCompiledCalls, testCanonicalCalls) }
    }
    #endif

    private func project(_ hyperInput: MLXArray) -> (mixed: MLXArray, injection: MLXArray) {
        if foldsRows(hyperInput) {
            return projectRows(hyperInput)
        }
        if Qwen4ExpHyperConnectionCompile.eligible(hyperInput) {
            if let plan = fusedPlan(hyperInput), let blockInjectWeight,
                let out = Qwen4ExpHCFused.apply(
                    plan, hyper: hyperInput, pending: nil, norm: hcNorm,
                    down: inputMixWeightDown, injection: blockInjectWeight)
            {
                return (out.1, out.2)
            }
            let out = compiledDecodeForward()([hyperInput])
            if out.count == 2 {
                Qwen4ExpHyperConnectionCompile.recordCompiled()
                #if DEBUG
                testPathLock.withLock { testCompiledCalls += 1 }
                #endif
                return (out[0], out[1])
            }
        }
        if let out = projectPrefill(hyperInput, pending: nil) {
            return (out.1, out.2)
        }
        Qwen4ExpHyperConnectionCompile.recordCanonical()
        #if DEBUG
        testPathLock.withLock { testCanonicalCalls += 1 }
        #endif
        return projectCanonical(hyperInput)
    }

    /// The previous branch's injection `keep(hyper + branch ⊗ injection)` and
    /// this mixer's projection as ONE compiled call (decode and verify):
    /// `(hidden, mixed, injection)`. The ops and dtypes are those of
    /// `applyHyperInjection` then `project`, so the outputs are bit-identical
    /// to the two calls; MLX fuses the injection into the norm's first kernel
    /// and the host builds one call, not two. Applies where both calls would
    /// run compiled, and to prefill chunks, whose norm kernel applies the
    /// injection (`canInjectThenProject`).
    func canInjectThenProject(branch: MLXArray, hyper: MLXArray, injection: MLXArray) -> Bool {
        guard Qwen4ExpHyperConnectionCompile.residualFusionEnabled(),
            useCombine, hyper.dtype == .bfloat16, branch.dtype == .bfloat16,
            injection.dtype == .bfloat16
        else { return false }
        let leading = Array(hyper.shape.dropLast())
        guard branch.shape == leading + [hiddenSize], injection.shape == leading + [hcCount]
        else { return false }
        if foldsRows(hyper) {
            // Only the fused mixer's per-token kernels reproduce each row's
            // one-row injected call; otherwise the caller injects, then
            // projects row by row (`projectRows`), the same bits.
            return foldedPlan(hyper) != nil
        }
        return Qwen4ExpHyperConnectionCompile.eligible(hyper) || prefillPlan(hyper) != nil
    }

    /// Call only where `canInjectThenProject` holds.
    func injectThenProject(branch: MLXArray, hyper: MLXArray, injection: MLXArray)
        -> (MLXArray, MLXArray, MLXArray)
    {
        if foldsRows(hyper) {
            let (rows, columns) = (hyper.dim(0), hyper.dim(1))
            let tokens = rows * columns
            if let plan = foldedPlan(hyper), let blockInjectWeight,
                let out = Qwen4ExpHCFused.apply(
                    plan, hyper: hyper.reshaped(1, tokens, -1),
                    pending: (branch.reshaped(1, tokens, -1), injection.reshaped(1, tokens, -1)),
                    norm: hcNorm, down: inputMixWeightDown, injection: blockInjectWeight)
            {
                Qwen4ExpHyperConnectionCompile.recordFusedResidual()
                return (
                    out.0.reshaped(rows, columns, -1), out.1.reshaped(rows, columns, -1),
                    out.2.reshaped(rows, columns, -1)
                )
            }
            let hidden =
                Qwen4ExpFusions.isEnabled
                ? Qwen4ExpFusions.hyperInjection(branch: branch, hyper: hyper, injection: injection)
                : Self.hyperInjectionGraph(branch: branch, hyper: hyper, injection: injection)
            let projected = projectRows(hidden)
            return (hidden, projected.mixed, projected.injection)
        }
        if let plan = fusedPlan(hyper), let blockInjectWeight,
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper, pending: (branch, injection), norm: hcNorm,
                down: inputMixWeightDown, injection: blockInjectWeight)
        {
            Qwen4ExpHyperConnectionCompile.recordFusedResidual()
            return out
        }
        if let out = projectPrefill(hyper, pending: (branch, injection)) {
            Qwen4ExpHyperConnectionCompile.recordFusedResidual()
            return out
        }
        let out = compiledInjectDecodeForward()([branch, hyper, injection])
        precondition(out.count == 3, "Qwen4 fused hyper-connection call returned \(out.count)")
        Qwen4ExpHyperConnectionCompile.recordCompiled()
        Qwen4ExpHyperConnectionCompile.recordFusedResidual()
        #if DEBUG
        testPathLock.withLock { testCompiledCalls += 1 }
        #endif
        return (out[0], out[1], out[2])
    }

    /// The three-launch mixer (`Qwen4ExpHCFused`) where it reproduces this
    /// mixer's compiled trace exactly.
    func fusedPlan(_ hyper: MLXArray, foldedRows: Bool = false) -> Qwen4ExpHCFused.Plan? {
        Qwen4ExpHCFused.plan(
            hyper: hyper, norm: hcNorm, down: inputMixWeightDown, injection: blockInjectWeight,
            up: inputMixWeightUp, hcCount: hcCount, hiddenSize: hiddenSize,
            foldedRows: foldedRows, wideSplit: wideSplit, actOnce: hcActOnce, fold: hcFold,
            foldRPT8: hcFoldRPT8)
    }

    /// `hcActOnce` only: the load-time self-checks of the act-once launches
    /// on every up-mix grid they serve (`Qwen4ExpHCFused.preCheckActOnce`).
    /// Returns (probes checked, failed).
    func preCheckActOnce() -> (checked: Int, failed: Int) {
        guard hcActOnce, let blockInjectWeight else { return (0, 0) }
        let width = hcCount * hiddenSize
        return Qwen4ExpHCFused.preCheckActOnce(
            plans: { tokens, folded in
                self.fusedPlan(
                    MLXArray.zeros([1, tokens, width], dtype: .bfloat16), foldedRows: folded)
            }, norm: hcNorm, down: inputMixWeightDown, injection: blockInjectWeight)
    }

    /// `hcFoldRPT8` only: the load-time self-checks of the folded launch at 8
    /// down rows (`Qwen4ExpHCFoldRPT8.preCheck`). Returns (probes checked,
    /// failed).
    func preCheckFoldRPT8() -> (checked: Int, failed: Int) {
        guard hcFold, hcFoldRPT8, let blockInjectWeight else { return (0, 0) }
        let width = hcCount * hiddenSize
        return Qwen4ExpHCFoldRPT8.preCheck(
            plans: { tokens, folded in
                self.fusedPlan(
                    MLXArray.zeros([1, tokens, width], dtype: .bfloat16), foldedRows: folded)
            }, norm: hcNorm, down: inputMixWeightDown, injection: blockInjectWeight)
    }

    /// Exact multirow rows `[B, T, W]` (`Qwen4ExpMultirow`): decode rows
    /// (T = 1) or MTP cohort verify windows.
    func foldsRows(_ hyper: MLXArray) -> Bool {
        exactMultirow && hyper.ndim == 3 && Qwen4ExpMultirow.isMultirowWindow(hyper)
    }

    /// The fused mixer for rows folded into the window `[1, B·T, W]`, where
    /// each row's one-request call takes it too: compiled decode on and T
    /// within the fused mixer's verify widths (the one-request call of a
    /// wider window keeps the compiled trace).
    private func foldedPlan(_ hyper: MLXArray) -> Qwen4ExpHCFused.Plan? {
        // `Qwen4ExpHyperConnectionCompile.eligible` of one row `[1, T, W]`.
        guard hyper.dim(1) <= Qwen4ExpHCFused.maxTokens, hyper.dtype == .bfloat16,
            Qwen4ExpHyperConnectionCompile.isEnabled()
        else { return nil }
        let window = hyper.reshaped(1, hyper.dim(0) * hyper.dim(1), hyper.dim(2))
        return fusedPlan(window, foldedRows: true)
    }

    /// Each row's own one-request bits: the fused mixer's per-token kernels
    /// on the folded window (column t equals the T = 1 launch on token t),
    /// else every row through its own call.
    private func projectRows(_ hyper: MLXArray) -> (mixed: MLXArray, injection: MLXArray) {
        let (rows, columns) = (hyper.dim(0), hyper.dim(1))
        if let plan = foldedPlan(hyper), let blockInjectWeight,
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper.reshaped(1, rows * columns, -1), pending: nil, norm: hcNorm,
                down: inputMixWeightDown, injection: blockInjectWeight)
        {
            return (out.1.reshaped(rows, columns, -1), out.2.reshaped(rows, columns, -1))
        }
        var mixed: [MLXArray] = []
        var injections: [MLXArray] = []
        mixed.reserveCapacity(rows)
        injections.reserveCapacity(rows)
        for row in 0 ..< rows {
            let projected = project(hyper[row ..< row + 1])
            mixed.append(projected.mixed)
            injections.append(projected.injection)
        }
        return (concatenated(mixed, axis: 0), concatenated(injections, axis: 0))
    }

    /// The prefill mixer (`Qwen4ExpHCFused.prefillPlan`) for chunks wider
    /// than the compiled trace.
    func prefillPlan(_ hyper: MLXArray) -> Qwen4ExpHCFused.PrefillPlan? {
        Qwen4ExpHCFused.prefillPlan(
            hyper: hyper, norm: hcNorm, hcCount: hcCount, hiddenSize: hiddenSize)
    }

    /// `(hidden, mixed, injection)` of a prefill chunk: the norm kernel (with
    /// the pending injection), the canonical projections and the tail
    /// kernel; the canonical graph's bits. Nil where `prefillPlan` is.
    func projectPrefill(
        _ hyper: MLXArray, pending: (branch: MLXArray, injection: MLXArray)?
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard let plan = prefillPlan(hyper) else { return nil }
        let (hidden, normed) = Qwen4ExpHCFused.normalize(
            plan, hyper: hyper, pending: pending, norm: hcNorm)
        let projected = lowRankProjections(normed)
        let mix = silu(projected.mix / Float(hcCount))
        if let upBank = Qwen4ExpHCPrefillNax.bank(
            inputMixWeightUp, tokens: hyper.dim(1), rows: hcLowrank, hidden: hiddenSize,
            hcCount: hcCount)
        {
            // MLX's NAX up projection and the tail in one launch, same bits.
            let (mixed, injection) = Qwen4ExpHCPrefillNax.upTail(
                mix, up: upBank, normed: normed, injectRaw: projected.injectRaw,
                hidden: hiddenSize)
            Qwen4ExpHCFusedInvocation.recordPrefill()
            return (hidden, mixed, injection)
        }
        let up = Qwen4ExpAffineQMM.apply(inputMixWeightUp, mix)
        let (mixed, injection) = Qwen4ExpHCFused.tail(
            plan, up: up, normed: normed, injectRaw: projected.injectRaw)
        return (hidden, mixed, injection)
    }

    /// The down rows and (decoder mixers) the raw inject rows of the normed
    /// streams, as the canonical graph computes them.
    private func lowRankProjections(_ normed: MLXArray) -> (mix: MLXArray, injectRaw: MLXArray?) {
        // Fusion `hybrid_projection`: at the decode shape the raw `down` and
        // `inject` banks come out of one dispatch (bit-identical to the two
        // stock qmv calls). Slices of `combined` are views, no copy kernel.
        if let blockInjectWeight,
            let combined = Qwen4ExpHCHybrid.apply(
                normed, down: inputMixWeightDown, injection: blockInjectWeight)
        {
            return (combined[.ellipsis, 0 ..< hcLowrank], combined[.ellipsis, hcLowrank...])
        }
        if let blockInjectWeight, Qwen4ExpAffineQMV.logShapes {
            let d = inputMixWeightDown as? QuantizedLinear
            let i = blockInjectWeight as? QuantizedLinear
            Qwen4ExpAffineQMV.logShapeOnce(
                "hc-hybrid-declined x=\(normed.shape) \(normed.dtype) "
                    + "down=\(d.map { "\($0.bits)b g\($0.groupSize) \(type(of: $0))" } ?? "dense") "
                    + "inject=\(i.map { "\($0.bits)b g\($0.groupSize) \(type(of: $0))" } ?? "dense")"
            )
        }
        return (
            Qwen4ExpAffineQMM.apply(inputMixWeightDown, normed),
            blockInjectWeight.map { Qwen4ExpAffineQMM.apply($0, normed) }
        )
    }

    /// `Qwen4ExpFusions.hyperInjection`'s graph, uncompiled.
    static func hyperInjectionGraph(branch: MLXArray, hyper: MLXArray, injection: MLXArray)
        -> MLXArray
    {
        let weighted = branch.expandedDimensions(axis: -2) * injection.expandedDimensions(axis: -1)
        return Qwen4ExpActivation.keep(hyper + weighted.reshaped(hyper.shape))
    }

    private var compiledInjectDecode: (@Sendable ([MLXArray]) -> [MLXArray])?

    private func compiledInjectDecodeForward() -> @Sendable ([MLXArray]) -> [MLXArray] {
        compiledDecodeLock.withLock {
            if let compiledInjectDecode { return compiledInjectDecode }
            nonisolated(unsafe) let compiled = compile(inputs: [], outputs: []) {
                [unowned self] (args: [MLXArray]) -> [MLXArray] in
                let hidden = Self.hyperInjectionGraph(
                    branch: args[0], hyper: args[1], injection: args[2])
                let projected = self.projectCanonical(hidden)
                return [hidden, projected.mixed, projected.injection]
            }
            // Serving (no evaluating profile armed): the plain call, as before.
            let fn: @Sendable ([MLXArray]) -> [MLXArray]
            if Qwen4ExpDecodeProfile.evaluatingHooksArmed {
                fn = { args in Qwen4ExpDecodeProfile.traced { compiled(args) } }
            } else {
                fn = { compiled($0) }
            }
            compiledInjectDecode = fn
            return fn
        }
    }

    private func compiledDecodeForward() -> @Sendable ([MLXArray]) -> [MLXArray] {
        compiledDecodeLock.withLock {
            if let compiledDecode { return compiledDecode }
            // The body reads module weights, so it uses MLX's non-Sendable
            // `compile(inputs:outputs:)` overload with no declared state, as
            // the earlier mlx-swift `compile` did. The wrapper calls it unchanged.
            nonisolated(unsafe) let compiled = compile(inputs: [], outputs: []) {
                [unowned self] (args: [MLXArray]) -> [MLXArray] in
                let projected = self.projectCanonical(args[0])
                return [projected.mixed, projected.injection]
            }
            // Serving (no evaluating profile armed): the plain call, as before.
            let fn: @Sendable ([MLXArray]) -> [MLXArray]
            if Qwen4ExpDecodeProfile.evaluatingHooksArmed {
                fn = { args in Qwen4ExpDecodeProfile.traced { compiled(args) } }
            } else {
                fn = { compiled($0) }
            }
            compiledDecode = fn
            return fn
        }
    }

    /// Canonical uncompiled graph (Fusion `_forward`). Internal so tests can
    /// pin the compiled trace against it.
    func projectCanonical(_ hyperInput: MLXArray) -> (mixed: MLXArray, injection: MLXArray) {
        let normed = hcNorm(hyperInput)
        let hc = Float(hcCount)
        let projected = lowRankProjections(normed)
        var mix = silu(projected.mix / hc)
        mix = sigmoid(Qwen4ExpAffineQMM.apply(inputMixWeightUp, mix))
        let streamShape = Array(normed.shape.dropLast()) + [hcCount, hiddenSize]
        mix = mix.reshaped(streamShape)
        let streams = normed.reshaped(streamShape)
        let mixed = Qwen4ExpActivation.keep((mix * streams).mean(axis: -2))
        let injection: MLXArray
        if let raw = projected.injectRaw {
            injection = Qwen4ExpActivation.keep(2.0 * sigmoid(raw / hc))
        } else {
            injection = MLXArray.ones(
                [hyperInput.dim(0), hyperInput.dim(1), hcCount], dtype: hyperInput.dtype)
        }
        return (mixed, injection)
    }
}

// MARK: - QSA indexer + attention

final class Qwen4ExpQSAIndexer: Module {
    let nHeads: Int
    let kvHeads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpRMSNorm

    init(_ args: Qwen4ExpTextConfiguration) {
        self.nHeads = args.indexerNHeads
        self.kvHeads = args.indexerKVHeads
        self.headDim = args.indexerHeadDim
        self.tokenBudget = args.indexerBudget
        self.compressRatio = args.indexerCompressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (nHeads + kvHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        super.init()
    }
}

final class Qwen4ExpAttention: Module {
    var batchedQSAEnabled: Bool
    /// Decode and verification windows extend the pooled index bank
    /// (`Qwen4ExpPooledIndex.decodeEnabled`: `qwen4_moe` by default).
    let pooledIncrementalDecode: Bool
    /// Decode and verification windows end their rows' prefill mirrors
    /// (`Qwen4ExpPrefillMirror.releaseApplies`: `qwen4_moe` by default).
    let releasesPrefillMirror: Bool
    /// Sparse prompt tiles shrink past 128K keys to bound their scores
    /// (`Qwen4ExpGatheredQSA.scoreTileApplies`: `qwen4_moe` by default).
    let scoreTile: Bool
    let inexactPrefill: Bool
    let cachePolicy: Qwen4CachePolicy
    /// Mirror-less prompt chunks gather one bounded range and end the layer
    /// (`Qwen4ExpPrefillMirror.boundedGatherApplies`: `qwen4_moe` by default).
    let boundedPrefillGather: Bool
    /// The prompt mirror is charged to admission and sized to the prompt
    /// (`Qwen4ExpPrefillMirror.chargedApplies`: `qwen4_moe` by default).
    let chargedPrefillMirror: Bool
    /// A charged mirror needs a bound admission
    /// (`Qwen4ExpPrefillMirror.requiresAdmissionApplies`: `qwen4_moe` by default).
    let prefillMirrorRequiresAdmission: Bool
    /// The bounded gather's K and V are views of its combined gather
    /// (`Qwen4ExpPrefillMirror.gatherViewsApplies`: `qwen4_moe` by default).
    let prefillGatherViews: Bool
    /// Rows one multirow call may carry: `Qwen4ExpMultirow.maximumRows` on an
    /// exact multirow target, the four-row candidate otherwise.
    let maximumBatchRows: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPELayer
    let mrope: Qwen35MRoPE
    /// `rope`'s rotary width and base (`MLXNN.RoPE`, non-traditional, scale 1).
    let ropeDims: Int
    let ropeBase: Float
    /// Exact multirow dense rows' index history, one bank per layer.
    private let indexRowBatch = Qwen4ExpIndexRowBatch()
    /// Sparse windows of at most eight query rows select their blocks with
    /// `Qwen4ExpDecodeSelector` (`qwen4_moe`).
    let decodeSelector: Bool
    let selectorV2: Bool
    /// Sparse windows copy their selected K/V rows with one slot-computing
    /// gather (`Qwen4ExpCompactQSA.fusedGatherEnvFlag`, `qwen4_moe`).
    let fusedGather: Bool
    /// Sparse windows run the pipelined decode core (`Qwen4ExpDecodePV`).
    let decodeCore: Bool
    /// Their QK score kernel is the pipelined one (`Qwen4ExpDecodePV.scoresSource`).
    let decodeQK: Bool
    /// `qwen4_moe`: multi-row o_proj calls opt into `Qwen4ExpTileQMV`.
    let tileOutProjection: Bool
    /// `qwen4_moe`: the q / k / v / indexer projection fold's 3 ... 8-row
    /// calls opt into the multi-projection tile (`DARKBLOOM_QWEN4_QSA_TILE`).
    let tileProjectionFold: Bool
    /// Verify windows past the budget always take the compact path
    /// (`Qwen4ExpCompactQSA.compactVerifyEnvFlag`).
    let compactVerify: Bool
    /// Exact multirow sparse decode rows attend in one batched launch pair
    /// (`Qwen4ExpBatchedSparseQSA`, `qwen4_moe` by default).
    let batchedSparseRows: Bool
    let batchedSparseVerify: Bool
    /// ... and select their blocks in one score and one top-k launch
    /// (`Qwen4ExpBatchedSparseSelect`, `qwen4_moe` by default).
    let batchedSparseSelect: Bool
    /// ... on the wide kernels (`Qwen4ExpWideSelect`, opt-in).
    let wideSparseSelect: Bool
    /// One-request dense windows read their K/V through the covering gather
    /// (`Qwen4ExpDenseDecodeRead`, `PagedLayerCache.qwen4AttendDense`).
    let denseDecodeRead: Bool
    /// Exact multirow dense decode rows write and read their bank K/V in one
    /// launch per segment binding batch (`Qwen4ExpDenseRowsRead`,
    /// `PagedLayerCache.qwen4AttendRowsDense`).
    let denseRowsRead: Bool
    /// Paged caches this attention writes its index side-state to release it off
    /// the engine queue (`Qwen4ExpAsyncIndexerRelease`).
    let asyncIndexerRelease: Bool

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpQSAIndexer

    init(_ args: Qwen4ExpTextConfiguration) {
        let exactMultirow = Qwen4ExpMultirow.isEnabled(modelType: args.modelType)
        self.tileOutProjection = Qwen4ExpTileQMV.applies(modelType: args.modelType)
        self.tileProjectionFold = Qwen4ExpTileQMV.qsaFoldApplies(modelType: args.modelType)
        self.batchedQSAEnabled = Qwen4ExpBatchedQSA.isEnabled() || exactMultirow
        self.decodeSelector = Qwen4ExpDecodeSelector.applies(modelType: args.modelType)
        self.selectorV2 =
            args.indexerCompressRatio == Qwen4ExpNativeIndexer.maskRatio
            && Qwen4ExpDecodeSelector.usesV2(modelType: args.modelType)
        self.fusedGather = Qwen4ExpCompactQSA.fusedGatherApplies(modelType: args.modelType)
        self.decodeCore = Qwen4ExpDecodePV.applies(modelType: args.modelType)
        self.decodeQK = Qwen4ExpDecodePV.qkApplies(modelType: args.modelType)
        self.pooledIncrementalDecode = Qwen4ExpPooledIndex.decodeEnabled(modelType: args.modelType)
        self.releasesPrefillMirror = Qwen4ExpPrefillMirror.releaseApplies(modelType: args.modelType)
        self.scoreTile = Qwen4ExpGatheredQSA.scoreTileApplies(modelType: args.modelType)
        self.inexactPrefill = Qwen4ExpInexactOptIn.qualified(modelType: args.modelType)
        self.cachePolicy = Qwen4CachePolicy(modelType: args.modelType)
        self.boundedPrefillGather = Qwen4ExpPrefillMirror.boundedGatherApplies(
            modelType: args.modelType)
        self.chargedPrefillMirror = Qwen4ExpPrefillMirror.chargedApplies(modelType: args.modelType)
        self.prefillMirrorRequiresAdmission = Qwen4ExpPrefillMirror.requiresAdmissionApplies(
            modelType: args.modelType)
        self.prefillGatherViews = Qwen4ExpPrefillMirror.gatherViewsApplies(
            modelType: args.modelType)
        self.compactVerify = Qwen4ExpCompactQSA.compactVerifyApplies(modelType: args.modelType)
        let gpu = Qwen4ExpInexactOptIn.gpuName
        func maxAllows(_ flag: String) -> Bool {
            gpu != "Apple M5 Max"
                || Qwen4CachePolicy.sparseEnabled(
                    flag, modelType: args.modelType, gpu: gpu,
                    environment: Qwen4ExpEnvironment.snapshot)
        }
        self.batchedSparseRows =
            exactMultirow && maxAllows(Qwen4ExpBatchedSparseQSA.environmentKey)
            && Qwen4ExpBatchedSparseQSA.applies(modelType: args.modelType)
        self.batchedSparseSelect =
            decodeSelector && batchedSparseRows
            && maxAllows(Qwen4ExpBatchedSparseSelect.environmentKey)
            && Qwen4ExpBatchedSparseSelect.applies(modelType: args.modelType)
        self.batchedSparseVerify =
            selectorV2 && cachePolicy.gather && Qwen4ExpBatchedSparseQSA.verifyEnabled()
        self.wideSparseSelect =
            selectorV2 && batchedSparseSelect && gpu == "Apple M5 Ultra"
            && Qwen4ExpWideSelect.applies(modelType: args.modelType)
        self.denseDecodeRead = Qwen4ExpDenseDecodeRead.applies(modelType: args.modelType)
        self.denseRowsRead = Qwen4ExpDenseRowsRead.applies(modelType: args.modelType)
        self.asyncIndexerRelease = Qwen4ExpAsyncIndexerRelease.applies(modelType: args.modelType)
        self.maximumBatchRows =
            exactMultirow ? Qwen4ExpMultirow.maximumRows : CBv2Qwen4BatchPolicy.maximumCandidateRows
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.headDim = args.headDim
        self.scale = pow(Float(args.headDim), -0.5)
        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * args.headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * args.headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * args.headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * args.headDim, args.hiddenSize, bias: args.attentionBias)
        _qNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: args.headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: args.headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(args)
        let ropeDims = max(1, Int(Float(args.headDim) * args.partialRotaryFactor))
        self.ropeDims = ropeDims
        self.ropeBase = args.ropeTheta
        self.rope = initializeRope(
            dims: ropeDims,
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: [
                "type": .string("default"),
                "mrope_section": .ints(args.mropeSection),
                "rope_theta": .float(args.ropeTheta),
                "partial_rotary_factor": .float(args.partialRotaryFactor),
            ],
            maxPositionEmbeddings: args.maxPositionEmbeddings)
        self.mrope = Qwen35MRoPE(
            rope: self.rope, dim: ropeDims, base: args.ropeTheta,
            scalingConfig: [
                "type": .string("default"),
                "mrope_section": .ints(args.mropeSection),
                "rope_theta": .float(args.ropeTheta),
                "partial_rotary_factor": .float(args.partialRotaryFactor),
            ],
            sections: args.mropeSection)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)
        let qSplit = qwen4Linear(qProj, x).reshaped(B, L, attentionHeads, -1).split(
            parts: 2, axis: -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        let gate = qSplit[1].reshaped(B, L, -1)
        var keys = kNorm(qwen4Linear(kProj, x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        var values = qwen4Linear(vProj, x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        queries = applyRotaryPosition(rope, to: queries, cache: cache)
        keys = applyRotaryPosition(rope, to: keys, cache: cache)
        let attended = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask)
        let output = attended.transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return outProjection(output * sigmoid(gate))
    }

    func cbv2Forward(
        _ x: MLXArray, cache: any CBv2AttendingLayerCache,
        positionIds: MLXArray? = nil,
        batchedQSAEnabled: Bool? = nil
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)
        precondition(
            B == 1
                || ((batchedQSAEnabled ?? self.batchedQSAEnabled)
                    && B <= maximumBatchRows),
            "Qwen4 multirow QSA requires the explicit experimental batching capability")
        cachePolicy.bind(cache)
        // Decode and verification windows end their rows' prefill mirrors
        // before any K/V write (`Qwen4ExpPrefillMirror.release`).
        if releasesPrefillMirror { Qwen4ExpPrefillMirror.release(cache, rows: L) }
        // B1: the q, k, v and indexer projections in one launch when all four
        // take the dense QMV (`Qwen4ExpQSAProjectionFold`, the same values).
        let projectionInput = Qwen4ExpStageRepeat.chained("qsa.pre", x) { input in
            let projected =
                Qwen4ExpQSAProjectionFold.project(
                    input, [qProj, kProj, vProj, indexer.indexQKProj], tile: tileProjectionFold)
                ?? [qwen4Linear(qProj, input), qwen4Linear(kProj, input)]
            let split = projected[0].reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
            return Qwen4ExpQSAQKKernel.apply(
                q: split[0], k: projected[1].reshaped(B, L, kvHeads, -1), qWeight: qNorm.weight,
                kWeight: kNorm.weight, eps: qNorm.eps, offsets: cache.positionOffsets,
                rotaryDim: ropeDims, base: ropeBase)?.queries ?? split[0]
        }
        // Exact multirow rows (decode rows or MTP cohort verify windows) take
        // the same one-request folds: every token row of the fold and of the
        // q/k kernel keeps its one-token arithmetic, each row rotating from its
        // own offset (`Qwen4ExpMultirow.qsaFolds`).
        let rowFolds =
            B > 1 && Qwen4ExpMultirow.qsaFolds
            && maximumBatchRows == Qwen4ExpMultirow.maximumRows
        let folded =
            B == 1 || rowFolds
            ? Qwen4ExpQSAProjectionFold.project(
                projectionInput, [qProj, kProj, vProj, indexer.indexQKProj],
                rowsAdjacent: rowFolds, tile: tileProjectionFold)
            : nil
        let qSplit = (folded?[0] ?? qwen4Linear(qProj, x)).reshaped(B, L, attentionHeads, -1).split(
            parts: 2, axis: -1)
        let qsaType = Qwen4ExpNativeSparseGQA.activationType(x.dtype)
        let gate = qSplit[1].reshaped(B, L, -1)
        let keyProjection = (folded?[1] ?? qwen4Linear(kProj, x)).reshaped(B, L, kvHeads, -1)
        // B1 text positions: the q/k norms and the rope in one launch
        // (`Qwen4ExpQSAQKKernel`, the same values); `attendProjected` then
        // skips its rope.
        let prepared =
            (B == 1 || rowFolds) && positionIds == nil && qsaType == x.dtype && rope is RoPE
            ? Qwen4ExpQSAQKKernel.apply(
                q: qSplit[0], k: keyProjection, qWeight: qNorm.weight, kWeight: kNorm.weight,
                eps: qNorm.eps, offsets: cache.positionOffsets, rotaryDim: ropeDims,
                base: ropeBase)
            : nil
        let queries =
            prepared?.queries ?? qNorm(qSplit[0]).transposed(0, 2, 1, 3).asType(qsaType)
        let keys =
            prepared?.keys ?? kNorm(keyProjection).transposed(0, 2, 1, 3).asType(qsaType)
        let values = (folded?[2] ?? qwen4Linear(vProj, x)).reshaped(B, L, kvHeads, -1)
            .transposed(0, 2, 1, 3)
            .asType(qsaType)
        let output: MLXArray
        if B == 1 {
            output = attendProjected(
                x, queries: queries, keys: keys, values: values,
                cache: cache, positionIds: positionIds,
                indexProjection: folded.map {
                    $0[3].reshaped(B, L, indexer.nHeads + indexer.kvHeads, indexer.headDim)
                }, roped: prepared != nil)
        } else {
            guard let rowProvider = cache as? any CBv2Qwen4BatchScopeProviding else {
                preconditionFailure("Qwen4 batched QSA requires request-owned sparse cache views")
            }
            let scope = rowProvider.qwen4BeginBatchScope()
            for view in scope.caches { cachePolicy.bind(view) }
            precondition(scope.caches.count == B, "Qwen4 QSA batch/cache row mismatch")
            let indexProjection = (folded?[3] ?? qwen4Linear(indexer.indexQKProj, x)).reshaped(
                B, L, indexer.nHeads + indexer.kvHeads, indexer.headDim)
            var rows: [MLXArray] = []
            rows.reserveCapacity(B)
            var bankAttended = false
            // Decode and MTP verify rows (L = 1 ... 6) past the budget defer
            // their attention to one batched launch pair
            // (`Qwen4ExpBatchedSparseQSA`, this call's collector).
            let sparseRows =
                batchedSparseRows
                    && Qwen4ExpBatchedSparseQSA.batches(width: L, verify: batchedSparseVerify)
                    && maximumBatchRows == Qwen4ExpMultirow.maximumRows
                ? Qwen4ExpBatchedSparseQSA.Collector(
                    rows: B, width: L, selects: batchedSparseSelect, wide: wideSparseSelect) : nil
            if let dense = attendRowsDense(
                x, queries: queries, keys: keys, values: values, bank: cache,
                views: scope.caches, positionIds: positionIds, indexProjection: indexProjection,
                roped: prepared != nil)
            {
                rows = dense.rows
                bankAttended = dense.bankAttended
            } else if let split = attendRowsSplit(
                x, queries: queries, keys: keys, values: values, bank: cache, scope: scope,
                positionIds: positionIds, indexProjection: indexProjection,
                roped: prepared != nil, sparseRows: sparseRows)
            {
                // The bank itself attended no row: its offsets advance once in
                // `scope.finish` below.
                rows = split
            } else {
                for row in 0 ..< B {
                    let slice = row ..< row + 1
                    rows.append(
                        deferringSparse(sparseRows, row: row) {
                            attendProjected(
                                x[slice], queries: queries[slice], keys: keys[slice],
                                values: values[slice], cache: scope.caches[row],
                                positionIds: Qwen4ExpBatchedQSA.positions(
                                    positionIds, row: row, batch: B, length: L),
                                indexProjection: indexProjection[slice], batchedRow: true,
                                roped: prepared != nil)
                        })
                }
            }
            // The deferred rows' attention, after the last row's gather.
            var whole: MLXArray?
            if let sparseRows { (rows, whole) = sparseRows.resolve(rows: rows, dtype: x.dtype) }
            if bankAttended ? scope.finishAfterBankAttention(length: L) : scope.finish(length: L) {
                Qwen4ExpBatchedQSAInvocation.record(batch: B)
            }
            output = whole ?? (rows.count == 1 ? rows[0] : concatenated(rows, axis: 0))
        }
        // The output gate as one compiled kernel (each op at its traced
        // dtype: the same values) where Qwen4's compiled chains are on.
        // The compiled gate reads the gate half of the q projection in place
        // (head layout, strided), so the reshape copy of `gate` is not made.
        let gated =
            Qwen4ExpFusions.isEnabled && output.dtype == gate.dtype
            ? Qwen35DecodeFusions.sigmoidGate(
                output.reshaped(B, L, attentionHeads, -1), qSplit[1]
            ).reshaped(B, L, -1)
            : output * sigmoid(gate)
        let gatedInput = Qwen4ExpStageRepeat.chained("qsa.out", gated) { outProjection($0) }
        return Qwen4ExpDecodeProfile.substage("qsa.out") { outProjection(gatedInput) }
    }

    /// Exact multirow rows that all attend densely (below the QSA budget, text
    /// positions): the rotary embeddings and the index queries/keys run once
    /// for every row, from the bank's per-row offsets (elementwise ops and
    /// per-row reductions: each row's values are its own window's), then each
    /// row appends its index history and attends its own pages exactly as
    /// `attendProjected` does. Nil (before any state changes) where a row
    /// needs another path. `DARKBLOOM_QWEN4_MULTIROW_DENSE=0` keeps the
    /// per-row path.
    private func attendRowsDense(
        _ x: MLXArray, queries: MLXArray, keys: MLXArray, values: MLXArray,
        bank: any CBv2AttendingLayerCache,
        views: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache],
        positionIds: MLXArray?, indexProjection: MLXArray, roped: Bool = false
    ) -> (rows: [MLXArray], bankAttended: Bool)? {
        guard maximumBatchRows == Qwen4ExpMultirow.maximumRows, Qwen4ExpMultirow.denseRows else {
            return nil
        }
        let B = x.dim(0)
        let L = x.dim(1)
        var offsets: [Int] = []
        offsets.reserveCapacity(B)
        for (row, view) in views.enumerated() {
            // Text rows keep the offset-based rotary path (no explicit planes).
            guard
                Qwen4ExpBatchedQSA.positions(positionIds, row: row, batch: B, length: L) == nil,
                let offset = (view as? KVCache)?.offset,
                !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                    offset: offset, compressRatio: indexer.compressRatio,
                    tokenBudget: indexer.tokenBudget),
                L == 1 || offset + L <= indexer.tokenBudget,
                // The per-row check is a dtype check; the rows share it.
                view.qwen4ValidateProjectedKV(keys: keys, values: values)
            else { return nil }
            offsets.append(offset)
        }
        let rowOffsets = bank.positionOffsets + 0
        // `roped`: the q/k kernel already applied each row's rotary.
        let rotatedQueries = roped ? queries : rope(queries, offset: rowOffsets)
        let rotatedKeys = roped ? keys : rope(keys, offset: rowOffsets)
        var ramps: [Int32] = []
        ramps.reserveCapacity(B * L)
        for offset in offsets {
            for position in offset ..< offset + L { ramps.append(Int32(position)) }
        }
        let window = indexerWindow(
            projected: indexProjection, positions: MLXArray(ramps, [B, L]))
        // A paged bank attends every row in one call (its rows share one K/V
        // write and one read pass: `PagedLayerCache.decodeExactSDPA`); the
        // views then only carry each row's index side-state.
        let bankAttends = Qwen4ExpMultirow.bankAttention && bank is PagedLayerCache
        // Every row's index window in one write per array where each row has
        // committed history (`Qwen4ExpIndexRowBatch`), else row by row.
        if asyncIndexerRelease {
            for view in views { (view as? PagedLayerCache)?.qwen4AsyncIndexerRelease = true }
        }
        let indexedTogether =
            Qwen4ExpMultirow.indexRowBatch
            && indexRowBatch.append(
                views: views, offsets: offsets, length: L, rawKeys: window.rawKeys,
                positions: window.positions, compressRatio: indexer.compressRatio)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(B)
        for (row, view) in views.enumerated() {
            let slice = row ..< row + 1
            // Dense attention does not read the index history. A row without
            // committed history (for example an assistant head that replayed
            // only K/V) clears its side-state exactly as its one-row call does.
            if !indexedTogether {
                _ = updateIndexer(
                    hidden: x[slice], cache: view, offset: offsets[row], positionIds: nil,
                    textPositions: nil, length: L,
                    prepared: {
                        (window.queries[slice], window.rawKeys[slice], window.positions[slice])
                    })
            }
            Qwen4ExpQSAInvocation.recordDense()
            // Bank rows are harvested after the bank call below.
            if bankAttends { continue }
            let output = view.updateAndAttend(
                queries: rotatedQueries[slice], keys: rotatedKeys[slice], values: values[slice],
                scale: scale, sinks: nil
            )
            .transposed(0, 2, 1, 3)
            .reshaped(1, L, -1)
            .asType(x.dtype)
            if !view.qwen4HasWriteFault, let layer = view as? PagedLayerCache,
                layer.rows.count == 1
            {
                CBv2Qwen4IndexerBind.harvest(view, into: layer.rows[0])
            } else if !view.qwen4HasWriteFault, let layer = view as? CBv2LayerCache,
                layer.rows.count == 1
            {
                CBv2Qwen4IndexerBind.harvest(view, into: layer.rows[0])
            }
            outputs.append(output)
        }
        if bankAttends {
            let harvestFirst = Qwen4ExpMultirow.harvestsBankRowsBeforeTheWriteForTesting
            if harvestFirst { harvestBankRows(views) }
            // The bank's shared gather is allocated at a stepped capacity
            // (`PagedGatherCapacity`, A3B only: this scope); same values.
            let attended = PagedGatherCapacity.$qwen4Scope.withValue(true) {
                // `denseRowsRead`: the bound transfers where they apply (nil,
                // before any state change, elsewhere).
                (denseRowsRead
                    ? (bank as? PagedLayerCache)?.qwen4AttendRowsDense(
                        queries: rotatedQueries, keys: rotatedKeys, values: values, scale: scale)
                    : nil)
                    ?? bank.updateAndAttend(
                        queries: rotatedQueries, keys: rotatedKeys, values: values, scale: scale,
                        sinks: nil)
            }
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, -1)
            .asType(x.dtype)
            // Harvest each row's index history only now that the bank call
            // advanced its KV owner: `harvest` caps the history at the row's
            // frontier, so before the write it dropped this window and, on
            // the next step, the whole history (a row then crossing the
            // budget had nothing to select from).
            if !harvestFirst { harvestBankRows(views) }
            return ([attended], true)
        }
        return (outputs, false)
    }

    /// A multirow call's one-row attention of `row`; under `sparseRows` a
    /// sparse decode row defers its attention to that collector.
    private func deferringSparse(
        _ sparseRows: Qwen4ExpBatchedSparseQSA.Collector?, row: Int, _ body: () -> MLXArray
    ) -> MLXArray {
        guard let sparseRows else { return body() }
        return Qwen4ExpBatchedSparseQSA.$pending.withValue(
            Qwen4ExpBatchedSparseQSA.Pending(collector: sparseRows, row: row), operation: body)
    }

    private func harvestBankRows(
        _ views: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache]
    ) {
        for view in views where !view.qwen4HasWriteFault {
            if let layer = view as? PagedLayerCache, layer.rows.count == 1 {
                CBv2Qwen4IndexerBind.harvest(view, into: layer.rows[0])
            }
        }
    }

    /// A mixed multirow batch (`Qwen4ExpMultirow.mixedDenseRows`): some rows
    /// past the QSA budget, at least two below it. The rows `attendRowsDense`
    /// takes (below the budget, text positions, decode or a window that stays
    /// below) attend together through a bank over just those rows
    /// (`PagedLayerCache.qwen4SubsetBank`: one shared K/V write and read pass,
    /// one rows-SDPA launch); every other row attends alone
    /// (`attendProjected`), as the whole batch did before. Rows are
    /// independent, so each keeps the bits of its own call. Returns each
    /// row's `[1, L, H]` output in row order; nil, before any state changes,
    /// where the batch is not mixed or the bank cannot take a subset.
    private func attendRowsSplit(
        _ x: MLXArray, queries: MLXArray, keys: MLXArray, values: MLXArray,
        bank: any CBv2AttendingLayerCache, scope: CBv2Qwen4BatchScope,
        positionIds: MLXArray?, indexProjection: MLXArray, roped: Bool,
        sparseRows: Qwen4ExpBatchedSparseQSA.Collector? = nil
    ) -> [MLXArray]? {
        Qwen4ExpMixedDenseRowsInvocation.record(.reached)
        guard Qwen4ExpMultirow.mixedDenseRows,
            maximumBatchRows == Qwen4ExpMultirow.maximumRows, Qwen4ExpMultirow.denseRows,
            Qwen4ExpMultirow.bankAttention
        else { return nil }
        guard let paged = bank as? PagedLayerCache else {
            Qwen4ExpMixedDenseRowsInvocation.record(.notPaged)
            return nil
        }
        let B = x.dim(0)
        let L = x.dim(1)
        // `attendRowsDense`'s per-row conditions. Its text rows keep
        // offset-based rotary, so the subset call takes no position planes.
        var dense: [Int] = []
        for (row, view) in scope.caches.enumerated() {
            if Qwen4ExpBatchedQSA.positions(positionIds, row: row, batch: B, length: L) == nil,
                let offset = (view as? KVCache)?.offset,
                !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                    offset: offset, compressRatio: indexer.compressRatio,
                    tokenBudget: indexer.tokenBudget),
                L == 1 || offset + L <= indexer.tokenBudget,
                view.qwen4ValidateProjectedKV(keys: keys, values: values)
            {
                dense.append(row)
            }
        }
        guard dense.count >= 2, dense.count < B else {
            Qwen4ExpMixedDenseRowsInvocation.record(.notMixed)
            return nil
        }
        guard let subset = paged.qwen4SubsetBank(dense) else {
            Qwen4ExpMixedDenseRowsInvocation.record(.noSubset)
            return nil
        }
        let pick = MLXArray(dense.map { Int32($0) })
        guard
            let together = attendRowsDense(
                x[pick], queries: queries[pick], keys: keys[pick], values: values[pick],
                bank: subset, views: dense.map { scope.caches[$0] }, positionIds: nil,
                indexProjection: indexProjection[pick], roped: roped)
        else {
            Qwen4ExpMixedDenseRowsInvocation.record(.denseDeclined)
            return nil
        }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(B)
        var next = 0
        for row in 0 ..< B {
            if next < dense.count, dense[next] == row {
                outputs.append(
                    together.bankAttended
                        ? together.rows[0][next ..< next + 1] : together.rows[next])
                next += 1
                continue
            }
            let slice = row ..< row + 1
            outputs.append(
                deferringSparse(sparseRows, row: row) {
                    attendProjected(
                        x[slice], queries: queries[slice], keys: keys[slice],
                        values: values[slice], cache: scope.caches[row],
                        positionIds: Qwen4ExpBatchedQSA.positions(
                            positionIds, row: row, batch: B, length: L),
                        indexProjection: indexProjection[slice], batchedRow: true,
                        roped: roped)
                })
        }
        Qwen4ExpMixedDenseRowsInvocation.record(dense: dense.count, alone: B - dense.count)
        return outputs
    }

    /// The original singleton attention arithmetic, after projection. A
    /// multirow caller supplies its own cache/positions and rejoins the
    /// output before the batched output projection.
    private func attendProjected(
        _ x: MLXArray, queries inputQueries: MLXArray, keys inputKeys: MLXArray,
        values: MLXArray, cache: any CBv2AttendingLayerCache,
        positionIds: MLXArray?, indexProjection: MLXArray? = nil,
        batchedRow: Bool = false, roped: Bool = false
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)
        precondition(B == 1, "Qwen4 sparse attention requires a request-local view")
        if let validation = cache as? any CBv2Qwen4GatheredCache,
            !validation.qwen4ValidateProjectedKV(keys: inputKeys, values: values)
        {
            // Shape-only placeholder. The engine rejects this entire graph
            // before sampling/evaluation and owns fenced row retirement.
            return MLXArray.zeros([B, L, attentionHeads * headDim], dtype: x.dtype)
        }
        var queries = inputQueries
        var keys = inputKeys
        let textPositions = Qwen4ExpTextPositions.canonicalText(positionIds, length: L)
        if let positionIds {
            (queries, keys) = mrope.apply(
                queries: queries, keys: keys, positionIds: positionIds)
        } else if !roped {
            let offsets = cache.positionOffsets + 0
            queries = rope(queries, offset: offsets)
            keys = rope(keys, offset: offsets)
        }
        let offset = (cache as? KVCache)?.offset ?? 0
        let gatheredCache = cache as? CBv2Qwen4GatheredCache
        defer {
            // Index and KV frontiers now describe the same completed graph.
            // The row owns the sidecar across bank recomposition and release.
            if let gatheredCache, !gatheredCache.qwen4HasWriteFault {
                if let layer = cache as? CBv2LayerCache, layer.rows.count == 1 {
                    CBv2Qwen4IndexerBind.harvest(gatheredCache, into: layer.rows[0])
                } else if let layer = cache as? PagedLayerCache, layer.rows.count == 1 {
                    CBv2Qwen4IndexerBind.harvest(gatheredCache, into: layer.rows[0])
                }
            }
        }
        let (indexerReady, indexQueries) = Qwen4ExpDecodeProfile.substage(
            "qsa.index",
            {
                updateIndexer(
                    hidden: x, cache: gatheredCache, offset: offset,
                    positionIds: positionIds, textPositions: textPositions, length: L,
                    indexProjection: indexProjection)
            }, arrays: { [$0.1].compactMap { $0 } + [queries, keys] })
        // A batched row needs its index history exactly where its one-row
        // call does: a window that must attend sparsely. A dense window
        // attends densely without it, as alone.
        if batchedRow, !(indexerReady && indexQueries != nil),
            windowNeedsSparseAttention(offset: offset, length: L)
        {
            return refusedWindow(
                cache: gatheredCache, batch: B, length: L, dtype: x.dtype,
                reason: "Qwen4 batched row past the QSA budget lacks its committed index history")
        }
        let longContextText = gatheredPrefillEligible(
            batch: B, length: L, offset: offset, positionIds: positionIds)
        if longContextText,
            let crossingCache = cache as? (any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache),
            crossingCache.qwen4SerializesRectangularAttention,
            Qwen4ExpGatheredQSA.serialCrossoverEligible(
                offset: offset, length: L, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget)
        {
            guard indexerReady, let indexQueries else {
                preconditionFailure("Qwen4 MTP crossover is missing trusted indexer state")
            }
            let output = Qwen4ExpGatheredQSA.attendCrossover(
                cache: crossingCache, queries: queries, keys: keys, values: values,
                indexQueries: indexQueries, offset: offset,
                queryHeads: attentionHeads, kvHeads: kvHeads, headDim: headDim,
                indexerHeadDim: indexer.headDim, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget, scale: scale,
                indexKeyNorm: { self.indexer.kLayerNorm($0) },
                applyIndexRope: { states, positions in
                    self.applyIndexRope(states, positions: positions)
                },
                incrementalDecode: pooledIncrementalDecode)
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if longContextText, let gatheredCache,
            gatheredCache.qwen4SerializesRectangularAttention,
            !Qwen4ExpNativeSparseGQA.canAttend(
                queries: queries, keys: keys, values: values,
                selectedWidth: indexer.tokenBudget / indexer.compressRatio)
        {
            guard indexerReady, let indexQueries else {
                preconditionFailure(
                    "Qwen4 canonical sparse verify is missing trusted indexer state")
            }
            let views = gatheredCache.updateKVAndAdvanceOffsets(keys: keys, values: values)
            if gatheredCache.qwen4HasWriteFault {
                return MLXArray.zeros([B, L, attentionHeads * headDim], dtype: x.dtype)
            }
            precondition(views.count == 1)
            let output = Qwen4ExpGatheredQSA.attendCanonicalSparseColumns(
                cache: gatheredCache, queries: queries, keys: views[0].keys,
                values: views[0].values,
                indexQueries: indexQueries, queryHeads: attentionHeads, kvHeads: kvHeads,
                headDim: headDim, indexerHeadDim: indexer.headDim,
                compressRatio: indexer.compressRatio, tokenBudget: indexer.tokenBudget,
                indexKeyNorm: { self.indexer.kLayerNorm($0) },
                applyIndexRope: { states, positions in
                    self.applyIndexRope(states, positions: positions)
                },
                incrementalDecode: pooledIncrementalDecode)
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if Qwen4ExpCompactQSA.enabled(), indexerReady, let indexQueries,
            indexer.compressRatio == 4, indexer.tokenBudget == 2048,
            Qwen4ExpTextPositions.isBatchOneText(positionIds, length: L),
            let selectedCache = cache as? any CBv2Qwen4SelectedKVCache,
            let output = Qwen4ExpCompactQSA.attend(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                cache: selectedCache, offset: offset, indexerHeadDim: indexer.headDim,
                indexKeyNorm: { self.indexer.kLayerNorm($0) },
                applyIndexRope: { states, positions in
                    self.applyIndexRope(states, positions: positions)
                },
                decodeSelector: decodeSelector, selectorV2: selectorV2, fusedGather: fusedGather,
                decodeCore: Qwen4ExpDecodePV.coreApplies(decodeCore, batchedRow: batchedRow),
                decodeQK: Qwen4ExpDecodePV.coreApplies(decodeQK, batchedRow: batchedRow),
                incrementalDecode: pooledIncrementalDecode, compactVerify: compactVerify)
        {
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if gatheredVerifyEligible(
            batch: B, length: L, offset: offset, positionIds: positionIds)
        {
            // mlx-serve `qsaVerifyGatherAttn` (S=2..15). Prefill native GQA
            // still streams the whole KV; that is the 80K Lightning TTFT miss.
            guard let gatheredCache, let indexQueries, indexerReady else {
                preconditionFailure(
                    "Qwen4 QSA long-context text verify cannot fall back to dense SDPA")
            }
            let views = gatheredCache.updateKVAndAdvanceOffsets(keys: keys, values: values)
            precondition(views.count == 1, "Qwen4 gathered QSA is B1-only")
            let kvLen = views[0].keys.dim(2)
            let indexKeyNorm: (MLXArray) -> MLXArray = { self.indexer.kLayerNorm($0) }
            let applyIndexRope: (MLXArray, MLXArray) -> MLXArray = { states, positions in
                self.applyIndexRope(states, positions: positions)
            }
            let pooled = Qwen4ExpPooledIndex.reuseOrCompute(
                cache: gatheredCache,
                compressRatio: indexer.compressRatio,
                logicalTokens: kvLen,
                indexKeyNorm: indexKeyNorm,
                applyIndexRope: applyIndexRope,
                incrementalDecode: pooledIncrementalDecode)
            let output = Qwen4ExpGatheredQSA.attendVerify(
                queries: queries,
                keys: views[0].keys,
                values: views[0].values,
                indexQueries: indexQueries,
                pooledIndexKeys: pooled,
                queryHeads: attentionHeads,
                kvHeads: kvHeads,
                headDim: headDim,
                indexerHeadDim: indexer.headDim,
                compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget,
                minKeyTokens: Qwen4ExpGatheredQSA.verifyMinKeyTokens())
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if longContextText {
            guard let gatheredCache, let indexQueries, indexerReady else {
                let stored = gatheredCache?.qwen4IndexKeys?.dim(1) ?? -1
                let storedPos = gatheredCache?.qwen4IndexPositionIds?.dim(-1) ?? -1
                let detail =
                    "gathered=\(gatheredCache != nil) ready=\(indexerReady) iq=\(indexQueries != nil) B=\(B) L=\(L) offset=\(offset) storedKeys=\(stored) storedPos=\(storedPos)"
                #if DEBUG
                try? detail.write(
                    to: URL(fileURLWithPath: "/tmp/qwen4-qsa-gathered-prefill-trap.txt"),
                    atomically: true, encoding: .utf8)
                #endif
                preconditionFailure(
                    "Qwen4 QSA long-context text prefill cannot fall back to dense SDPA \(detail)")
            }
            // Paged rows read their history from a contiguous mirror instead of
            // gathering it out of the pages for every chunk.
            Qwen4ExpPrefillMirror.arm(
                cache, keys: keys, boundedGather: boundedPrefillGather,
                charged: chargedPrefillMirror,
                gatherViews: prefillGatherViews, requiresAdmission: prefillMirrorRequiresAdmission)
            let gathersBefore = (cache as? PagedLayerCache)?.prefillHistoryGathers
            let views = Qwen4ExpDecodeProfile.substage(
                "qsa.kv_write",
                { gatheredCache.updateKVAndAdvanceOffsets(keys: keys, values: values) },
                arrays: { $0.flatMap { [$0.keys, $0.values] } })
            precondition(views.count == 1, "Qwen4 gathered QSA is B1-only")
            let indexKeyNorm: (MLXArray) -> MLXArray = { self.indexer.kLayerNorm($0) }
            let applyIndexRope: (MLXArray, MLXArray) -> MLXArray = { states, positions in
                self.applyIndexRope(states, positions: positions)
            }
            let kvLen = views[0].keys.dim(2)
            let pooled = Qwen4ExpDecodeProfile.substage(
                "qsa.pool",
                {
                    Qwen4ExpPooledIndex.reuseOrCompute(
                        cache: gatheredCache,
                        compressRatio: indexer.compressRatio,
                        logicalTokens: kvLen,
                        indexKeyNorm: indexKeyNorm,
                        applyIndexRope: applyIndexRope,
                        promptRows: L,
                        incrementalDecode: pooledIncrementalDecode)
                }, arrays: { [$0] })
            guard
                let indexKeys = Qwen4ExpIndexCapacity.logicalTokens(
                    gatheredCache.qwen4IndexKeys, length: kvLen),
                let indexPositionIds = Qwen4ExpIndexCapacity.logicalPositions(
                    gatheredCache.qwen4IndexPositionIds, length: kvLen)
            else {
                preconditionFailure(
                    "Qwen4 QSA indexer side-state shorter than the gathered KV")
            }
            let output = Qwen4ExpGatheredQSA.attend(
                queries: queries,
                keys: views[0].keys,
                values: views[0].values,
                indexQueries: indexQueries,
                indexKeys: indexKeys,
                indexPositionIds: indexPositionIds,
                queryHeads: attentionHeads,
                kvHeads: kvHeads,
                headDim: headDim,
                indexerHeadDim: indexer.headDim,
                compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget,
                indexKeyNorm: indexKeyNorm,
                applyIndexRope: applyIndexRope,
                pooledIndexKeys: pooled,
                scoreTile: scoreTile, inexactPrefill: inexactPrefill, selectorV2: selectorV2)
            Qwen4ExpQSALayerSync.afterAttend(output, keyTokens: views[0].keys.dim(2))
            if boundedPrefillGather, let gathersBefore,
                (cache as? PagedLayerCache)?.prefillHistoryGathers != gathersBefore
            {
                Qwen4ExpPrefillMirror.layerBoundary(output)
            }
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if gatheredDecodeEligible(batch: B, length: L, offset: offset, positionIds: positionIds) {
            // Fusion `_gathered_text_decode`. Past the budget the model is
            // sparse on every step; dense SDPA here would attend to rows QSA
            // never selects. B1 text always carries aligned indexer state from
            // its own prefill, so a miss is a contract break, not a fallback.
            guard let gatheredCache, let indexQueries, indexerReady else {
                preconditionFailure(
                    "Qwen4 QSA long-context text decode cannot fall back to dense SDPA")
            }
            let views = Qwen4ExpDecodeProfile.stageKV("qsa.kv_read") {
                gatheredCache.updateKVAndAdvanceOffsets(keys: keys, values: values)
            }
            precondition(views.count == 1, "Qwen4 gathered QSA is B1-only")
            let kvLen = views[0].keys.dim(2)
            let indexKeyNorm: (MLXArray) -> MLXArray = { self.indexer.kLayerNorm($0) }
            let applyIndexRope: (MLXArray, MLXArray) -> MLXArray = { states, positions in
                self.applyIndexRope(states, positions: positions)
            }
            let pooled = Qwen4ExpDecodeProfile.stage("qsa.pool") {
                Qwen4ExpPooledIndex.reuseOrCompute(
                    cache: gatheredCache,
                    compressRatio: indexer.compressRatio,
                    logicalTokens: kvLen,
                    indexKeyNorm: indexKeyNorm,
                    applyIndexRope: applyIndexRope,
                    incrementalDecode: pooledIncrementalDecode)
            }
            let output = Qwen4ExpDecodeProfile.stage("qsa.attend") {
                Qwen4ExpGatheredQSA.attendDecode(
                    queries: queries,
                    keys: views[0].keys,
                    values: views[0].values,
                    indexQueries: indexQueries,
                    pooledIndexKeys: pooled,
                    queryHeads: attentionHeads,
                    kvHeads: kvHeads,
                    headDim: headDim,
                    indexerHeadDim: indexer.headDim,
                    compressRatio: indexer.compressRatio,
                    tokenBudget: indexer.tokenBudget,
                    decodeSelector: selectorV2)
            }
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if batchedRow, windowNeedsSparseAttention(offset: offset, length: L) {
            return refusedWindow(
                cache: gatheredCache, batch: B, length: L, dtype: x.dtype,
                reason: "Qwen4 batched long-context attention cannot fall back to dense SDPA")
        }
        Qwen4ExpQSAInvocation.recordDense()
        return Qwen4ExpDecodeProfile.substage("qsa.dense") {
            // `denseDecodeRead`: the covering read where it applies (nil,
            // before any state change, elsewhere).
            ((denseDecodeRead
                ? (cache as? PagedLayerCache)?.qwen4AttendDense(
                    queries: queries, keys: keys, values: values, scale: scale)
                : nil)
                ?? cache.updateAndAttend(
                    queries: queries, keys: keys, values: values,
                    scale: scale, sinks: nil))
                .transposed(0, 2, 1, 3)
                .reshaped(B, L, -1)
                .asType(x.dtype)
        }
    }

    private func qwen4Linear(_ linear: Linear, _ x: MLXArray) -> MLXArray {
        Qwen4ExpAffineQMM.apply(linear, x)
    }

    /// `o_proj` through the exact affine QMV; multi-row calls on the tile QMV
    /// when `tileOutProjection` (same bits per row).
    private func outProjection(_ x: MLXArray) -> MLXArray {
        Qwen4ExpAffineQMM.apply(oProj, x, tile: tileOutProjection ? true : nil)
    }

    /// The load-time self-check of `o_proj`'s tile kinds (`tileOutProjection`)
    /// and the projection fold's (`tileProjectionFold`). Returns (kinds
    /// checked, failed).
    func preCheckTiles() -> (checked: Int, failed: Int) {
        let out = tileOutProjection ? Qwen4ExpAffineQMM.preCheckTiles(oProj) : (0, 0)
        let fold =
            tileProjectionFold
            ? Qwen4ExpQSAProjectionFold.preCheckTiles([qProj, kProj, vProj, indexer.indexQKProj])
            : (0, 0)
        return (out.0 + fold.0, out.1 + fold.1)
    }

    /// The load-time self-checks of the batched sparse rows' kinds
    /// (`batchedSparseRows`: this geometry at the activation dtype;
    /// `batchedSparseSelect`: every binding class of the selection;
    /// `wideSparseSelect`: every binding class of the wide selection).
    /// Returns (kinds checked, failed).
    func preCheckSparseRows() -> (checked: Int, failed: Int) {
        guard batchedSparseRows, kvHeads > 0, attentionHeads % kvHeads == 0,
            headDim == Qwen4ExpBatchedSparseQSA.headDim
        else { return (0, 0) }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(qNorm.weight.dtype)
        let rows = Qwen4ExpBatchedSparseQSA.preCheck(
            gqa: attentionHeads / kvHeads, dtypes: [dtype], verify: batchedSparseVerify)
        guard batchedSparseSelect else { return rows }
        let select = Qwen4ExpBatchedSparseSelect.preCheck(
            dtypes: [dtype], verify: batchedSparseVerify)
        let wide =
            wideSparseSelect
            ? Qwen4ExpWideSelect.preCheck(dtypes: [dtype], verify: batchedSparseVerify) : (0, 0)
        return (
            rows.checked + select.checked + wide.0, rows.failed + select.failed + wide.1
        )
    }

    /// Whether a one-request window attends sparsely past the QSA budget
    /// (a verify/prompt window ending past it, or a decode token whose
    /// completed blocks exceed it); below it QSA is exactly dense attention.
    private func windowNeedsSparseAttention(offset: Int, length: Int) -> Bool {
        length > 1
            ? offset + length > indexer.tokenBudget
            : Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offset, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget)
    }

    /// A batched row's window that no exact path can serve: record a typed
    /// cache fault (the engine rejects the graph and retires its rows with an
    /// error) and return a shape-only placeholder; trap only when the cache
    /// has no fault latch.
    private func refusedWindow(
        cache: CBv2Qwen4GatheredCache?, batch: Int, length: Int, dtype: DType, reason: String
    ) -> MLXArray {
        guard let cache, cache.qwen4RefuseWindow(reason) else { preconditionFailure(reason) }
        return MLXArray.zeros([batch, length, attentionHeads * headDim], dtype: dtype)
    }

    /// Fusion `_gathered_text_prefill_eligible` widened to B1 multimodal:
    /// an image/video window past the QSA budget is indexed with its genuine
    /// three-plane M-RoPE (stored in the sidecar) instead of falling to dense
    /// SDPA, which would attend to rows official QSA never selects.
    private func gatheredPrefillEligible(
        batch: Int, length: Int, offset: Int, positionIds: MLXArray?
    ) -> Bool {
        batch == 1
            && length > 1
            && offset + length > indexer.tokenBudget
            && Qwen4ExpTextPositions.isBatchOnePositions(positionIds, length: length)
    }

    /// mlx-serve verify-width gather: B1 text, S in 2..15, past the QSA
    /// budget and the union-vs-cache floor. Dense SDPA here would attend to
    /// rows QSA never selects.
    private func gatheredVerifyEligible(
        batch: Int, length: Int, offset: Int, positionIds: MLXArray?
    ) -> Bool {
        guard Qwen4ExpGatheredQSA.verifyGatherEnabled() else { return false }
        guard batch == 1,
            length >= 2,
            length <= Qwen4ExpGatheredQSA.verifyMaxQueryTokens,
            Qwen4ExpTextPositions.isBatchOneText(positionIds, length: length)
        else { return false }
        let keyTokens = offset + length
        guard keyTokens > Qwen4ExpGatheredQSA.verifyMinKeyTokens() else { return false }
        guard keyTokens > indexer.tokenBudget else { return false }
        let blockBudget = indexer.tokenBudget / max(indexer.compressRatio, 1)
        guard
            let geom = Qwen4ExpGatheredQSA.verifyGeometry(
                queryTokens: length, keyTokens: keyTokens,
                compressRatio: indexer.compressRatio, blockBudget: blockBudget),
            geom.gatheredRows > 0, geom.gatheredRows < keyTokens
        else { return false }
        return Qwen4ExpGatheredQSA.decodeCrossesBudget(
            offset: offset, compressRatio: indexer.compressRatio,
            tokenBudget: indexer.tokenBudget)
    }

    /// Request-local singleton whose
    /// completed blocks exceed the budget. Below that, official full attention
    /// is exactly QSA (every block is selected) and stays on dense SDPA.
    private func gatheredDecodeEligible(
        batch: Int, length: Int, offset: Int, positionIds: MLXArray?
    ) -> Bool {
        batch == 1
            && length == 1
            && Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offset, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget)
            && Qwen4ExpTextPositions.isBatchOnePositions(positionIds, length: 1)
    }

    private func applyIndexRope(_ states: MLXArray, positions: MLXArray) -> MLXArray {
        mrope.apply(queries: states, keys: states, positionIds: positions).0
    }

    /// Fusion indexer `_apply_rope(x, position_ids)`: index queries and the
    /// stored raw keys carry the same M-RoPE the attention path uses, so an
    /// image window is roped with its genuine three planes, not a text ramp.
    /// `projected` is `[B, L, nHeads + kvHeads, D]`; every op is per row
    /// (elementwise or a per-row reduction), so a cohort's rows equal their
    /// one-request windows.
    func indexerWindow(projected: MLXArray, positions: MLXArray) -> IndexerWindow {
        // Text positions: the norm and the rope in one launch (the same values).
        if let rotation = mrope.defaultRotation,
            let queries = Qwen4ExpIndexQueryKernel.apply(
                projected: projected, heads: indexer.nHeads,
                weight: indexer.qLayerNorm.weight, eps: indexer.qLayerNorm.eps,
                positions: positions, invFreq: rotation.invFreq, rotaryDim: rotation.rotaryDim)
        {
            return (
                queries, projected[0..., 0..., indexer.nHeads..., 0...].squeezed(axis: 2),
                positions
            )
        }
        let queries = indexer.qLayerNorm(projected[0..., 0..., 0 ..< indexer.nHeads, 0...])
            .transposed(0, 2, 1, 3)
        let rawKeys = projected[0..., 0..., indexer.nHeads..., 0...].squeezed(axis: 2)
        return (
            applyIndexRope(queries, positions: positions).transposed(0, 2, 1, 3), rawKeys,
            positions
        )
    }

    /// One request's index queries, raw index keys and their positions for
    /// this window (`updateIndexer` builds them after its frontier checks;
    /// exact multirow rows pass their slice of the cohort's).
    typealias IndexerWindow = (queries: MLXArray, rawKeys: MLXArray, positions: MLXArray)

    private func updateIndexer(
        hidden: MLXArray, cache: CBv2Qwen4GatheredCache?, offset: Int,
        positionIds: MLXArray?, textPositions: MLXArray?, length: Int,
        indexProjection: MLXArray? = nil, prepared: (() -> IndexerWindow)? = nil
    ) -> (Bool, MLXArray?) {
        guard let cache else { return (false, nil) }
        if asyncIndexerRelease { (cache as? PagedLayerCache)?.qwen4AsyncIndexerRelease = true }
        let B = hidden.dim(0)
        precondition(B == 1, "Qwen4 index state must be updated per request")
        if cache.qwen4IndexKeys == nil {
            if let layer = cache as? CBv2LayerCache, layer.rows.count == 1 {
                _ = CBv2Qwen4IndexerBind.restore(cache, from: layer.rows[0])
            } else if let layer = cache as? PagedLayerCache, layer.rows.count == 1 {
                _ = CBv2Qwen4IndexerBind.restore(cache, from: layer.rows[0])
            }
        }
        guard
            CBv2Qwen4IndexerFrontier.covers(
                offset, count: cache.qwen4IndexTokenCount,
                keys: cache.qwen4IndexKeys, positions: cache.qwen4IndexPositionIds)
        else {
            cache.clearQwen4IndexerState()
            return (false, nil)
        }
        Qwen4ExpPooledIndex.reconcileCommittedFrontier(
            cache: cache,
            committedTokens: offset,
            compressRatio: indexer.compressRatio)
        let window =
            prepared?()
            ?? indexerWindow(
                projected: indexProjection
                    ?? qwen4Linear(indexer.indexQKProj, hidden).reshaped(
                        B, length, indexer.nHeads + indexer.kvHeads, indexer.headDim),
                positions: Qwen4ExpTextPositions.indexerPositions(
                    positionIds: positionIds, textPositions: textPositions,
                    offset: offset, length: length))
        let indexQueries = window.queries
        let rawKeys = window.rawKeys
        let positions = window.positions
        let end = offset + length
        if Qwen4ExpIndexCapacity.isEnabled() {
            if let stored = cache.qwen4IndexKeys, let storedPos = cache.qwen4IndexPositionIds {
                guard stored.dim(1) >= offset, storedPos.dim(-1) >= offset else {
                    cache.clearQwen4IndexerState()
                    return (false, nil)
                }
                let aligned = Qwen4ExpIndexCapacity.alignPositionRanks(
                    stored: storedPos, rows: positions)
                cache.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                    buffer: stored, offset: offset, rows: rawKeys)
                cache.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                    buffer: aligned.stored, offset: offset, rows: aligned.rows)
            } else if offset == 0 {
                cache.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                    buffer: nil, offset: 0, rows: rawKeys)
                cache.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                    buffer: nil, offset: 0, rows: positions)
            } else {
                cache.clearQwen4IndexerState()
                return (false, nil)
            }
            // Do not eval the capacity bank here. Prefill attend already
            // materializes the logical prefix; a per-layer eval is the same
            // sync that made `DARKBLOOM_QWEN4_QSA_POOLED_INCREMENTAL=1` miss
            // 80K live (late_visible 90.3 s). Default is this buffer;
            // concat is the kill-switch path.
        } else if let stored = cache.qwen4IndexKeys, let storedPos = cache.qwen4IndexPositionIds {
            guard stored.dim(1) >= offset, storedPos.dim(-1) >= offset else {
                cache.clearQwen4IndexerState()
                return (false, nil)
            }
            let prefixKeys = stored.dim(1) == offset ? stored : stored[0..., 0 ..< offset, 0...]
            let prefixPos =
                storedPos.dim(-1) == offset
                ? storedPos : Qwen4ExpIndexCapacity.logicalPositions(storedPos, length: offset)
            guard let prefixPos else {
                cache.clearQwen4IndexerState()
                return (false, nil)
            }
            let aligned = Qwen4ExpIndexCapacity.alignPositionRanks(
                stored: prefixPos, rows: positions)
            cache.qwen4IndexKeys = concatenated([prefixKeys, rawKeys], axis: 1)
            cache.qwen4IndexPositionIds = concatenated(
                [aligned.stored, aligned.rows], axis: -1)
        } else if offset == 0 {
            cache.qwen4IndexKeys = rawKeys
            cache.qwen4IndexPositionIds = positions
        } else {
            cache.clearQwen4IndexerState()
            return (false, nil)
        }
        let keysReady =
            Qwen4ExpIndexCapacity.logicalTokens(cache.qwen4IndexKeys, length: end) != nil
            && Qwen4ExpIndexCapacity.logicalPositions(cache.qwen4IndexPositionIds, length: end)
                != nil
        if keysReady {
            cache.qwen4IndexTokenCount = end
        }
        return (keysReady, indexQueries)
    }
}

// MARK: - Decoder

final class Qwen4ExpDecoderLayer: Module {
    let isLinear: Bool
    let hasPLE: Bool
    /// `Qwen4ExpMultirow`, fixed at construction.
    let exactMultirow: Bool
    /// The GDN mixer's window step moves its FP32 state rows as `float4`s
    /// (`Qwen4ExpGDNVecState`, `qwen4_moe` by default), fixed at construction.
    let vecGDNState: Bool
    /// A prompt window's staged GDN and PLE states are evaluated with the
    /// layer (`Qwen4ExpGDNPrefill.stateTieApplies`: `qwen4_moe` by default).
    let tiesPrefillStates: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen35SparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    init(
        _ args: Qwen4ExpTextConfiguration, layerIdx: Int, mmapPLE: Bool,
        fuseGateUp: Bool = true
    ) throws {
        let layerType = args.layerTypes[layerIdx]
        self.isLinear = layerType == "linear_attention"
        self.hasPLE = args.pleLayerIds.contains(layerIdx + 1)
        self.exactMultirow = Qwen4ExpMultirow.isEnabled(modelType: args.modelType)
        self.vecGDNState =
            layerType == "linear_attention"
            && Qwen4ExpGDNVecState.applies(modelType: args.modelType)
        self.tiesPrefillStates = Qwen4ExpGDNPrefill.stateTieApplies(modelType: args.modelType)
        let bridge = try args.qwen35BridgeConfiguration()
        if isLinear {
            _linearAttn.wrappedValue = Qwen35GatedDeltaNet(
                bridge, qkNormalization: .qwen4L2, outputGate: try args.recurrentOutputGate(),
                qwen4Tile: Qwen4ExpTileQMV.applies(modelType: args.modelType),
                qwen4NarrowTile: Qwen4ExpNarrowQMV.applies(modelType: args.modelType),
                inexactPrefill: Qwen4ExpInexactOptIn.qualified(modelType: args.modelType))
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        _mlp.wrappedValue = Qwen35SparseMoeBlock(
            bridge,
            fuseGateUp: fuseGateUp,
            weightedReductionProfile: .qwen4ProductionSwiGLU)
        if hasPLE, let pleIndex = args.pleLayerIds.firstIndex(of: layerIdx + 1) {
            _ple.wrappedValue = Qwen4ExpPLELayer(
                args, layerIndex: layerIdx, pleIndex: pleIndex, mmap: mmapPLE)
        }
        _attnHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ hidden: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        pleCache: ArraysCache? = nil
    ) -> MLXArray {
        var hiddenStates = Qwen4ExpActivation.keep(hidden)
        if let ple {
            hiddenStates = hiddenStates + ple(hiddenStates, inputIds: inputIds, cache: pleCache)
        }
        let (attnMixed, attnHyper, attnInject) = attnHyperConnection(hiddenStates)
        let attnBranch: MLXArray
        if isLinear {
            attnBranch = linearAttn!(
                attnMixed, mask: ssmMask, cache: cache as? MambaCache, nConfirmed: 0)
        } else {
            attnBranch = selfAttn!(attnMixed, mask: attentionMask, cache: cache)
        }
        let mlpMixed: MLXArray
        let mlpHyper: MLXArray
        let mlpInject: MLXArray
        if mlpHyperConnection.canInjectThenProject(
            branch: attnBranch, hyper: attnHyper, injection: attnInject)
        {
            (mlpHyper, mlpMixed, mlpInject) = mlpHyperConnection.injectThenProject(
                branch: attnBranch, hyper: attnHyper, injection: attnInject)
        } else {
            hiddenStates = applyHyperInjection(
                branch: attnBranch, hyper: attnHyper, injection: attnInject)
            (mlpMixed, mlpHyper, mlpInject) = mlpHyperConnection(hiddenStates)
        }
        let mlpBranch = Qwen4ExpSparseMoePrefill.apply(mlp, mlpMixed) ?? mlp(mlpMixed)
        return applyHyperInjection(branch: mlpBranch, hyper: mlpHyper, injection: mlpInject)
    }

    func cbv2Forward(
        _ x: MLXArray,
        inputIds: MLXArray,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        captureRecurrentWindow: Bool = false
    ) -> MLXArray {
        // Stage keys mirror Fusion's `_profile_stage` boundaries; no-ops
        // unless DARKBLOOM_QWEN4_DECODE_PROFILE=1 sampled this call.
        let output = cbv2ForwardDeferred(
            .hidden(x), inputIds: inputIds, modelLayerIndex: modelLayerIndex,
            attentionCache: attentionCache, recurrentState: recurrentState,
            positionIds: positionIds, captureRecurrentWindow: captureRecurrentWindow)
        let out = materialize(output)
        Qwen4ExpDecodeProfile.dumpStage("mlp_residual", layer: modelLayerIndex, out)
        return out
    }

    /// A layer's output stream, or its MLP branch before injection so the
    /// next mixer can inject it inside its own compiled call.
    enum Residual {
        case hidden(MLXArray)
        case pending(branch: MLXArray, hyper: MLXArray, injection: MLXArray)
    }

    func materialize(_ residual: Residual) -> MLXArray {
        switch residual {
        case .hidden(let hidden):
            return hidden
        case .pending(let branch, let hyper, let injection):
            return Qwen4ExpDecodeProfile.stage("mlp_residual") {
                applyHyperInjection(branch: branch, hyper: hyper, injection: injection)
            }
        }
    }

    /// `cbv2Forward` that takes and returns a `Residual`: a pending
    /// injection from the previous layer runs inside this layer's attention
    /// mixer call where `canInjectThenProject` holds (no PLE). Bit-identical
    /// to materializing it first.
    func cbv2ForwardDeferred(
        _ input: Residual,
        inputIds: MLXArray,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        captureRecurrentWindow: Bool = false
    ) -> Residual {
        // Stage keys mirror Fusion's `_profile_stage` boundaries; no-ops
        // unless DARKBLOOM_QWEN4_DECODE_PROFILE=1 sampled this call.
        typealias P = Qwen4ExpDecodeProfile
        var hiddenStates: MLXArray
        let attnMixed: MLXArray
        let attnHyper: MLXArray
        let attnInject: MLXArray
        if ple == nil, case .pending(let branch, let hyper, let injection) = input,
            attnHyperConnection.canInjectThenProject(
                branch: branch, hyper: hyper, injection: injection)
        {
            (attnHyper, attnMixed, attnInject) = P.stage3("mlp_residual+attn_hc") {
                attnHyperConnection.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
            }
            hiddenStates = attnHyper
            P.dumpStage("input", layer: modelLayerIndex, hiddenStates)
        } else {
            hiddenStates = Qwen4ExpActivation.keep(materialize(input))
            if let ple {
                hiddenStates = P.stage("ple") {
                    hiddenStates
                        + ple.cbv2Forward(
                            hiddenStates, inputIds: inputIds, recurrentState: recurrentState,
                            captureRecurrentWindow: captureRecurrentWindow,
                            tieState: tiesPrefillStates)
                }
            }
            P.dumpStage("input", layer: modelLayerIndex, hiddenStates)
            (attnMixed, attnHyper, attnInject) = P.stage3("attn_hc") {
                attnHyperConnection(hiddenStates)
            }
        }
        P.dumpStage("attn_hc.mixed", layer: modelLayerIndex, attnMixed)
        P.dumpStage("attn_hc.inject", layer: modelLayerIndex, attnInject)
        let attnBranch: MLXArray
        if isLinear {
            precondition(attentionCache == nil, "Qwen4 recurrent layer received attention KV")
            // Its window step may move the FP32 state rows as float4s
            // (`Qwen4ExpGDNVecState`, same bits; this layer's scope).
            attnBranch = Qwen4ExpGDNVecState.$scope.withValue(vecGDNState) {
                P.stage("gdn") { () -> MLXArray in
                    if !captureRecurrentWindow, recurrentState.count == 1,
                        let prefill = Qwen4ExpGDNPrefill.recurrent(
                            linearAttn!, attnMixed,
                            states: [
                                recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
                            ],
                            tieStates: tiesPrefillStates)
                    {
                        // A one-request prompt window: Qwen4's own prefill chain.
                        do {
                            try recurrentState[0].stage(
                                modelLayerIndex: modelLayerIndex, conv: prefill.states[0].conv!,
                                ssm: prefill.states[0].ssm!)
                        } catch {
                            preconditionFailure(
                                "Qwen4 GDN prefill stage failed at layer \(modelLayerIndex): \(error)"
                            )
                        }
                        return prefill.output
                    }
                    return if captureRecurrentWindow {
                        linearAttn!.cbv2ForwardCaptured(
                            attnMixed, modelLayerIndex: modelLayerIndex,
                            recurrentState: recurrentState,
                            preferCapturedStacks: true)
                    } else {
                        linearAttn!.cbv2Forward(
                            Qwen4ExpStageRepeat.chained("gdn", attnMixed) { input in
                                self.linearAttn!.cbv2Recurrent(
                                    input,
                                    states: recurrentState.map {
                                        $0.inputState(modelLayerIndex: modelLayerIndex)
                                    }
                                ).output
                            },
                            modelLayerIndex: modelLayerIndex,
                            recurrentState: recurrentState)
                    }
                }
            }
        } else {
            guard let attentionCache else {
                preconditionFailure("Qwen4 QSA layer is missing its CBv2 cache")
            }
            attnBranch = P.stage("qsa") {
                selfAttn!.cbv2Forward(attnMixed, cache: attentionCache, positionIds: positionIds)
            }
        }
        P.dumpStage("attn_branch", layer: modelLayerIndex, attnBranch)
        let mlpMixed: MLXArray
        let mlpHyper: MLXArray
        let mlpInject: MLXArray
        if mlpHyperConnection.canInjectThenProject(
            branch: attnBranch, hyper: attnHyper, injection: attnInject)
        {
            let hcBranch = Qwen4ExpStageRepeat.chained("hc", attnBranch) {
                self.mlpHyperConnection.injectThenProject(
                    branch: $0, hyper: attnHyper, injection: attnInject
                ).1
            }
            (mlpHyper, mlpMixed, mlpInject) = P.stage3("attn_residual+mlp_hc") {
                mlpHyperConnection.injectThenProject(
                    branch: hcBranch, hyper: attnHyper, injection: attnInject)
            }
            hiddenStates = mlpHyper
            P.dumpStage("attn_residual", layer: modelLayerIndex, hiddenStates)
        } else {
            hiddenStates = P.stage("attn_residual") {
                applyHyperInjection(branch: attnBranch, hyper: attnHyper, injection: attnInject)
            }
            P.dumpStage("attn_residual", layer: modelLayerIndex, hiddenStates)
            hiddenStates = Qwen4ExpStageRepeat.chained("hc", hiddenStates) {
                self.mlpHyperConnection($0).0
            }
            (mlpMixed, mlpHyper, mlpInject) = P.stage3("mlp_hc") {
                mlpHyperConnection(hiddenStates)
            }
        }
        P.dumpStage("mlp_hc.mixed", layer: modelLayerIndex, mlpMixed)
        let mlpBranch = P.stage("moe") {
            routedMLP(Qwen4ExpStageRepeat.chained("moe", mlpMixed) { self.routedMLP($0) })
        }
        P.dumpStage("moe", layer: modelLayerIndex, mlpBranch)
        return .pending(branch: mlpBranch, hyper: mlpHyper, injection: mlpInject)
    }

    /// Exact multirow rows (decode and MTP cohort verify) never sort their
    /// expert assignments: at 64 (eight top-8 decode rows) SwitchGLU would
    /// group them by expert and reduce through the sorted path, which rounds
    /// differently from the unsorted reduction every smaller cohort and the
    /// one-request call use. Unsorted, each (row, expert) pair stays its own
    /// M = 1 gathered product and per-assignment down-projection QMV.
    private func routedMLP(_ x: MLXArray) -> MLXArray {
        guard exactMultirow, Qwen4ExpMultirow.isMultirowWindow(x) else {
            // Prompt windows (`[1, T, H]`, T > 16): the Qwen4 MoE prefill
            // dispatch (`Qwen4ExpSparseMoePrefill`), else the shared block.
            return Qwen4ExpSparseMoePrefill.apply(mlp, x) ?? mlp(x)
        }
        return SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) { mlp(x) }
    }

    private func applyHyperInjection(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray
    ) -> MLXArray {
        if Qwen4ExpFusions.isEnabled {
            return Qwen4ExpFusions.hyperInjection(
                branch: branch, hyper: hyper, injection: injection)
        }
        let weighted = branch.expandedDimensions(axis: -2) * injection.expandedDimensions(axis: -1)
        return Qwen4ExpActivation.keep(hyper + weighted.reshaped(hyper.shape))
    }
}

final class Qwen4ExpTextModelInner: Module {
    let configuration: Qwen4ExpTextConfiguration
    /// `Qwen4ExpCPUPreramp` (`DARKBLOOM_QWEN4_CPU_PRERAMP`, off: nil): a helper
    /// core kept busy around the engine's idle gaps; the forward only reports
    /// when it begins and ends.
    let cpuPreramp: Qwen4ExpCPUPreramp?
    /// `Qwen4ExpMultirow`, fixed at construction.
    let exactMultirow: Bool
    let batchingPolicy = Qwen4ExpBatchedQSAPolicyState()
    var currentBatchedQSAPolicy: Bool {
        let attention = layers.compactMap(\.selfAttn)
        return !attention.isEmpty && attention.allSatisfy(\.batchedQSAEnabled)
    }
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, mmapPLE: Bool) throws {
        self.configuration = args
        self.cpuPreramp = Qwen4ExpCPUPreramp.make(modelType: args.modelType)
        self.exactMultirow = Qwen4ExpMultirow.isEnabled(modelType: args.modelType)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        _layers.wrappedValue = try (0 ..< args.hiddenLayers).map { index in
            try Qwen4ExpDecoderLayer(args, layerIdx: index, mmapPLE: mmapPLE)
        }
        // oQ4e has no final `norm`. Fusion tiles embeddings by `hc_count`
        // and mixes the residual streams here (`use_combine=False`).
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        super.init()
    }

    func embedAndTile(_ inputs: MLXArray, inputEmbeddings: MLXArray? = nil) -> MLXArray {
        let embedded = inputEmbeddings ?? embedTokens(inputs)
        return Qwen4ExpActivation.keep(
            tiled(embedded, repetitions: [1, 1, configuration.hcCount]))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        cpuPreramp?.forwardBegan()
        defer { cpuPreramp?.forwardEnded() }
        batchingPolicy.sealOnForward { currentBatchedQSAPolicy }
        var hidden = embedAndTile(inputs)
        let pleCount = layers.filter { $0.ple != nil }.count
        if let cache {
            precondition(
                cache.count == layers.count + pleCount,
                "Qwen4 request cache must include attention/GDN and PLE state")
        }
        let attentionCaches = cache.map { Array($0.prefix(layers.count)) }
        let mask = createAttentionMask(h: hidden, cache: attentionCaches)
        var pleCacheIndex = layers.count
        for (index, layer) in layers.enumerated() {
            let pleCache: ArraysCache?
            if layer.ple != nil {
                pleCache = cache?[pleCacheIndex] as? ArraysCache
                precondition(cache == nil || pleCache != nil, "Qwen4 PLE cache has the wrong type")
                pleCacheIndex += 1
            } else {
                pleCache = nil
            }
            hidden = layer(
                hidden,
                inputIds: inputs,
                attentionMask: mask,
                ssmMask: nil,
                cache: attentionCaches?[index], pleCache: pleCache)
        }
        return hyperConnectionMixer.mix(hidden)
    }

    func cbv2ForwardResidual(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false
    ) -> MLXArray {
        // The engine's step forward (`cbv2Forward` and MTP verify enter here).
        cpuPreramp?.forwardBegan()
        defer { cpuPreramp?.forwardEnded() }
        batchingPolicy.sealOnForward { currentBatchedQSAPolicy }
        let shapeCall =
            CBv2ForwardShapeObservation.isActive
            ? CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: inputs.dim(0), sequenceWidth: inputs.dim(1)) : nil
        defer { shapeCall?.end() }
        precondition(
            caches.count == layers.filter({ !$0.isLinear }).count,
            "Qwen4 CBv2 requires only QSA caches")
        let slice = recurrentState.first?.layerSlice
        var hiddenStates =
            slice?.pending?.0
            ?? Qwen4ExpDecodeProfile.stage("embed+mask") {
                embedAndTile(inputs, inputEmbeddings: inputEmbeddings)
            }
        let layerSubmission = Qwen4ExpLayerSubmission.plan(
            batchSize: inputs.dim(0), sequenceWidth: inputs.dim(1),
            hasEmbeddings: inputEmbeddings != nil, hasPositions: positionIds != nil,
            positionsAreCanonicalText: Qwen4ExpTextPositions.isReadbackFreeText(
                positionIds, length: inputs.dim(1)),
            caches: caches, maximumRows: exactMultirow ? Qwen4ExpMultirow.maximumRows : 1)
        var attentionIndex = 0
        // A layer's MLP injection runs inside the next layer's attention mixer
        // call unless stage dumps need each layer's stream. Early submission
        // enqueues the MLP branch instead of the stream: the branch's call
        // also computes the stream's other two inputs.
        let deferInjection =
            Qwen4ExpDecodeProfile.dumpDirectory == nil
            || Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        var residual = Qwen4ExpDecoderLayer.Residual.hidden(hiddenStates)
        if let slice, let pending = slice.pending {
            residual = .pending(branch: pending.0, hyper: pending.1, injection: pending.2)
            attentionIndex = slice.attention
            slice.pending = nil
        }
        let first = slice?.next ?? 0
        for modelLayerIndex in first ..< layers.count {
            if let slice, modelLayerIndex - first >= slice.limit,
                case .pending(let branch, let hyper, let injection) = residual
            {
                slice.pending = (branch, hyper, injection)
                slice.next = modelLayerIndex
                slice.attention = attentionIndex
                return branch
            }
            let layer = layers[modelLayerIndex]
            let attentionCache: (any CBv2AttendingLayerCache)?
            if layer.isLinear {
                attentionCache = nil
            } else {
                attentionCache = caches[attentionIndex]
                precondition(
                    attentionCache!.kind.modelLayerIndex == nil
                        || attentionCache!.kind.modelLayerIndex == modelLayerIndex,
                    "Qwen4 CBv2 attention cache mapped to the wrong model layer")
                attentionIndex += 1
            }
            if deferInjection {
                residual = layer.cbv2ForwardDeferred(
                    residual,
                    inputIds: inputs,
                    modelLayerIndex: modelLayerIndex,
                    attentionCache: attentionCache,
                    recurrentState: recurrentState,
                    positionIds: positionIds,
                    captureRecurrentWindow: captureRecurrentWindow)
                if let layerSubmission, case .pending(let branch, _, _) = residual {
                    Qwen4ExpDecodeProfile.timed("submit") { layerSubmission.submit(branch) }
                }
            } else {
                hiddenStates = layer.cbv2Forward(
                    layer.materialize(residual),
                    inputIds: inputs,
                    modelLayerIndex: modelLayerIndex,
                    attentionCache: attentionCache,
                    recurrentState: recurrentState,
                    positionIds: positionIds,
                    captureRecurrentWindow: captureRecurrentWindow)
                if let layerSubmission {
                    Qwen4ExpDecodeProfile.timed("submit") { layerSubmission.submit(hiddenStates) }
                }
                residual = .hidden(hiddenStates)
            }
        }
        guard let last = layers.last else { return hiddenStates }
        return last.materialize(residual)
    }

    func cbv2Forward(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false
    ) -> MLXArray {
        let residual = cbv2ForwardResidual(
            inputs, inputEmbeddings: inputEmbeddings, caches: caches,
            recurrentState: recurrentState, positionIds: positionIds,
            captureRecurrentWindow: captureRecurrentWindow)
        return Qwen4ExpDecodeProfile.stage("final_hc") { hyperConnectionMixer.mix(residual) }
    }
}

/// Explicit teardown seam for SSD-backed PLE resources. Providers call this
/// after draining the engine and before dropping the model container; object
/// deinitialization remains a backstop, not the primary lifecycle.
public protocol Qwen4ExpExternalPLEReleasing: AnyObject {
    func releaseExternalPLEResources()
}

/// Load-time validation seam for SSD-backed PLE resources. Providers invoke
/// this after checkpoint weights are loaded but before constructing a serving
/// engine, so a missing/corrupt mmap catalog is a model-load error instead of
/// a process trap during the first request.
public protocol Qwen4ExpExternalPLEValidating: AnyObject {
    func validateExternalPLEResources() throws
}

public class Qwen4ExpTextModel:
    Module, LLMModel, KVCacheDimensionProvider
{
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4ExpTextConfiguration
    /// Where the n-gram table lives, fixed at construction.
    public let pleResidency: Qwen4ExpPLEResidencyMode
    public var mmapPLE: Bool { pleResidency == .ssd }
    private let pleDirectoryLease: Qwen4ExpPLEDirectoryLease?
    /// The head masks `Qwen4ExpReservedTokenMask.reservedIDs` (`qwen4_moe`).
    /// A flag, not an array: a stored `MLXArray` would become a parameter.
    let masksReservedTokens: Bool
    /// Verify windows score on the multi-token head (`Qwen4ExpMultirowHead`).
    let multirowHead: Bool
    /// Prompt steps submit their layers early (`Qwen4ExpPrefillLayerSubmit`).
    let submitsPromptLayersEarly: Bool
    /// The engine wakes for enqueues and backs off its idle recheck (`Qwen4ExpIdleWake`).
    let wakesIdleEngine: Bool
    /// ... and from 1 s of idle every 200 ms (`Qwen4ExpIdleWakeLongBackoff`).
    let idleWakeLongBackoff: Bool
    /// ... and a kick that wakes it coalesces a burst (`Qwen4ExpIdleWakeCoalesce`).
    let idleWakeCoalesce: Bool
    /// Greedy decode rows take the engine's certified-token offers
    /// (`Qwen4ExpGreedyPick`, `qwen4_moe`).
    let greedyPick: Bool

    @ModuleInfo(key: "model") var model: Qwen4ExpTextModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    /// Staged by `loadWeights` before `sanitize` so split oQ4e
    /// `switch_mlp.{gate,up}_proj` halves fuse only when they share a policy.
    public var checkpointPerLayerQuantization: BaseConfiguration.PerLayerQuantization?

    public convenience init(_ args: Qwen4ExpTextConfiguration) {
        self.init(
            args, pleResidency: Qwen4ExpPLEResidency.resolvedMode(forModelType: args.modelType))
    }

    public init(_ args: Qwen4ExpTextConfiguration, pleResidency: Qwen4ExpPLEResidencyMode) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.pleResidency = pleResidency
        let mmapPLE = pleResidency == .ssd
        self.pleDirectoryLease = mmapPLE ? Qwen4ExpPLEResidency.retainCurrentDirectory() : nil
        self.masksReservedTokens = Qwen4ExpReservedTokenMask.applies(
            modelType: args.modelType, vocabularySize: args.vocabularySize)
        self.multirowHead = Qwen4ExpMultirowHead.applies(modelType: args.modelType)
        self.submitsPromptLayersEarly = Qwen4ExpPrefillLayerSubmit.applies(
            modelType: args.modelType)
        self.wakesIdleEngine = Qwen4ExpIdleWake.applies(modelType: args.modelType)
        self.idleWakeLongBackoff = Qwen4ExpIdleWakeLongBackoff.applies(modelType: args.modelType)
        self.idleWakeCoalesce = Qwen4ExpIdleWakeCoalesce.applies(modelType: args.modelType)
        self.greedyPick = Qwen4ExpGreedyPick.applies(modelType: args.modelType)
        do {
            _model.wrappedValue = try Qwen4ExpTextModelInner(args, mmapPLE: mmapPLE)
        } catch {
            fatalError("Qwen4ExpTextModel construction failed: \(error)")
        }
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        headLogits(model(inputs, cache: cache))
    }

    /// Head logits through the exact affine QMV whenever the shape allows.
    /// Stock `QuantizedLinear` picks a different Metal kernel for one row
    /// (qmv) than for a verify window (qmm), and the two round the 8-bit
    /// g64 lm_head differently (3 of 4,096 outputs at N=4,096 in a direct
    /// check). Lightning verify columns must score with the same bits as
    /// serial decode or MTP and non-MTP outputs diverge at temperature 0.
    /// The QMV equals stock qmv at T=1, so serial decode is unchanged.
    func headLogits(_ hidden: MLXArray) -> MLXArray {
        let headInput = Qwen4ExpStageRepeat.chained("head", hidden) {
            self.maskReserved(self.unmaskedHeadLogits($0))
        }
        return maskReserved(unmaskedHeadLogits(headInput))
    }

    private func unmaskedHeadLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_HEAD"] == "0" {
                return lmHead(hidden)
            }
            return Qwen4ExpMultirowHead.logits(lmHead, hidden, multiToken: multirowHead)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Reserved special-token slots at the dtype's lowest finite value for
    /// `qwen4_moe` (`Qwen4ExpReservedTokenMask`); other heads unchanged.
    func maskReserved(_ logits: MLXArray) -> MLXArray {
        guard masksReservedTokens else { return logits }
        return Qwen4ExpReservedTokenMask.apply(logits, mask: Qwen4ExpReservedTokenMask.sharedMask)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        let attention: [KVCache] = model.layers.map { layer in
            layer.isLinear ? MambaCache() : KVCacheSimple()
        }
        // Preserve layer-indexed attention/GDN positions; PLE state is also
        // owned by this request rather than retained on the shared model.
        let ple: [KVCache] = model.layers.compactMap { layer in
            layer.ple == nil ? nil : ArraysCache(size: 2)
        }
        return attention + ple
    }

    public var loraLayers: [Module] { model.layers }

    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.cbv2LayerKinds }

    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        configuration.cbv2RecurrentStateSpec(
            activationDType: Qwen4ExpActivation.hiddenDType(from: model.embedTokens))
    }

    public var cbv2Capabilities: CBv2ModelCapabilities { configuration.cbv2Capabilities }
    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try cbv2LayerKinds.enumerated().map { storageIndex, kind in
            try makeLayerCache(kind.modelLayerIndex ?? storageIndex, kind)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = weights
        weights = weights.filter { key, _ in
            !Qwen4ExpWeightSanitizer.shouldDrop(key, mmapPLE: mmapPLE)
        }
        if configuration.tieWordEmbeddings {
            weights["lm_head.weight"] = nil
        }
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)
        for (key, value) in weights {
            var value = value
            if key.contains("conv1d.weight") && value.ndim == 3 && value.dim(-1) != 1 {
                value = value.movedAxis(source: 2, destination: 1)
            }
            sanitized[key] = value
        }
        if configuration.numExperts > 0 {
            sanitized = qwen35FuseSwitchMLPGateUp(
                weights: sanitized,
                perLayerQuantization: checkpointPerLayerQuantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: self) })
        }
        Qwen4ExpWeightSanitizer.injectMissingNgramWeightScale(
            into: &sanitized, pleLayerIds: configuration.pleLayerIds)
        return sanitized
    }
}

public class Qwen4ExpModel:
    Module, LLMModel, KVCacheDimensionProvider
{
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "language_model") var languageModel: Qwen4ExpTextModel

    /// Resolves the residency from the top-level `model_type`, the type the
    /// factory's directory lease used.
    public convenience init(_ args: Qwen4ExpConfiguration) {
        self.init(
            args, pleResidency: Qwen4ExpPLEResidency.resolvedMode(forModelType: args.modelType))
    }

    public init(_ args: Qwen4ExpConfiguration, pleResidency: Qwen4ExpPLEResidencyMode) {
        let text = Qwen4ExpTextModel(args.textConfig, pleResidency: pleResidency)
        self.vocabularySize = text.vocabularySize
        self.kvHeads = text.kvHeads
        _languageModel.wrappedValue = text
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.newCache(parameters: parameters)
    }

    public var loraLayers: [Module] { languageModel.loraLayers }

    public var cbv2LayerKinds: [CBv2LayerKind] { languageModel.cbv2LayerKinds }
    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        languageModel.cbv2RecurrentStateSpec
    }
    public var cbv2Capabilities: CBv2ModelCapabilities { languageModel.cbv2Capabilities }
    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try languageModel.newCacheV2(makeLayerCache: makeLayerCache)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        for (key, value) in weights {
            if Qwen4ExpWeightSanitizer.shouldDrop(key, mmapPLE: languageModel.mmapPLE) {
                continue
            }
            var key = key
            if key.hasPrefix("model.language_model") {
                key = key.replacingOccurrences(
                    of: "model.language_model", with: "language_model.model")
            } else if !key.hasPrefix("language_model.") {
                key = "language_model." + key
            }
            sanitized[key] = value
        }
        if languageModel.configuration.numExperts > 0 {
            sanitized = qwen35FuseSwitchMLPGateUp(
                weights: sanitized,
                perLayerQuantization: checkpointPerLayerQuantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: self) })
        }
        return languageModel.sanitize(weights: sanitized)
    }
}

extension Qwen4ExpTextModel: QuantizationPathAliasing {
    public func quantizationPathAliases(for path: String) -> [String] {
        qwen35GateUpQuantizationAliases(for: path)
    }
}

extension Qwen4ExpTextModel: QuantizationPolicyReceiving {}

extension Qwen4ExpTextModel: CheckpointWeightLoadFiltering {
    public var checkpointWeightLoadFilter: CheckpointWeightLoadFilter {
        Qwen4ExpCheckpointLoad.filter(
            mmapPLE: mmapPLE, keepVisionTower: false)
    }

    public var skipWholeShardPrefetch: Bool { mmapPLE }
}

extension Qwen4ExpTextModel: Qwen4ExpExternalPLEReleasing {
    public func releaseExternalPLEResources() {
        for layer in model.layers {
            layer.ple?.releaseExternalResources()
        }
        pleDirectoryLease?.release()
    }
}

extension Qwen4ExpTextModel: Qwen4ExpExternalPLEValidating {
    public func validateExternalPLEResources() throws {
        for layer in model.layers {
            try layer.ple?.validateExternalResources()
        }
    }
}

extension Qwen4ExpTextModel: Qwen4ExpPLEResidencyReporting {
    /// Binds a resident table's shards for the GPU row gather after the
    /// checkpoint loads, so the first forward does not evaluate them. On
    /// `qwen4_moe`, also runs the exact tile QMV's self-checks for every
    /// tile kind its projections can take (`Qwen4ExpTileQMV`; one GDN layer's
    /// banks and one attention layer's o_proj cover every layer's shapes, plus
    /// the target head's), so serving never syncs on a first-use check.
    public func prepare() throws {
        for layer in model.layers {
            layer.ple?.prepareResidentGather()
        }
        prepareTileSelfChecks()
        prepareHCFoldRPT8SelfChecks()
        prepareHCSelfChecks()
        prepareNarrowTileSelfChecks()
        prepareSparseRowsSelfChecks()
        prepareConcurrentMTPKernels()
    }

    /// `DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS`: on unless `0/false/no/off`.
    /// Read once.
    static let prepareMTPKernelsEnabled: Bool = preparesMTPKernels(
        environment: Qwen4ExpEnvironment.snapshot)

    static func preparesMTPKernels(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Decode rows the MTP warm-ups cover: every cohort that drafts under the
    /// default cap (`moeDefaultCohortMaximumRows`, one to four rows). Larger
    /// cohorts (cap raised or removed) compile on first use.
    static var preparedCohortRows: Int {
        Qwen4ExpInlineMTPAssistant.moeDefaultCohortMaximumRows - 1
    }

    /// Pre-compiles the bounded Metal kernels hit on solo and concurrent MTP
    /// verify/draft paths so cold Metal pipeline caches (fresh signed binaries,
    /// sandboxed runs) do not stall live generation for several seconds.
    func prepareConcurrentMTPKernels() {
        guard Self.prepareMTPKernelsEnabled,
            configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var warmed: [MLXArray] = []
        let dtype = Qwen4ExpActivation.hiddenDType(from: model.embedTokens)
        // Cohort shapes only where exact multirow decodes several rows.
        let cohortRows = model.exactMultirow ? Self.preparedCohortRows : 1

        // 1. GDN fused window step (B=1 solo & B>1 multirow rows, S=1...4).
        if let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn {
            let channels = (2 * gdn.numKHeads + gdn.numVHeads) * 128
            let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
            let ssmOne = MLXArray.zeros([1, gdn.numVHeads, 128, 128], dtype: .float32)
            let ssmTwo = [ssmOne, ssmOne]
            Qwen4ExpGDNVecState.$scope.withValue(
                Qwen4ExpGDNVecState.applies(modelType: configuration.modelType)
            ) {
                for steps in 1 ... 4 {
                    let qkv1 = MLXArray.zeros([1, steps, channels], dtype: .bfloat16)
                    let z1 = MLXArray.zeros([1, steps, gdn.numVHeads, 128], dtype: .bfloat16)
                    let ab1 = MLXArray.zeros([1, steps, gdn.numVHeads], dtype: .bfloat16)
                    let conv1 = MLXArray.zeros([1, 3, channels], dtype: .bfloat16)
                    if let out = Qwen4ExpGDNFusedStep.apply(
                        qkv: qkv1, z: z1, a: ab1, b: ab1, convState: conv1,
                        convWeight: gdn.conv1d.weight, ssm: ssmOne, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads)
                    {
                        warmed.append(out.normed)
                    }
                    guard cohortRows > 1 else { continue }
                    let qkv2 = MLXArray.zeros([2, steps, channels], dtype: .bfloat16)
                    let z2 = MLXArray.zeros([2, steps, gdn.numVHeads, 128], dtype: .bfloat16)
                    let ab2 = MLXArray.zeros([2, steps, gdn.numVHeads], dtype: .bfloat16)
                    let conv2 = MLXArray.zeros([2, 3, channels], dtype: .bfloat16)
                    if let out = Qwen4ExpGDNFusedStep.apply(
                        qkv: qkv2, z: z2, a: ab2, b: ab2, convState: conv2,
                        convWeight: gdn.conv1d.weight, ssmRows: ssmTwo, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads)
                    {
                        warmed.append(out.normed)
                    }
                }
            }
        }

        // 2. PLE shard gather (window = 1...4) and n-gram ID kernel.
        if let ple = model.layers.first(where: { $0.ple != nil })?.ple {
            let hcHidden = configuration.hcCount * configuration.hiddenSize
            for batch in 1 ... cohortRows {
                for width in 1 ... 4 {
                    let y = ple(
                        MLXArray.zeros([batch, width, hcHidden], dtype: dtype),
                        inputIds: MLXArray.zeros([batch, width], dtype: .int32))
                    warmed.append(y)
                }
            }
        }

        // 3. Hyper-connection fused kernels (solo T=1 and grouped T>1, with & without residual).
        if let layer = model.layers.first {
            let h = configuration.hiddenSize
            let hc = configuration.hcCount
            let hcHidden = hc * h
            for (b, t) in [(1, 1), (1, 2), (2, 1), (2, 2)] where b <= cohortRows {
                let hyper = MLXArray.zeros([b, t, hcHidden], dtype: dtype)
                let (attnMixed, _, _) = layer.attnHyperConnection(hyper)
                warmed.append(attnMixed)
                let branch = MLXArray.zeros([b, t, h], dtype: dtype)
                let injection = MLXArray.ones([b, t, hc], dtype: dtype)
                if layer.mlpHyperConnection.canInjectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                {
                    let (_, mlpMixed, _) = layer.mlpHyperConnection.injectThenProject(
                        branch: branch, hyper: hyper, injection: injection)
                    warmed.append(mlpMixed)
                }
            }
        }

        // 4. MoE routed decode/verify folds and router GEMV (B = 1 ... 4 rows of
        // widths 1 ... 4: 1 ... 16 token rows).
        if let moe = model.layers.first?.mlp {
            let h = configuration.hiddenSize
            for batch in 1 ... cohortRows {
                for width in 1 ... 4 {
                    let x = MLXArray.zeros([batch, width, h], dtype: dtype)
                    let y = SwitchGLUSortScope.$minimumAssignments.withValue(
                        batch > 1 ? Int.max : nil
                    ) {
                        moe(x)
                    }
                    warmed.append(y)
                }
            }
        }

        // 5. Draft vocabulary prefix QMV (solo rows=1 & multi-token rows=2,4,8) & TopTwo.
        if let head = lmHead as? QuantizedLinear, head.mode == .affine, head.bias == nil,
            let biases = head.biases
        {
            let h = configuration.hiddenSize
            for tier in Qwen4ExpInlineMTPAssistant.qwen4MoEDraftVocabularyTiers
            where tier < head.weight.dim(0) {
                let w = head.weight[0 ..< tier]
                let s = head.scales[0 ..< tier]
                let b = biases[0 ..< tier]
                if let y1 = Qwen4ExpAffineQMV.tryMatmul(
                    x: MLXArray.zeros([1, 1, h], dtype: dtype),
                    weight: w, scales: s, biases: b,
                    bits: head.bits, groupSize: head.groupSize,
                    multiToken: false, tile: false)
                {
                    warmed.append(y1)
                }
                for rows in [2, 4, 8] where cohortRows > 1 {
                    if let y = Qwen4ExpAffineQMV.tryMatmul(
                        x: MLXArray.zeros([rows, 1, h], dtype: dtype),
                        weight: w, scales: s, biases: b,
                        bits: head.bits, groupSize: head.groupSize,
                        multiToken: true,
                        multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup,
                        tile: false)
                    {
                        warmed.append(y)
                    }
                }
            }
            if let yFull = Qwen4ExpAffineQMV.tryMatmul(
                x: MLXArray.zeros([1, 1, h], dtype: dtype),
                weight: head.weight, scales: head.scales, biases: biases,
                bits: head.bits, groupSize: head.groupSize,
                multiToken: false, tile: false)
            {
                warmed.append(yFull)
            }
            for batch in [1, 2] where batch <= cohortRows {
                let topTwo = cbv2MTPTopTwo(
                    MLXArray.zeros([batch, 2, head.weight.dim(0)], dtype: dtype))
                warmed.append(topTwo.ids)
                warmed.append(topTwo.values)
            }
        }

        if !warmed.isEmpty {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(warmed)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let message =
                "[qwen4-mtp-prepare] pre-warmed \(warmed.count) bounded MTP/multirow pipelines,"
                + " \(String(format: "%.0f", ms)) ms\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    /// The batched sparse rows' self-check (`Qwen4ExpBatchedSparseQSA`; one
    /// attention layer's kind covers every layer), so serving never syncs on
    /// a first-use check.
    func prepareSparseRowsSelfChecks() {
        guard let attention = model.layers.first(where: { $0.selfAttn != nil })?.selfAttn,
            attention.batchedSparseRows
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = attention.preCheckSparseRows()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        guard result.checked > 0 else { return }
        let ok = result.checked - result.failed
        let message: String =
            "[qwen4-sparse-rows] load-time self-check: \(result.checked) kinds, \(ok) ok, "
            + "\(result.failed) mismatched (those keep the per-row path), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// `qwen4_moe`: the act-once HC launches' self-checks (one mixer's banks
    /// cover every layer's shapes), so serving never syncs on a first use.
    func prepareHCSelfChecks() {
        guard let mixer = model.layers.first?.attnHyperConnection, mixer.hcActOnce else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = mixer.preCheckActOnce()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        Qwen4ExpHCFused.logAct(
            "load-time self-check: \(result.checked) probes, \(result.checked - result.failed) ok, "
                + "\(result.failed) mismatched (those grids keep recomputing), "
                + String(format: "%.0f ms", ms))
    }

    /// `DARKBLOOM_QWEN4_HC_RPT8` (opt-in): the folded HC launch's 8-row
    /// self-checks (one mixer's banks cover every layer's shapes), before act
    /// once's so its probes run on the launches serving takes.
    func prepareHCFoldRPT8SelfChecks() {
        guard let mixer = model.layers.first?.attnHyperConnection, mixer.hcFoldRPT8 else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = mixer.preCheckFoldRPT8()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        Qwen4ExpHCFoldRPT8.log(
            "load-time self-check: \(result.checked) probes, \(result.checked - result.failed) ok, "
                + "\(result.failed) mismatched (those keep 4 rows), "
                + String(format: "%.0f ms", ms))
    }

    /// The narrow-tile QMV's self-checks (`Qwen4ExpNarrowQMV`; one GDN
    /// layer's in- and out-projection cover every layer's shapes), so serving
    /// never syncs on a first-use check.
    func prepareNarrowTileSelfChecks() {
        guard let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn,
            gdn.qwen4NarrowTile
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = gdn.qwen4PreCheckNarrowTile()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        guard result.checked > 0 else { return }
        let ok = result.checked - result.failed
        let message: String =
            "[qwen4-narrow-tile] load-time self-check: \(result.checked) kinds, \(ok) ok, "
            + "\(result.failed) mismatched (those keep the one-row route), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    func prepareTileSelfChecks() {
        guard Qwen4ExpTileQMV.applies(modelType: configuration.modelType) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var checked = 0
        var failed = 0
        if let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn {
            let result = gdn.qwen4PreCheckTiles()
            checked += result.checked
            failed += result.failed
        }
        if let attention = model.layers.first(where: { $0.selfAttn != nil })?.selfAttn {
            let result = attention.preCheckTiles()
            checked += result.checked
            failed += result.failed
        }
        // The target head's kinds (its verify windows and batched rows), when
        // it scores through `Qwen4ExpMultirowHead` with its tile on.
        if multirowHead, Qwen4ExpMultirowHead.tileEnabledInProcess, let lmHead,
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_HEAD"] != "0"
        {
            let result = Qwen4ExpAffineQMM.preCheckTiles(lmHead)
            checked += result.checked
            failed += result.failed
        }
        Qwen4ExpTileQMV.logLoad(
            checked: checked, failed: failed,
            milliseconds: Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
    }
}

extension Qwen4ExpModel: QuantizationPathAliasing {
    public func quantizationPathAliases(for path: String) -> [String] {
        qwen35GateUpQuantizationAliases(for: path)
    }
}

extension Qwen4ExpModel: QuantizationPolicyReceiving {
    public var checkpointPerLayerQuantization: BaseConfiguration.PerLayerQuantization? {
        get { languageModel.checkpointPerLayerQuantization }
        set { languageModel.checkpointPerLayerQuantization = newValue }
    }
}

extension Qwen4ExpModel: CheckpointWeightLoadFiltering {
    public var checkpointWeightLoadFilter: CheckpointWeightLoadFilter {
        Qwen4ExpCheckpointLoad.filter(
            mmapPLE: languageModel.mmapPLE, keepVisionTower: false)
    }

    public var skipWholeShardPrefetch: Bool { languageModel.mmapPLE }
}

extension Qwen4ExpModel: Qwen4ExpExternalPLEReleasing {
    public func releaseExternalPLEResources() {
        languageModel.releaseExternalPLEResources()
    }
}

extension Qwen4ExpModel: Qwen4ExpExternalPLEValidating {
    public func validateExternalPLEResources() throws {
        try languageModel.validateExternalPLEResources()
    }
}

extension Qwen4ExpModel: Qwen4ExpPLEResidencyReporting {
    public var pleResidency: Qwen4ExpPLEResidencyMode { languageModel.pleResidency }

    public func prepare() throws {
        try languageModel.prepare()
    }
}

public enum Qwen4ExpPLEResidencyError: Error, LocalizedError, Equatable {
    case conflictingActiveModel

    public var errorDescription: String? {
        switch self {
        case .conflictingActiveModel:
            return "A different Qwen4 PLE checkpoint is already resident"
        }
    }
}

public enum Qwen4ExpPLEResidency {
    /// Legacy switch: `1` selects `.ssd`, `0` selects `.memory`.
    /// `residencyFlag` wins when both are set.
    public static let mmapFlag = "DARKBLOOM_QWEN4_PLE_SSD_OFFLOAD"
    public static let qwen4ExpModelTypes: Set<String> = [
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
    ]

    /// Checkpoint types whose n-gram table is memory resident by default.
    /// Flash-Next (`qwen4_exp*`) keeps SSD rows by default.
    public static let residentByDefaultModelTypes: Set<String> = [
        "qwen4_moe",
        "qwen4_moe_text",
    ]

    private static let directoryLock = NSLock()
    nonisolated(unsafe) private static var _modelDirectory: URL?
    nonisolated(unsafe) private static var _retainCount = 0

    /// A loaded model owns its binding independently of the temporary loader
    /// adoption. Its idempotent lease also closes on model deinitialization.
    public static func retainCurrentDirectory() -> Qwen4ExpPLEDirectoryLease? {
        directoryLock.lock()
        defer { directoryLock.unlock() }
        guard let directory = _modelDirectory, _retainCount < Int.max else { return nil }
        _retainCount += 1
        return Qwen4ExpPLEDirectoryLease(directory: directory)
    }

    public static var modelDirectory: URL? {
        get {
            directoryLock.lock()
            defer { directoryLock.unlock() }
            return _modelDirectory
        }
        set {
            directoryLock.lock()
            _modelDirectory = newValue.map { $0.standardizedFileURL }
            _retainCount = newValue == nil ? 0 : 1
            directoryLock.unlock()
        }
    }

    public static var retainCount: Int {
        directoryLock.lock()
        defer { directoryLock.unlock() }
        return _retainCount
    }

    public static var resolvedModelDirectory: URL? {
        modelDirectory
    }

    public static var useMmap: Bool { useMmap(forModelType: nil) }

    /// Whether `resolvedMode(forModelType:)` is `.ssd`.
    public static func useMmap(forModelType modelType: String?) -> Bool {
        resolvedMode(forModelType: modelType) == .ssd
    }

    public static func isQwen4ExpModelType(_ modelType: String?) -> Bool {
        guard let modelType else { return false }
        return qwen4ExpModelTypes.contains(modelType)
    }

    /// Temporary factory ownership. Construct the model while this lease is
    /// alive so its own lease is retained before the factory scope exits.
    /// Use the already decoded type rather than rereading a mutable config.
    /// A memory-resident table reads no files, so it takes no lease.
    public static func acquireLoadLease(
        directory: URL, modelType: String?
    ) throws -> Qwen4ExpPLEDirectoryLease? {
        guard isQwen4ExpModelType(modelType), resolvedMode(forModelType: modelType) == .ssd
        else { return nil }
        guard adopt(directory: directory) else {
            throw Qwen4ExpPLEResidencyError.conflictingActiveModel
        }
        return Qwen4ExpPLEDirectoryLease(directory: directory.standardizedFileURL)
    }

    public static func configDeclaresQwen4Exp(at directory: URL) -> Bool {
        let url = directory.appendingPathComponent("config.json")
        guard let data = try? weightFileContents(of: url),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return isQwen4ExpModelType(json["model_type"] as? String)
    }

    /// Bind the process-wide mmap root only for a Qwen4 checkpoint.
    /// A live different tree is left alone (one PLE root per process).
    /// Returns whether this directory is now retained.
    @discardableResult
    public static func adoptIfQwen4Exp(directory: URL) -> Bool {
        guard configDeclaresQwen4Exp(at: directory) else { return false }
        return adopt(directory: directory)
    }

    /// Provider load seam: non-Qwen4 models need no binding, while a Qwen4
    /// checkpoint must either retain its own tree or fail before loading.
    /// Continuing after `adopt` returns false would make its PLE layer resolve
    /// rows from the already-live checkpoint's process-wide root.
    @discardableResult
    public static func adoptForLoadIfQwen4Exp(directory: URL) throws -> Bool {
        guard configDeclaresQwen4Exp(at: directory) else { return false }
        guard adopt(directory: directory) else {
            throw Qwen4ExpPLEResidencyError.conflictingActiveModel
        }
        return true
    }

    @discardableResult
    public static func adopt(directory: URL) -> Bool {
        let url = directory.standardizedFileURL
        directoryLock.lock()
        defer { directoryLock.unlock() }
        if let current = _modelDirectory {
            if current == url {
                _retainCount += 1
                return true
            }
            if _retainCount > 0 {
                return false
            }
        }
        _modelDirectory = url
        _retainCount = 1
        return true
    }

    public static func release(directory: URL) {
        let url = directory.standardizedFileURL
        directoryLock.lock()
        defer { directoryLock.unlock() }
        guard _modelDirectory == url else { return }
        _retainCount = max(0, _retainCount - 1)
        if _retainCount == 0 {
            _modelDirectory = nil
        }
    }

    public static func reset() {
        directoryLock.lock()
        _modelDirectory = nil
        _retainCount = 0
        directoryLock.unlock()
    }
}

extension Qwen4ExpTextModel: CBv2PositionAxisProviding {
    public var cbv2PositionAxisCount: Int? { 3 }
}

extension Qwen4ExpTextModel: CBv2PositionedRecurrentLanguageModelForwardable,
    CBv2PositionedRecurrentEmbeddingForwardable
{
    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        positionedForward(
            tokens, inputEmbedding: nil, cache: caches,
            recurrentState: recurrentState, positionIds: nil)
    }

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        positionedForward(
            tokens, inputEmbedding: nil, cache: caches,
            recurrentState: recurrentState, positionIds: positionIds)
    }

    public var supportsVisionSpanPrefill: Bool { false }
    public var supportsCausalVisionPrefill: Bool { true }

    public func scaledInputEmbeddings(_ inputs: MLXArray) -> MLXArray {
        model.embedTokens(inputs)
    }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?
    ) -> MLXArray {
        preconditionFailure("Qwen4 embedding prefill requires request-owned recurrent state")
    }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        positionedForward(
            inputs, inputEmbedding: inputEmbedding, cache: cache,
            recurrentState: recurrentState, positionIds: positionIds)
    }

    private func positionedForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        let attending = (cache ?? []).map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        // Fusion `_decode_profile_context_tokens`: the QSA cache offset
        // before this step is the visible context length.
        let contextTokens = (attending.first as? KVCache)?.offset ?? 0
        typealias P = Qwen4ExpDecodeProfile
        P.beginDump(
            inputs: inputs, inputEmbeddings: inputEmbedding, contextTokens: contextTokens,
            kind: "serial")
        defer { P.endDumpIfPending() }
        if let sample = P.beginFine(
            inputs: inputs, inputEmbeddings: inputEmbedding, contextTokens: contextTokens)
        {
            let totalStart = P.now()
            let hidden = model.cbv2Forward(
                inputs, inputEmbeddings: inputEmbedding, caches: attending,
                recurrentState: recurrentState, positionIds: positionIds)
            sample.modelNs = P.now() &- totalStart
            let logits = headLogits(hidden)
            P.endFine(sample, logits: logits, totalStart: totalStart)
            P.endDump(logits: logits)
            return logits
        }
        if let coarse = P.beginCoarse(
            inputs: inputs, inputEmbeddings: inputEmbedding, contextTokens: contextTokens)
        {
            let buildStart = P.now()
            let hidden = model.cbv2Forward(
                inputs, inputEmbeddings: inputEmbedding, caches: attending,
                recurrentState: recurrentState, positionIds: positionIds)
            let logits = headLogits(hidden)
            P.endCoarse(coarse, logits: logits, buildStart: buildStart)
            P.endDump(logits: logits)
            return logits
        }
        let hidden = model.cbv2Forward(
            inputs, inputEmbeddings: inputEmbedding, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds)
        let logits = headLogits(hidden)
        P.endDump(logits: logits)
        // A greedy decode step's tokens and non-finite flags from these
        // logits (`Qwen4ExpGreedyPick`), when the engine offers it.
        if greedyPick,
            let placeholder = Qwen4ExpGreedyPick.fulfill(
                CBv2CertifiedTokenRequest.current, logits: logits)
        {
            return placeholder
        }
        return logits
    }
}

extension Qwen4ExpTextModel: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool { false }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        let attending = (cache ?? []).map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        typealias P = Qwen4ExpDecodeProfile
        let sample = P.beginPrefill(
            inputs: inputs, contextTokens: (attending.first as? KVCache)?.offset ?? 0)
        let totalStart = P.now()
        let hidden = model.cbv2Forward(
            inputs, inputEmbeddings: inputEmbedding, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds)
        let result: MLXArray
        switch requirement {
        case .evaluationOnly:
            result = hidden[0..., -1, 0 ..< 1]
        case .lastPositionLogits:
            let last = hidden[0..., -1, 0...]
            result = headLogits(last)
        }
        if let sample {
            sample.modelNs = P.now() &- totalStart
            P.endFine(sample, logits: result, totalStart: totalStart)
        }
        return result
    }
}

extension Qwen4ExpModel: CBv2PositionAxisProviding {
    public var cbv2PositionAxisCount: Int? { languageModel.cbv2PositionAxisCount }
}

extension Qwen4ExpModel: CBv2PositionedRecurrentLanguageModelForwardable,
    CBv2PositionedRecurrentEmbeddingForwardable
{
    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        languageModel.cbv2Forward(tokens, caches: caches, recurrentState: recurrentState)
    }

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        languageModel.cbv2Forward(
            tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds)
    }

    public var supportsVisionSpanPrefill: Bool { languageModel.supportsVisionSpanPrefill }
    public var supportsCausalVisionPrefill: Bool { languageModel.supportsCausalVisionPrefill }

    public func scaledInputEmbeddings(_ inputs: MLXArray) -> MLXArray {
        languageModel.scaledInputEmbeddings(inputs)
    }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?
    ) -> MLXArray {
        languageModel.embeddingForward(inputs, inputEmbedding: inputEmbedding, cache: cache)
    }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        languageModel.embeddingForward(
            inputs, inputEmbedding: inputEmbedding, cache: cache,
            recurrentState: recurrentState, positionIds: positionIds)
    }
}

extension Qwen4ExpModel: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool { languageModel.cbv2SupportsPackedPrefill }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        languageModel.cbv2RecurrentPrefill(
            inputs, inputEmbedding: inputEmbedding, cache: cache,
            recurrentState: recurrentState, positionIds: positionIds,
            requirement: requirement)
    }
}

extension Qwen4ExpTextModel: CBv2RecurrentMTPForwardable {
    public func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        hiddenCapture(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds, captureRecurrentWindow: false)
    }
}

extension Qwen4ExpTextModel: CBv2RecurrentCaptureMTPForwardable,
    CBv2RecurrentPrefillHiddenForwardable
{
    /// Lightning MTP consumes the pre-mixer residual `[B, T, hc·H]`.
    /// Logits still come from the mixed `[B, T, H]` tower — Fusion
    /// `capture_layer_ids == []`.
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        hiddenCapture(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds, captureRecurrentWindow: true)
    }

    /// Prefill chunk under Lightning MTP: the same arithmetic as
    /// `cbv2RecurrentPrefill` (residual → final mixer over every position →
    /// head on the LAST position), so the first token is bit-identical to
    /// serial decode's, plus the pre-mixer residual for every position for
    /// the assistant backlog. `hiddenCapture` scored every position with the
    /// 248,320-way head instead — ~6.8 s of the 80K TTFT (88.5 s vs 81.7 s
    /// with MTP off, 2026-09-05) for rows the caller discarded.
    public func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        let residual = model.cbv2ForwardResidual(
            tokens, inputEmbeddings: nil, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds,
            captureRecurrentWindow: false)
        if recurrentState.first?.layerSlice?.pending != nil { return (residual, residual) }
        let mixed = Qwen4ExpDecodeProfile.stage("final_hc") {
            model.hyperConnectionMixer.mix(residual)
        }
        let last = mixed[0..., (mixed.dim(1) - 1)..., 0...]
        switch requirement {
        case .evaluationOnly:
            return (last[0..., 0..., 0 ..< 1], residual)
        case .lastPositionLogits:
            return (headLogits(last), residual)
        }
    }

    fileprivate func hiddenCapture(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        captureRecurrentWindow: Bool
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        // Same diagnostic hooks as `positionedForward`, so the Lightning
        // verify width (1+k) can be attributed per stage when the operator
        // raises DARKBLOOM_QWEN4_DECODE_PROFILE_MAX_WIDTH. No-ops otherwise.
        let contextTokens = (attending.first as? KVCache)?.offset ?? 0
        typealias P = Qwen4ExpDecodeProfile
        P.beginDump(
            inputs: tokens, inputEmbeddings: nil, contextTokens: contextTokens,
            kind: captureRecurrentWindow ? "verify" : "seed")
        defer { P.endDumpIfPending() }
        if let sample = P.beginFine(
            inputs: tokens, inputEmbeddings: nil, contextTokens: contextTokens)
        {
            let totalStart = P.now()
            let residual = model.cbv2ForwardResidual(
                tokens, inputEmbeddings: nil, caches: attending,
                recurrentState: recurrentState, positionIds: positionIds,
                captureRecurrentWindow: captureRecurrentWindow)
            let mixed = P.stage("final_hc") { model.hyperConnectionMixer.mix(residual) }
            sample.modelNs = P.now() &- totalStart
            let logits = headLogits(mixed)
            P.endFine(sample, logits: logits, totalStart: totalStart)
            P.endDump(logits: logits)
            return (logits, residual)
        }
        if let coarse = P.beginCoarse(
            inputs: tokens, inputEmbeddings: nil, contextTokens: contextTokens)
        {
            let buildStart = P.now()
            let residual = model.cbv2ForwardResidual(
                tokens, inputEmbeddings: nil, caches: attending,
                recurrentState: recurrentState, positionIds: positionIds,
                captureRecurrentWindow: captureRecurrentWindow)
            let mixed = model.hyperConnectionMixer.mix(residual)
            let logits = headLogits(mixed)
            P.endCoarse(coarse, logits: logits, buildStart: buildStart)
            P.endDump(logits: logits)
            return (logits, residual)
        }
        let residual = model.cbv2ForwardResidual(
            tokens, inputEmbeddings: nil, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds,
            captureRecurrentWindow: captureRecurrentWindow)
        let mixed = model.hyperConnectionMixer.mix(residual)
        let logits = headLogits(mixed)
        P.endDump(logits: logits)
        return (logits, residual)
    }
}

extension Qwen4ExpTextModel: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        precondition(logits.ndim == 3, "Qwen4 MTP policy logits must be [B,L,V]")
        let batch = logits.dim(0)
        let length = logits.dim(1)
        let vocabularySize = logits.dim(2)
        precondition(batch > 0 && length > 0 && vocabularySize >= 2)
        let rows = batch * length
        let topTwo = qwen35MTPTopTwoRows(
            logits.reshaped([1, rows, vocabularySize]))
        return (
            topTwo.ids.reshaped([batch, length, 2]),
            topTwo.values.reshaped([batch, length, 2])
        )
    }
}

extension Qwen4ExpModel: CBv2RecurrentMTPForwardable {
    public var cbv2MTPTargetIdentity: ObjectIdentifier {
        ObjectIdentifier(languageModel)
    }

    public func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        languageModel.cbv2ForwardWithHidden(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }
}

extension Qwen4ExpModel: CBv2RecurrentCaptureMTPForwardable, CBv2RecurrentPrefillHiddenForwardable {
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        languageModel.cbv2ForwardWithHiddenCaptured(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }

    public func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        languageModel.cbv2ForwardWithHiddenForPrefill(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds, requirement: requirement)
    }
}

extension Qwen4ExpModel: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        languageModel.cbv2MTPTopTwo(logits)
    }
}

/// Diagnostic only: `DARKBLOOM_QWEN4_STAGE_REPEAT=<stage>:<k>` runs every call
/// of that decode stage k times. Stages: `moe`, `gdn`, `hc` (whole calls) and
/// the launches inside them: `moe.router`, `moe.front`, `moe.tail`, `gdn.in`,
/// `gdn.step`, `gdn.out` (decode), `gdn.vin`, `gdn.vstep`, `gdn.vout` (one
/// request's verify window), `hc.a` (norm + down/inject), `hc.b` (up-mix),
/// `qsa.pre` (projections + q/k prework), `qsa.out` (gate + o_proj), `ple`
/// (the PLE mix and short conv), `head` (LM head + reserved mask). Each extra
/// call chained to the next through `x + y[..., :1] * 0` (one launch, the same
/// input values), so a bench's step-time delta divided by (k - 1) x calls is
/// the stage's pipelined per-call cost. The GDN extras run the step without
/// staging state; the real call stages it. Read once per process; unset by
/// default (no extra calls).
enum Qwen4ExpStageRepeat {
    static let spec: (stage: String, count: Int)? = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_STAGE_REPEAT"] else {
            return nil
        }
        let parts = raw.split(separator: ":")
        guard parts.count == 2, let count = Int(parts[1]), count >= 2 else { return nil }
        return (String(parts[0]).lowercased(), count)
    }()

    private static let chainCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) { args in
        [args[0] + args[1] * 0]
    }

    /// `DARKBLOOM_QWEN4_STAGE_DIAG` (timing only; the model's own launches and
    /// values are unchanged): the extra calls run something else in place of
    /// `body`. `chain`: nothing (the chain op alone); `empty[:TGSxTHREADS]`:
    /// an empty kernel with that grid (default 1 x 32), the dispatch floor.
    static let diag: (kind: String, groups: Int, threads: Int)? = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_STAGE_DIAG"]?.lowercased()
        else { return nil }
        let parts = raw.split(separator: ":")
        if parts.first == "chain" { return ("chain", 0, 0) }
        guard parts.first == "empty" else { return nil }
        if parts.count == 2 {
            let dims = parts[1].split(separator: "x").compactMap { Int($0) }
            if dims.count == 2, dims[0] >= 1, (32 ... 1024).contains(dims[1]),
                dims[1].isMultiple(of: 32)
            {
                return ("empty", dims[0], dims[1])
            }
        }
        return ("empty", 1, 32)
    }()

    private static let emptyKernel = MLXFast.metalKernel(
        name: "qwen4_stage_empty", inputNames: ["x"], outputNames: ["y"],
        source: """
            if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0) {
              y[0] = T(0);
            }
            """)

    /// `x` after `count - 1` chained extra calls of `body` (or `x` itself).
    /// Each extra output's first element (times zero) feeds the next input.
    static func chained(_ stage: String, _ x: MLXArray, _ body: (MLXArray) -> MLXArray) -> MLXArray
    {
        guard let spec, spec.stage == stage else { return x }
        var input = x
        for _ in 1 ..< spec.count {
            let y: MLXArray
            switch diag?.kind {
            case "chain":
                y = input
            case "empty":
                let d = diag!
                y =
                    emptyKernel(
                        [input], template: [("T", input.dtype)],
                        grid: (d.threads, d.groups, 1), threadGroup: (d.threads, 1, 1),
                        outputShapes: [[1]], outputDTypes: [input.dtype])[0]
            default:
                y = body(input)
            }
            input = chainCompiled([input, y.reshaped(-1)[0 ..< 1]])[0]
        }
        return input
    }
}
