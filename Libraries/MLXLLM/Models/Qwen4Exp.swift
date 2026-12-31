// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Native Qwen 3.8 Next / Qwen4-Exp text family (`qwen4_exp` / `qwen4_exp_text`).
// Source of truth: Fusion `mlx_vlm/models/qwen4_exp/` (language.py, config.py).
// This is not a wrap of `qwen3_5`. Instant cache / keepwarm stay out.
// N-gram PLE remains packed on SSD; hardware-tier qualification is separate.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Enables Metal `MTLResidencySet` wiring once per process for `qwen4_moe`
/// targets on GPU when no external wired limit has been installed yet. Keeps
/// model weights and KV slabs pinned in standing command-queue residency sets
/// (up to 90% of `maxRecommendedWorkingSetSize`). Opt-in only:
/// `DARKBLOOM_QWEN4_WIRED_LIMIT=1`; unset runs the parent path.
private enum Qwen4ExpWiredResidency {
    static let environmentKey = "DARKBLOOM_QWEN4_WIRED_LIMIT"
    private static let lock = NSLock()
    private nonisolated(unsafe) static var installed = false

    static func ensureInstalled(modelType: String?) {
        guard let modelType, modelType.hasPrefix("qwen4_moe") else { return }
        guard
            Qwen4ExpEnvironment.snapshot[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines) == "1"
        else { return }
        guard Device.defaultDevice().deviceType == .gpu else { return }
        lock.lock()
        defer { lock.unlock() }
        guard !installed else { return }
        guard let maxBytes = GPU.maxRecommendedWorkingSetBytes(), maxBytes > 0 else { return }
        let target = min(maxBytes, Int(Double(maxBytes) * 0.90))
        guard target > 0 else { return }
        var previous: size_t = 0
        if mlx_set_wired_limit(&previous, size_t(target)) == 0 {
            if previous > size_t(target) {
                var ignored: size_t = 0
                _ = mlx_set_wired_limit(&ignored, previous)
            }
            installed = true
        }
    }
}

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
        // 8,192-wide rows (`Qwen4ExpWideRMSNorm`, self-checked at load).
        if groupSize == nil, let y = Qwen4ExpWideRMSNorm.apply(x, weight: weight, eps: eps) {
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

private func denseProbeEligible(_ modelType: String) -> Bool {
    Device.defaultDevice().deviceType == .gpu
        && Qwen4ExpProductionArms.qualifies(modelType: modelType, gpu: Qwen4ExpInexactOptIn.gpuName)
        && GPU.deviceInfo().architecture == Qwen4ExpProductionArms.qualifiedArchitecture
}

final class Qwen4ExpGatedResidual: Module {
    let hcCount: Int
    let hiddenSize: Int
    let hcLowrank: Int
    let useCombine: Bool
    /// `Qwen4ExpMultirow`: decode rows `[B, 1, W]` keep their one-row bits.
    let exactMultirow: Bool
    // One model-owned, prequalified folded launch. Written at load only.
    var foldedUpmix: Qwen4ExpHCFused.FoldedUpmix?
    /// The checked launches for six, eight, nine and twelve rows (`Qwen4ExpHCCohort`). Written at load only.
    var cohort: Qwen4ExpHCCohort.Mixer?
    var wideDown = false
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
    /// Folded windows of 2...6 tokens pair two tokens in one threadgroup of
    /// 4 down rows where self-checked (`Qwen4ExpHCFoldTC2`,
    /// `DARKBLOOM_QWEN4_HC_DOWN_TC2`, opt-in, `qwen4_moe` only).
    let hcFoldTC2: Bool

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
        self.hcFoldTC2 =
            Qwen4ExpHCFoldTC2.applies(modelType: args.modelType)
            && (Qwen4ExpHCFoldTC2.enabledOverride != nil || denseProbeEligible(args.modelType))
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
        if !useCombine, Qwen4ExpHyperConnectionCompile.eligible(hyperInput),
            let fast = Qwen4ExpFinalHCFused.apply(self, hyperInput)
        {
            return fast
        }
        if !useCombine, foldsRows(hyperInput),
            let rows = Qwen4ExpFinalHCFused.applyRows(self, hyperInput)
        {
            return rows.mixed
        }
        return project(hyperInput).mixed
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
        // A short, single-request row cannot fold or prefill. Match the
        // same leading dimensions without building temporary shape arrays.
        if Qwen4ExpHCFused.shortHost, hyper.ndim == 3 {
            let (batch, tokens, _) = hyper.shape3
            if batch == 1, (1 ... 4).contains(tokens) {
                return branch.ndim == 3 && injection.ndim == 3
                    && branch.shape3 == (1, tokens, hiddenSize)
                    && injection.shape3 == (1, tokens, hcCount)
                    && Qwen4ExpHyperConnectionCompile.isEnabled()
            }
        }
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
    func injectThenProject(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray,
        onFusedUpmix: (QuantizedLinear) -> Void = { _ in }
    ) -> (MLXArray, MLXArray, MLXArray) {
        if foldsRows(hyper) {
            let (rows, columns) = (hyper.dim(0), hyper.dim(1))
            let tokens = rows * columns
            if let out = cohort?.apply(self, hyper: hyper, branch: branch, inject: injection) {
                Qwen4ExpHyperConnectionCompile.recordFusedResidual()
                return out
            }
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
            onFusedUpmix(plan.up)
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
            foldRPT8: hcFoldRPT8, foldTC2: hcFoldTC2)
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

    /// `hcFoldTC2` only: the load-time self-checks of the folded token-pair
    /// launch (`Qwen4ExpHCFoldTC2.preCheck`). Returns (probes checked, failed).
    func preCheckFoldTC2() -> (checked: Int, failed: Int) {
        guard hcFold, hcFoldTC2, let blockInjectWeight else { return (0, 0) }
        let width = hcCount * hiddenSize
        return Qwen4ExpHCFoldTC2.preCheck(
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
        if window.dim(1) <= 4,
            Qwen4ExpMultirow.asOneWindow(rows: hyper.dim(0), width: hyper.dim(1))
        {
            return fusedPlan(window)
        }
        guard let choice = foldedUpmix,
            Qwen4ExpHCFused.foldedShape(
                batch: hyper.dim(0), columns: hyper.dim(1), width: choice.width)
        else { return fusedPlan(window, foldedRows: true) }
        var plan = fusedPlan(window, foldedRows: true)
        plan?.foldedUpmix = choice
        return plan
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
        let (mixed, injection) = prefillLowRankAndTail(
            plan: plan, normed: normed, tokens: hyper.dim(1))
        return (hidden, mixed, injection)
    }

    private func prefillLowRankAndTail(
        plan: Qwen4ExpHCFused.PrefillPlan, normed: MLXArray, tokens: Int
    ) -> (mixed: MLXArray, injection: MLXArray) {
        let mix: MLXArray
        let projected: (mix: MLXArray, injectRaw: MLXArray?)
        if let inject = blockInjectWeight,
            let joint = Qwen4ExpHCPrefillDown.project(
                normed, down: inputMixWeightDown, inject: inject, wide: wideDown)
        {
            // The unsplit down also computes silu(down / hc) in the joint launch.
            mix = joint.0
            projected = (joint.0, joint.1)
        } else {
            let injectRaw = blockInjectWeight.flatMap {
                Qwen4ExpHCPrefillInject.raw(normed, injection: $0)
            }
            projected =
                injectRaw.map { (Qwen4ExpAffineQMM.apply(inputMixWeightDown, normed), $0) }
                ?? lowRankProjections(normed)
            mix = Qwen4ExpHCPrefillNax.scaledSilu(projected.mix, hcCount: hcCount)
        }
        if let upBank = Qwen4ExpHCPrefillNax.bank(
            inputMixWeightUp, tokens: tokens, rows: hcLowrank, hidden: hiddenSize,
            hcCount: hcCount)
        {
            // MLX's NAX up projection and the tail in one launch, same bits.
            let (mixed, injection) = Qwen4ExpHCPrefillNax.upTail(
                mix, up: upBank, normed: normed, injectRaw: projected.injectRaw,
                hidden: hiddenSize)
            Qwen4ExpHCFusedInvocation.recordPrefill()
            return (mixed, injection)
        }
        let up = Qwen4ExpAffineQMM.apply(inputMixWeightUp, mix)
        return Qwen4ExpHCFused.tail(
            plan, up: up, normed: normed, injectRaw: projected.injectRaw)
    }

    /// True when this mixer can participate in two-injection prefill HC
    /// (`Qwen4ExpHCFused.preCheckDoubleInject` passed and shape matches).
    func canPrefillDoubleInject(_ hyper: MLXArray) -> Bool {
        guard prefillPlan(hyper) != nil else { return false }
        return Qwen4ExpHCFused.canDoubleInject(tokens: hyper.dim(1), weight: hcNorm.weight.dtype)
    }

    /// Prefill attention mixer skipping the 8 MiB `hidden` write; caller keeps
    /// `(branch, hyper, injection)` for `injectTwoThenProject` on the MLP mixer.
    func prefillNormOnly(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray
    ) -> (mixed: MLXArray, injection: MLXArray)? {
        guard let plan = prefillPlan(hyper),
            let normed = Qwen4ExpHCFused.normalizeSkippingHidden(
                plan, hyper: hyper, pending: (branch, injection), norm: hcNorm)
        else { return nil }
        return prefillLowRankAndTail(plan: plan, normed: normed, tokens: hyper.dim(1))
    }

    /// Prefill MLP mixer applying both deferred injections in exact rounding
    /// order `T(T(hyper + T(first)) + T(second))`.
    func injectTwoThenProject(
        firstBranch: MLXArray, firstInjection: MLXArray,
        secondBranch: MLXArray, secondInjection: MLXArray,
        hyper: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard let plan = prefillPlan(hyper),
            let (hidden, normed) = Qwen4ExpHCFused.normalizeDoubleInject(
                plan, hyper: hyper,
                first: (firstBranch, firstInjection),
                second: (secondBranch, secondInjection),
                norm: hcNorm)
        else { return nil }
        let (mixed, inj) = prefillLowRankAndTail(
            plan: plan, normed: normed, tokens: hyper.dim(1))
        return (hidden, mixed, inj)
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

/// Skip dead index-query norm/RoPE and projection rows when a single-stream
/// text window stays strictly below the QSA budget (`offset + L <= tokenBudget`),
/// where attention is 100% dense and `indexQueries` is never consumed.
/// Raw index keys and positions must match the full projection slice exactly
/// for sparse crossover; the sliced key-only dense linear does not (N=128 vs
/// N=640 QMM rounding), so this switch is default OFF, explicit =1 opt-in only.
enum Qwen4ExpDenseIndexKeyOnly {
    static let environmentKey = "DARKBLOOM_QWEN4_DENSE_INDEX_KEY_ONLY"
    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }()
    static let prefillStridedGateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_STRIDED_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    static let verifyIndexShapeCheck: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_INDEX_SHAPE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    private static let keySliceLock = NSLock()
    nonisolated(unsafe) private static var keySlices:
        [ObjectIdentifier: (weightPtr: UnsafeMutableRawPointer?, linear: QuantizedLinear)] = [:]

    /// Cached zero-copy row slice covering only the raw index-key rows
    /// `[nHeads * headDim, (nHeads + kvHeads) * headDim)` of `indexer.indexQKProj`.
    /// Stored outside the `Module` hierarchy so `Module` reflection never visits it,
    /// and keyed on `weight.ctx.ctx` so weight reloads invalidate cleanly.
    static func cachedKeyOnlyLinear(for indexer: Qwen4ExpQSAIndexer) -> Linear? {
        guard indexer.kvHeads == 1,
            let quantized = indexer.indexQKProj as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            quantized.weight.ndim == 2, quantized.scales.ndim == 2
        else { return nil }
        let id = ObjectIdentifier(indexer)
        let token = quantized.weight.ctx.ctx
        if let hit = keySliceLock.withLock({ keySlices[id] }), hit.weightPtr == token {
            return hit.linear
        }
        let keyStart = indexer.nHeads * indexer.headDim
        let keyEnd = (indexer.nHeads + indexer.kvHeads) * indexer.headDim
        guard keyStart > 0, quantized.weight.dim(0) == keyEnd,
            quantized.scales.dim(0) == keyEnd
        else { return nil }
        if let biases = quantized.biases, biases.shape != quantized.scales.shape {
            return nil
        }
        let made = QuantizedLinear(
            weight: quantized.weight[keyStart ..< keyEnd],
            bias: nil,
            scales: quantized.scales[keyStart ..< keyEnd],
            biases: quantized.biases.map { $0[keyStart ..< keyEnd] },
            groupSize: quantized.groupSize,
            bits: quantized.bits,
            mode: quantized.mode,
            globalScale: quantized.globalScale)
        keySliceLock.withLock { keySlices[id] = (token, made) }
        return made
    }

    /// Materialize the zero-copy slice views of every full-attention indexer
    /// once at model load so decode/verify builds add zero `Slice` graph nodes.
    static func warmKeyOnlySlices(in layers: [Qwen4ExpDecoderLayer]) {
        guard isEnabled else { return }
        var arrays: [MLXArray] = []
        for layer in layers {
            guard let indexer = layer.selfAttn?.indexer,
                let q = cachedKeyOnlyLinear(for: indexer) as? QuantizedLinear
            else { continue }
            arrays.append(q.weight)
            arrays.append(q.scales)
            if let biases = q.biases { arrays.append(biases) }
        }
        if !arrays.isEmpty { eval(arrays) }
    }
}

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

    /// Zero-copy row slice covering only the raw index-key rows
    /// `[nHeads * headDim, (nHeads + kvHeads) * headDim)` of `indexQKProj`.
    /// Every affine row is independent and `nHeads * headDim` (512) is a
    /// multiple of the QMM/QMV N-tile, so the sliced rows produce identical bits.
    func denseKeyOnlyLinear() -> Linear? {
        Qwen4ExpDenseIndexKeyOnly.cachedKeyOnlyLinear(for: self)
    }
}

final class Qwen4ExpAttention: Module {
    /// Exact configuration model type for stack helper scope checks.
    let modelType: String
    var batchedQSAEnabled: Bool
    /// Decode and verification windows extend the pooled index bank
    /// (`Qwen4ExpPooledIndex.decodeEnabled`: `qwen4_moe` by default).
    let pooledIncrementalDecode: Bool
    /// Default-OFF pooled-bank in-place append (`Qwen4ExpPooledIndex.pooledInPlaceApplies`).
    let pooledInPlace: Bool
    /// Default-OFF L1 numeric opt-in (`Qwen4ExpSelectorRefresh.applies`):
    /// stride-2 reuse of selected blocks in compact decode/verify windows.
    let selectorRefresh: Bool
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
    /// The index side of every request's sparse window in one launch; nil keeps
    /// the separate ones (`Qwen4ExpJointIndex.install`, at load).
    var jointIndex: Qwen4ExpJointIndex?
    /// Sparse windows of at most eight query rows select their blocks with
    /// `Qwen4ExpDecodeSelector` (`qwen4_moe`).
    let decodeSelector: Bool
    let selectorV2: Bool
    /// Resolved selector flags for the verify / crossover / canonical-column
    /// call sites: `false, false` unless `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1`.
    let forwardedDecodeSelector: Bool
    let forwardedSelectorV2: Bool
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
    // Written only during model preparation. Each attention bank must pass.
    private var tile3Verified = false
    var projectionRows = Qwen4ExpAttentionRows()
    var copyCache = Qwen4ExpCopyCache()

    func prepareTile3() -> Bool {
        tile3Verified =
            tileProjectionFold && indexer.kvHeads == 1
            && indexer.nHeads * indexer.headDim == 512 && indexer.headDim == 128
            && Qwen4ExpQSATile3.preCheck(
                [qProj, kProj, vProj], index: indexer.indexQKProj, key: indexer.denseKeyOnlyLinear()
            )
        return tile3Verified
    }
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
    let bitmapSelection: Bool
    // Assigned during this model's self-check only. Never shared across loads.
    fileprivate var keyMajorBank: Int?
    fileprivate var blockGather: Qwen4ExpBatchedSparseQSA.Gather?
    /// The batched sparse rows' opt-in pipeline parts
    /// (`DARKBLOOM_QWEN4_SPARSE_BATCH_OPT`, default off).
    let sparseBatchOptimizations: Qwen4ExpSparseBatchOptimizations.Flags
    /// ... with the batched coalesced head-packed kernels
    /// (`Qwen4ExpBatchedHeadpack`, `DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK`,
    /// opt-in default OFF): the reviewed `32`/`64` variant, nil off scope.
    let batchedHeadpackVariant: Int?
    /// W16-02 W12E overlay arm (`QSA_HEADPACK_SCORE=32` +
    /// `QSA_POOLED_OVERLAY=1`), scoped to `qwen4_moe`/`qwen4_moe_text` on M5
    /// Ultra and plain B1 compact decode; false runs the parent pooled bank.
    let overlayArmActive: Bool
    /// Paired overlay-M>1 arm (`DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH`,
    /// opt-in default OFF): overlay rows on compact widths 1 ... 6 and batched
    /// stage B selection carry their overlay view; requires the batched
    /// headpack arm and the reviewed W12E pair.
    let overlayBatchActive: Bool
    /// Default-OFF GQA 8 QSA de-padding arm (`DARKBLOOM_QWEN4_QSA_GQA8_DEPAD=1`),
    /// exact `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra (`applegpu_g17d`);
    /// false runs the parent `H_PAD=16`/`WM=2` kernels byte for byte.
    let qsaGQA8Depad: Bool
    /// Default-OFF QSA prefill row-lists path (`DARKBLOOM_QWEN4_QSA_ROW_LISTS`):
    /// exact `qwen4_moe`/`qwen4_moe_text` on Apple10/11 tensor-unit GPUs,
    /// evaluated once at load; false runs no new precheck, allocation or kernel.
    let qsaRowLists: Bool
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
        self.modelType = args.modelType
        let exactMultirow = Qwen4ExpMultirow.isEnabled(modelType: args.modelType)
        self.tileOutProjection = Qwen4ExpTileQMV.applies(modelType: args.modelType)
        self.tileProjectionFold = Qwen4ExpTileQMV.qsaFoldApplies(modelType: args.modelType)
        self.batchedQSAEnabled = Qwen4ExpBatchedQSA.isEnabled() || exactMultirow
        let decodeSelectorApplies = Qwen4ExpDecodeSelector.applies(modelType: args.modelType)
        self.decodeSelector = decodeSelectorApplies
        let selectorV2Applies =
            args.indexerCompressRatio == Qwen4ExpNativeIndexer.maskRatio
            && Qwen4ExpDecodeSelector.usesV2(modelType: args.modelType)
        self.selectorV2 = selectorV2Applies
        let forwarded = Qwen4ExpDecodeSelector.forwardedFlags(
            decodeSelector: decodeSelectorApplies, selectorV2: selectorV2Applies)
        self.forwardedDecodeSelector = forwarded.decodeSelector
        self.forwardedSelectorV2 = forwarded.selectorV2
        self.fusedGather = Qwen4ExpCompactQSA.fusedGatherApplies(modelType: args.modelType)
        self.decodeCore = Qwen4ExpDecodePV.applies(modelType: args.modelType)
        self.decodeQK = Qwen4ExpDecodePV.qkApplies(modelType: args.modelType)
        self.pooledIncrementalDecode = Qwen4ExpPooledIndex.decodeEnabled(modelType: args.modelType)
        self.pooledInPlace = Qwen4ExpPooledIndex.pooledInPlaceApplies(modelType: args.modelType)
        self.selectorRefresh = Qwen4ExpSelectorRefresh.applies(modelType: args.modelType)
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
        func explicitlyOff(_ key: String) -> Bool {
            Qwen4ExpProductionArms.isRestoringValue(
                key: key, raw: Qwen4ExpEnvironment.snapshot[key])
        }
        let batchedSparseRowsValue =
            exactMultirow && maxAllows(Qwen4ExpBatchedSparseQSA.environmentKey)
            && Qwen4ExpBatchedSparseQSA.applies(modelType: args.modelType)
        let sparseBatchOptimizations =
            batchedSparseRowsValue
            ? Qwen4ExpSparseBatchOptimizations.enabled(modelType: args.modelType) : []
        self.batchedSparseRows = batchedSparseRowsValue
        self.sparseBatchOptimizations = sparseBatchOptimizations
        let batchedSparseSelectValue =
            decodeSelectorApplies && batchedSparseRowsValue
            && maxAllows(Qwen4ExpBatchedSparseSelect.environmentKey)
            && Qwen4ExpBatchedSparseSelect.applies(modelType: args.modelType)
        self.batchedSparseSelect = batchedSparseSelectValue
        self.batchedSparseVerify =
            selectorV2Applies && cachePolicy.gather
            && !explicitlyOff(Qwen4ExpBatchedSparseQSA.verifyKey)
            && (Qwen4ExpProductionGates.sparseVerifyBatchActive(modelType: args.modelType)
                || (batchedSparseRowsValue
                    && Qwen4ExpBatchedSparseQSA.maxVerifyRequested(
                        modelType: args.modelType, gpu: gpu,
                        architecture: Device.defaultDevice().deviceType == .gpu
                            ? GPU.deviceInfo().architecture : ""))
                || sparseBatchOptimizations.contains(.verifyBatch))
        self.bitmapSelection =
            selectorV2Applies && batchedSparseSelectValue
            && Qwen4ExpBlockBitmap.requested(args)
        let wideSparseSelectValue =
            selectorV2Applies && batchedSparseSelectValue && gpu == "Apple M5 Ultra"
            && !explicitlyOff(Qwen4ExpWideSelect.environmentKey)
            && (Qwen4ExpWideSelect.productionApplies(modelType: args.modelType)
                || sparseBatchOptimizations.contains(.wideSelect))
        self.wideSparseSelect = wideSparseSelectValue
        let overlayArmActiveValue =
            decodeSelectorApplies && selectorV2Applies
            && Qwen4ExpProductionGates.w12eOverlayActive(modelType: args.modelType)
        self.overlayArmActive = overlayArmActiveValue
        let eligible = wideSparseSelectValue && Qwen4ExpBatchedHeadpack.compatible()
        self.batchedHeadpackVariant =
            eligible
            ? Qwen4ExpBatchedHeadpack.variant(modelType: args.modelType) : nil
        self.overlayBatchActive =
            eligible && overlayArmActiveValue
            && Qwen4ExpBatchedHeadpack.overlayBatchVariant(modelType: args.modelType) != nil
        self.qsaGQA8Depad =
            Qwen4ExpProductionGates.qsaGQA8DepadActive(modelType: args.modelType)
        self.qsaRowLists = Qwen4ExpQSARowLists.applies(modelType: args.modelType)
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
        batchedQSAEnabled: Bool? = nil,
        promptTail: Bool = false, historyTailRows: Int = 0, assistantRow: MLXArray? = nil,
        trioProjection: Qwen4TrioProjection? = nil,
        deferCopyQuery: Bool = false,
        projected: [MLXArray]? = nil,
        preparedQK: (queries: MLXArray, keys: MLXArray)? = nil,
        beforeOutput: Bool = false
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
        let offsetForDense = B == 1 ? ((cache as? KVCache)?.offset ?? 0) : Int.max
        let denseIndexKeyOnly =
            Qwen4ExpDenseIndexKeyOnly.isEnabled
            && B == 1 && positionIds == nil && indexer.kvHeads == 1
            && offsetForDense + L <= indexer.tokenBudget
            && !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offsetForDense, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget)
        let denseFoldKeyLinear: Linear? =
            denseIndexKeyOnly && L <= 2 ? indexer.denseKeyOnlyLinear() : nil
        let localDenseFold: [MLXArray]? =
            denseIndexKeyOnly && L >= 3 && tileProjectionFold
            ? projected
                ?? indexer.denseKeyOnlyLinear().flatMap {
                    Qwen4ExpLocalTileFold.project(
                        projectionInput, [qProj, kProj, vProj, $0], tile: true)
                }
            : nil
        let tile3 =
            localDenseFold == nil && denseIndexKeyOnly && L == 4 && tile3Verified
            ? Qwen4ExpQSATile3.project(
                projectionInput, [qProj, kProj, vProj], key: indexer.denseKeyOnlyLinear())
            : nil
        let folded =
            localDenseFold ?? tile3
            ?? (B == 1 || rowFolds
                ? Qwen4ExpQSAProjectionFold.project(
                    projectionInput,
                    [qProj, kProj, vProj, denseFoldKeyLinear ?? indexer.indexQKProj],
                    rowsAdjacent: rowFolds, tile: tileProjectionFold)
                : nil)
        let trims: (query: Bool, output: Bool) =
            promptTail && positionIds == nil && folded == nil && assistantRow == nil
            ? projectionRows.prompt(x, cache: cache, budget: indexer.tokenBudget) : (false, false)
        // Prompt prime-ahead (`Qwen4ExpPrimeQueryFree`): only the cache arrays
        // are evaluated. The keys take `q = k` in the fused q/k launch below
        // and every query reader gets a zero view, never evaluated.
        let queryFree: Bool =
            Qwen4ExpPrimeQueryFree.active && B == 1 && folded == nil && !trims.query
            && positionIds == nil && cache is CBv2LayerCache && rope is RoPE
            && Qwen4ExpNativeSparseGQA.activationType(x.dtype) == x.dtype
            && Qwen4ExpPrimeQueryFree.covers(length: L, heads: attentionHeads + kvHeads)
        let q: MLXArray =
            queryFree
            ? broadcast(MLXArray(0, dtype: x.dtype), to: [B, L, attentionHeads * headDim * 2])
            : trims.query
                ? Qwen4ExpAttentionRows.tail(x, rows: Qwen4ExpAttentionRows.queryRows) {
                    qwen4Linear(qProj, $0)
                } : (folded?[0] ?? qwen4Linear(qProj, x))
        let qSplit = q.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        let qsaType = Qwen4ExpNativeSparseGQA.activationType(x.dtype)
        let keyProjection = (folded?[1] ?? qwen4Linear(kProj, x)).reshaped(B, L, kvHeads, -1)
        // B1 text positions: the q/k norms and the rope in one launch
        // (`Qwen4ExpQSAQKKernel`, the same values); `attendProjected` then
        // skips its rope.
        // Multirow rows with their own positions: the same two steps per batch.
        let prepared: (queries: MLXArray, keys: MLXArray)?
        let rowPositions =
            rowFolds ? Qwen4ExpBatchedQSA.rowPositions(positionIds, batch: B, length: L) : nil
        if let rowPositions, qsaType == x.dtype, rope is RoPE {
            prepared = rotatedRows(
                q: qSplit[0], k: keyProjection, positions: rowPositions.positions,
                explicit: rowPositions.explicit, offsets: cache.positionOffsets)
            if prepared != nil { Qwen4ExpRowPositionsInvocation.record(rotated: 1) }
        } else if let preparedQK, localDenseFold != nil, B == 1, positionIds == nil,
            qsaType == x.dtype,
            rope is RoPE, !queryFree
        {
            prepared = preparedQK
        } else {
            prepared =
                (B == 1 || rowFolds) && positionIds == nil && qsaType == x.dtype && rope is RoPE
                ? Qwen4ExpQSAQKKernel.apply(
                    q: queryFree ? keyProjection : qSplit[0], k: keyProjection,
                    qWeight: queryFree ? kNorm.weight : qNorm.weight, kWeight: kNorm.weight,
                    eps: qNorm.eps, offsets: cache.positionOffsets, rotaryDim: ropeDims,
                    base: ropeBase)
                : nil
        }
        if queryFree, prepared != nil { Qwen4ExpPrimeQueryFree.record() }
        let queries: MLXArray =
            queryFree
            ? broadcast(MLXArray(0, dtype: qsaType), to: [B, attentionHeads, L, headDim])
            : prepared?.queries ?? qNorm(qSplit[0]).transposed(0, 2, 1, 3).asType(qsaType)
        // Preserve the usual query graph in case copying stops. Only the
        // assistant's verified, single-row cache path can request this split.
        let copied =
            deferCopyQuery && assistantRow != nil && denseIndexKeyOnly
                && prepared != nil && folded != nil
                && (denseFoldKeyLinear != nil || localDenseFold != nil)
            ? copyCache.project(self, x, offsets: cache.positionOffsets) : nil
        let keys =
            copied?.keys ?? prepared?.keys
            ?? kNorm(keyProjection).transposed(0, 2, 1, 3).asType(qsaType)
        let values = (copied?.values ?? folded?[2] ?? qwen4Linear(vProj, x)).reshaped(
            B, L, kvHeads, -1
        )
        .transposed(0, 2, 1, 3)
        .asType(qsaType)
        var alreadyGated = false
        var tailAttendedRows = 0
        let output: MLXArray
        if B == 1 {
            let fusedGate: MLXArray? =
                Qwen4ExpFusions.isEnabled && denseDecodeRead && qsaType == x.dtype
                    && qSplit[1].dtype == x.dtype ? qSplit[1] : nil
            let sparseGate: MLXArray? = {
                guard Qwen4ExpDecodePV.gateFusionEnabledInProcess,
                    Qwen4ExpDecodePV.gateFusionReady(
                        gqa: attentionHeads / kvHeads, dtype: qsaType),
                    qsaType == x.dtype, qSplit[1].dtype == qsaType, (1 ... 6).contains(L)
                else { return nil }
                return qSplit[1]
            }()
            let tailQueryRows =
                trims.query && Qwen4ExpLastLayerTail.attnLastBlockEnabled
                ? Qwen4ExpAttentionRows.queryRows : 0
            let indexProjectionArg: MLXArray?
            let rawIndexKeysArg: MLXArray?
            if denseIndexKeyOnly {
                indexProjectionArg = nil
                if let copied {
                    rawIndexKeysArg = copied.index
                } else if let f = folded {
                    if denseFoldKeyLinear != nil || localDenseFold != nil || tile3 != nil {
                        rawIndexKeysArg = f[3]
                    } else {
                        rawIndexKeysArg = f[3][0..., 0..., (indexer.nHeads * indexer.headDim)...]
                    }
                } else {
                    rawIndexKeysArg = nil
                }
            } else {
                indexProjectionArg = folded.map {
                    $0[3].reshaped(B, L, indexer.nHeads + indexer.kvHeads, indexer.headDim)
                }
                rawIndexKeysArg = nil
            }
            output = attendProjectedImpl(
                x, queries: queries, keys: keys, values: values,
                cache: cache, positionIds: positionIds,
                indexProjection: indexProjectionArg,
                rawIndexKeys: rawIndexKeysArg,
                skipIndexQueries: denseIndexKeyOnly,
                roped: prepared != nil,
                fusedGate: fusedGate,
                // A verify window's own attention launch can do the q/k norm
                // and rope `prepared` would (the same values; checked at load).
                prework: prepared != nil && copied == nil && (2 ... 4).contains(L)
                    ? Qwen4QKPrework(
                        rawQueries: qSplit[0], rawKeys: keyProjection, queryNorm: qNorm.weight,
                        keyNorm: kNorm.weight, eps: qNorm.eps, logBase: log2(ropeBase),
                        rotaryDim: ropeDims) : nil,
                sparseGate: sparseGate,
                alreadyGated: &alreadyGated,
                tailQueryRows: tailQueryRows, historyTailRows: historyTailRows,
                tailAttendedRows: &tailAttendedRows)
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
            let sparseRows = sparseCollector(rows: B, width: L)
            let sharedPositions = prepared == nil ? nil : rowPositions?.positions
            if let dense = attendRowsDense(
                x, queries: queries, keys: keys, values: values, bank: cache,
                views: scope.caches, positionIds: positionIds, indexProjection: indexProjection,
                roped: prepared != nil, sharedPositions: sharedPositions)
            {
                rows = dense.rows
                bankAttended = dense.bankAttended
            } else if let split = attendRowsSplit(
                x, queries: queries, keys: keys, values: values, bank: cache, scope: scope,
                positionIds: positionIds, indexProjection: indexProjection,
                roped: prepared != nil, sharedPositions: sharedPositions, sparseRows: sparseRows)
            {
                // The bank itself attended no row: its offsets advance once in
                // `scope.finish` below.
                rows = split
            } else if let mixed = attendRowsMixed(
                x, queries: queries, keys: keys, values: values, scope: scope,
                positionIds: positionIds, indexProjection: indexProjection,
                roped: prepared != nil, sharedPositions: sharedPositions)
            {
                rows = mixed
            } else {
                let ownPositions = (0 ..< B).map {
                    Qwen4ExpBatchedQSA.positions(positionIds, row: $0, batch: B, length: L)
                }
                let joint =
                    sparseRows?.selects == true
                        && (sharedPositions != nil || ownPositions.allSatisfy { $0 == nil })
                    // MLX encodes a launch as late as its readers allow: the q/k norm
                    // would run beside the block selection and the K/V write after it.
                    // Ordered before the index launch, both run beside other launches.
                    ? appendIndexTogether(
                        scope.caches,
                        projected: depends(input: indexProjection, dependencies: [keys]),
                        positions: sharedPositions, length: L) : nil
                // Only rotated rows: without `prepared` each row's own call rotates its
                // queries and keys, and these would still be the projected ones.
                if let joint, prepared != nil {
                    sparseRows?.whole = .init(
                        queries: queries, keys: keys, values: values, indexQueries: joint)
                }
                for row in 0 ..< B {
                    let slice = row ..< row + 1
                    rows.append(
                        deferringSparse(sparseRows, row: row) {
                            attendProjected(
                                x[slice], queries: queries[slice], keys: keys[slice],
                                values: values[slice], cache: scope.caches[row],
                                positionIds: ownPositions[row],
                                indexProjection: indexProjection[slice], batchedRow: true,
                                roped: prepared != nil,
                                appendedIndex: joint?[slice].transposed(0, 2, 1, 3))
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
        // When the direct paged SDPA kernel already applied the gate in its
        // store epilogue (`alreadyGated`), skip this launch completely.
        let gated: MLXArray
        let gateSlice =
            tailAttendedRows > 0
            ? qSplit[1][0..., (L - tailAttendedRows)..., 0..., 0...] : qSplit[1]
        let gatedRows = tailAttendedRows > 0 ? tailAttendedRows : L
        if alreadyGated {
            gated = output
        } else if Qwen4ExpFusions.isEnabled && output.dtype == gateSlice.dtype {
            gated = Qwen35DecodeFusions.sigmoidGate(
                output.reshaped(B, gatedRows, attentionHeads, -1), gateSlice
            ).reshaped(B, gatedRows, -1)
        } else {
            gated = output * sigmoid(gateSlice.reshaped(B, gatedRows, -1))
        }
        // The caller projects this window together with the next one.
        if beforeOutput, assistantRow == nil, tailAttendedRows == 0, !trims.output { return gated }
        // `o_proj`'s first weights, read beside the attention.
        if B == 1 { Qwen4ExpWeightWarm.countLeftOut(rows: gatedRows) }
        let warmed = Qwen4ExpWeightWarm.before(
            gated, .attentionOut, weights: [oProj.weight], anchor: queries)
        if let trioProjection, B == 3, L == 2, assistantRow == nil, positionIds == nil,
            !beforeOutput, tailAttendedRows == 0, !trims.output,
            let compact = trioProjection.selectAttention(warmed)
        {
            return outProjection(compact)
        }
        if let assistantRow, positionIds == nil, assistantRow.dtype == .int32,
            assistantRow.ndim == 1, assistantRow.dim(0) == 1,
            projectionRows.assistant(gated, cache: cache)
        {
            return outProjection(take(warmed, assistantRow, axis: 1))
        }
        if historyTailRows > 0, tailAttendedRows == historyTailRows {
            return padded(
                outProjection(warmed), widths: [0, .init((L - tailAttendedRows, 0)), 0])
        }
        if tailAttendedRows > 0 {
            if trims.output {
                let keep = Qwen4ExpAttentionRows.outputRows
                let padded320 =
                    keep > tailAttendedRows
                    ? padded(gated, widths: [0, .init((keep - tailAttendedRows, 0)), 0]) : gated
                let out320 = outProjection(padded320)
                if Qwen4ExpLastLayerTail.tail320Verified {
                    return out320
                }
                return padded(out320, widths: [0, .init((L - keep, 0)), 0])
            }
            let paddedFull = padded(gated, widths: [0, .init((L - tailAttendedRows, 0)), 0])
            return outProjection(paddedFull)
        }
        if trims.output {
            if Qwen4ExpLastLayerTail.tail320Verified {
                let start = L - Qwen4ExpAttentionRows.outputRows
                return outProjection(gated[0..., start..., 0...])
            }
            return Qwen4ExpAttentionRows.tail(
                gated, rows: Qwen4ExpAttentionRows.outputRows, project: outProjection)
        }
        let gatedInput = Qwen4ExpStageRepeat.chained("qsa.out", warmed) { outProjection($0) }
        return Qwen4ExpDecodeProfile.substage("qsa.out") { outProjection(gatedInput) }
    }

    /// Exact multirow rows that all attend densely (below the QSA budget, text
    /// positions): the rotary embeddings and the index queries/keys run once
    /// for every row, from the bank's per-row offsets (elementwise ops and
    /// per-row reductions: each row's values are its own window's), then each
    /// row appends its index history and attends its own pages exactly as
    /// `attendProjected` does. Nil (before any state changes) where a row
    /// needs another path. `DARKBLOOM_QWEN4_MULTIROW_DENSE=0` keeps the
    /// per-row path. `sharedPositions` (`[B, L]`, only with `roped`): the rows'
    /// positions where some carry their own, stored beside their index keys;
    /// attention itself reads only the rotated values.
    private func attendRowsDense(
        _ x: MLXArray, queries: MLXArray, keys: MLXArray, values: MLXArray,
        bank: any CBv2AttendingLayerCache,
        views: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache],
        positionIds: MLXArray?, indexProjection: MLXArray, roped: Bool = false,
        sharedPositions: MLXArray? = nil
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
                sharedPositions != nil
                    || Qwen4ExpBatchedQSA.positions(
                        positionIds, row: row, batch: B, length: L) == nil,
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
        let positions: MLXArray
        if let sharedPositions {
            positions = sharedPositions
        } else {
            var ramps: [Int32] = []
            ramps.reserveCapacity(B * L)
            for offset in offsets {
                for position in offset ..< offset + L { ramps.append(Int32(position)) }
            }
            positions = MLXArray(ramps, [B, L])
        }
        let window = indexerWindow(
            projected: indexProjection, positions: positions, needsQueries: false)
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
                    textPositions: nil, length: L, needsQueries: false,
                    prepared: {
                        (window.queries?[slice], window.rawKeys[slice], window.positions[slice])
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
            if sharedPositions != nil { Qwen4ExpRowPositionsInvocation.record(attended: 1) }
            return ([attended], true)
        }
        return (outputs, false)
    }

    /// The q/k norms and rotary embeddings of a multirow window that holds rows
    /// with their own positions: `mrope`'s arithmetic for those rows
    /// (`Qwen4ExpIndexQueryKernel`), the text rows' offset rotary for the others
    /// (`Qwen4ExpQSAQKKernel`), each over the whole batch. Every row keeps the
    /// values of its one-request call. Nil where a kernel does not cover the
    /// window: the rows then rotate one by one.
    func rotatedRows(
        q: MLXArray, k: MLXArray, positions: MLXArray, explicit: [Bool], offsets: MLXArray
    ) -> (queries: MLXArray, keys: MLXArray)? {
        guard let rotation = mrope.defaultRotation else { return nil }
        func own(_ states: MLXArray, _ norm: Qwen4ExpRMSNorm) -> MLXArray? {
            Qwen4ExpIndexQueryKernel.apply(
                projected: states, heads: states.dim(2), weight: norm.weight, eps: norm.eps,
                positions: positions, invFreq: rotation.invFreq, rotaryDim: rotation.rotaryDim
            )?.transposed(0, 2, 1, 3)
        }
        guard let queries = own(q, qNorm), let keys = own(k, kNorm) else { return nil }
        if explicit.allSatisfy({ $0 }) { return (queries, keys) }
        guard
            let text = Qwen4ExpQSAQKKernel.apply(
                q: q, k: k, qWeight: qNorm.weight, kWeight: kNorm.weight, eps: qNorm.eps,
                offsets: offsets, rotaryDim: ropeDims, base: ropeBase)
        else { return nil }
        let own = MLXArray(explicit).reshaped([explicit.count, 1, 1, 1])
        return (which(own, queries, text.queries), which(own, keys, text.keys))
    }

    /// The collector of `rows` sparse rows of a multirow call, nil where each attends alone.
    private func sparseCollector(rows: Int, width: Int) -> Qwen4ExpBatchedSparseQSA.Collector? {
        guard batchedSparseRows,
            Qwen4ExpBatchedSparseQSA.batches(width: width, verify: batchedSparseVerify),
            maximumBatchRows == Qwen4ExpMultirow.maximumRows
        else { return nil }
        return Qwen4ExpBatchedSparseQSA.Collector(
            rows: rows, width: width, selects: batchedSparseSelect, wide: wideSparseSelect,
            longBank: Qwen4ExpLongTopK.arm == nil ? nil : ObjectIdentifier(self),
            score3Bank: Qwen4ExpScore3.enabled && !wideSparseSelect ? ObjectIdentifier(self) : nil,
            optimizations: sparseBatchOptimizations,
            headpack: batchedHeadpackVariant, overlayBatch: overlayBatchActive,
            qsaGQA8Depad: qsaGQA8Depad,
            keyMajorBank: keyMajorBank, bitmap: bitmapSelection, gather: blockGather)
    }

    /// The rows `long` of a mixed batch, all past the QSA budget, as a joint window of their
    /// own (`Qwen4ExpMultirow.mixedLongRows`): the launches of a batch that holds nobody else,
    /// so every row keeps its bits. Their `[1, L, H]` outputs in the order of `long`.
    private func attendLongRows(
        _ long: [Int], into collector: Qwen4ExpBatchedSparseQSA.Collector, _ x: MLXArray,
        queries: MLXArray, keys: MLXArray, values: MLXArray, scope: CBv2Qwen4BatchScope,
        positionIds: MLXArray?, indexProjection: MLXArray, roped: Bool, sharedPositions: MLXArray?
    ) -> [MLXArray] {
        let B = x.dim(0)
        let L = x.dim(1)
        let adjacent = long[long.count - 1] - long[0] == long.count - 1
        func part(_ rows: MLXArray) -> MLXArray {
            adjacent
                ? rows[long[0] ..< long[0] + long.count] : rows[MLXArray(long.map { Int32($0) })]
        }
        let ownPositions = long.map {
            Qwen4ExpBatchedQSA.positions(positionIds, row: $0, batch: B, length: L)
        }
        let joint =
            sharedPositions != nil || ownPositions.allSatisfy { $0 == nil }
            ? appendIndexTogether(
                long.map { scope.caches[$0] },
                projected: depends(input: part(indexProjection), dependencies: [keys]),
                positions: sharedPositions.map(part), length: L) : nil
        if let joint, roped, long.count > 1 {
            collector.whole = .init(
                queries: part(queries), keys: part(keys), values: part(values),
                indexQueries: joint)
        }
        let rows = long.enumerated().map { index, row in
            deferringSparse(collector, row: index) {
                attendProjected(
                    x[row ..< row + 1], queries: queries[row ..< row + 1],
                    keys: keys[row ..< row + 1], values: values[row ..< row + 1],
                    cache: scope.caches[row], positionIds: ownPositions[index],
                    indexProjection: indexProjection[row ..< row + 1], batchedRow: true,
                    roped: roped,
                    appendedIndex: joint?[index ..< index + 1].transposed(0, 2, 1, 3))
            }
        }
        CBv2WayCounts.took(.mixedLongRows, long.count)
        // Where every row deferred, only the whole holds their attention.
        let resolved = collector.resolve(rows: rows, dtype: x.dtype)
        return resolved.whole.map { whole in long.indices.map { whole[$0 ..< $0 + 1] } }
            ?? resolved.rows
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
        sharedPositions: MLXArray? = nil,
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
        // offset-based rotary, so the subset call takes no position planes;
        // `sharedPositions` rows are already rotated.
        var dense: [Int] = []
        for (row, view) in scope.caches.enumerated() {
            if sharedPositions != nil
                || Qwen4ExpBatchedQSA.positions(positionIds, row: row, batch: B, length: L) == nil,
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
                indexProjection: indexProjection[pick], roped: roped,
                sharedPositions: sharedPositions?[pick])
        else {
            Qwen4ExpMixedDenseRowsInvocation.record(.denseDeclined)
            return nil
        }
        var long: IndexingIterator<[MLXArray]>?
        if Qwen4ExpMultirow.mixedLongRows,
            let collector = sparseCollector(rows: B - dense.count, width: L), collector.selects
        {
            long = attendLongRows(
                (0 ..< B).filter { !dense.contains($0) }, into: collector, x, queries: queries,
                keys: keys, values: values, scope: scope, positionIds: positionIds,
                indexProjection: indexProjection, roped: roped, sharedPositions: sharedPositions
            ).makeIterator()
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
            if let output = long?.next() {
                outputs.append(output)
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

    /// A mixed multirow batch `attendRowsSplit` leaves: one row below the QSA budget beside rows
    /// past it. It attends alone, the others in their joint window (`attendLongRows`), instead of
    /// every row alone. Nil, before any state changes, where the batch isn't mixed.
    private func attendRowsMixed(
        _ x: MLXArray, queries: MLXArray, keys: MLXArray, values: MLXArray,
        scope: CBv2Qwen4BatchScope, positionIds: MLXArray?, indexProjection: MLXArray,
        roped: Bool, sharedPositions: MLXArray?
    ) -> [MLXArray]? {
        guard Qwen4ExpMultirow.mixedLongRows else { return nil }
        let B = x.dim(0)
        let L = x.dim(1)
        let long = (0 ..< B).filter {
            windowNeedsSparseAttention(
                offset: (scope.caches[$0] as? KVCache)?.offset ?? 0, length: L)
        }
        guard !long.isEmpty, long.count < B,
            let collector = sparseCollector(rows: long.count, width: L), collector.selects
        else { return nil }
        // The short rows' writes come first: they wait for nothing, the long rows' for their
        // selection.
        var rows: [Int: MLXArray] = [:]
        for row in 0 ..< B where !long.contains(row) {
            let slice = row ..< row + 1
            rows[row] = attendProjected(
                x[slice], queries: queries[slice], keys: keys[slice], values: values[slice],
                cache: scope.caches[row],
                positionIds: Qwen4ExpBatchedQSA.positions(
                    positionIds, row: row, batch: B, length: L),
                indexProjection: indexProjection[slice], batchedRow: true, roped: roped)
        }
        let attended = attendLongRows(
            long, into: collector, x, queries: queries, keys: keys, values: values, scope: scope,
            positionIds: positionIds, indexProjection: indexProjection, roped: roped,
            sharedPositions: sharedPositions)
        for (row, output) in zip(long, attended) { rows[row] = output }
        return (0 ..< B).map { rows[$0]! }
    }

    /// The original singleton attention arithmetic, after projection. A
    /// multirow caller supplies its own cache/positions and rejoins the
    /// output before the batched output projection.
    private func attendProjected(
        _ x: MLXArray, queries inputQueries: MLXArray, keys inputKeys: MLXArray,
        values: MLXArray, cache: any CBv2AttendingLayerCache,
        positionIds: MLXArray?, indexProjection: MLXArray? = nil,
        batchedRow: Bool = false, roped: Bool = false, appendedIndex: MLXArray? = nil
    ) -> MLXArray {
        var unusedGated = false
        var unusedTail = 0
        return attendProjectedImpl(
            x, queries: inputQueries, keys: inputKeys, values: values,
            cache: cache, positionIds: positionIds, indexProjection: indexProjection,
            batchedRow: batchedRow, roped: roped, appendedIndex: appendedIndex,
            alreadyGated: &unusedGated,
            tailAttendedRows: &unusedTail)
    }

    private func attendProjectedImpl(
        _ x: MLXArray, queries inputQueries: MLXArray, keys inputKeys: MLXArray,
        values: MLXArray, cache: any CBv2AttendingLayerCache,
        positionIds: MLXArray?, indexProjection: MLXArray? = nil,
        rawIndexKeys: MLXArray? = nil, skipIndexQueries: Bool = false,
        batchedRow: Bool = false, roped: Bool = false,
        fusedGate: MLXArray? = nil, prework: Qwen4QKPrework? = nil,
        sparseGate: MLXArray? = nil, appendedIndex: MLXArray? = nil,
        alreadyGated: inout Bool,
        tailQueryRows: Int = 0, historyTailRows: Int = 0, tailAttendedRows: inout Int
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
        if roped {
            // The caller rotated this row's queries and keys already.
        } else if let positionIds {
            (queries, keys) = mrope.apply(
                queries: queries, keys: keys, positionIds: positionIds)
        } else {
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
        let needsSparse = windowNeedsSparseAttention(offset: offset, length: L)
        let (indexerReady, indexQueries) = Qwen4ExpDecodeProfile.substage(
            "qsa.index",
            {
                // `appendedIndex`: a joint launch appended this window already.
                if let queries = appendedIndex { return (true, queries) }
                if jointIndex != nil, !batchedRow, needsSparse, !skipIndexQueries,
                    let gatheredCache, positionIds == nil || textPositions != nil,
                    let queries = appendIndexTogether(
                        [gatheredCache],
                        projected: indexProjection
                            ?? qwen4Linear(indexer.indexQKProj, x).reshaped(
                                B, L, indexer.nHeads + indexer.kvHeads, indexer.headDim),
                        positions: textPositions, length: L)
                {
                    return (true, queries.transposed(0, 2, 1, 3))
                }
                return updateIndexer(
                    hidden: x, cache: gatheredCache, offset: offset,
                    positionIds: positionIds, textPositions: textPositions, length: L,
                    indexProjection: indexProjection, rawIndexKeys: rawIndexKeys,
                    needsQueries: needsSparse)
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
                incrementalDecode: pooledIncrementalDecode,
                decodeSelector: forwardedDecodeSelector,
                selectorV2: forwardedSelectorV2)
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
                incrementalDecode: pooledIncrementalDecode,
                qsaGQA8Depad: qsaGQA8Depad,
                decodeSelector: forwardedDecodeSelector,
                selectorV2: forwardedSelectorV2)
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if Qwen4ExpCompactQSA.enabled(), indexerReady, let indexQueries,
            indexer.compressRatio == 4, indexer.tokenBudget == 2048,
            Qwen4ExpTextPositions.isBatchOneText(positionIds, length: L),
            let selectedCache = cache as? any CBv2Qwen4SelectedKVCache
        {
            let attended: (output: MLXArray, gated: Bool)?
            if let sparseGate {
                attended = Qwen4ExpCompactQSA.attendGated(
                    queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                    cache: selectedCache, offset: offset, indexerHeadDim: indexer.headDim,
                    indexKeyNorm: { self.indexer.kLayerNorm($0) },
                    applyIndexRope: { states, positions in
                        self.applyIndexRope(states, positions: positions)
                    }, fusedKey: pooledKeySource,
                    decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
                    fusedGather: fusedGather,
                    decodeCore: Qwen4ExpDecodePV.coreApplies(decodeCore, batchedRow: batchedRow),
                    decodeQK: Qwen4ExpDecodePV.coreApplies(decodeQK, batchedRow: batchedRow),
                    incrementalDecode: pooledIncrementalDecode, compactVerify: compactVerify,
                    pooledInPlace: pooledInPlace, selectorRefresh: selectorRefresh,
                    overlayActive: overlayArmActive, overlayBatch: overlayBatchActive,
                    qsaGQA8Depad: qsaGQA8Depad, gate: sparseGate)
            } else {
                attended = Qwen4ExpCompactQSA.attend(
                    queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                    cache: selectedCache, offset: offset, indexerHeadDim: indexer.headDim,
                    indexKeyNorm: { self.indexer.kLayerNorm($0) },
                    applyIndexRope: { states, positions in
                        self.applyIndexRope(states, positions: positions)
                    }, fusedKey: pooledKeySource,
                    decodeSelector: decodeSelector, selectorV2: selectorV2, modelType: modelType,
                    fusedGather: fusedGather,
                    decodeCore: Qwen4ExpDecodePV.coreApplies(decodeCore, batchedRow: batchedRow),
                    decodeQK: Qwen4ExpDecodePV.coreApplies(decodeQK, batchedRow: batchedRow),
                    incrementalDecode: pooledIncrementalDecode, compactVerify: compactVerify,
                    pooledInPlace: pooledInPlace, selectorRefresh: selectorRefresh,
                    overlayActive: overlayArmActive, overlayBatch: overlayBatchActive,
                    qsaGQA8Depad: qsaGQA8Depad
                ).map { ($0, false) }
            }
            if let attended {
                if attended.gated { alreadyGated = true }
                return attended.output.reshaped(B, L, -1).asType(x.dtype)
            }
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
                incrementalDecode: pooledIncrementalDecode,
                overlayActive: overlayArmActive,
                pooledInPlace: pooledInPlace)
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
                minKeyTokens: Qwen4ExpGatheredQSA.verifyMinKeyTokens(),
                qsaGQA8Depad: qsaGQA8Depad,
                decodeSelector: forwardedDecodeSelector,
                selectorV2: forwardedSelectorV2)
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
                        incrementalDecode: pooledIncrementalDecode,
                        overlayActive: overlayArmActive,
                        pooledInPlace: pooledInPlace)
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
            // Every row's K, V and index keys are stored above; only the rows
            // read later attend (`Qwen4ExpHistoryTail`).
            let attendedRows = (1 ..< L).contains(historyTailRows) ? historyTailRows : L
            let output = Qwen4ExpGatheredQSA.attend(
                queries: attendedRows < L
                    ? queries[0..., 0..., (L - attendedRows)..., 0...] : queries,
                keys: views[0].keys,
                values: views[0].values,
                indexQueries: attendedRows < L
                    ? indexQueries[0..., (L - attendedRows)..., 0..., 0...] : indexQueries,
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
                pooledIndexKeys: pooled, leadingRows: L - attendedRows,
                scoreTile: scoreTile, inexactPrefill: inexactPrefill, selectorV2: selectorV2,
                qsaGQA8Depad: qsaGQA8Depad, rowListsEligible: qsaRowLists)
            Qwen4ExpQSALayerSync.afterAttend(output, keyTokens: views[0].keys.dim(2))
            if boundedPrefillGather, let gathersBefore,
                (cache as? PagedLayerCache)?.prefillHistoryGathers != gathersBefore
            {
                Qwen4ExpPrefillMirror.layerBoundary(
                    output, rangeBytes: views[0].keys.nbytes + views[0].values.nbytes)
            }
            if attendedRows < L { tailAttendedRows = attendedRows }
            return output.reshaped(B, attendedRows, -1).asType(x.dtype)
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
                    incrementalDecode: pooledIncrementalDecode,
                    overlayActive: overlayArmActive,
                    pooledInPlace: pooledInPlace)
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
                    decodeSelector: selectorV2, selectorV2: selectorV2, modelType: modelType,
                    overlayActive: overlayArmActive,
                    qsaGQA8Depad: qsaGQA8Depad)
            }
            return output.reshaped(B, L, -1).asType(x.dtype)
        }
        if batchedRow, windowNeedsSparseAttention(offset: offset, length: L) {
            return refusedWindow(
                cache: gatheredCache, batch: B, length: L, dtype: x.dtype,
                reason: "Qwen4 batched long-context attention cannot fall back to dense SDPA")
        }
        Qwen4ExpQSAInvocation.recordDense()
        if tailQueryRows > 0, let paged = cache as? PagedLayerCache,
            let tailAttended = paged.qwen4AttendDensePrefillTail(
                queries: queries, keys: keys, values: values, scale: scale,
                tailQueryRows: tailQueryRows)
        {
            tailAttendedRows = tailQueryRows
            if let fusedGate, Qwen4ExpDenseIndexKeyOnly.prefillStridedGateEnabled,
                tailAttended.dtype == fusedGate.dtype, fusedGate.dtype == x.dtype
            {
                alreadyGated = true
                let gateSlice = fusedGate[0..., (L - tailQueryRows)..., 0..., 0...]
                return Qwen35DecodeFusions.sigmoidGate(
                    tailAttended.transposed(0, 2, 1, 3), gateSlice
                ).reshaped(B, tailQueryRows, -1)
            }
            return tailAttended.transposed(0, 2, 1, 3).reshaped(B, tailQueryRows, -1).asType(
                x.dtype)
        }
        if let fusedGate, denseDecodeRead, let paged = cache as? PagedLayerCache {
            let result = Qwen4ExpDecodeProfile.substage(
                "qsa.dense",
                { () -> (output: MLXArray, gated: Bool) in
                    if L >= 128, CBv2Qwen4CausalSoftmax.fusedGatedEnabled,
                        queries.dtype == x.dtype, fusedGate.dtype == x.dtype,
                        let fg = paged.qwen4AttendDensePrefillGated(
                            queries: queries, keys: keys, values: values, gate: fusedGate,
                            scale: scale)
                    {
                        return (fg, true)
                    }
                    if let res = paged.qwen4AttendDenseGated(
                        queries: queries, keys: keys, values: values, gate: fusedGate, scale: scale,
                        prework: roped && positionIds == nil ? prework : nil)
                    {
                        if res.gated {
                            return (res.output.asType(x.dtype), true)
                        }
                        return (
                            res.output.transposed(0, 2, 1, 3).reshaped(B, L, -1).asType(x.dtype),
                            false
                        )
                    }
                    let attended =
                        paged.qwen4AttendDense(
                            queries: queries, keys: keys, values: values, scale: scale)
                        ?? cache.updateAndAttend(
                            queries: queries, keys: keys, values: values,
                            scale: scale, sinks: nil)
                    if L > 1, Qwen4ExpDenseIndexKeyOnly.prefillStridedGateEnabled,
                        attended.dtype == fusedGate.dtype, fusedGate.dtype == x.dtype
                    {
                        let gatedOut = Qwen35DecodeFusions.sigmoidGate(
                            attended.transposed(0, 2, 1, 3), fusedGate
                        ).reshaped(B, L, -1)
                        return (gatedOut, true)
                    }
                    return (
                        attended.transposed(0, 2, 1, 3).reshaped(B, L, -1).asType(x.dtype), false
                    )
                },
                arrays: { [$0.output] })
            alreadyGated = result.gated
            return result.output
        }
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

    /// The input projections of two four-row windows in one eight-row launch
    /// (`Qwen4ExpLocalTileFold`, checked at load), split by window plus joined.
    func pairedProjections(_ first: MLXArray, _ second: MLXArray, sums: MLXArray? = nil)
        -> (left: [MLXArray], right: [MLXArray], joined: [MLXArray])?
    {
        guard tileProjectionFold, first.shape == [1, 4, 2048], second.shape == first.shape,
            let key = indexer.denseKeyOnlyLinear(),
            let folded = Qwen4ExpLocalTileFold.project(
                concatenated([first, second], axis: 1), [qProj, kProj, vProj, key], tile: true,
                pair: (first, second), pairSums: sums),
            folded.count == 4
        else { return nil }
        let left: [MLXArray] = folded.map { $0[0..., 0 ..< 4, 0...] }
        let right: [MLXArray] = folded.map { $0[0..., 4 ..< 8, 0...] }
        return (left, right, folded)
    }

    /// Single 8-row Q/K norm + RoPE + paired direct paged gated SDPA across two
    /// consecutive 4-row dense verify windows (reads historical KV once across all
    /// 8 queries and writes both windows in one Metal launch). Returns `nil` before
    /// any cache mutation when ineligible.
    func pairedAttend8(
        joined: [MLXArray], left: MLXArray, right: MLXArray,
        leftRawIndex: MLXArray, rightRawIndex: MLXArray,
        cache: PagedLayerCache, expectedSecondOffset: Int
    ) -> (
        first: MLXArray, second: MLXArray, joined: MLXArray?, sums: MLXArray?,
        viewB: PagedLayerCache
    )? {
        guard Qwen4ExpQSAQKKernel.isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            !cache.qwen4HasWriteFault,
            cache.offset + 4 == expectedSecondOffset,
            Qwen4ExpDenseIndexKeyOnly.isEnabled,
            !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: cache.offset, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget),
            cache.offset + 8 <= indexer.tokenBudget,
            rope is RoPE, joined.count >= 4,
            attentionHeads == 16, kvHeads == 2, headDim == 256
        else { return nil }
        let qsaType = Qwen4ExpNativeSparseGQA.activationType(joined[0].dtype)
        guard qsaType == joined[0].dtype, PagedLayerCache.qwen4Pair8SDPAActive(qsaType) else {
            return nil
        }
        let frontier = cache.offset
        let qg = joined[0].reshaped(1, 8, attentionHeads, -1).split(parts: 2, axis: -1)
        let qRaw = qg[0]
        let gate = qg[1]
        let kRaw = joined[1].reshaped(1, 8, kvHeads, -1)
        let v = joined[2].reshaped(1, 8, kvHeads, -1).transposed(0, 2, 1, 3)
        guard
            let qk = Qwen4ExpQSAQKKernel.apply(
                q: qRaw, k: kRaw, qWeight: qNorm.weight, kWeight: kNorm.weight,
                eps: qNorm.eps, offsets: cache.positionOffsets, rotaryDim: ropeDims, base: ropeBase),
            cache.qwen4ValidateProjectedKV(keys: qk.keys, values: v),
            let res = cache.qwen4AttendDenseGatedPair8(
                queries: qk.queries, keys: qk.keys, values: v, gate: gate, scale: scale)
        else { return nil }
        _ = updateIndexer(
            hidden: left, cache: cache, offset: frontier, positionIds: nil, textPositions: nil,
            length: 4, rawIndexKeys: leftRawIndex, needsQueries: false)
        if !cache.qwen4HasWriteFault, cache.rows.count == 1 {
            CBv2Qwen4IndexerBind.harvest(cache, into: cache.rows[0])
        }
        _ = updateIndexer(
            hidden: right, cache: res.viewB, offset: frontier + 4, positionIds: nil,
            textPositions: nil, length: 4, rawIndexKeys: rightRawIndex, needsQueries: false)
        if !res.viewB.qwen4HasWriteFault, res.viewB.rows.count == 1 {
            CBv2Qwen4IndexerBind.harvest(res.viewB, into: res.viewB.rows[0])
        }
        Qwen4ExpQSAInvocation.recordDense()
        Qwen4ExpQSAInvocation.recordDense()
        let sameType = res.joined.dtype == left.dtype
        return (
            res.first.asType(left.dtype), res.second.asType(right.dtype),
            sameType ? res.joined : nil, sameType ? res.sums : nil, res.viewB
        )
    }

    /// Single 8-row Q/K norm + RoPE launch for both four-row windows before
    /// either attention runs (`row 4 + l` uses `offset + 4`).
    func pairedQK(
        joined: [MLXArray], cache: PagedLayerCache, expectedSecondOffset: Int
    ) -> (first: (queries: MLXArray, keys: MLXArray), second: (queries: MLXArray, keys: MLXArray))?
    {
        guard Qwen4ExpQSAQKKernel.pairActive,
            Qwen4ExpQSAQKKernel.isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            !cache.qwen4HasWriteFault,
            cache.offset + 4 == expectedSecondOffset,
            Qwen4ExpDenseIndexKeyOnly.isEnabled,
            !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: cache.offset, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget),
            cache.offset + 8 <= indexer.tokenBudget,
            rope is RoPE, joined.count >= 2
        else { return nil }
        let qsaType = Qwen4ExpNativeSparseGQA.activationType(joined[0].dtype)
        guard qsaType == joined[0].dtype else { return nil }
        let q = joined[0].reshaped(1, 8, attentionHeads, -1).split(parts: 2, axis: -1)[0]
        let k = joined[1].reshaped(1, 8, kvHeads, -1)
        return Qwen4ExpQSAQKKernel.applyPair(
            q: q, k: k, qWeight: qNorm.weight, kWeight: kNorm.weight,
            eps: qNorm.eps, offsets: cache.positionOffsets, rotaryDim: ropeDims, base: ropeBase)
    }

    /// The output projection of two windows, together where the eight-row
    /// launch was checked.
    func pairedOutput(
        _ first: MLXArray, _ second: MLXArray, joined: MLXArray? = nil, sums: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        if tileOutProjection,
            let pair = Qwen4ExpVerifyTile8.pairOutput(
                oProj, first, second, joined: joined, sums: sums)
        {
            return pair
        }
        return (outProjection(first), outProjection(second))
    }

    func verifyOutput(_ gated: MLXArray) -> MLXArray { outProjection(gated) }

    /// The output gate and `o_proj` as a prompt window takes them
    /// (`Qwen4ExpHistoryTail`'s load-time check).
    func gateAndProject(_ attended: MLXArray, gate: MLXArray) -> MLXArray {
        let (B, L) = (attended.dim(0), attended.dim(1))
        guard Qwen4ExpFusions.isEnabled, attended.dtype == gate.dtype else {
            return outProjection(attended * sigmoid(gate.reshaped(B, L, -1)))
        }
        return outProjection(
            Qwen35DecodeFusions.sigmoidGate(
                attended.reshaped(B, L, attentionHeads, -1), gate
            ).reshaped(B, L, -1))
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
        let denseFold: (checked: Int, failed: Int)
        if tileProjectionFold, Qwen4ExpDenseIndexKeyOnly.isEnabled,
            let keyOnly = indexer.denseKeyOnlyLinear()
        {
            denseFold = Qwen4ExpLocalTileFold.preCheck([qProj, kProj, vProj, keyOnly])
        } else {
            denseFold = (0, 0)
        }
        return (out.0 + fold.0 + denseFold.checked, out.1 + fold.1 + denseFold.failed)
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
            gqa: attentionHeads / kvHeads, dtypes: [dtype], verify: batchedSparseVerify,
            optimizations: sparseBatchOptimizations, depad: qsaGQA8Depad)
        if PagedJointSelectedGather.requested, PagedJointSelectedGather.check(),
            Qwen4ExpCacheAttention.requested
        {
            for kind in Qwen4ExpBatchedSparseQSA.pipelinedKinds {
                Qwen4ExpCacheAttention.check(kind)
                if Qwen4ExpAttentionPlaces.requested { Qwen4ExpAttentionPlaces.check(kind) }
            }
        }
        guard batchedSparseSelect else { return rows }
        let select = Qwen4ExpBatchedSparseSelect.preCheck(
            dtypes: [dtype], verify: batchedSparseVerify)
        let wide =
            wideSparseSelect
            ? Qwen4ExpWideSelect.preCheck(
                dtypes: [dtype], verify: batchedSparseVerify,
                adaptiveGrid: sparseBatchOptimizations.contains(.wideSelect)) : (0, 0)
        if bitmapSelection, rows.checked > 0, rows.failed == 0,
            select.checked > 0, select.failed == 0,
            !wideSparseSelect || (wide.0 > 0 && wide.1 == 0)
        {
            _ = Qwen4ExpBlockBitmap.preCheck()
        }
        let hp =
            batchedHeadpackVariant.map { variant in
                Qwen4ExpBatchedHeadpack.preCheck(
                    dtypes: [dtype], variant: variant, verify: batchedSparseVerify,
                    overlays: overlayBatchActive)
            } ?? (0, 0)
        return (
            rows.checked + select.checked + wide.0 + hp.0,
            rows.failed + select.failed + wide.1 + hp.1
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

    /// The same norm and rotation for `Qwen4ExpPooledKeyKernel`; nil where the
    /// rotation is not the default one.
    var pooledKeySource: Qwen4ExpPooledKeyKernel.Source? {
        guard let rotation = mrope.defaultRotation else { return nil }
        return Qwen4ExpPooledKeyKernel.Source(
            weight: indexer.kLayerNorm.weight, eps: indexer.kLayerNorm.eps,
            invFreq: rotation.invFreq, rotaryDim: rotation.rotaryDim)
    }

    /// Fusion indexer `_apply_rope(x, position_ids)`: index queries and the
    /// stored raw keys carry the same M-RoPE the attention path uses, so an
    /// image window is roped with its genuine three planes, not a text ramp.
    /// `projected` is `[B, L, nHeads + kvHeads, D]`; every op is per row
    /// (elementwise or a per-row reduction), so a cohort's rows equal their
    /// one-request windows.
    func indexerWindow(
        projected: MLXArray, positions: MLXArray, needsQueries: Bool = true
    ) -> IndexerWindow {
        let rawKeys = projected[0..., 0..., indexer.nHeads..., 0...].squeezed(axis: 2)
        guard needsQueries else {
            return (nil, rawKeys, positions)
        }
        // Text positions: the norm and the rope in one launch (the same values).
        if let rotation = mrope.defaultRotation,
            let queries = Qwen4ExpIndexQueryKernel.apply(
                projected: projected, heads: indexer.nHeads,
                weight: indexer.qLayerNorm.weight, eps: indexer.qLayerNorm.eps,
                positions: positions, invFreq: rotation.invFreq, rotaryDim: rotation.rotaryDim)
        {
            return (queries, rawKeys, positions)
        }
        let queries = indexer.qLayerNorm(projected[0..., 0..., 0 ..< indexer.nHeads, 0...])
            .transposed(0, 2, 1, 3)
        return (
            applyIndexRope(queries, positions: positions).transposed(0, 2, 1, 3), rawKeys,
            positions
        )
    }

    /// Whether a text verify window of `length` tokens at `offset` takes the
    /// dense gated path, the only one a window computed ahead may take
    /// (`PagedLayerCache.speculativeWindowView`).
    func supportsAheadWindow(offset: Int, length: Int) -> Bool {
        length > 1 && Qwen4ExpDenseIndexKeyOnly.isEnabled && indexer.kvHeads == 1
            && offset + length <= indexer.tokenBudget
            && !Qwen4ExpGatheredQSA.decodeCrossesBudget(
                offset: offset, compressRatio: indexer.compressRatio,
                tokenBudget: indexer.tokenBudget)
            && Qwen4ExpFusions.isEnabled && denseDecodeRead
    }

    /// Make a window computed ahead on `view` this layer's own, with the
    /// bookkeeping of the skipped call in its order: the index append at the
    /// old frontier, the row and its rope offsets, then the row's copy of the
    /// index. The caller has checked `cache.canAdoptAhead(view)`.
    func adoptAhead(_ view: PagedLayerCache, into cache: PagedLayerCache) {
        guard let window = view.aheadWindow, let index = window.indexWindow else {
            preconditionFailure("Qwen4 early attention window without its index rows")
        }
        _ = updateIndexer(
            hidden: index.rawKeys, cache: cache, offset: window.frontier, positionIds: nil,
            textPositions: nil, length: window.width, needsQueries: false,
            prepared: { (nil, index.rawKeys, index.positions) })
        cache.adoptAhead(view)
        if !cache.qwen4HasWriteFault {
            CBv2Qwen4IndexerBind.harvest(cache, into: cache.rows[0])
        }
    }

    /// One request's index queries, raw index keys and their positions for
    /// this window (`updateIndexer` builds them after its frontier checks;
    /// exact multirow rows pass their slice of the cohort's).
    typealias IndexerWindow = (queries: MLXArray?, rawKeys: MLXArray, positions: MLXArray)

    /// The index windows of `caches`' requests in one launch
    /// (`Qwen4ExpJointIndex`), with `updateIndexer`'s bookkeeping for each: the
    /// queries `[requests, 4, L, 128]`. Nil, before any change, where the layer
    /// has no such launch or a request needs `updateIndexer`.
    private func appendIndexTogether(
        _ caches: [any CBv2Qwen4GatheredCache], projected: MLXArray?, positions: MLXArray?,
        length: Int
    ) -> MLXArray? {
        guard let jointIndex, let projected else { return nil }
        let layers = caches.compactMap { $0 as? PagedLayerCache }
        let offsets = layers.map(\.offset)
        guard layers.count == caches.count,
            offsets.allSatisfy({ windowNeedsSparseAttention(offset: $0, length: length) }),
            let queries = jointIndex.append(
                caches: layers, offsets: offsets, projected: projected, positions: positions)
        else { return nil }
        for layer in layers {
            if asyncIndexerRelease { layer.qwen4AsyncIndexerRelease = true }
            indexRowBatch.forget(layer)
        }
        return queries
    }

    private func updateIndexer(
        hidden: MLXArray, cache: CBv2Qwen4GatheredCache?, offset: Int,
        positionIds: MLXArray?, textPositions: MLXArray?, length: Int,
        indexProjection: MLXArray? = nil, rawIndexKeys: MLXArray? = nil,
        needsQueries: Bool = true, prepared: (() -> IndexerWindow)? = nil
    ) -> (Bool, MLXArray?) {
        guard let cache else { return (false, nil) }
        if asyncIndexerRelease { (cache as? PagedLayerCache)?.qwen4AsyncIndexerRelease = true }
        let B = hidden.dim(0)
        precondition(B == 1, "Qwen4 index state must be updated per request")
        if let ahead = (cache as? PagedLayerCache)?.aheadWindow {
            // A window computed ahead leaves the index history alone: the append
            // below writes the stored arrays in place, and the owner, its row and
            // every view share them. The owner appends these rows on adoption
            // (`adoptAhead`). Dense windows only; they never read the history.
            guard !needsQueries, positionIds == nil, let rawIndexKeys else {
                ahead.failed = true
                return (false, nil)
            }
            ahead.indexWindow = (
                rawIndexKeys,
                Qwen4ExpTextPositions.indexerPositions(
                    positionIds: nil, textPositions: textPositions,
                    offset: offset, length: length)
            )
            return (false, nil)
        }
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
            compressRatio: indexer.compressRatio,
            overlayActive: overlayArmActive,
            batchedOverlay: overlayBatchActive)
        let indexQueries: MLXArray?
        let rawKeys: MLXArray
        let positions: MLXArray
        if let prepared {
            let window = prepared()
            indexQueries = window.queries
            rawKeys = window.rawKeys
            positions = window.positions
        } else if !needsQueries {
            positions = Qwen4ExpTextPositions.indexerPositions(
                positionIds: positionIds, textPositions: textPositions,
                offset: offset, length: length)
            if let rawIndexKeys {
                rawKeys = rawIndexKeys
            } else if let indexProjection {
                rawKeys = indexProjection[0..., 0..., indexer.nHeads..., 0...].squeezed(axis: 2)
            } else if Qwen4ExpDenseIndexKeyOnly.isEnabled,
                let keyOnly = indexer.denseKeyOnlyLinear()
            {
                rawKeys = qwen4Linear(keyOnly, hidden)
            } else {
                let full = qwen4Linear(indexer.indexQKProj, hidden).reshaped(
                    B, length, indexer.nHeads + indexer.kvHeads, indexer.headDim)
                rawKeys = full[0..., 0..., indexer.nHeads..., 0...].squeezed(axis: 2)
            }
            indexQueries = nil
        } else {
            let window = indexerWindow(
                projected: indexProjection
                    ?? qwen4Linear(indexer.indexQKProj, hidden).reshaped(
                        B, length, indexer.nHeads + indexer.kvHeads, indexer.headDim),
                positions: Qwen4ExpTextPositions.indexerPositions(
                    positionIds: positionIds, textPositions: textPositions,
                    offset: offset, length: length),
                needsQueries: needsQueries)
            indexQueries = window.queries
            rawKeys = window.rawKeys
            positions = window.positions
        }
        let end = offset + length
        indexRowBatch.forget(cache)
        if Qwen4ExpIndexCapacity.isEnabled() {
            if let stored = cache.qwen4IndexKeys, let storedPos = cache.qwen4IndexPositionIds {
                guard stored.dim(1) >= offset, storedPos.dim(-1) >= offset else {
                    cache.clearQwen4IndexerState()
                    return (false, nil)
                }
                let aligned = Qwen4ExpIndexCapacity.alignPositionRanks(
                    stored: storedPos, rows: positions)
                Qwen4ExpQsaRowRefs.drop(cache: cache, keys: true, positions: true)
                if Qwen4ExpIndexCapacity.inPlaceEnabled {
                    let appended = Qwen4ExpIndexCapacity.appendInPlaceOrCopy(
                        keysBuffer: stored, posBuffer: aligned.stored, offset: offset,
                        keysRows: rawKeys, posRows: aligned.rows)
                    cache.qwen4IndexKeys = appended.keys
                    cache.qwen4IndexPositionIds = appended.positions
                } else {
                    cache.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                        buffer: stored, offset: offset, rows: rawKeys)
                    cache.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                        buffer: aligned.stored, offset: offset, rows: aligned.rows)
                }
            } else if offset == 0 {
                Qwen4ExpQsaRowRefs.drop(cache: cache, keys: true, positions: true)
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
        let keysReady: Bool
        if !needsQueries, positionIds == nil, (2 ... 4).contains(length),
            Qwen4ExpDenseIndexKeyOnly.verifyIndexShapeCheck,
            let paged = cache as? PagedLayerCache, paged.qwen4SerializesRectangularAttention,
            let stored = paged.qwen4IndexKeys, stored.ndim == 3,
            let storedPos = paged.qwen4IndexPositionIds, storedPos.ndim == 2
        {
            // After both appends the two logical views are discarded. For
            // these ranks their success is determined entirely by the extents.
            keysReady = end > 0 && stored.dim(1) >= end && storedPos.dim(-1) >= end
        } else {
            keysReady =
                Qwen4ExpIndexCapacity.logicalTokens(cache.qwen4IndexKeys, length: end) != nil
                && Qwen4ExpIndexCapacity.logicalPositions(cache.qwen4IndexPositionIds, length: end)
                    != nil
        }
        if keysReady {
            cache.qwen4IndexTokenCount = end
        }
        return (keysReady, indexQueries)
    }
}

/// Fuses reserved-token masking, non-finite detection, and exact top-two
/// extraction into one single-pass Metal reduction during fast rectangular MTP
/// verification. Credit: benbuschmann, submission 547322bc. Kill switch:
/// `DARKBLOOM_QWEN4_FUSED_VERIFY_TOPTWO=0`.
enum Qwen4ExpFusedVerifyTopTwo {
    static let environmentKey = "DARKBLOOM_QWEN4_FUSED_VERIFY_TOPTWO"
    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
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
    /// The sparse block over two verify windows (`Qwen4ExpPairExperts`).
    let pairedExperts = Qwen4ExpPairedBlock()
    var promptPanels: Qwen4ExpPrefillMoEAhead.Panels?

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
            weightedReductionProfile: .qwen4ProductionSwiGLU,
            qwen4ModelType: args.modelType)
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
        let mlpBranch =
            Qwen4ExpSparseMoePrefill.apply(mlp, mlpMixed)
            ?? Qwen4ExpMoEGroupedPrefill.apply(mlp, mlpMixed)
            ?? mlp(mlpMixed)
        return applyHyperInjection(branch: mlpBranch, hyper: mlpHyper, injection: mlpInject)
    }

    func cbv2Forward(
        _ x: MLXArray,
        inputIds: MLXArray,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        captureRecurrentWindow: Bool = false,
        selectOutputRow: MLXArray? = nil,
        cohortOutputRows: MLXArray? = nil,
        deferCopyQuery: Bool = false
    ) -> MLXArray {
        // Stage keys mirror Fusion's `_profile_stage` boundaries; no-ops
        // unless DARKBLOOM_QWEN4_DECODE_PROFILE=1 sampled this call.
        let output = cbv2ForwardDeferred(
            .hidden(x), inputIds: inputIds, modelLayerIndex: modelLayerIndex,
            attentionCache: attentionCache, recurrentState: recurrentState,
            positionIds: positionIds, captureRecurrentWindow: captureRecurrentWindow,
            selectOutputRow: selectOutputRow, cohortOutputRows: cohortOutputRows,
            deferCopyQuery: deferCopyQuery)
        let out = materialize(output)
        Qwen4ExpDecodeProfile.dumpStage("mlp_residual", layer: modelLayerIndex, out)
        return out
    }

    /// A layer's output stream, or its MLP branch before injection so the
    /// next mixer can inject it inside its own compiled call.
    enum Residual {
        case hidden(MLXArray)
        case pending(branch: MLXArray, hyper: MLXArray, injection: MLXArray)

        /// The same pending injection with another branch.
        func replacingBranch(_ branch: MLXArray) -> Residual {
            guard case .pending(_, let hyper, let injection) = self else { return self }
            return .pending(branch: branch, hyper: hyper, injection: injection)
        }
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

    /// Both windows' sparse blocks, together where `Qwen4ExpPairExperts` serves
    /// them. `second` nil: that window ended in this layer.
    func pairedBranches(_ first: MLXArray, _ second: MLXArray?) -> (MLXArray, MLXArray?) {
        guard let second else { return (routedMLP(first), nil) }
        guard let out = pairedExperts.run(mlp, first, second) else {
            return (routedMLP(first), routedMLP(second))
        }
        if Qwen4ExpCopyPrefix.checkEnabled {
            Qwen4ExpCopyPrefixCheck.recordJoint(
                "experts", [out.0, out.1], [routedMLP(first), routedMLP(second)])
        }
        return (out.0, out.1)
    }

    /// The `mlp_hc` calls `cbv2ForwardDeferred` held for both windows, side
    /// by side, each with the inputs and the call its forward would have made;
    /// where checked at load their norm and window projection run in one launch
    /// each (`Qwen4ExpHCWindow.Pair`). Each result: the window's expert input
    /// and its residual, as its forward would have returned them.
    func pairedMLPMixers(_ first: Qwen4ExpHCWindow.MixerHold, _ second: Qwen4ExpHCWindow.MixerHold)
        -> (
            first: (rows: MLXArray, residual: Residual)?,
            second: (rows: MLXArray, residual: Residual)?
        )
    {
        var upA: MLXArray?
        var upB: MLXArray?
        let mixer = mlpHyperConnection
        func one(_ x: (branch: MLXArray, hyper: MLXArray, inject: MLXArray), _ up: inout MLXArray?)
            -> (MLXArray, MLXArray, MLXArray)
        {
            mixer.injectThenProject(
                branch: x.branch, hyper: x.hyper, injection: x.inject,
                onFusedUpmix: { up = $0.weight })
        }
        var outA: (MLXArray, MLXArray, MLXArray)?
        var outB: (MLXArray, MLXArray, MLXArray)?
        if let a = first.inputs, let b = second.inputs, first.finish != nil, second.finish != nil {
            let pair: ((MLXArray, MLXArray, MLXArray), (MLXArray, MLXArray, MLXArray)) =
                Qwen4ExpHCWindow.pairing(hyper: b.hyper, branch: b.branch, inject: b.inject) {
                    (one(a, &upA), one(b, &upB))
                }
            outA = pair.0
            outB = pair.1
        } else {
            if let a = first.inputs { outA = one(a, &upA) }
            if let b = second.inputs { outB = one(b, &upB) }
        }
        func done(
            _ out: (MLXArray, MLXArray, MLXArray)?, _ hold: Qwen4ExpHCWindow.MixerHold,
            _ up: MLXArray?
        )
            -> (rows: MLXArray, residual: Residual)?
        {
            guard let out, let finish = hold.finish else { return nil }
            // injectThenProject returns (hyper, mixed, inject).
            let rows = finish(out.1, up)
            return (rows, .pending(branch: rows, hyper: out.0, injection: out.2))
        }
        return (done(outA, first, upA), done(outB, second, upB))
    }

    struct PreparedInput {
        let mixer: (MLXArray, MLXArray, MLXArray)
        let projection: Qwen35GatedDeltaNet.PairedProjection?
        /// The current window only: both windows' projection in one array.
        var both: Qwen35GatedDeltaNet.PairedProjection? = nil
    }

    private static let pairsAttention = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_MTP_PAIR_ATTENTION")

    /// An attention layer's mixers and input projections for both windows.
    func pairedAttentionInput(_ current: Residual, _ next: Residual)
        -> (
            left: PreparedInput, right: PreparedInput,
            projected: ([MLXArray], [MLXArray]), joined: [MLXArray]
        )?
    {
        guard Self.pairsAttention, !isLinear, !hasPLE, ple == nil, let selfAttn,
            Qwen4ExpVerifyTile8.window?.pairedOutput != nil,
            case .pending(let ab, let ah, let ai) = current,
            case .pending(let bb, let bh, let bi) = next,
            !attnHyperConnection.canPrefillDoubleInject(ah),
            !attnHyperConnection.canPrefillDoubleInject(bh),
            attnHyperConnection.canInjectThenProject(branch: ab, hyper: ah, injection: ai),
            attnHyperConnection.canInjectThenProject(branch: bb, hyper: bh, injection: bi)
        else { return nil }
        // Where checked at load, A's and B's norm and window projection run
        // in one launch each (`Qwen4ExpHCWindow.Pair` / `Qwen4ExpHCPairFuse`).
        let paired: (((MLXArray, MLXArray, MLXArray), (MLXArray, MLXArray, MLXArray)), MLXArray?) =
            Qwen4ExpHCPairFuse.upmixSumsPair8Enabled
            ? Qwen4ExpHCWindow.pairingWithSums(hyper: bh, branch: bb, inject: bi) {
                (
                    attnHyperConnection.injectThenProject(branch: ab, hyper: ah, injection: ai),
                    attnHyperConnection.injectThenProject(branch: bb, hyper: bh, injection: bi)
                )
            }
            : (
                Qwen4ExpHCWindow.pairing(hyper: bh, branch: bb, inject: bi) {
                    (
                        attnHyperConnection.injectThenProject(branch: ab, hyper: ah, injection: ai),
                        attnHyperConnection.injectThenProject(branch: bb, hyper: bh, injection: bi)
                    )
                }, nil
            )
        let ((left, right), mixedSums) = paired
        guard let projected = selfAttn.pairedProjections(left.1, right.1, sums: mixedSums) else {
            return nil
        }
        return (
            PreparedInput(mixer: left, projection: nil),
            PreparedInput(mixer: right, projection: nil),
            (projected.left, projected.right), projected.joined
        )
    }

    /// Prepare just the token-local pieces. The ordinary decoder still owns
    /// both recurrent updates, both output projections, both MoEs and replay.
    func pairedInput(_ current: Residual, _ next: Residual) -> (PreparedInput, PreparedInput)? {
        guard isLinear, !hasPLE, ple == nil, let gdn = linearAttn,
            case .pending(let ab, let ah, let ai) = current,
            case .pending(let bb, let bh, let bi) = next,
            !attnHyperConnection.canPrefillDoubleInject(ah),
            !attnHyperConnection.canPrefillDoubleInject(bh),
            attnHyperConnection.canInjectThenProject(branch: ab, hyper: ah, injection: ai),
            attnHyperConnection.canInjectThenProject(branch: bb, hyper: bh, injection: bi)
        else { return nil }
        // The normal callback only warms the subsequent projection. Both
        // windows here consume the same bank in one launch instead.
        let paired: (((MLXArray, MLXArray, MLXArray), (MLXArray, MLXArray, MLXArray)), MLXArray?) =
            Qwen4ExpHCPairFuse.upmixSumsPair8Enabled
            ? Qwen4ExpHCWindow.pairingWithSums(hyper: bh, branch: bb, inject: bi) {
                (
                    attnHyperConnection.injectThenProject(branch: ab, hyper: ah, injection: ai),
                    attnHyperConnection.injectThenProject(branch: bb, hyper: bh, injection: bi)
                )
            }
            : (
                Qwen4ExpHCWindow.pairing(hyper: bh, branch: bb, inject: bi) {
                    (
                        attnHyperConnection.injectThenProject(branch: ab, hyper: ah, injection: ai),
                        attnHyperConnection.injectThenProject(branch: bb, hyper: bh, injection: bi)
                    )
                }, nil
            )
        let ((left, right), mixedSums) = paired
        guard let pair = gdn.pairedInputs(left.1, right.1, precomputedSums: mixedSums) else {
            return nil
        }
        return (
            PreparedInput(mixer: left, projection: pair.0, both: pair.both),
            PreparedInput(mixer: right, projection: pair.1)
        )
    }

    /// `pairedInput` for the pair lead's layers 0 and 1, whose inputs are not
    /// pending: each window's `attn_hc` mixer as the plain branch of
    /// `cbv2ForwardDeferred` makes it, then one input projection for both
    /// (`pairedInputs`, checked at load). Layer 0 takes the two embeddings
    /// (`keep`, as `keep(materialize(.hidden))`); the PLE layer takes both
    /// windows' `hiddenStates + ple(...)` (`pleHidden`), made by the caller with
    /// that branch's call. Nil: the caller runs the per-window path.
    /// After patternrecognition9-del (e78dde45).
    func pairedHiddenInput(
        _ current: Residual, _ next: Residual, pleHidden: (MLXArray, MLXArray)?
    ) -> (PreparedInput, PreparedInput)? {
        guard isLinear, let gdn = linearAttn else { return nil }
        let first: MLXArray
        let second: MLXArray
        if let pleHidden {
            guard hasPLE, ple != nil else { return nil }
            (first, second) = pleHidden
        } else {
            guard !hasPLE, ple == nil, case .hidden(let x) = current, case .hidden(let y) = next
            else { return nil }
            first = Qwen4ExpActivation.keep(x)
            second = Qwen4ExpActivation.keep(y)
        }
        let (mixedA, hyperA, injectA) = attnHyperConnection(first)
        let (mixedB, hyperB, injectB) = attnHyperConnection(second)
        guard let pair = gdn.pairedInputs(mixedA, mixedB) else { return nil }
        return (
            PreparedInput(mixer: (hyperA, mixedA, injectA), projection: pair.0, both: pair.both),
            PreparedInput(mixer: (hyperB, mixedB, injectB), projection: pair.1)
        )
    }

    /// Both windows' DeltaNet steps, the second from the state the first one
    /// staged (`seed`), and one output projection for the two. Where the
    /// eight-row step was checked at load both steps are one launch, whose
    /// second half starts from exactly the state `seed` hands over. The second
    /// branch is nil where its state was not available; nil (nothing staged)
    /// where the first step is not covered.
    func pairedRecurrent(
        _ prepared: (PreparedInput, PreparedInput), modelLayerIndex: Int,
        first: CBv2RecurrentStateEvaluation, second: CBv2RecurrentStateEvaluation,
        seed: () -> Bool
    ) -> (MLXArray, MLXArray?)? {
        guard let gdn = linearAttn else { return nil }
        let joint = Qwen4ExpGDNVecState.$scope.withValue(vecGDNState) {
            prepared.0.both.flatMap {
                gdn.qwen4PairStep($0, modelLayerIndex: modelLayerIndex, recurrentState: first)
            }
        }
        func step(
            _ input: PreparedInput, _ state: CBv2RecurrentStateEvaluation,
            _ computed: Qwen4ExpGDNDeferred.Step?
        ) -> MLXArray? {
            Qwen4ExpGDNVecState.$scope.withValue(vecGDNState) {
                gdn.qwen4DeferredVerify(
                    input.mixer.1, modelLayerIndex: modelLayerIndex, recurrentState: [state],
                    projected: input.projection, computed: computed, beforeOutput: true)
            }
        }
        guard let a = step(prepared.0, first, joint?.first) else { return nil }
        guard seed(), let b = step(prepared.1, second, joint?.second) else {
            return (gdn.qwen4VerifyOutput(a), nil)
        }
        if let pair = Qwen4ExpVerifyTile8.pairOutput(
            gdn.outProj, a, b, joined: joint?.normed.reshaped(1, 8, -1),
            sums: joint.flatMap { $0.normedSums })
        {
            return pair
        }
        return (gdn.qwen4VerifyOutput(a), gdn.qwen4VerifyOutput(b))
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
        captureRecurrentWindow: Bool = false,
        moeTailRows: Int = 0,
        promptTail: Bool = false,
        historyTailRows: Int = 0,
        decodePLE: Bool = false,
        selectOutputRow: MLXArray? = nil,
        cohortOutputRows: MLXArray? = nil,
        trioProjection: Qwen4TrioProjection? = nil,
        deferCopyQuery: Bool = false,
        submitFirstMixer: ((MLXArray) -> Void)? = nil,
        preparedInput: PreparedInput? = nil,
        attentionBranch: MLXArray? = nil,
        expertsInput: Qwen4ExpPairExperts.Held? = nil,
        mixerHold: Qwen4ExpHCWindow.MixerHold? = nil,
        pleHidden: MLXArray? = nil
    ) -> Residual {
        // Stage keys mirror Fusion's `_profile_stage` boundaries; no-ops
        // unless DARKBLOOM_QWEN4_DECODE_PROFILE=1 sampled this call.
        typealias P = Qwen4ExpDecodeProfile
        var hiddenStates: MLXArray
        let attnMixed: MLXArray
        let attnHyper: MLXArray
        let attnInject: MLXArray
        var attnFusedMixerUp: MLXArray?
        var deferredFirstInjection: (branch: MLXArray, injection: MLXArray)?
        if let preparedInput {
            (attnHyper, attnMixed, attnInject) = preparedInput.mixer
            hiddenStates = attnHyper
        } else if ple == nil, case .pending(let branch, let hyper, let injection) = input,
            attnHyperConnection.canInjectThenProject(
                branch: branch, hyper: hyper, injection: injection)
        {
            if selectOutputRow == nil, P.dumpDirectory == nil,
                attnHyperConnection.canPrefillDoubleInject(hyper),
                mlpHyperConnection.canPrefillDoubleInject(hyper),
                let normOnly = attnHyperConnection.prefillNormOnly(
                    branch: branch, hyper: hyper, injection: injection)
            {
                attnHyper = hyper
                attnMixed = normOnly.mixed
                attnInject = normOnly.injection
                deferredFirstInjection = (branch, injection)
                hiddenStates = hyper
            } else {
                (attnHyper, attnMixed, attnInject) = P.stage3("mlp_residual+attn_hc") {
                    attnHyperConnection.injectThenProject(
                        branch: branch, hyper: hyper, injection: injection,
                        onFusedUpmix: { attnFusedMixerUp = $0.weight })
                }
                hiddenStates = attnHyper
                P.dumpStage("input", layer: modelLayerIndex, hiddenStates)
            }
        } else if let pleHidden, ple != nil {
            // This layer's `hiddenStates + ple(...)`, made by the caller with the
            // call of the branch below (the pair lead's layer 1).
            hiddenStates = pleHidden
            P.dumpStage("input", layer: modelLayerIndex, hiddenStates)
            (attnMixed, attnHyper, attnInject) = P.stage3("attn_hc") {
                attnHyperConnection(hiddenStates)
            }
        } else {
            hiddenStates = Qwen4ExpActivation.keep(materialize(input))
            if let ple {
                // `hiddenStates + ple(...)`; decode and verify windows add it
                // inside the PLE tail's kernel (`Qwen4ExpPLEFusedChains`).
                hiddenStates = P.stage("ple") {
                    ple.cbv2Forward(
                        hiddenStates, inputIds: inputIds, recurrentState: recurrentState,
                        captureRecurrentWindow: captureRecurrentWindow,
                        tieState: tiesPrefillStates, addResidual: true, decode: decodePLE)
                }
            }
            P.dumpStage("input", layer: modelLayerIndex, hiddenStates)
            (attnMixed, attnHyper, attnInject) = P.stage3("attn_hc") {
                attnHyperConnection(hiddenStates)
            }
        }
        P.dumpStage("attn_hc.mixed", layer: modelLayerIndex, attnMixed)
        P.dumpStage("attn_hc.inject", layer: modelLayerIndex, attnInject)
        // The next projection's first weights, read beside the HC launch.
        let attnAnchor: MLXArray
        if case .pending(let branch, _, _) = input {
            attnAnchor = branch
        } else {
            attnAnchor = attnHyper
        }
        // A lazy copy needs only K/V and the raw index. Do not fetch
        // query weights that the next copy may leave entirely unused.
        let attnInput =
            (deferCopyQuery || preparedInput != nil)
            ? attnMixed
            : Qwen4ExpWeightWarm.beforeAttnIn(
                attnMixed,
                mixerUp: captureRecurrentWindow && selectOutputRow == nil
                    && !P.evaluatingHooksArmed && P.dumpDirectory == nil
                    && Qwen4ExpStageRepeat.spec == nil
                    ? attnFusedMixerUp : nil,
                weights: [isLinear ? linearAttn!.inProjQKV.weight : selfAttn!.qProj.weight],
                anchor: attnAnchor)
        let attnBranch: MLXArray
        if let attentionBranch {
            attnBranch = attentionBranch
        } else if isLinear {
            precondition(attentionCache == nil, "Qwen4 recurrent layer received attention KV")
            // Its window step may move the FP32 state rows as float4s
            // (`Qwen4ExpGDNVecState`, same bits; this layer's scope).
            attnBranch = Qwen4ExpGDNVecState.$scope.withValue(vecGDNState) {
                P.stage("gdn") { () -> MLXArray in
                    if Qwen4ExpGDNWindowPrefill.isEnabled,
                        !captureRecurrentWindow, recurrentState.count == 1,
                        let window = Qwen4ExpGDNWindowPrefill.recurrent(
                            linearAttn!, attnMixed,
                            states: [
                                recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
                            ],
                            tieStates: tiesPrefillStates)
                    {
                        // A short prompt window (2...16 rows): one-launch chain.
                        do {
                            try recurrentState[0].stage(
                                modelLayerIndex: modelLayerIndex, conv: window.states[0].conv!,
                                ssm: window.states[0].ssm!)
                        } catch {
                            preconditionFailure(
                                "Qwen4 GDN window prefill stage failed at layer \(modelLayerIndex): \(error)"
                            )
                        }
                        return window.output
                    }
                    if !captureRecurrentWindow, recurrentState.count == 1,
                        let prefill = Qwen4ExpGDNPrefill.recurrent(
                            linearAttn!, attnInput,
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
                    if captureRecurrentWindow,
                        let deferred = linearAttn!.qwen4DeferredVerify(
                            attnInput, modelLayerIndex: modelLayerIndex,
                            recurrentState: recurrentState, projected: preparedInput?.projection)
                    {
                        return deferred
                    }
                    return if captureRecurrentWindow {
                        linearAttn!.cbv2ForwardCaptured(
                            attnInput, modelLayerIndex: modelLayerIndex,
                            recurrentState: recurrentState,
                            preferCapturedStacks: true)
                    } else {
                        linearAttn!.cbv2Forward(
                            Qwen4ExpStageRepeat.chained("gdn", attnInput) { input in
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
            let eligibleTrio = trioProjection.flatMap { choice -> Qwen4TrioProjection? in
                guard cohortOutputRows == nil, selectOutputRow == nil, !deferCopyQuery,
                    !captureRecurrentWindow,
                    moeTailRows == 0, !promptTail, positionIds == nil, ple == nil,
                    deferredFirstInjection == nil, preparedInput == nil, expertsInput == nil,
                    mixerHold == nil, choice.supports(attnHyper, attnInject)
                else { return nil }
                return choice
            }
            attnBranch = P.stage("qsa") {
                selfAttn!.cbv2Forward(
                    attnInput, cache: attentionCache, positionIds: positionIds,
                    promptTail: promptTail && moeTailRows == Qwen4ExpAttentionRows.queryRows,
                    historyTailRows: historyTailRows,
                    assistantRow: selectOutputRow, trioProjection: eligibleTrio,
                    deferCopyQuery: deferCopyQuery)
            }
        }
        P.dumpStage("attn_branch", layer: modelLayerIndex, attnBranch)
        submitFirstMixer?(attnBranch)
        // For the 1-layer MTP assistant, once attention/KV update finishes,
        // `mlp_hc` and `routedMLP` are token-independent: narrow to the single
        // kept output row before both blocks (saving 3/4 MoE rows on prefold
        // and 511/512 rows on single-chunk cold priming).
        let hcAttnBranch: MLXArray
        let hcAttnHyper: MLXArray
        let hcAttnInject: MLXArray
        if let choice = trioProjection, choice.projected {
            // o_proj already saw a single column per request. Gather only
            // the two residual inputs with that same row-local index.
            hcAttnBranch = attnBranch
            hcAttnHyper = choice.selected(attnHyper)
            hcAttnInject = choice.selected(attnInject)
        } else if let rows = cohortOutputRows, selectOutputRow == nil, !deferCopyQuery,
            exactMultirow, !isLinear, !hasPLE, moeTailRows == 0, !promptTail,
            deferredFirstInjection == nil, mixerHold == nil, expertsInput == nil,
            rows.dtype == .int32, rows.shape == [3],
            attnBranch.shape == [3, 2, 2048], attnHyper.shape == [3, 2, 8192],
            attnInject.shape == [3, 2, 4], attnBranch.dtype == .bfloat16,
            attnHyper.dtype == .bfloat16, attnInject.dtype == .bfloat16
        {
            // Attention and all KV/index writes still span both columns.
            // No assistant row hint was passed to QSA. Only the tail narrows.
            let index = rows.reshaped([3, 1, 1])
            hcAttnBranch = takeAlong(attnBranch, index, axis: 1)
            hcAttnHyper = takeAlong(attnHyper, index, axis: 1)
            hcAttnInject = takeAlong(attnInject, index, axis: 1)
        } else if let row = selectOutputRow {
            precondition(
                moeTailRows == 0 && row.ndim == 1 && row.dim(0) == 1,
                "selectOutputRow requires moeTailRows == 0 and a [1] index")
            // The checked assistant can gather before o_proj. Select only once.
            hcAttnBranch = attnBranch.dim(1) == 1 ? attnBranch : take(attnBranch, row, axis: 1)
            hcAttnHyper = take(attnHyper, row, axis: 1)
            hcAttnInject = take(attnInject, row, axis: 1)
        } else if promptTail, moeTailRows == Qwen4ExpAttentionRows.queryRows,
            Qwen4ExpLastLayerTail.tail320Verified,
            attnBranch.dim(1) == Qwen4ExpAttentionRows.outputRows,
            attnBranch.dim(1) < attnHyper.dim(1)
        {
            let start = attnHyper.dim(1) - attnBranch.dim(1)
            hcAttnBranch = attnBranch
            hcAttnHyper = attnHyper[0..., start..., 0...]
            hcAttnInject = attnInject[0..., start..., 0...]
            if let first = deferredFirstInjection {
                deferredFirstInjection = (
                    first.branch[0..., start..., 0...],
                    first.injection[0..., start..., 0...]
                )
            }
        } else {
            hcAttnBranch = attnBranch
            hcAttnHyper = attnHyper
            hcAttnInject = attnInject
        }
        // Where this window's experts are held for a joint launch, its
        // `mlp_hc` is held too: the caller makes both windows' calls side by
        // side (`pairedMLPMixers`) with these same inputs, then `finish` does
        // what follows here. The returned residual is replaced by the caller.
        if let mixerHold, expertsInput != nil, deferredFirstInjection == nil,
            moeTailRows == 0, selectOutputRow == nil, P.dumpDirectory == nil,
            Qwen4ExpStageRepeat.spec == nil, Qwen4ExpHCWindow.pairsMLP,
            mlpHyperConnection.canInjectThenProject(
                branch: hcAttnBranch, hyper: hcAttnHyper, injection: hcAttnInject)
        {
            mixerHold.inputs = (hcAttnBranch, hcAttnHyper, hcAttnInject)
            let warm = captureRecurrentWindow && !P.evaluatingHooksArmed
            let weights = [mlp.sharedExpert.gateProj.weight, mlp.sharedExpert.upProj.weight]
            let anchor = attnBranch
            mixerHold.finish = { mixed, up in
                Qwen4ExpWeightWarm.beforeMLP(
                    mixed, mixerUp: warm ? up : nil, weights: weights, anchor: anchor)
            }
            return .pending(branch: hcAttnBranch, hyper: hcAttnHyper, injection: hcAttnInject)
        }
        let mlpMixed: MLXArray
        let mlpHyper: MLXArray
        let mlpInject: MLXArray
        var fusedMixerUp: MLXArray?
        if let first = deferredFirstInjection,
            let doubleOut = mlpHyperConnection.injectTwoThenProject(
                firstBranch: first.branch, firstInjection: first.injection,
                secondBranch: hcAttnBranch, secondInjection: hcAttnInject,
                hyper: hcAttnHyper)
        {
            (mlpHyper, mlpMixed, mlpInject) = doubleOut
            hiddenStates = mlpHyper
            P.dumpStage("attn_residual", layer: modelLayerIndex, hiddenStates)
        } else {
            let effectiveAttnHyper: MLXArray
            if let first = deferredFirstInjection {
                effectiveAttnHyper = applyHyperInjection(
                    branch: first.branch, hyper: hcAttnHyper, injection: first.injection)
            } else {
                effectiveAttnHyper = hcAttnHyper
            }
            if mlpHyperConnection.canInjectThenProject(
                branch: hcAttnBranch, hyper: effectiveAttnHyper, injection: hcAttnInject)
            {
                let hcBranch = Qwen4ExpStageRepeat.chained("hc", hcAttnBranch) {
                    self.mlpHyperConnection.injectThenProject(
                        branch: $0, hyper: effectiveAttnHyper, injection: hcAttnInject
                    ).1
                }
                (mlpHyper, mlpMixed, mlpInject) = P.stage3("attn_residual+mlp_hc") {
                    mlpHyperConnection.injectThenProject(
                        branch: hcBranch, hyper: effectiveAttnHyper, injection: hcAttnInject,
                        onFusedUpmix: { fusedMixerUp = $0.weight })
                }
                hiddenStates = mlpHyper
                P.dumpStage("attn_residual", layer: modelLayerIndex, hiddenStates)
            } else {
                hiddenStates = P.stage("attn_residual") {
                    applyHyperInjection(
                        branch: hcAttnBranch, hyper: effectiveAttnHyper, injection: hcAttnInject)
                }
                P.dumpStage("attn_residual", layer: modelLayerIndex, hiddenStates)
                hiddenStates = Qwen4ExpStageRepeat.chained("hc", hiddenStates) {
                    self.mlpHyperConnection($0).0
                }
                (mlpMixed, mlpHyper, mlpInject) = P.stage3("mlp_hc") {
                    mlpHyperConnection(hiddenStates)
                }
            }
        }
        P.dumpStage("mlp_hc.mixed", layer: modelLayerIndex, mlpMixed)
        let mlpBranch = P.stage("moe") {
            if moeTailRows > 0 {
                let oneRow: Bool = Qwen4ExpLastLayerTail.oneRowMoEVerified
                return routedMLP(mlpMixed, tailRows: moeTailRows, replicateLastRow: oneRow)
            }
            if historyTailRows > 0 { return routedMLP(mlpMixed, tailRows: historyTailRows) }
            let mlpInput = Qwen4ExpWeightWarm.beforeMLP(
                mlpMixed,
                mixerUp: captureRecurrentWindow && selectOutputRow == nil
                    && !P.evaluatingHooksArmed && P.dumpDirectory == nil
                    && Qwen4ExpStageRepeat.spec == nil
                    ? fusedMixerUp : nil,
                weights: [mlp.sharedExpert.gateProj.weight, mlp.sharedExpert.upProj.weight],
                anchor: attnBranch)
            // The caller runs this block for two windows together and puts its
            // branch in the place of this input.
            if let expertsInput {
                expertsInput.rows = mlpInput
                return mlpInput
            }
            return routedMLP(Qwen4ExpStageRepeat.chained("moe", mlpInput) { self.routedMLP($0) })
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
    ///
    /// `replicateLastRow` (with `tailRows > 0`, `Qwen4ExpLastLayerTail.oneRowMoEVerified`):
    /// the routed experts of the tail see only the last row, repeated, so only
    /// that row's output is meaningful (checked at load against the tail).
    func routedMLP(_ x: MLXArray, tailRows: Int = 0, replicateLastRow: Bool = false) -> MLXArray {
        guard exactMultirow, Qwen4ExpMultirow.isMultirowWindow(x) else {
            // Prompt windows (`[1, T, H]`, T > 16): the Qwen4 MoE prefill
            // dispatch (`Qwen4ExpSparseMoePrefill`), else the shared block.
            if let fast = Qwen4ExpSparseMoePrefill.apply(
                mlp, x, tailRows: tailRows, replicateLastRow: replicateLastRow,
                panels: promptPanels)
            {
                return fast
            }
            if tailRows > 0 {
                return Qwen4ExpLastLayerTail.moe(x, rows: tailRows) { self.mlp($0) }
            }
            return Qwen4ExpMoEGroupedPrefill.apply(mlp, x) ?? mlp(x)
        }
        if Qwen4ExpMultirow.moePerRowEnabled, !replicateLastRow,
            Qwen4ExpMultirow.moePerRowEligible(
                rows: x.dim(0), width: x.dim(1), tailRows: tailRows)
        {
            var rows: [MLXArray] = []
            rows.reserveCapacity(x.dim(0))
            for index in 0 ..< x.dim(0) {
                rows.append(mlp(x[index ..< index + 1]))
            }
            return concatenated(rows, axis: 0)
        }
        let joint = x.dim(0) * x.dim(1)
        if Qwen4ExpMultirow.asOneWindow(rows: x.dim(0), width: x.dim(1)),
            joint <= 4
                || (Qwen4ExpExpertFront.servesJoint(rows: joint)
                    && Qwen4ExpExpertTail.servesJoint(rows: joint))
        {
            CBv2WayCounts.took(.experts, joint)
            let rows = x.reshaped([1, -1, x.dim(2)])
            return Qwen4ExpMultirow.withExperts(rows: rows.dim(1)) { mlp(rows) }
                .reshaped(x.shape)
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
    private static let earlyCopyMixer =
        Qwen4ExpEnvironment.snapshot[Qwen4ExpLayerSubmission.everyFlag] == nil
        && !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        && Qwen4ExpStageRepeat.spec == nil

    let configuration: Qwen4ExpTextConfiguration
    /// `Qwen4ExpCPUPreramp` (`DARKBLOOM_QWEN4_CPU_PRERAMP`, off: nil): a helper
    /// core kept busy around the engine's idle gaps; the forward only reports
    /// when it begins and ends.
    let cpuPreramp: Qwen4ExpCPUPreramp?
    /// `Qwen4ExpMultirow`, fixed at construction.
    let exactMultirow: Bool
    private let attentionLayerCount: Int
    private static let targetEmbedRowsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TARGET_EMBED_ROWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    let targetRows: Qwen4ExpEmbedRows? = targetEmbedRowsEnabled ? Qwen4ExpEmbedRows() : nil
    let batchingPolicy = Qwen4ExpBatchedQSAPolicyState()
    let gdn3 = Qwen4ExpGDN3()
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
        let builtLayers = try (0 ..< args.hiddenLayers).map { index in
            try Qwen4ExpDecoderLayer(args, layerIdx: index, mmapPLE: mmapPLE)
        }
        self.attentionLayerCount = builtLayers.reduce(0) { $0 + ($1.isLinear ? 0 : 1) }
        _layers.wrappedValue = builtLayers
        // oQ4e has no final `norm`. Fusion tiles embeddings by `hc_count`
        // and mixes the residual streams here (`use_combine=False`).
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        super.init()
    }

    func embedAndTile(_ inputs: MLXArray, inputEmbeddings: MLXArray? = nil) -> MLXArray {
        let embedded =
            inputEmbeddings
            ?? (inputs.dtype == .int32 ? targetRows?.apply(embedTokens, inputs) : nil)
            ?? embedTokens(inputs)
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
        captureRecurrentWindow: Bool = false,
        lastLayerTailRows: Int = 0,
        historyTailRows: Int = 0,
        decodePLE: Bool = false
    ) -> MLXArray {
        func run() -> MLXArray {
            Qwen4ExpPrefillMirror.withAhead(rows: inputs.dim(1)) {
                self.forwardResidualImpl(
                    inputs, inputEmbeddings: inputEmbeddings, caches: caches,
                    recurrentState: recurrentState, positionIds: positionIds,
                    captureRecurrentWindow: captureRecurrentWindow,
                    lastLayerTailRows: lastLayerTailRows, historyTailRows: historyTailRows,
                    decodePLE: decodePLE)
            }
        }
        guard Qwen4ExpAffineQMV.gdn3Requested else { return run() }
        return gdn3.withTarget(
            inputs, capture: captureRecurrentWindow, decode: decodePLE,
            eligible: exactMultirow && inputEmbeddings == nil && recurrentState.count == 3
                && caches.count == 10 && lastLayerTailRows == 0,
            run)
    }

    private func forwardResidualImpl(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false,
        lastLayerTailRows: Int = 0,
        historyTailRows: Int = 0,
        decodePLE: Bool = false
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
            caches.count == attentionLayerCount,
            "Qwen4 CBv2 requires only QSA caches")
        let slice = recurrentState.first?.layerSlice
        let layers = self.layers
        // A layer's MLP injection runs inside the next layer's attention mixer
        // call unless stage dumps need each layer's stream. Early submission
        // enqueues the MLP branch instead of the stream: the branch's call
        // also computes the stream's other two inputs.
        let deferInjection =
            Qwen4ExpDecodeProfile.dumpDirectory == nil
            || Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        var startLayer = slice?.next ?? 0
        var attentionIndex = 0
        var prefixCheck: Qwen4ExpCopyPrefixCheck?
        var adoptedLead: Qwen4ExpPairLeadLane?
        var adoptedMaterialized: MLXArray?
        var checkLead: Qwen4ExpPairLeadLane?
        var checkLeadKV: [[MLXArray]]?
        var residual: Qwen4ExpDecoderLayer.Residual
        // A prefill slice resumes its own residual and cache cursor, never a verify prefix.
        if let slice, let pending = slice.pending {
            residual = .pending(branch: pending.0, hyper: pending.1, injection: pending.2)
            attentionIndex = slice.attention
            slice.pending = nil
        } else if slice == nil, let adoption = CBv2MTPCopyPrefixScope.current,
            let staged = adoption.prefix as? Qwen4ExpSpeculativeVerifyPrefix,
            staged.owner === self,
            captureRecurrentWindow,
            deferInjection,
            inputEmbeddings == nil,
            positionIds == nil,
            lastLayerTailRows == 0,
            !decodePLE,
            CBv2DeferredHostFill.current == nil,
            inputs.ndim == 2, inputs.dim(0) == 1, inputs.dim(1) == staged.expectedTokens.count,
            inputs.dtype == .int32,
            adoption.actualTokens == staged.expectedTokens,
            adoption.actualPosition == staged.expectedPosition,
            recurrentState.count == 1,
            SwitchGLUSortScope.minimumAssignments == staged.sortMinimumAssignments,
            (Qwen4ExpHCWindow.current != nil) == staged.hcWindowActive,
            (Qwen4ExpVerifyTile8.window != nil) == staged.verifyTile8Active,
            MLX.Stream.defaultStream == staged.stream,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpStageRepeat.spec == nil,
            staged.layerCount <= layers.count,
            layers[0 ..< staged.layerCount].reduce(0, { $0 + ($1.isLinear ? 0 : 1) })
                == staged.attentionViews.count,
            staged.attentionViews.count <= caches.count,
            zip(caches, staged.attentionViews).allSatisfy({ cache, view in
                (cache as? PagedLayerCache)?.canAdoptAhead(view) == true
            }),
            recurrentState[0].matchesInputIdentity(
                with: staged.detachedEvaluation, layerIndices: staged.stateIndices),
            Qwen4ExpCopyPrefix.checkEnabled
                || (Qwen4ExpCopyPrefix.leadCheckEnabled && staged.lead != nil)
                || recurrentState[0].adoptPrefixReplayStages(
                    from: staged.detachedEvaluation, layerIndices: staged.stateIndices)
        {
            adoption.adopted = true
            Qwen4ExpCopyPrefix.recordAdopted()
            if let lead = staged.lead {
                Qwen4ExpCopyPrefix.recordPairLead(staged.requestID, held: true)
                Qwen4ExpCopyPrefix.countPairLead(
                    staged.requestID, depth: lead.late?.total ?? staged.layerCount, adopted: true)
            }
            if Qwen4ExpCopyPrefix.checkEnabled
                || (Qwen4ExpCopyPrefix.leadCheckEnabled && staged.lead != nil)
            {
                // Compare instead of adopting: the early K/V is copied out of the
                // pages before the ordinary pass below overwrites it.
                prefixCheck = Qwen4ExpCopyPrefixCheck(staged)
                checkLead = staged.lead
                // The lead's second window wrote where this pass's paired window
                // writes again: copy its K/V out first.
                if let views = staged.lead?.views, !views.isEmpty {
                    checkLeadKV = Qwen4ExpCopyPrefixCheck.storedKV(views)
                }
                residual = .hidden(embedAndTile(inputs, inputEmbeddings: inputEmbeddings))
            } else {
                for (index, layer) in layers[0 ..< staged.layerCount].enumerated()
                where !layer.isLinear {
                    let cache = caches[attentionIndex] as! PagedLayerCache
                    precondition(
                        cache.kind.modelLayerIndex == nil || cache.kind.modelLayerIndex == index,
                        "Qwen4 early attention window mapped to the wrong model layer")
                    layer.selfAttn!.adoptAhead(
                        staged.attentionViews[attentionIndex], into: cache)
                    attentionIndex += 1
                }
                staged.attentionChain?.restoreAfterAdoption()
                residual = staged.residual
                startLayer = staged.layerCount
                adoptedLead = staged.lead
                if staged.isAdjacent, startLayer == layers.count {
                    adoptedMaterialized = staged.materializedResidual
                    Qwen4ExpCopyPrefix.noteWholeAdopted(
                        layers: startLayer, attention: attentionIndex)
                }
            }
        } else {
            if slice == nil, let current = CBv2MTPCopyPrefixScope.current {
                Qwen4ExpCopyPrefix.recordMissed()
                // A paired window or a lead not taken: the copy broke here.
                if let staged = current.prefix as? Qwen4ExpSpeculativeVerifyPrefix,
                    staged.isAdjacent || staged.lead != nil
                {
                    Qwen4ExpCopyPrefix.recordPairLead(staged.requestID, held: false)
                }
            }
            let embedded = Qwen4ExpDecodeProfile.stage("embed+mask") {
                embedAndTile(inputs, inputEmbeddings: inputEmbeddings)
            }
            residual = .hidden(embedded)
        }
        let adjacent: AdjacentLane?
        // A short adopted prefix (recurrent layers only) leaves room for a pair.
        let mayPair =
            CBv2MTPCopyPrefixScope.current.map {
                $0.prefix.opensPair
                    // A pair lead may hold attention layers; another prefix may not.
                    && (attentionIndex == 0 || adoptedLead != nil)
                    // A pair lead that was not adopted leaves a pass from layer 0.
                    && ($0.adopted || $0.prefix.carriesPairLead)
            } ?? (startLayer == 0)
        if slice == nil, captureRecurrentWindow, mayPair, deferInjection,
            inputEmbeddings == nil, positionIds == nil,
            lastLayerTailRows == 0, !decodePLE, recurrentState.count == 1,
            inputs.shape == [1, 4], inputs.dtype == .int32,
            let scope = CBv2MTPCopyPrefixScope.adjacent, let prediction = scope.prediction
        {
            let resumed = adoptedLead.flatMap {
                startLayer == $0.completed && prediction.tokens == $0.tokens
                    && prediction.position == $0.position
                    ? resumeAdjacentLane(scope, lead: $0, caches: caches) : nil
            }
            adjacent =
                resumed
                ?? makeAdjacentLane(
                    scope, tokens: prediction.tokens, position: prediction.position,
                    first: recurrentState[0], caches: caches)
        } else {
            adjacent = nil
        }
        let verifyLayers =
            slice == nil && captureRecurrentWindow && configuration.modelType.hasPrefix("qwen4_moe")
            ? max(0, layers.count - startLayer) : 0
        var layerSubmission = Qwen4ExpLayerSubmission.plan(
            batchSize: inputs.dim(0), sequenceWidth: inputs.dim(1),
            hasEmbeddings: inputEmbeddings != nil, hasPositions: positionIds != nil,
            positionsAreCanonicalText: Qwen4ExpTextPositions.isReadbackFreeText(
                positionIds, length: inputs.dim(1)),
            rowPositionsAreCanonicalText: Qwen4ExpBatchedQSA.rowPositions(
                positionIds, batch: inputs.dim(0), length: inputs.dim(1)) != nil,
            caches: caches, maximumRows: exactMultirow ? Qwen4ExpMultirow.maximumRows : 1,
            // The second window's catch-up layers below are submitted as well.
            verifyLayers: verifyLayers > 0 && adjacent != nil
                ? verifyLayers + startLayer - adjacent!.completed : verifyLayers,
            modelType: configuration.modelType)
        if let adjacent, startLayer > adjacent.completed {
            // This window is `startLayer` layers ahead: the next one runs those
            // layers alone, from the adopted states, then both advance together.
            for index in adjacent.completed ..< startLayer where adjacent.alive {
                adjacent.advance(
                    layers[index], at: index, first: recurrentState[0], cache: nil, prepared: nil)
                if adjacent.alive, case .pending(let branch, _, _) = adjacent.residual {
                    layerSubmission?.submit(branch)
                }
            }
        }
        // The pair lead's early layers, woven between this round's own
        // (`CBv2MTPCopyPrefixScope.pairLeadWeave`).
        var woven: Qwen4ExpPairLeadBuild?
        if adjacent != nil { Qwen4ExpCopyPrefix.wovenLead = nil }
        if CBv2MTPCopyPrefixScope.pairLeadWeave, let lane = adjacent, lane.alive,
            layerSubmission != nil, let scope = CBv2MTPCopyPrefixScope.adjacent,
            let windows = scope.leadWindows, let prediction = scope.prediction,
            prediction.position == lane.position
        {
            woven = beginWovenLead(
                requestID: prediction.id, first: windows.first, second: windows.second,
                position: lane.position, laneIndices: lane.indices, source: lane.second,
                sortMinimumAssignments: SwitchGLUSortScope.minimumAssignments)
        }
        let weaveStart = Qwen4ExpCopyPrefix.pairLeadWeaveStart ?? startLayer
        // After the round's layer `index`: the lead's layers due by then whose
        // paired-window layer exists.
        func weave(after index: Int) {
            guard let build = woven, let lane = adjacent, !build.failed else { return }
            guard lane.alive, let scope = CBv2MTPCopyPrefixScope.adjacent else {
                build.failed = true
                return
            }
            let due =
                index < weaveStart
                ? 0 : (index - weaveStart) / Qwen4ExpCopyPrefix.pairLeadWeaveEvery + 1
            let end = min(due, build.beside, lane.completed)
            guard end > build.done else { return }
            let views = scope.views
            let before = build.done
            _ = advanceWovenLead(build, to: end, parent: { $0 < views.count ? views[$0] : nil })
            build.woven += Array(repeating: index, count: max(0, build.done - before))
        }
        let earlyPromptLayers =
            slice == nil && layerSubmission == nil && inputs.dim(0) == 1
                && inputs.dim(1) >= Qwen4ExpGDNPrefill.minimumTokens
                && inputEmbeddings == nil && positionIds == nil && !captureRecurrentWindow
            ? Qwen4ExpPrefillLayerSubmit.earlyLayers : 0
        var submitFirstMixer: ((MLXArray) -> Void)?
        if startLayer == 0, verifyLayers > 4, let plan = layerSubmission, plan.batchSize == 1,
            (2 ... 4).contains(plan.sequenceWidth), plan.every == 1, recurrentState.count == 1,
            CBv2CopiedVerify.matches(inputs), Self.earlyCopyMixer,
            let first = layers.first, first.isLinear, !first.hasPLE,
            CBv2DeferredHostFill.current == nil, Device.defaultDevice().deviceType == .gpu
        {
            // Enqueue the existing GDN output while the host builds its MoE.
            // Keep the real layer plan's four recent roots and layer count untouched.
            // As for a failed layer submission, leave all remaining work to
            // the engine's checked final evaluation.
            submitFirstMixer = { branch in
                let mixer = Qwen4ExpLayerSubmission.Plan(
                    sequenceWidth: plan.sequenceWidth, caches: plan.caches)
                if !mixer.submit(branch) { layerSubmission = nil }
            }
        } else if Qwen4ExpPrefillHeadStart.enabled, startLayer == 0, earlyPromptLayers > 0,
            let first = layers.first, first.isLinear, !first.hasPLE,
            CBv2DeferredHostFill.current == nil, Device.defaultDevice().deviceType == .gpu
        {
            // Prompt head start: submit layer 0's DeltaNet output before building
            // layer 0's MoE so the GPU starts work immediately on timed prefill.
            submitFirstMixer = { branch in
                CBv2LayerSubmission.modelBoundary([branch])
            }
        }
        for modelLayerIndex in startLayer ..< layers.count {
            if let slice, modelLayerIndex - startLayer >= slice.limit,
                case .pending(let branch, let hyper, let injection) = residual
            {
                slice.pending = (branch, hyper, injection)
                slice.next = modelLayerIndex
                slice.attention = attentionIndex
                return branch
            }
            defer { if woven != nil { weave(after: modelLayerIndex) } }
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
                let active = adjacent.flatMap { $0.alive && modelLayerIndex < $0.stop ? $0 : nil }
                var prepared = active.flatMap { layer.pairedInput(residual, $0.residual) }
                var branches: (MLXArray, MLXArray?)?
                if let active, !layer.isLinear, let attentionCache,
                    let pair = active.attend(layer, current: residual, cache: attentionCache)
                {
                    prepared = pair.prepared
                    branches = pair.branches
                }
                if let active, let prepared, layer.isLinear,
                    Qwen4ExpVerifyTile8.window?.pairedOutput != nil,
                    submitFirstMixer == nil || modelLayerIndex != 0
                {
                    branches = layer.pairedRecurrent(
                        prepared, modelLayerIndex: modelLayerIndex, first: recurrentState[0],
                        second: active.second,
                        seed: {
                            active.second.seedAdjacent(modelLayerIndex, from: recurrentState[0])
                        })
                }
                // Both windows stop before their experts, which then run in one
                // launch (`Qwen4ExpPairExperts`).
                let held =
                    active != nil && Qwen4ExpPairExperts.isServed
                    ? (first: Qwen4ExpPairExperts.Held(), second: Qwen4ExpPairExperts.Held()) : nil
                // The first window's read of the MLP mixer's and the shared
                // expert's weights serves the second window as well.
                let touch: Qwen4ExpWeightWarm.PairTouch? =
                    active != nil && Qwen4ExpWeightWarm.PairTouch.enabled ? .init() : nil
                // Both windows' `mlp_hc` wait there too and are made side by side.
                let holds =
                    held != nil && Qwen4ExpHCWindow.pairsMLP
                    ? (first: Qwen4ExpHCWindow.MixerHold(), second: Qwen4ExpHCWindow.MixerHold())
                    : nil
                let current = residual
                residual = Qwen4ExpWeightWarm.$pairTouch.withValue(touch) {
                    layer.cbv2ForwardDeferred(
                        current,
                        inputIds: inputs,
                        modelLayerIndex: modelLayerIndex,
                        attentionCache: attentionCache,
                        recurrentState: recurrentState,
                        positionIds: positionIds,
                        captureRecurrentWindow: captureRecurrentWindow,
                        moeTailRows: modelLayerIndex == layers.count - 1 ? lastLayerTailRows : 0,
                        promptTail: lastLayerTailRows > 0 && inputEmbeddings == nil
                            && !captureRecurrentWindow,
                        historyTailRows: modelLayerIndex == layers.count - 1
                            && !captureRecurrentWindow ? historyTailRows : 0,
                        decodePLE: decodePLE,
                        submitFirstMixer: modelLayerIndex == 0 ? submitFirstMixer : nil,
                        preparedInput: prepared?.0, attentionBranch: branches?.0,
                        expertsInput: held?.first, mixerHold: holds?.first)
                }
                if let active {
                    Qwen4ExpWeightWarm.$pairTouch.withValue(touch) {
                        if let branches {
                            active.advance(
                                layer, at: modelLayerIndex, prepared: prepared?.1,
                                branch: branches.1, expertsInput: held?.second,
                                mixerHold: holds?.second)
                        } else {
                            active.advance(
                                layer, at: modelLayerIndex, first: recurrentState[0],
                                cache: attentionCache, prepared: prepared?.1,
                                expertsInput: held?.second, mixerHold: holds?.second)
                        }
                    }
                }
                if let active, let held, let holds {
                    // Whatever each window's forward held, alive or not: its
                    // residual is then what that forward would have returned.
                    // `finish` is each forward's own `beforeMLP`, so it runs
                    // under the same pair touch, first window first.
                    let mixed = Qwen4ExpWeightWarm.$pairTouch.withValue(touch) {
                        layer.pairedMLPMixers(holds.first, holds.second)
                    }
                    if let a = mixed.first {
                        held.first.rows = a.rows
                        residual = a.residual
                    }
                    if let b = mixed.second {
                        held.second.rows = b.rows
                        active.residual = b.residual
                    }
                }
                if let active, let held {
                    if let rows = held.first.rows {
                        let next = active.alive ? held.second.rows : nil
                        let out = layer.pairedBranches(rows, next)
                        residual = residual.replacingBranch(out.0)
                        if let branch = out.1 {
                            active.residual = active.residual.replacingBranch(branch)
                        } else {
                            active.alive = false
                        }
                    } else if held.second.rows != nil {
                        // The first window did not stop before its experts, so
                        // the second one's held input has no partner.
                        active.alive = false
                    }
                }
                if let layerSubmission, case .pending(let branch, _, _) = residual {
                    var pairedBranch: MLXArray?
                    if let active, active.alive, case .pending(let next, _, _) = active.residual {
                        pairedBranch = next
                    }
                    Qwen4ExpDecodeProfile.timed("submit") {
                        layerSubmission.submit(branch, paired: pairedBranch)
                    }
                    // The next window's early layers start from this one's states.
                    if verifyLayers > 0, layer.hasPLE, recurrentState.count == 1,
                        cbv2AttendsEarly, Qwen4ExpCopyPrefix.earlyStates,
                        modelLayerIndex < Qwen4ExpCopyPrefix.layerCount,
                        let states = recurrentState[0].replayStageArrays(
                            modelLayerIndex: Qwen4ExpNGramGeometry.recurrentLayerIndex(
                                modelLayerIndex))
                    {
                        // The window's final evaluation holds these roots as well.
                        try? withError { fault in
                            asyncEval(states)
                            try fault.check()
                        }
                    }
                } else if earlyPromptLayers > modelLayerIndex,
                    case .pending(let branch, _, _) = residual
                {
                    // A prompt window's first layers: the engine's own boundary
                    // only arrives with the first attention layer, so the GPU
                    // would idle until the host had built four layers.
                    CBv2LayerSubmission.modelBoundary([branch])
                }
            } else {
                let hiddenStates = layer.cbv2Forward(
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
            if let check = prefixCheck, modelLayerIndex + 1 == check.staged.layerCount {
                check.compare(residual: residual, recurrentState: recurrentState[0], caches: caches)
                prefixCheck = nil
            }
            if let lead = checkLead, modelLayerIndex + 1 == lead.completed {
                // Check mode: the paired window of this pass ran its first
                // layers from the real ones; the lead ran them from its own.
                if let lane = adjacent, lane.alive, lane.completed == lead.completed,
                    lane.position == lead.position,
                    let prediction = CBv2MTPCopyPrefixScope.adjacent?.prediction,
                    prediction.tokens == lead.tokens
                {
                    let early = Qwen4ExpSpeculativeVerifyPrefix(
                        owner: self, requestID: prediction.id,
                        expectedTokens: lead.tokens, expectedPosition: lead.position,
                        layerIndices: Array(0 ..< lead.completed), stateIndices: lead.leadIndices,
                        residual: lead.residual, detachedEvaluation: lead.evaluation,
                        sortMinimumAssignments: SwitchGLUSortScope.minimumAssignments,
                        hcWindowActive: Qwen4ExpHCWindow.current != nil,
                        verifyTile8Active: Qwen4ExpVerifyTile8.window != nil,
                        stream: MLX.Stream.defaultStream, evaluationRoots: [],
                        attentionViews: lead.views)
                    Qwen4ExpCopyPrefixCheck(early, earlyKV: checkLeadKV ?? []).compare(
                        residual: lane.residual, recurrentState: lane.second, caches: [],
                        laneViews: lead.views.isEmpty
                            ? nil
                            : Array(
                                (CBv2MTPCopyPrefixScope.adjacent?.views ?? [])
                                    .prefix(lead.views.count)))
                }
                checkLead = nil
            }
        }
        if let build = woven {
            // Beside layers the round's own did not reach go now, still beside.
            weave(after: layers.count)
            if let lane = adjacent, lane.alive, let scope = CBv2MTPCopyPrefixScope.adjacent,
                !build.failed, build.done < build.beside
            {
                let views = scope.views
                _ = advanceWovenLead(
                    build, to: build.beside, parent: { $0 < views.count ? views[$0] : nil })
            }
        }
        adjacent?.finish(owner: self, first: recurrentState[0])
        if let build = woven {
            joinWovenLead(build)
            if !build.failed, CBv2MTPCopyPrefixScope.adjacent?.prefix != nil {
                Qwen4ExpCopyPrefix.wovenLead = build
            }
            if Qwen4ExpCopyPrefix.logEnabled {
                FileHandle.standardError.write(
                    Data(
                        ("[qwen4-pair-lead-weave] round from layer \(startLayer): lead layers 0..<\(build.done) "
                            + "woven after round layers \(build.woven.map(String.init).joined(separator: ",")) "
                            + "failed=\(build.failed)\n").utf8))
            }
        }
        guard let last = layers.last else {
            return embedAndTile(inputs, inputEmbeddings: inputEmbeddings)
        }
        if let tail = last.materializeTail(residual, rows: lastLayerTailRows) { return tail }
        if let adoptedMaterialized {
            return adoptedMaterialized
        }
        return last.materialize(residual)
    }

    private final class AdjacentLane {
        let scope: CBv2MTPCopyPrefixScope.Adjacent
        let depth: Int
        /// Layers that run beside the current window. One less than `depth`
        /// where the last layer waits for that window's result (`pairTail`).
        let stop: Int
        let position: Int
        let ids: MLXArray
        let second: CBv2RecurrentStateEvaluation
        let indices: [Int]
        var residual: Qwen4ExpDecoderLayer.Residual
        var alive = true
        var completed = 0
        var shared = 0

        init(
            scope: CBv2MTPCopyPrefixScope.Adjacent, depth: Int, stop: Int, position: Int,
            ids: MLXArray, second: CBv2RecurrentStateEvaluation,
            indices: [Int], residual: Qwen4ExpDecoderLayer.Residual, completed: Int = 0
        ) {
            self.scope = scope
            self.depth = depth
            self.stop = stop
            self.position = position
            self.ids = ids
            self.second = second
            self.indices = indices
            self.residual = residual
            self.completed = completed
            scope.started = true
        }

        func advance(
            _ layer: Qwen4ExpDecoderLayer, at i: Int, first: CBv2RecurrentStateEvaluation,
            cache: (any CBv2AttendingLayerCache)?, prepared: Qwen4ExpDecoderLayer.PreparedInput?,
            expertsInput: Qwen4ExpPairExperts.Held? = nil,
            mixerHold: Qwen4ExpHCWindow.MixerHold? = nil
        ) {
            // A failed guard abandons only the detached lane. Its predecessor
            // has already been staged and is never executed a second time.
            alive = false
            guard i == completed else { return }
            var view: PagedLayerCache?
            if layer.isLinear {
                guard second.seedAdjacent(i, from: first) else { return }
                if layer.ple != nil {
                    let pleIndex = Qwen4ExpNGramGeometry.recurrentLayerIndex(i)
                    guard second.seedAdjacent(pleIndex, from: first) else { return }
                }
            } else {
                // Capture only after this owner's actual direct K/V write.
                guard let owner = cache as? PagedLayerCache, !owner.qwen4HasWriteFault,
                    owner.offset == position,
                    let made = owner.speculativeWindowView(width: 4)
                else { return }
                scope.views.append(made)
                view = made
            }
            residual = layer.cbv2ForwardDeferred(
                residual, inputIds: ids, modelLayerIndex: i, attentionCache: view,
                recurrentState: [second], positionIds: nil, captureRecurrentWindow: true,
                preparedInput: prepared, expertsInput: expertsInput, mixerHold: mixerHold)
            if let view {
                guard let w = view.aheadWindow, w.isComplete, !w.failed, w.indexWindow != nil,
                    !view.qwen4HasWriteFault
                else { return }
            }
            if prepared != nil { shared += 1 }
            completed += 1
            alive = true
        }

        /// Both windows' attention: one launch for the input projections, the
        /// current window's write and read, then this window's on a view opened
        /// after that write, and one launch for the output projections. nil,
        /// with nothing written, where the projections cannot be shared.
        func attend(
            _ layer: Qwen4ExpDecoderLayer, current: Qwen4ExpDecoderLayer.Residual,
            cache: any CBv2AttendingLayerCache
        ) -> (
            prepared: (Qwen4ExpDecoderLayer.PreparedInput, Qwen4ExpDecoderLayer.PreparedInput),
            branches: (MLXArray, MLXArray?)
        )? {
            guard let attention = layer.selfAttn, let owner = cache as? PagedLayerCache,
                let input = layer.pairedAttentionInput(current, residual)
            else { return nil }
            let prepared = (input.left, input.right)
            if input.projected.0.count >= 4, input.projected.1.count >= 4,
                let pair8 = attention.pairedAttend8(
                    joined: input.joined, left: input.left.mixer.1, right: input.right.mixer.1,
                    leftRawIndex: input.projected.0[3], rightRawIndex: input.projected.1[3],
                    cache: owner, expectedSecondOffset: position)
            {
                scope.views.append(pair8.viewB)
                if let w = pair8.viewB.aheadWindow, w.isComplete, !w.failed, w.indexWindow != nil,
                    !pair8.viewB.qwen4HasWriteFault
                {
                    let pair = attention.pairedOutput(
                        pair8.first, pair8.second, joined: pair8.joined, sums: pair8.sums)
                    return (prepared, (pair.0, pair.1))
                }
                return (prepared, (attention.verifyOutput(pair8.first), nil))
            }
            let pairedQK =
                Qwen4ExpQSAQKKernel.pairActive
                ? attention.pairedQK(
                    joined: input.joined, cache: owner, expectedSecondOffset: position)
                : nil
            let first: MLXArray = attention.cbv2Forward(
                input.left.mixer.1, cache: owner, projected: input.projected.0,
                preparedQK: pairedQK?.first, beforeOutput: true)
            // Only the current window's real write opens the next one's view.
            guard !owner.qwen4HasWriteFault, owner.offset == position,
                let view = owner.speculativeWindowView(width: 4)
            else { return (prepared, (attention.verifyOutput(first), nil)) }
            scope.views.append(view)
            let second: MLXArray = attention.cbv2Forward(
                input.right.mixer.1, cache: view, projected: input.projected.1,
                preparedQK: pairedQK?.second, beforeOutput: true)
            guard let w = view.aheadWindow, w.isComplete, !w.failed, w.indexWindow != nil,
                !view.qwen4HasWriteFault
            else { return (prepared, (attention.verifyOutput(first), nil)) }
            let pair = attention.pairedOutput(first, second)
            return (prepared, (pair.0, pair.1))
        }

        /// The rest of a layer whose branch was built with the current window's.
        func advance(
            _ layer: Qwen4ExpDecoderLayer, at i: Int,
            prepared: Qwen4ExpDecoderLayer.PreparedInput?, branch: MLXArray?,
            expertsInput: Qwen4ExpPairExperts.Held? = nil,
            mixerHold: Qwen4ExpHCWindow.MixerHold? = nil
        ) {
            alive = false
            guard i == completed, let prepared, let branch else { return }
            residual = layer.cbv2ForwardDeferred(
                residual, inputIds: ids, modelLayerIndex: i, attentionCache: nil,
                recurrentState: [second], positionIds: nil, captureRecurrentWindow: true,
                preparedInput: prepared, attentionBranch: branch, expertsInput: expertsInput,
                mixerHold: mixerHold)
            shared += 1
            completed += 1
            alive = true
        }

        func finish(owner: Qwen4ExpTextModelInner, first: CBv2RecurrentStateEvaluation) {
            // This joins the last primary write with the speculative chain,
            // even on abandonment. The views remain owned through submission.
            let chain = PagedLayerCache.finishAheadWindows(scope.views)
            let roots: [MLXArray] =
                switch residual {
                case .hidden(let hidden): [hidden]
                case .pending(let branch, let hyper, let inject): [branch, hyper, inject]
                }
            if Qwen4ExpCopyPrefix.logEnabled || Qwen4ExpCopyPrefix.checkEnabled {
                let msg =
                    "[qwen4-pair] completed=\(completed) shared=\(shared) depth=\(depth) stop=\(stop)\n"
                FileHandle.standardError.write(Data(msg.utf8))
            }
            if stop < depth {
                finishLater(owner: owner, first: first, chain: chain, roots: roots)
                return
            }
            guard alive, completed == depth, shared > 0, let prediction = scope.prediction,
                scope.views.count == owner.layers.prefix(depth).filter({ !$0.isLinear }).count,
                let staged = second.detachedStagedEvaluationRoots(for: indices)
            else {
                scope.extraRoots = roots
                return
            }
            let prefix = Qwen4ExpSpeculativeVerifyPrefix(
                owner: owner, requestID: prediction.id, expectedTokens: prediction.tokens,
                expectedPosition: position, layerIndices: Array(0 ..< depth),
                stateIndices: indices, residual: residual, detachedEvaluation: second,
                sortMinimumAssignments: SwitchGLUSortScope.minimumAssignments,
                hcWindowActive: Qwen4ExpHCWindow.current != nil,
                verifyTile8Active: Qwen4ExpVerifyTile8.window != nil,
                stream: MLX.Stream.defaultStream, evaluationRoots: roots + staged,
                attentionViews: scope.views, attentionChain: chain)
            prefix.isAdjacent = true
            scope.prefix = prefix
            Qwen4ExpCopyPrefix.recordBuilt(layers: depth, attentionLayers: scope.views.count)
        }

        /// Everything but the last layer goes out with the round. The last one,
        /// a DeltaNet layer, is seeded now from the current window's own stage
        /// and built after the round was submitted, ordered behind its result:
        /// beside the current window it costs about half a layer, behind it it
        /// uses time in which the GPU waits for the host.
        private func finishLater(
            owner: Qwen4ExpTextModelInner, first: CBv2RecurrentStateEvaluation,
            chain: PagedLayerCache.AheadChain?, roots: [MLXArray]
        ) {
            let last = stop
            guard alive, completed == last, last == self.depth - 1, shared > 0,
                let prediction = scope.prediction,
                scope.views.count == owner.layers.prefix(self.depth).filter({ !$0.isLinear }).count,
                case .pending(let branch, let hyper, let injection) = residual,
                let early = self.second.detachedStagedEvaluationRoots(
                    for: owner.copyPrefixStateIndices(Array(0 ..< last))),
                self.second.seedAdjacent(last, from: first)
            else {
                scope.extraRoots = roots
                return
            }
            scope.extraRoots = roots + early
            // No reference to the lane: the scope holds this closure.
            let depth = self.depth
            let position = self.position
            let ids = self.ids
            let second = self.second
            let indices = self.indices
            let views = scope.views
            // The layer is built outside the pass. Give it the pass's scopes.
            let mixer = Qwen4ExpHCWindow.current
            let tile = Qwen4ExpVerifyTile8.window
            let sort = SwitchGLUSortScope.minimumAssignments
            let stream = MLX.Stream.defaultStream
            scope.tail = { root in
                guard CBv2DeferredHostFill.current == nil, stream == MLX.Stream.defaultStream,
                    let held = Qwen4ExpCopyPrefix.bits(branch, behind: root)
                else { return nil }
                let output = Qwen4ExpHCWindow.$current.withValue(mixer) {
                    Qwen4ExpVerifyTile8.$window.withValue(tile) {
                        SwitchGLUSortScope.$minimumAssignments.withValue(sort) {
                            owner.layers[last].cbv2ForwardDeferred(
                                .pending(branch: held, hyper: hyper, injection: injection),
                                inputIds: ids, modelLayerIndex: last, attentionCache: nil,
                                recurrentState: [second], positionIds: nil,
                                captureRecurrentWindow: true)
                        }
                    }
                }
                guard case .pending(let b, let h, let i) = output,
                    let staged = second.detachedStagedEvaluationRoots(for: indices),
                    let late = second.detachedStagedEvaluationRoots(
                        for: owner.copyPrefixStateIndices([last]))
                else { return nil }
                let prefix = Qwen4ExpSpeculativeVerifyPrefix(
                    owner: owner, requestID: prediction.id, expectedTokens: prediction.tokens,
                    expectedPosition: position, layerIndices: Array(0 ..< depth),
                    stateIndices: indices, residual: output, detachedEvaluation: second,
                    sortMinimumAssignments: sort, hcWindowActive: mixer != nil,
                    verifyTile8Active: tile != nil, stream: stream,
                    evaluationRoots: [b, h, i] + staged,
                    attentionViews: views, attentionChain: chain)
                prefix.isAdjacent = true
                Qwen4ExpCopyPrefix.recordBuilt(layers: depth, attentionLayers: views.count)
                return (prefix, [b, h, i] + late)
            }
        }
    }

    /// How many layers the paired window runs beside the current one: all of
    /// them (`Qwen4ExpCopyPrefix.pairLast`) where the last layer is an attention
    /// layer without PLE whose ahead window of four positions opens at
    /// `position`, so that the round that adopts the window runs only its final
    /// norm and head; else `Qwen4ExpCopyPrefix.adjacentLayers`. The last layer
    /// holds no recurrent state, so the state indices (and a pair lead's
    /// `laneIndices`) are those of the shorter depth. After
    /// patternrecognition9-del (e78dde45).
    private func pairDepth(position: Int, caches: [any CBv2AttendingLayerCache]) -> Int {
        let depth = Qwen4ExpCopyPrefix.adjacentLayers
        let attention = layers.filter({ !$0.isLinear }).count
        guard Qwen4ExpCopyPrefix.pairLast, depth > 0, depth == layers.count - 1,
            let last = layers.last, !last.isLinear, !last.hasPLE, last.ple == nil,
            attention > 0, attention <= caches.count,
            let cache = caches[attention - 1] as? PagedLayerCache,
            cache.kind.modelLayerIndex == nil || cache.kind.modelLayerIndex == layers.count - 1,
            !cache.qwen4HasWriteFault, cache.offset == position - 4,
            last.selfAttn?.supportsAheadWindow(offset: position, length: 4) == true,
            copyPrefixStateIndices(Array(0 ..< depth))
                == copyPrefixStateIndices(Array(0 ..< layers.count))
        else { return depth }
        return layers.count
    }

    private func makeAdjacentLane(
        _ scope: CBv2MTPCopyPrefixScope.Adjacent, tokens: [Int], position: Int,
        first: CBv2RecurrentStateEvaluation, caches: [any CBv2AttendingLayerCache]
    ) -> AdjacentLane? {
        let depth = pairDepth(position: position, caches: caches)
        guard depth > 0, depth <= layers.count, !scope.started,
            Qwen4ExpCopyPrefix.enabledByEnvironment, configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu, CBv2DeferredHostFill.current == nil,
            Qwen4ExpVerifyTile8.window?.pairedInput != nil,
            Qwen4ExpGDNDeferred.active(positions: 4), Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed, !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            tokens.count == 4,
            tokens.allSatisfy({ (0 ..< configuration.vocabularySize).contains($0) }),
            layers.prefix(depth).filter({ $0.hasPLE }).count <= 1
        else { return nil }
        var attention = 0
        for i in 0 ..< depth {
            let layer = layers[i]
            if layer.isLinear {
                guard layer.linearAttn != nil, layer.hasPLE == (layer.ple != nil) else {
                    return nil
                }
            } else {
                guard !layer.hasPLE, layer.ple == nil, attention < caches.count,
                    let cache = caches[attention] as? PagedLayerCache, !cache.qwen4HasWriteFault,
                    cache.offset == position - 4,
                    layer.selfAttn?.supportsAheadWindow(offset: position, length: 4) == true
                else { return nil }
                attention += 1
            }
        }
        let indices = copyPrefixStateIndices(Array(0 ..< depth))
        var ids = tokens.compactMap { Int32(exactly: $0) }
        guard ids.count == 4, let second = first.makeAdjacentEvaluation(indices) else { return nil }
        if Qwen4ExpCopyPrefix.checkFault == "token" { ids[3] ^= 1 }
        let input = MLXArray(ids).reshaped([1, 4])
        let last = layers[depth - 1]
        let later = Qwen4ExpCopyPrefix.pairTail && last.isLinear && !last.hasPLE && last.ple == nil
        return AdjacentLane(
            scope: scope, depth: depth, stop: later ? depth - 1 : depth,
            position: position, ids: input, second: second,
            indices: indices, residual: .hidden(embedAndTile(input)))
    }

    /// The paired window of a pass that adopted a pair lead: it continues behind
    /// the lead's layers instead of starting at layer 0 (after ArthurOstapenko,
    /// 948da374). The conditions are those of `makeAdjacentLane`.
    private func resumeAdjacentLane(
        _ scope: CBv2MTPCopyPrefixScope.Adjacent, lead: Qwen4ExpPairLeadLane,
        caches: [any CBv2AttendingLayerCache]
    ) -> AdjacentLane? {
        let depth = pairDepth(position: lead.position, caches: caches)
        guard depth > lead.completed + 1, depth <= layers.count, !scope.started,
            Qwen4ExpCopyPrefix.enabledByEnvironment, configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu, CBv2DeferredHostFill.current == nil,
            Qwen4ExpVerifyTile8.window?.pairedInput != nil,
            Qwen4ExpGDNDeferred.active(positions: 4), Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed, !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            lead.tokens.count == 4, layers.prefix(depth).filter({ $0.hasPLE }).count <= 1,
            lead.laneIndices == copyPrefixStateIndices(Array(0 ..< depth)),
            lead.views.count == layers[0 ..< lead.completed].filter({ !$0.isLinear }).count
        else { return nil }
        var attention = 0
        for i in 0 ..< depth {
            let layer = layers[i]
            if layer.isLinear {
                guard layer.linearAttn != nil, layer.hasPLE == (layer.ple != nil) else {
                    return nil
                }
            } else if i < lead.completed {
                // The lead wrote this layer's K/V behind the window this pass
                // adopted: the owner's frontier is now the view's.
                let view = lead.views[attention]
                guard !layer.hasPLE, layer.ple == nil, attention < caches.count,
                    let cache = caches[attention] as? PagedLayerCache, !cache.qwen4HasWriteFault,
                    let window = view.aheadWindow, window.owner === cache,
                    window.frontier == lead.position, window.width == 4,
                    window.isComplete, !window.failed, window.indexWindow != nil,
                    cache.offset == lead.position
                else { return nil }
                attention += 1
            } else {
                guard !layer.hasPLE, layer.ple == nil, attention < caches.count,
                    let cache = caches[attention] as? PagedLayerCache, !cache.qwen4HasWriteFault,
                    cache.offset == lead.position - 4,
                    layer.selfAttn?.supportsAheadWindow(offset: lead.position, length: 4) == true
                else { return nil }
                attention += 1
            }
        }
        // The lane's views, in layer order: the lead's first.
        scope.views.append(contentsOf: lead.views)
        let last = layers[depth - 1]
        let later = Qwen4ExpCopyPrefix.pairTail && last.isLinear && !last.hasPLE && last.ple == nil
        return AdjacentLane(
            scope: scope, depth: depth, stop: later ? depth - 1 : depth,
            position: lead.position, ids: lead.ids, second: lead.evaluation,
            indices: lead.laneIndices, residual: lead.residual, completed: lead.completed)
    }

    /// The first `Qwen4ExpCopyPrefix.pairLeadLayers` layers of the two copied
    /// windows after `source` (the paired window of the pass in flight). Pair
    /// lead by ArthurOstapenko (948da374, 2e3b1fe9). The first window's part is
    /// an ordinary short prefix; the second's rides along and resumes as the
    /// paired window of that later pass. Both windows share the launches a
    /// paired pass shares (`pairedRecurrent`, `pairedBranches`, one weight
    /// read), and each layer is its own submission, so that the next round's
    /// work is not queued behind all of them. Past layer 2 the lead holds
    /// attention layers: each window writes its K/V into a view behind the
    /// window before it (`speculativeWindowViewAfter`), the first window behind
    /// the paired window's view of that layer, the second behind the first's;
    /// those views are adopted in order like the paired window's own.
    func buildPairLead(
        requestID: CBv2RequestID, first: [Int], firstIds: MLXArray, second: [Int],
        secondIds: MLXArray, source: Qwen4ExpSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?, total: Int = Qwen4ExpCopyPrefix.pairLeadLayers,
        hold: MLXArray? = nil
    ) -> Qwen4ExpSpeculativeVerifyPrefix? {
        let depth = Qwen4ExpCopyPrefix.adjacentLayers
        let firstPosition = source.expectedPosition + 4
        guard total >= 1, total <= Qwen4ExpCopyPrefix.maximumPairLead,
            depth > total + 1, depth < layers.count, source.owner === self,
            Qwen4ExpCopyPrefix.enabledByEnvironment, configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu, CBv2DeferredHostFill.current == nil,
            Qwen4ExpGDNDeferred.active(positions: 4), Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed, !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            first.count == 4, second.count == 4, firstIds.shape == [1, 4],
            secondIds.shape == [1, 4],
            source.expectedTokens.count == 4
        else { return nil }
        // Each attention layer goes behind the paired window's view of it.
        var parents: [Int: PagedLayerCache] = [:]
        var attention = 0
        for i in 0 ..< total {
            let layer = layers[i]
            if layer.isLinear {
                guard layer.linearAttn != nil, layer.hasPLE == (layer.ple != nil) else {
                    return nil
                }
            } else {
                guard !layer.hasPLE, layer.ple == nil, let attn = layer.selfAttn,
                    attn.supportsAheadWindow(offset: firstPosition, length: 4),
                    attn.supportsAheadWindow(offset: firstPosition + 4, length: 4),
                    attention < source.attentionViews.count,
                    let window = source.attentionViews[attention].aheadWindow,
                    window.frontier == source.expectedPosition, window.width == 4,
                    window.isComplete, !window.failed
                else { return nil }
                parents[i] = source.attentionViews[attention]
                attention += 1
            }
        }
        // The last `pairLeadLate` layers wait for the next round (`finishPairLead`);
        // recurrent ones only, else none waits.
        let late = Qwen4ExpCopyPrefix.pairLeadLate
        let count =
            late > 0 && late < total && layers[(total - late) ..< total].allSatisfy({ $0.isLinear })
            ? total - late : total
        let leadIndices = copyPrefixStateIndices(Array(0 ..< count))
        let laneIndices = copyPrefixStateIndices(Array(0 ..< depth))
        // The first window takes the paired window's states of every lead layer
        // here, late ones included: they are the objects adoption compares.
        let totalIndices = copyPrefixStateIndices(Array(0 ..< total))
        guard count >= 1, !leadIndices.isEmpty,
            Set(totalIndices).isSubset(of: Set(source.stateIndices)),
            let firstState = CBv2RecurrentStateEvaluation.detachedChain(totalIndices),
            let secondState = CBv2RecurrentStateEvaluation.detachedChain(laneIndices),
            totalIndices.allSatisfy({
                firstState.seedFromDetached($0, from: source.detachedEvaluation)
            })
        else { return nil }
        var a = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(firstIds))
        var b = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(secondIds))
        var views: (first: [PagedLayerCache], second: [PagedLayerCache]) = ([], [])
        // With `pairLeadBesideLayers` = E the ids did not wait for the round:
        // layers E..<count do (the gap after the long round), the first E not.
        let besideLayers = Qwen4ExpCopyPrefix.pairLeadBesideLayers
        let holdAt: (layer: Int, root: MLXArray)? =
            hold.flatMap { besideLayers < count ? (besideLayers, $0) : nil }
        let ran = runPairLead(
            0 ..< count, a: &a, b: &b, firstIds: firstIds, secondIds: secondIds,
            firstState: firstState, secondState: secondState,
            sortMinimumAssignments: sortMinimumAssignments, parents: parents, views: &views,
            holdAt: holdAt)
        // Every later write of the page group waits for the lead's writes, used
        // or not: a dropped lead's late write must never land on a slot or page
        // that a later window was given. Never restored on adoption: the second
        // window's writes may still be in flight then.
        var written: [PagedLayerCache] = []
        for (index, view) in views.first.enumerated() {
            written.append(view)
            if index < views.second.count { written.append(views.second[index]) }
        }
        _ = PagedLayerCache.finishAheadWindows(written)
        let attentionLayers = layers[0 ..< count].filter { !$0.isLinear }.count
        guard ran, views.first.count == attentionLayers, views.second.count == attentionLayers,
            let firstRoots = firstState.detachedStagedEvaluationRoots(for: leadIndices),
            let secondRoots = secondState.detachedStagedEvaluationRoots(for: leadIndices)
        else { return nil }
        let prefix = Qwen4ExpSpeculativeVerifyPrefix(
            owner: self, requestID: requestID, expectedTokens: first,
            expectedPosition: firstPosition, layerIndices: Array(0 ..< count),
            stateIndices: leadIndices, residual: a, detachedEvaluation: firstState,
            sortMinimumAssignments: sortMinimumAssignments,
            hcWindowActive: Qwen4ExpHCWindow.current != nil,
            verifyTile8Active: Qwen4ExpVerifyTile8.window != nil,
            stream: MLX.Stream.defaultStream,
            evaluationRoots: Self.leadParts(a) + Self.leadParts(b) + firstRoots + secondRoots,
            attentionViews: views.first)
        prefix.opensPair = true
        prefix.lead = Qwen4ExpPairLeadLane(
            tokens: second, position: firstPosition + 4, ids: secondIds, residual: b,
            evaluation: secondState, leadIndices: leadIndices, laneIndices: laneIndices,
            completed: count, late: total > count ? (firstIds: firstIds, total: total) : nil,
            views: views.second)
        CBv2MTPCopyPrefixScope.$fillLayers.withValue(count) {
            Qwen4ExpCopyPrefix.recordBuilt(layers: count, attentionLayers: attentionLayers)
        }
        Qwen4ExpCopyPrefix.countPairLead(requestID, depth: total, adopted: false)
        if Qwen4ExpCopyPrefix.logEnabled {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-pair-lead] layers 0..<\(count) of \(total) attention=\(attentionLayers) "
                        + "beside=\(min(Qwen4ExpCopyPrefix.pairLeadBesideLayers, count))\n").utf8))
        }
        return prefix
    }

    /// The late layers of a pair lead (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE`),
    /// built in the short round that adopted the window before the lead and
    /// ordered behind that round's result `root`. The same states, launches and
    /// values as in one piece; only the start differs. Late layers are
    /// recurrent (`buildPairLead`). Nil: the lead is unusable (its states may be
    /// half taken) and has to be dropped.
    func finishPairLead(_ early: Qwen4ExpSpeculativeVerifyPrefix, behind root: MLXArray)
        -> Qwen4ExpSpeculativeVerifyPrefix?
    {
        guard let lane = early.lead, let late = lane.late, early.owner === self,
            early.layerCount == lane.completed, lane.completed >= 1, late.total > lane.completed,
            late.total < Qwen4ExpCopyPrefix.adjacentLayers - 1,
            layers[lane.completed ..< late.total].allSatisfy({ $0.isLinear }),
            CBv2DeferredHostFill.current == nil, MLX.Stream.defaultStream == early.stream,
            (Qwen4ExpHCWindow.current != nil) == early.hcWindowActive,
            (Qwen4ExpVerifyTile8.window != nil) == early.verifyTile8Active,
            case .pending(let branchA, let hyperA, let injectionA) = early.residual,
            case .pending(let branchB, let hyperB, let injectionB) = lane.residual,
            let heldA = Qwen4ExpCopyPrefix.bits(branchA, behind: root),
            let heldB = Qwen4ExpCopyPrefix.bits(branchB, behind: root)
        else { return nil }
        let range = lane.completed ..< late.total
        var a = Qwen4ExpDecoderLayer.Residual.pending(
            branch: heldA, hyper: hyperA, injection: injectionA)
        var b = Qwen4ExpDecoderLayer.Residual.pending(
            branch: heldB, hyper: hyperB, injection: injectionB)
        // A layer embedding reads the ids directly: those wait as well.
        let readsIds = layers[range].contains { $0.hasPLE }
        let firstIds =
            readsIds ? Qwen4ExpCopyPrefix.ids(late.firstIds, behind: root) : late.firstIds
        let secondIds = readsIds ? Qwen4ExpCopyPrefix.ids(lane.ids, behind: root) : lane.ids
        let lateIndices = copyPrefixStateIndices(Array(range))
        var views: (first: [PagedLayerCache], second: [PagedLayerCache]) = ([], [])
        guard
            runPairLead(
                range, a: &a, b: &b, firstIds: firstIds, secondIds: secondIds,
                firstState: early.detachedEvaluation, secondState: lane.evaluation,
                sortMinimumAssignments: early.sortMinimumAssignments, parents: [:],
                views: &views),
            views.first.isEmpty, views.second.isEmpty,
            let firstRoots = early.detachedEvaluation.detachedStagedEvaluationRoots(
                for: lateIndices),
            let secondRoots = lane.evaluation.detachedStagedEvaluationRoots(for: lateIndices)
        else { return nil }
        let indices = copyPrefixStateIndices(Array(0 ..< late.total))
        let prefix = Qwen4ExpSpeculativeVerifyPrefix(
            owner: self, requestID: early.requestID, expectedTokens: early.expectedTokens,
            expectedPosition: early.expectedPosition, layerIndices: Array(0 ..< late.total),
            stateIndices: indices, residual: a, detachedEvaluation: early.detachedEvaluation,
            sortMinimumAssignments: early.sortMinimumAssignments,
            hcWindowActive: early.hcWindowActive, verifyTile8Active: early.verifyTile8Active,
            stream: early.stream,
            evaluationRoots: Self.leadParts(a) + Self.leadParts(b) + firstRoots + secondRoots,
            attentionViews: early.attentionViews)
        prefix.opensPair = true
        prefix.lead = Qwen4ExpPairLeadLane(
            tokens: lane.tokens, position: lane.position, ids: lane.ids, residual: b,
            evaluation: lane.evaluation, leadIndices: indices, laneIndices: lane.laneIndices,
            completed: late.total, views: lane.views)
        if Qwen4ExpCopyPrefix.logEnabled {
            FileHandle.standardError.write(
                Data(
                    "[qwen4-pair-lead] late layers \(range.lowerBound)..<\(range.upperBound)\n".utf8
                ))
        }
        return prefix
    }

    private static func leadParts(_ residual: Qwen4ExpDecoderLayer.Residual) -> [MLXArray] {
        switch residual {
        case .hidden(let hidden): [hidden]
        case .pending(let branch, let hyper, let injection): [branch, hyper, injection]
        }
    }

    /// Whether a window computed ahead on `view` was built on the one path a
    /// view supports.
    private static func leadWindowBuilt(_ view: PagedLayerCache) -> Bool {
        guard let window = view.aheadWindow else { return false }
        return window.isComplete && !window.failed && window.indexWindow != nil
            && !view.qwen4HasWriteFault
    }

    /// Layers `range` of both windows of a pair lead, each but the last submitted
    /// on its own. An attention layer `i` runs the first window on a view behind
    /// `parents[i]` and the second on a view behind the first's; the views made
    /// are appended to `views`, built or not (the caller joins their writes).
    /// False: given up, with states possibly staged in part.
    private func runPairLead(
        _ range: Range<Int>, a: inout Qwen4ExpDecoderLayer.Residual,
        b: inout Qwen4ExpDecoderLayer.Residual, firstIds: MLXArray, secondIds: MLXArray,
        firstState: CBv2RecurrentStateEvaluation, secondState: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?, parents: [Int: PagedLayerCache],
        views: inout (first: [PagedLayerCache], second: [PagedLayerCache]),
        holdAt: (layer: Int, root: MLXArray)? = nil
    ) -> Bool {
        var submits = true
        var firstIds = firstIds
        var secondIds = secondIds
        return SwitchGLUSortScope.$minimumAssignments.withValue(sortMinimumAssignments) {
            () -> Bool in
            for i in range {
                let layer = layers[i]
                if let holdAt, i == holdAt.layer {
                    // From here on the lead waits for `root`, as the late layers
                    // do (`finishPairLead`): the same bits, a later start.
                    guard i > range.lowerBound,
                        case .pending(let branchA, let hyperA, let injectionA) = a,
                        case .pending(let branchB, let hyperB, let injectionB) = b,
                        let heldA = Qwen4ExpCopyPrefix.bits(branchA, behind: holdAt.root),
                        let heldB = Qwen4ExpCopyPrefix.bits(branchB, behind: holdAt.root)
                    else { return false }
                    a = .pending(branch: heldA, hyper: hyperA, injection: injectionA)
                    b = .pending(branch: heldB, hyper: hyperB, injection: injectionB)
                    if layers[i ..< range.upperBound].contains(where: { $0.hasPLE }) {
                        firstIds = Qwen4ExpCopyPrefix.ids(firstIds, behind: holdAt.root)
                        secondIds = Qwen4ExpCopyPrefix.ids(secondIds, behind: holdAt.root)
                    }
                }
                let states = copyPrefixStateIndices([i])
                // The PLE layer (1) with `pairLeadShare`: both windows'
                // `hiddenStates + ple(...)` first, by the call of
                // `cbv2ForwardDeferred`'s plain branch, the second window's PLE
                // state seeded in between from the one the first call staged.
                var pleHidden: (MLXArray, MLXArray)?
                if Qwen4ExpCopyPrefix.pairLeadShare, layer.isLinear, layer.hasPLE,
                    let ple = layer.ple, Qwen4ExpVerifyTile8.window?.pairedInput != nil
                {
                    let hiddenA = ple.cbv2Forward(
                        Qwen4ExpActivation.keep(layer.materialize(a)), inputIds: firstIds,
                        recurrentState: [firstState], captureRecurrentWindow: true,
                        tieState: layer.tiesPrefillStates, addResidual: true, decode: false)
                    guard
                        secondState.seedFromDetached(
                            Qwen4ExpNGramGeometry.recurrentLayerIndex(i), from: firstState)
                    else { return false }
                    let hiddenB = ple.cbv2Forward(
                        Qwen4ExpActivation.keep(layer.materialize(b)), inputIds: secondIds,
                        recurrentState: [secondState], captureRecurrentWindow: true,
                        tieState: layer.tiesPrefillStates, addResidual: true, decode: false)
                    pleHidden = (hiddenA, hiddenB)
                }
                let seededPLE =
                    pleHidden != nil ? Qwen4ExpNGramGeometry.recurrentLayerIndex(i) : nil
                func seed() -> Bool {
                    states.allSatisfy {
                        $0 == seededPLE || secondState.seedFromDetached($0, from: firstState)
                    }
                }
                var prepared:
                    (Qwen4ExpDecoderLayer.PreparedInput, Qwen4ExpDecoderLayer.PreparedInput)?
                var branches: (MLXArray, MLXArray?)?
                // Attention: the views of both windows; nil for a DeltaNet layer.
                var viewA: PagedLayerCache?
                var viewB: PagedLayerCache?
                if layer.isLinear {
                    // As a paired pass runs a layer: shared input projection, step
                    // and output projection where they apply; layers 0 and 1 too
                    // with `pairLeadShare` (mixers per window, `pairedHiddenInput`).
                    prepared = layer.pairedInput(a, b)
                    let viaHidden = prepared == nil && Qwen4ExpCopyPrefix.pairLeadShare
                    if viaHidden { prepared = layer.pairedHiddenInput(a, b, pleHidden: pleHidden) }
                    if let prepared, Qwen4ExpVerifyTile8.window?.pairedOutput != nil {
                        branches = layer.pairedRecurrent(
                            prepared, modelLayerIndex: i, first: firstState, second: secondState,
                            seed: seed)
                        if let branches, branches.1 == nil { return false }
                        if viaHidden, branches != nil {
                            Qwen4ExpCopyPrefix.notePairLeadShare(layer: i)
                        }
                    }
                } else {
                    guard let parent = parents[i], let attention = layer.selfAttn,
                        let first = parent.speculativeWindowViewAfter(width: 4)
                    else { return false }
                    views.first.append(first)
                    viewA = first
                    if let input = layer.pairedAttentionInput(a, b) {
                        if input.projected.0.count >= 4, input.projected.1.count >= 4,
                            let pair8 = attention.pairedAttend8(
                                joined: input.joined, left: input.left.mixer.1,
                                right: input.right.mixer.1,
                                leftRawIndex: input.projected.0[3],
                                rightRawIndex: input.projected.1[3],
                                cache: first, expectedSecondOffset: first.offset + 4)
                        {
                            views.second.append(pair8.viewB)
                            viewB = pair8.viewB
                            guard Self.leadWindowBuilt(first), Self.leadWindowBuilt(pair8.viewB)
                            else { return false }
                            let pair = attention.pairedOutput(
                                pair8.first, pair8.second, joined: pair8.joined, sums: pair8.sums)
                            prepared = (input.left, input.right)
                            branches = (pair.0, pair.1)
                        } else {
                            // As `AdjacentLane.attend`: one launch for both input
                            // projections, one 8-row Q/K norm+RoPE launch when
                            // active, each window's write and read, one launch for
                            // both output projections.
                            let pairedQK =
                                (Qwen4ExpQSAQKKernel.pairActive
                                    && Qwen4ExpQSAQKKernel.pairLeadEnabled)
                                ? attention.pairedQK(
                                    joined: input.joined, cache: first,
                                    expectedSecondOffset: first.offset + 4)
                                : nil
                            let outA: MLXArray = attention.cbv2Forward(
                                input.left.mixer.1, cache: first, projected: input.projected.0,
                                preparedQK: pairedQK?.first, beforeOutput: true)
                            guard Self.leadWindowBuilt(first),
                                let next = first.speculativeWindowViewAfter(width: 4)
                            else { return false }
                            views.second.append(next)
                            viewB = next
                            let outB: MLXArray = attention.cbv2Forward(
                                input.right.mixer.1, cache: next, projected: input.projected.1,
                                preparedQK: pairedQK?.second, beforeOutput: true)
                            guard Self.leadWindowBuilt(next) else { return false }
                            let pair = attention.pairedOutput(outA, outB)
                            prepared = (input.left, input.right)
                            branches = (pair.0, pair.1)
                        }
                    }
                }
                let shared = branches != nil
                let held =
                    Qwen4ExpPairExperts.isServed
                    ? (first: Qwen4ExpPairExperts.Held(), second: Qwen4ExpPairExperts.Held()) : nil
                let touch: Qwen4ExpWeightWarm.PairTouch? =
                    Qwen4ExpWeightWarm.PairTouch.enabled ? .init() : nil
                let seeded = Qwen4ExpWeightWarm.$pairTouch.withValue(touch) { () -> Bool in
                    a = layer.cbv2ForwardDeferred(
                        a, inputIds: firstIds, modelLayerIndex: i,
                        attentionCache: shared ? nil : viewA,
                        recurrentState: [firstState], positionIds: nil,
                        captureRecurrentWindow: true,
                        preparedInput: prepared?.0, attentionBranch: branches?.0,
                        expertsInput: held?.first, pleHidden: pleHidden?.0)
                    guard branches != nil || seed() else { return false }
                    if let first = viewA, !shared {
                        // The second window's view opens after the first's write.
                        guard Self.leadWindowBuilt(first),
                            let next = first.speculativeWindowViewAfter(width: 4)
                        else { return false }
                        views.second.append(next)
                        viewB = next
                    }
                    b = layer.cbv2ForwardDeferred(
                        b, inputIds: secondIds, modelLayerIndex: i,
                        attentionCache: shared ? nil : viewB,
                        recurrentState: [secondState], positionIds: nil,
                        captureRecurrentWindow: true,
                        preparedInput: prepared?.1, attentionBranch: branches?.1,
                        expertsInput: held?.second, pleHidden: pleHidden?.1)
                    if let second = viewB, !shared, !Self.leadWindowBuilt(second) { return false }
                    return true
                }
                guard seeded else { return false }
                if let held {
                    guard let rowsA = held.first.rows, let rowsB = held.second.rows else {
                        return false
                    }
                    let out = layer.pairedBranches(rowsA, rowsB)
                    guard let branchB = out.1 else { return false }
                    a = a.replacingBranch(out.0)
                    b = b.replacingBranch(branchB)
                }
                if submits, i + 1 < range.upperBound, case .pending(let branchA, _, _) = a,
                    case .pending(let branchB, _, _) = b,
                    let statesA = states.isEmpty
                        ? [] : firstState.detachedStagedEvaluationRoots(for: states),
                    let statesB = states.isEmpty
                        ? [] : secondState.detachedStagedEvaluationRoots(for: states)
                {
                    do {
                        try withError { fault in
                            asyncEval(
                                [branchA, branchB] + statesA + statesB
                                    + Qwen4ExpCopyPrefix.leadMarks(i))
                            try fault.check()
                        }
                    } catch { submits = false }
                }
            }
            return true
        }
    }

    // MARK: - Pair lead woven into the paired round (`pairLeadWeave`)

    /// The start of a pair lead whose early layers are built inside the paired
    /// round's forward, between the round's own layers. The same guards, depth,
    /// split, states and launches as `buildPairLead`; only the paired window's
    /// states and views are taken from the lane in flight (`source`, its
    /// `laneIndices`) instead of from its finished prefix. Nil: no woven lead
    /// (the lead, if any, is then built after the round as before).
    func beginWovenLead(
        requestID: CBv2RequestID, first: [Int], second: [Int], position: Int,
        laneIndices: [Int], source: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?
    ) -> Qwen4ExpPairLeadBuild? {
        let total = Qwen4ExpCopyPrefix.pairLeadDepth(for: requestID)
        let depth = Qwen4ExpCopyPrefix.adjacentLayers
        let firstPosition = position + 4
        guard total > Qwen4ExpCopyPrefix.recurrentOnlyLayers,
            total <= Qwen4ExpCopyPrefix.maximumPairLead,
            depth > total + 1, depth < layers.count,
            Qwen4ExpCopyPrefix.enabledByEnvironment, configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu, CBv2DeferredHostFill.current == nil,
            Qwen4ExpGDNDeferred.active(positions: 4), Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed, !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            first.count == 4, second.count == 4,
            (first + second).allSatisfy({ (0 ..< configuration.vocabularySize).contains($0) }),
            laneIndices == copyPrefixStateIndices(Array(0 ..< depth))
        else { return nil }
        for i in 0 ..< total {
            let layer = layers[i]
            if layer.isLinear {
                guard layer.linearAttn != nil, layer.hasPLE == (layer.ple != nil) else {
                    return nil
                }
            } else {
                guard !layer.hasPLE, layer.ple == nil, let attn = layer.selfAttn,
                    attn.supportsAheadWindow(offset: firstPosition, length: 4),
                    attn.supportsAheadWindow(offset: firstPosition + 4, length: 4)
                else { return nil }
            }
        }
        let late = Qwen4ExpCopyPrefix.pairLeadLate
        let count =
            late > 0 && late < total && layers[(total - late) ..< total].allSatisfy({ $0.isLinear })
            ? total - late : total
        let beside = min(Qwen4ExpCopyPrefix.pairLeadBesideLayers, count)
        let leadIndices = copyPrefixStateIndices(Array(0 ..< count))
        let totalIndices = copyPrefixStateIndices(Array(0 ..< total))
        func ids(_ tokens: [Int]) -> MLXArray {
            var values = tokens.map { Int32($0) }
            if Qwen4ExpCopyPrefix.checkFault == "token" { values[values.count - 1] ^= 1 }
            return MLXArray(values).reshaped([1, values.count])
        }
        guard beside >= 1, count >= 1, !leadIndices.isEmpty,
            Set(totalIndices).isSubset(of: Set(laneIndices)),
            let firstState = CBv2RecurrentStateEvaluation.detachedChain(totalIndices),
            let secondState = CBv2RecurrentStateEvaluation.detachedChain(laneIndices)
        else { return nil }
        let firstIds = ids(first)
        let secondIds = ids(second)
        return Qwen4ExpPairLeadBuild(
            requestID: requestID, first: first, second: second, firstIds: firstIds,
            secondIds: secondIds, firstPosition: firstPosition, total: total, count: count,
            beside: beside, leadIndices: leadIndices, laneIndices: laneIndices,
            totalIndices: totalIndices, firstState: firstState, secondState: secondState,
            source: source, sortMinimumAssignments: sortMinimumAssignments,
            a: .hidden(embedAndTile(firstIds)), b: .hidden(embedAndTile(secondIds)))
    }

    /// Layers `build.done ..< end` of a woven lead, each its own submission.
    /// `parent(k)`: the paired window's view of its k-th attention layer. With
    /// `hold`, the layer at `build.beside` and later ones wait for `hold`, as
    /// in `buildPairLead`. False: the lead is given up.
    func advanceWovenLead(
        _ build: Qwen4ExpPairLeadBuild, to end: Int, parent: (Int) -> PagedLayerCache?,
        hold: MLXArray? = nil
    ) -> Bool {
        guard !build.failed else { return false }
        while build.done < min(end, build.count) {
            let i = build.done
            let layer = layers[i]
            let states = copyPrefixStateIndices([i])
            // The first window starts from the paired window's state of this layer.
            for index in states where !build.seeded.contains(index) {
                guard build.firstState.seedFromDetached(index, from: build.source) else {
                    build.failed = true
                    return false
                }
                build.seeded.insert(index)
            }
            if let hold, i == build.beside, i > 0 {
                guard case .pending(let branchA, let hyperA, let injectionA) = build.a,
                    case .pending(let branchB, let hyperB, let injectionB) = build.b,
                    let heldA = Qwen4ExpCopyPrefix.bits(branchA, behind: hold),
                    let heldB = Qwen4ExpCopyPrefix.bits(branchB, behind: hold)
                else {
                    build.failed = true
                    return false
                }
                build.a = .pending(branch: heldA, hyper: hyperA, injection: injectionA)
                build.b = .pending(branch: heldB, hyper: hyperB, injection: injectionB)
                if layers[i ..< build.count].contains(where: { $0.hasPLE }) {
                    build.firstIds = Qwen4ExpCopyPrefix.ids(build.firstIds, behind: hold)
                    build.secondIds = Qwen4ExpCopyPrefix.ids(build.secondIds, behind: hold)
                }
            }
            var parents: [Int: PagedLayerCache] = [:]
            if !layer.isLinear {
                let ordinal = layers[0 ..< i].filter { !$0.isLinear }.count
                guard let view = parent(ordinal), let window = view.aheadWindow,
                    window.frontier == build.firstPosition - 4, window.width == 4,
                    window.isComplete, !window.failed
                else {
                    build.failed = true
                    return false
                }
                parents[i] = view
            }
            var a = build.a
            var b = build.b
            var views = build.views
            let ran = runPairLead(
                i ..< i + 1, a: &a, b: &b, firstIds: build.firstIds, secondIds: build.secondIds,
                firstState: build.firstState, secondState: build.secondState,
                sortMinimumAssignments: build.sortMinimumAssignments, parents: parents,
                views: &views)
            build.a = a
            build.b = b
            build.views = views
            guard ran else {
                build.failed = true
                return false
            }
            build.done += 1
            // Its own command buffer, as every layer of the lead.
            if build.submits, case .pending(let branchA, _, _) = build.a,
                case .pending(let branchB, _, _) = build.b,
                let statesA = states.isEmpty
                    ? [] : build.firstState.detachedStagedEvaluationRoots(for: states),
                let statesB = states.isEmpty
                    ? [] : build.secondState.detachedStagedEvaluationRoots(for: states)
            {
                do {
                    try withError { fault in
                        asyncEval(
                            [branchA, branchB] + statesA + statesB
                                + Qwen4ExpCopyPrefix.leadMarks(i))
                        try fault.check()
                    }
                } catch { build.submits = false }
            }
        }
        return true
    }

    /// Join the woven lead's views not joined yet into the page group's write
    /// chain (as `buildPairLead` does with all of its views).
    func joinWovenLead(_ build: Qwen4ExpPairLeadBuild) {
        var written: [PagedLayerCache] = []
        for index in build.joined ..< build.views.first.count {
            written.append(build.views.first[index])
            if index < build.views.second.count { written.append(build.views.second[index]) }
        }
        if build.views.second.count > build.views.first.count {
            written += build.views.second[build.views.first.count...]
        }
        build.joined = build.views.first.count
        if !written.isEmpty { _ = PagedLayerCache.finishAheadWindows(written) }
    }

    /// After the round: the woven lead's remaining layers (beside ones the
    /// forward did not reach, then those behind `after`), and the lead prefix,
    /// as `buildPairLead` makes it. Nil: dropped (its writes are joined).
    func continueWovenLead(
        _ build: Qwen4ExpPairLeadBuild, source: Qwen4ExpSpeculativeVerifyPrefix, after: MLXArray
    ) -> Qwen4ExpSpeculativeVerifyPrefix? {
        defer { joinWovenLead(build) }
        guard !build.failed, source.owner === self, source.isAdjacent,
            source.detachedEvaluation === build.source,
            source.expectedPosition + 4 == build.firstPosition,
            Set(build.totalIndices).isSubset(of: Set(source.stateIndices))
        else { return nil }
        // Late layers too: they are the objects adoption compares.
        for index in build.totalIndices where !build.seeded.contains(index) {
            guard build.firstState.seedFromDetached(index, from: build.source) else { return nil }
            build.seeded.insert(index)
        }
        let views = source.attentionViews
        let parent: (Int) -> PagedLayerCache? = { $0 < views.count ? views[$0] : nil }
        guard advanceWovenLead(build, to: build.beside, parent: parent),
            advanceWovenLead(build, to: build.count, parent: parent, hold: after)
        else { return nil }
        joinWovenLead(build)
        let count = build.count
        let attentionLayers = layers[0 ..< count].filter { !$0.isLinear }.count
        guard build.done == count, build.views.first.count == attentionLayers,
            build.views.second.count == attentionLayers,
            let firstRoots = build.firstState.detachedStagedEvaluationRoots(for: build.leadIndices),
            let secondRoots = build.secondState.detachedStagedEvaluationRoots(
                for: build.leadIndices)
        else { return nil }
        let prefix = Qwen4ExpSpeculativeVerifyPrefix(
            owner: self, requestID: build.requestID, expectedTokens: build.first,
            expectedPosition: build.firstPosition, layerIndices: Array(0 ..< count),
            stateIndices: build.leadIndices, residual: build.a,
            detachedEvaluation: build.firstState,
            sortMinimumAssignments: build.sortMinimumAssignments,
            hcWindowActive: Qwen4ExpHCWindow.current != nil,
            verifyTile8Active: Qwen4ExpVerifyTile8.window != nil,
            stream: MLX.Stream.defaultStream,
            evaluationRoots: Self.leadParts(build.a) + Self.leadParts(build.b) + firstRoots
                + secondRoots,
            attentionViews: build.views.first)
        prefix.opensPair = true
        prefix.lead = Qwen4ExpPairLeadLane(
            tokens: build.second, position: build.firstPosition + 4, ids: build.secondIds,
            residual: build.b, evaluation: build.secondState, leadIndices: build.leadIndices,
            laneIndices: build.laneIndices, completed: count,
            late: build.total > count ? (firstIds: build.firstIds, total: build.total) : nil,
            views: build.views.second)
        CBv2MTPCopyPrefixScope.$fillLayers.withValue(count) {
            Qwen4ExpCopyPrefix.recordBuilt(layers: count, attentionLayers: attentionLayers)
        }
        Qwen4ExpCopyPrefix.countPairLead(build.requestID, depth: build.total, adopted: false)
        if Qwen4ExpCopyPrefix.logEnabled {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-pair-lead] layers 0..<\(count) of \(build.total) attention=\(attentionLayers) "
                        + "beside=\(build.beside) woven=\(build.woven.count) after pass layers "
                        + "\(build.woven.map(String.init).joined(separator: ","))\n").utf8))
        }
        return prefix
    }

    private var cbv2AttendsEarly: Bool {
        Qwen4ExpCopyPrefix.enabledByEnvironment
            && Qwen4ExpCopyPrefix.layerCount > Qwen4ExpCopyPrefix.recurrentOnlyLayers
    }

    func copyPrefixLayerIndices() -> [Int] {
        // Never the last layers: the next window's pass may not finish early.
        let count = min(
            CBv2MTPCopyPrefixScope.fillLayers ?? Qwen4ExpCopyPrefix.layerCount, layers.count / 2)
        guard count >= 2 else { return [] }
        for idx in 0 ..< count {
            if layers[idx].isLinear {
                guard layers[idx].linearAttn != nil else { return [] }
            } else {
                guard idx >= 2, layers[idx].selfAttn != nil,
                    count > Qwen4ExpCopyPrefix.recurrentOnlyLayers
                else { return [] }
            }
        }
        return Array(0 ..< count)
    }

    /// Views for the prefix's attention layers, in order; nil where one of them
    /// cannot run ahead (the caller then keeps to the recurrent layers).
    private func copyPrefixAttentionViews(
        layerIndices: [Int], caches: [any CBv2AttendingLayerCache], position: Int, width: Int
    ) -> [PagedLayerCache]? {
        guard caches.count == attentionLayerCount else { return nil }
        var views: [PagedLayerCache] = []
        for index in layerIndices where !layers[index].isLinear {
            guard let cache = caches[views.count] as? PagedLayerCache,
                cache.kind.modelLayerIndex == nil || cache.kind.modelLayerIndex == index,
                cache.offset == position, let attention = layers[index].selfAttn,
                attention.supportsAheadWindow(offset: position, length: width),
                let view = cache.speculativeWindowView(width: width)
            else { return nil }
            views.append(view)
        }
        return views
    }

    func copyPrefixStateIndices(_ chosen: [Int]? = nil) -> [Int] {
        let layerIndices = chosen ?? copyPrefixLayerIndices()
        guard !layerIndices.isEmpty else { return [] }
        var indices: [Int] = []
        indices.reserveCapacity(layerIndices.count + 1)
        for idx in layerIndices where layers[idx].isLinear {
            indices.append(idx)
            if layers[idx].ple != nil {
                indices.append(Qwen4ExpNGramGeometry.recurrentLayerIndex(idx))
            }
        }
        return indices
    }

    func buildSpeculativeCopyVerifyPrefix(
        requestID: CBv2RequestID,
        tokens: [Int],
        inputIds: MLXArray? = nil,
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache] = []
    ) -> Qwen4ExpSpeculativeVerifyPrefix? {
        var layerIndices = copyPrefixLayerIndices()
        guard Qwen4ExpCopyPrefix.enabledByEnvironment,
            configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu,
            (2 ... 6).contains(tokens.count),
            Qwen4ExpGDNDeferred.active(positions: tokens.count),
            CBv2DeferredHostFill.current == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            Qwen4ExpStageRepeat.spec == nil,
            !layerIndices.isEmpty
        else { return nil }
        var attentionViews: [PagedLayerCache] = []
        if layerIndices.contains(where: { !layers[$0].isLinear }) {
            if let views = copyPrefixAttentionViews(
                layerIndices: layerIndices, caches: caches, position: expectedPosition,
                width: tokens.count)
            {
                attentionViews = views
                if Qwen4ExpCopyPrefix.tailAfterVerify, let after {
                    attentionViews.last?.delayAheadWindow(until: after)
                }
            } else {
                layerIndices = Array(layerIndices.prefix(2))
            }
        }
        let stateIndices = copyPrefixStateIndices(layerIndices)
        guard !stateIndices.isEmpty else { return nil }
        let resolvedInputIds: MLXArray
        if let inputIds {
            resolvedInputIds = inputIds
        } else {
            var tokenIDs: [Int32] = []
            tokenIDs.reserveCapacity(tokens.count)
            for token in tokens {
                guard let id = Int32(exactly: token), id >= 0 else { return nil }
                tokenIDs.append(id)
            }
            resolvedInputIds = MLXArray(tokenIDs).reshaped([1, tokens.count])
        }
        let stream = MLX.Stream.defaultStream
        let hcWindowActive = Qwen4ExpHCWindow.current != nil
        let verifyTile8Active = Qwen4ExpVerifyTile8.window != nil
        // A short prefix submits each layer: the window after it waits for the
        // same layer's state only, not for the whole prefix.
        let opensPair = CBv2MTPCopyPrefixScope.fillLayers != nil
        let stride = opensPair ? 1 : attentionViews.isEmpty ? 0 : Qwen4ExpCopyPrefix.submitStride
        let built = SwitchGLUSortScope.$minimumAssignments.withValue(sortMinimumAssignments) {
            () -> Qwen4ExpDecoderLayer.Residual? in
            var current = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(resolvedInputIds))
            var nextView = 0
            var submits = stride > 0
            var unsubmitted = 0
            for (position, layerIndex) in layerIndices.enumerated() {
                var view: PagedLayerCache?
                if !layers[layerIndex].isLinear {
                    view = attentionViews[nextView]
                    nextView += 1
                }
                current = layers[layerIndex].cbv2ForwardDeferred(
                    current,
                    inputIds: resolvedInputIds,
                    modelLayerIndex: layerIndex,
                    attentionCache: view,
                    recurrentState: [detachedEvaluation],
                    positionIds: nil,
                    captureRecurrentWindow: true,
                    moeTailRows: 0,
                    decodePLE: false)
                if let window = view?.aheadWindow, window.failed || !window.isComplete {
                    return nil
                }
                // Own command buffers, started while the host builds the rest.
                if submits, (position + 1) % stride == 0, position + 1 < layerIndices.count,
                    case .pending(let branch, _, _) = current
                {
                    let states =
                        Qwen4ExpCopyPrefix.earlyStates
                        ? detachedEvaluation.detachedStagedEvaluationRoots(
                            for: copyPrefixStateIndices(
                                Array(layerIndices[unsubmitted ... position])))
                        : nil
                    unsubmitted = position + 1
                    do {
                        try withError { fault in
                            asyncEval([branch] + (states ?? []))
                            try fault.check()
                        }
                    } catch { submits = false }
                }
            }
            return current
        }
        // Whatever was built or submitted stays ordered before later writes,
        // also when this prefix is given up here.
        let attentionChain = PagedLayerCache.finishAheadWindows(attentionViews)
        guard let residual = built else {
            Qwen4ExpCopyPrefix.recordAbandoned()
            return nil
        }
        guard let stagedRoots = detachedEvaluation.detachedStagedEvaluationRoots(for: stateIndices)
        else { return nil }
        let residualRoots: [MLXArray] =
            switch residual {
            case .hidden(let h): [h]
            case .pending(let branch, let hyper, let injection): [branch, hyper, injection]
            }
        Qwen4ExpCopyPrefix.recordBuilt(
            layers: layerIndices.count, attentionLayers: attentionViews.count)
        let prefix = Qwen4ExpSpeculativeVerifyPrefix(
            owner: self,
            requestID: requestID,
            expectedTokens: tokens,
            expectedPosition: expectedPosition,
            layerIndices: layerIndices,
            stateIndices: stateIndices,
            residual: residual,
            detachedEvaluation: detachedEvaluation,
            sortMinimumAssignments: sortMinimumAssignments,
            hcWindowActive: hcWindowActive,
            verifyTile8Active: verifyTile8Active,
            stream: stream,
            evaluationRoots: residualRoots + stagedRoots,
            attentionViews: attentionViews,
            attentionChain: attentionChain)
        prefix.opensPair = opensPair
        return prefix
    }

    func cbv2Forward(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false,
        lastLayerTailRows: Int = 0,
        decodePLE: Bool = false
    ) -> MLXArray {
        let residual = cbv2ForwardResidual(
            inputs, inputEmbeddings: inputEmbeddings, caches: caches,
            recurrentState: recurrentState, positionIds: positionIds,
            captureRecurrentWindow: captureRecurrentWindow,
            lastLayerTailRows: lastLayerTailRows, decodePLE: decodePLE)
        return Qwen4ExpDecodeProfile.stage("final_hc") {
            mixPrefillTail(residual, rows: lastLayerTailRows)
        }
    }

    func mixPrefillTail(_ residual: MLXArray, rows: Int) -> MLXArray {
        // The stepper's long forward reads one row: mix the kept tail only.
        if rows > 0, Qwen4ExpLastLayerTail.mixVerified,
            Qwen4ExpPromptTailHead.enabledInProcess, residual.dim(1) > rows
        {
            return hyperConnectionMixer.mix(residual[0..., (residual.dim(1) - rows)..., 0...])
        }
        return hyperConnectionMixer.mix(residual)
    }
}

extension Qwen4ExpDecoderLayer {
    /// The last layer's stream over its final `rows` rows; nil where the whole
    /// window is kept.
    func materializeTail(_ residual: Residual, rows: Int) -> MLXArray? {
        guard rows > 0, Qwen4ExpLastLayerTail.mixVerified,
            Qwen4ExpPromptTailHead.enabledInProcess, Qwen4ExpLastLayerTail.mlpTailEnabled,
            case .pending(let branch, let hyper, let injection) = residual, hyper.dim(1) > rows
        else { return nil }
        let start = hyper.dim(1) - rows
        return materialize(
            .pending(
                branch: branch[0..., start..., 0...], hyper: hyper[0..., start..., 0...],
                injection: injection[0..., start..., 0...]))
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
    let kernelEnvironment: Qwen4ExpEnvironment.ModelSnapshot?
    let gdnReadiness = Qwen4ExpGDNDeferred.Readiness()
    /// What the MTP drafters of this model read of a prompt chunk
    /// (`Qwen4ExpHistoryTail`), set as each one loads.
    var mtpHistory = Qwen4ExpHistoryTail.Policy()
    // CBv2 asks for this immutable metadata several times while building a
    // step. Cache only the BF16 layout and still read the live embedding dtype.
    private let bfloatRecurrentSpec: CBv2RecurrentStateSpec?
    /// Where the n-gram table lives, fixed at construction.
    public let pleResidency: Qwen4ExpPLEResidencyMode
    public var mmapPLE: Bool { pleResidency == .ssd }
    private let pleDirectoryLease: Qwen4ExpPLEDirectoryLease?
    /// The head masks `Qwen4ExpReservedTokenMask.reservedIDs` (`qwen4_moe`).
    /// A flag, not an array: a stored `MLXArray` would become a parameter.
    let masksReservedTokens: Bool
    /// Verify windows score on the multi-token head (`Qwen4ExpMultirowHead`).
    let multirowHead: Bool
    private let packedHead = Qwen4ExpPackedHead()
    private let planeHead = Qwen4ExpPlaneHead()

    /// Each request's drafts as seeds of its rows' search; its last row has none.
    static func cohortSeeds(_ tokens: MLXArray) -> MLXArray {
        let none = MLXArray.full([tokens.dim(0), 1], values: MLXArray(Int32(-1)))
        return concatenated([tokens[0..., 1...].asType(.int32), none], axis: 1).reshaped([-1])
    }
    private let expertReuse = Qwen4ExpB3ExpertReuse()
    private let batchExpertFront = Qwen4ExpBatchExpertFront()
    private let longTopK = Qwen4ExpLongTopK()
    private let score3 = Qwen4ExpScore3()
    private let verifyTile8 = Qwen4ExpVerifyTile8()
    private let hcWindow = Qwen4ExpHCWindow()
    let promptPair = Qwen4ExpPromptPair.Qualification()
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
        Qwen4ExpWiredResidency.ensureInstalled(modelType: args.modelType)
        self.configuration = args
        let profile = Qwen4ExpKernelProfile.resolve(args).map(
            Qwen4ExpEnvironment.ModelSnapshot.init)
        self.kernelEnvironment = profile
        self.bfloatRecurrentSpec =
            args.modelType.hasPrefix("qwen4_moe")
                && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RECURRENT_SPEC_CACHE"] == "1"
            ? args.cbv2RecurrentStateSpec(activationDType: .bfloat16) : nil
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
            _model.wrappedValue = try Qwen4ExpEnvironment.$modelSnapshot.withValue(profile) {
                try Qwen4ExpTextModelInner(args, mmapPLE: mmapPLE)
            }
        } catch {
            fatalError("Qwen4ExpTextModel construction failed: \(error)")
        }
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            headLogits(model(inputs, cache: cache))
        }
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
            return Qwen4ExpMultirowHead.logits(
                lmHead, hidden, multiToken: multirowHead, packedHead: packedHead)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// `DARKBLOOM_QWEN4_PROMPT_LAST_MASK`: apply reserved-token masking only
    /// after `Qwen4ExpPromptTailHead` slices out the last prompt row instead
    /// of masking all 64 projected rows (saving ~62.6 MB BF16 R+W per prefill).
    /// Unset/`1`: on; `0/off/false/no`: mask before slicing. Read once.
    private static let promptLastMaskEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_LAST_MASK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Reserved special-token slots at the dtype's lowest finite value for
    /// `qwen4_moe` (`Qwen4ExpReservedTokenMask`); other heads unchanged.
    func maskReserved(_ logits: MLXArray) -> MLXArray {
        guard masksReservedTokens, !Qwen4ExpReservedTokenMask.deferMaskToVerifyReduction else {
            return logits
        }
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
        let dtype = Qwen4ExpActivation.hiddenDType(from: model.embedTokens)
        if dtype == .bfloat16, let bfloatRecurrentSpec { return bfloatRecurrentSpec }
        return configuration.cbv2RecurrentStateSpec(activationDType: dtype)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities { configuration.cbv2Capabilities }
    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        if Qwen4ExpPrefillHeadStart.enabled, Device.defaultDevice().deviceType == .gpu,
            let w = model.layers.first?.attnHyperConnection.hcNorm.weight, w.size > 0
        {
            // Tiny 1-element read wakes the GPU command queue during `begin()`.
            asyncEval(w.reshaped([-1])[0 ..< 1] + Float(0))
        }
        return try cbv2LayerKinds.enumerated().map { storageIndex, kind in
            try makeLayerCache(kind.modelLayerIndex ?? storageIndex, kind)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        Qwen4ExpWiredResidency.ensureInstalled(modelType: configuration.modelType)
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
        try Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            try prepareProfileKernels()
        }
    }

    /// Whether preparing a `modelType` model may set the kernel choices kept
    /// once per process. They describe the last model that set them, so another
    /// build's load would drop or replace Qwen4-35B-A3B's while it serves. Only
    /// that build sets them; any other prepares what belongs to its own model
    /// and takes the ordinary kernels elsewhere.
    /// `DARKBLOOM_QWEN4_EXP_SHARED_PREPARE=1` lets every build set them.
    static func preparesSharedKernels(
        modelType: String, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        modelType.hasPrefix("qwen4_moe") || environment["DARKBLOOM_QWEN4_EXP_SHARED_PREPARE"] == "1"
    }

    /// The token rows this model reads straight from its embedding, checked
    /// against the module at load.
    private func prepareTargetRows() {
        guard let targetRows = model.targetRows else { return }
        let ok = targetRows.prepare(model.embedTokens)
        let msg =
            "[qwen4-target-embed] load-time self-check: \(ok ? "1 ok, 0 mismatched" : "0 ok, 1 mismatched (fallback to embedTokens)")\n"
        FileHandle.standardError.write(Data(msg.utf8))
    }

    private func prepareProfileKernels() throws {
        model.gdn3.invalidate()
        for layer in model.layers {
            layer.ple?.prepareResidentGather()
        }
        guard Self.preparesSharedKernels(modelType: configuration.modelType) else {
            Qwen4ExpDenseIndexKeyOnly.warmKeyOnlySlices(in: model.layers)
            prepareTargetRows()
            prepareGDNDeferredSelfCheck()
            Qwen4ExpFinalHCFused.preCheck(model.hyperConnectionMixer)
            model.gdn3.prepare(model.layers, configuration, exact: model.exactMultirow)
            return
        }
        let sb20Decode = Qwen4ExpSB20Interleaved.configure(modelType: configuration.modelType)
        Qwen4ExpDenseIndexKeyOnly.warmKeyOnlySlices(in: model.layers)
        Qwen4ExpMoEPrefillCombine.preCheck()
        if Qwen4ExpQSASparseSplit.w4OptIn {
            Qwen4ExpQSASparseSplit.prepare()
        }
        if let inject = model.layers.first?.attnHyperConnection.blockInjectWeight {
            Qwen4ExpHCPrefillInject.preCheck(inject)
        }
        if let mixer = model.layers.first?.attnHyperConnection {
            Qwen4ExpHCUpmixLanes.preCheck(
                mixer.inputMixWeightUp, hidden: mixer.hiddenSize, hcCount: mixer.hcCount)
        }
        if CBv2SDPAGateLanes.isEnabled {
            _ = qwen4PromptLaunchMatches("qwen4-sdpa-gate-lanes") {
                try CBv2SDPAGateLanes.preCheck() ?? -1
            }
        }
        if CBv2SDPATail.isEnabled {
            _ = qwen4PromptLaunchMatches("qwen4-sdpa-tail") {
                try CBv2SDPATail.preCheck() ?? -1
            }
        }
        // Off, or not this chip: nil. A thrown error leaves it unchecked, so off.
        _ = try? Qwen4DenseWindow1K.preCheck()
        if CBv2ParallelArgMax.vectorEnabled {
            _ = qwen4PromptLaunchMatches("qwen4-pick-vector") {
                try CBv2ParallelArgMax.preCheckVector() ?? -1
            }
        }
        if let expert = model.layers.first?.mlp.sharedExpert {
            Qwen4ExpPrefillShared.preCheck(expert)
        }
        Qwen4ExpPrefillShared.preCheckWide(
            model.layers.map(\.mlp.sharedExpert), modelType: configuration.modelType)
        Qwen4ExpPromptTailHead.prepare(lmHead)
        let firstAttention = model.layers.lazy.compactMap { $0.selfAttn }.first
        if CBv2Qwen4CausalSoftmax.precheckRequested {
            _ = CBv2Qwen4CausalSoftmax.preCheck(
                heads: firstAttention?.attentionHeads ?? 16,
                kvHeads: firstAttention?.kvHeads ?? 2)
        }
        Qwen4ExpQSAQKLanes.preCheck(firstAttention)
        Qwen4ExpQSAQKKernel.preCheckPair(firstAttention)
        Qwen4ExpPooledKeyKernel.preCheck(firstAttention)
        Qwen4ExpJointIndex.install(model.layers.compactMap(\.selfAttn))
        if Qwen4ExpDecodePV.gateFusionEnabledInProcess,
            configuration.modelType.hasPrefix("qwen4_moe")
        {
            _ = Qwen4ExpDecodePV.preCheckGate(
                gqa: 8, dtype: Qwen4ExpActivation.hiddenDType(from: model.embedTokens),
                depad: firstAttention?.qsaGQA8Depad ?? false)
        }
        if configuration.modelType.hasPrefix("qwen4_moe"), Qwen4ExpIndexCapacity.inPlaceEnabled {
            _ = Qwen4ExpIndexCapacity.preCheckInPlace()
        }
        prepareTargetRows()
        prepareTileSelfChecks()
        prepareSelectorStreamSelfChecks()
        // After the checks of the kernels they replace, whose references would take them.
        if configuration.modelType.hasPrefix("qwen4_moe") {
            if Qwen4ExpAttentionPlaces.requested { Qwen4ExpAttentionPlaces.checkAlone() }
            if Qwen4ExpSelectTiles.requested { Qwen4ExpSelectTiles.check() }
        }
        // Verify the kept suffix with the expert schedules used in serving.
        preparePromptMoEChecks()
        Qwen4ExpLastLayerTail.preCheck(model.layers.last)
        Qwen4ExpLastLayerTail.preCheckMixer(model.hyperConnectionMixer)
        if configuration.modelType.hasPrefix("qwen4_moe"), let last = model.layers.last,
            !last.hasPLE, let attention = last.selfAttn
        {
            attention.projectionRows = .prepare(attention, assistant: false)
        }
        prepareGDNDeferredSelfCheck()
        // Launch order of the dense prompt projections: before the split
        // check, which then covers it as well. Nothing runs with it off.
        preparePrefillDenseBanks()
        prepareGDNPrefillSeqSelfCheck()
        // Prompt pieces of gunjoh001 (8b061e8e), compared and timed here.
        if configuration.modelType.hasPrefix("qwen4_moe") {
            Qwen4ExpPrefillMoE.preCheckRouter()
            Qwen4ExpIndexQueryKernel.preCheck(eps: configuration.rmsNormEps)
            Qwen4ExpGatheredQSA.preCheckPrefillTopK()
        }
        prepareHCFoldRPT8SelfChecks()
        prepareHCFoldTC2SelfChecks()
        prepareHCSelfChecks()
        Qwen4ExpCopyPrefix.warmPairFill()
        hcWindow.prepare(model.layers.prefix(3).map(\.mlpHyperConnection))
        Qwen4ExpHCFused.preCheckPairedUpmix(model.layers.prefix(3).map(\.attnHyperConnection))
        Qwen4ExpHCFused.preCheckQuadUpmix(model.layers.prefix(3).map(\.attnHyperConnection))
        if Qwen4ExpEnvironment.snapshot[Qwen4ExpHCFused.foldedWidthKey] != nil {
            Qwen4ExpHCFused.prepareFoldedUpmix(
                model.layers.flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] },
                config: configuration)
        }
        Qwen4ExpHCFused.preCheckPairUpmix8(
            model.layers.prefix(3).flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] })
        Qwen4ExpHCCohort.prepare(
            model.layers.flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] })
        Qwen4ExpHCPrefillNax.preCheckStaged(model.layers.first?.attnHyperConnection)
        Qwen4ExpHCPrefillNax.preCheckLate(model.layers.first?.attnHyperConnection)
        Qwen4ExpHCFused.preCheckSharedBranch(model.layers.first?.attnHyperConnection.hcNorm)
        Qwen4ExpHCFused.preCheckDoubleInject(model.layers.first?.attnHyperConnection.hcNorm)
        Qwen4ExpHCPrefillDown.preCheck(model.layers.first?.attnHyperConnection)
        Qwen4ExpHCPrefillDown.prepareWide(
            modelType: configuration.modelType,
            mixers: model.layers.flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] })
        Qwen4ExpFinalHCFused.preCheck(model.hyperConnectionMixer)
        Qwen4ExpLastLayerTail.preCheckTail320(model.layers.last)
        Qwen4ExpLastLayerTail.preCheckOneRowMoE(model.layers.last)
        Qwen4ExpGDNPromptPlan.prepare(
            model.layers.first(where: { $0.linearAttn != nil })?.linearAttn)
        if configuration.modelType.hasPrefix("qwen4_moe") {
            if Qwen4ExpRouterGEMV.bf12Enabled {
                Qwen4ExpRouterGEMV.prepareBF12(model.layers)
            }
            if Qwen4ExpRouterGEMV.prefetchOverride == true
                || (Qwen4ExpRouterGEMV.prefetchEnabledByEnvironment
                    && denseProbeEligible(configuration.modelType))
            {
                _ = Qwen4ExpRouterGEMV.preCheckRouterPrefetch(
                    gates: model.layers.map { $0.mlp.gate })
            }
            CBv2ParallelArgMax.prepareGreedyWindows()
        }
        // Packed scales and biases of the routed banks: a no-op unless a switch is 1.
        if configuration.modelType.hasPrefix("qwen4_moe") {
            Qwen4ExpPackedScales.prepare(model.layers)
            if Qwen4ExpHCPairFuse.anyEnabled {
                Qwen4ExpHCPairFuse.prepareAll(
                    layers: model.layers, incumbentPair: hcWindow.preparedPair())
            }
        }
        let expertPrepare =
            configuration.modelType.hasPrefix("qwen4_moe") && Qwen4ExpFusions.isEnabled
            && Qwen4ExpRowOwnedRouter.enabled()
            && Qwen4ExpExactSharedGate.enabled()
        if expertPrepare || sb20Decode {
            Qwen4ExpExpertFront.prepare(model.layers)
            Qwen4ExpExpertTail.prepare(model.layers)
            if sb20Decode {
                Qwen4ExpExpertFront.prepareSingleSB20(model.layers)
            }
        }
        prepareNarrowTileSelfChecks()
        prepareSparseRowsSelfChecks()
        if model.exactMultirow {
            expertReuse.prepare(model.layers, configuration)
            batchExpertFront.prepare(model.layers, configuration)
            longTopK.prepare(model.layers, configuration)
            score3.prepare(model.layers, configuration)
        }
        prepareConcurrentMTPKernels()
        model.gdn3.prepare(model.layers, configuration, exact: model.exactMultirow)
        Qwen4ExpPromptPair.preCheck(model.layers, into: promptPair)
        Qwen4PrefillSelectorActivation.beginServingIfEnabled()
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
    func prepareConcurrentMTPKernels(envelope: Bool? = nil) {
        if Qwen4MetalKernelCache.enabled(modelType: configuration.modelType) {
            MetalKernelWarmupRegistry.shared.runOnce(
                plan:
                    "qwen4-mtp-prepare:\(configuration.modelType):\(configuration.hiddenSize):\(Qwen4ExpInexactOptIn.gpuName):\(String(describing: envelope))",
                cacheSummary: { MetalKernelRuntime.shared.summaryLine() },
                work: { self.prepareConcurrentMTPKernelsBody(envelope: envelope) })
            return
        }
        _ = prepareConcurrentMTPKernelsBody(envelope: envelope)
    }

    func prepareConcurrentMTPKernelsBody(envelope: Bool?) -> Int {
        guard Self.prepareMTPKernelsEnabled,
            configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu
        else { return 0 }
        let start = DispatchTime.now().uptimeNanoseconds
        var warmed: [MLXArray] = []
        let dtype = Qwen4ExpActivation.hiddenDType(from: model.embedTokens)
        // Cohort shapes only where exact multirow decodes several rows.
        let cohortRows = model.exactMultirow ? Self.preparedCohortRows : 1
        // Tests only: `envelope` overrides the environment/architecture gate.
        let envelopeActive =
            model.exactMultirow
            && (envelope
                ?? Qwen4ExpMTPPrewarm.applies(
                    modelType: configuration.modelType,
                    architectureVerified: Qwen4ExpBatchedSparseQSA.architectureVerified))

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
                if envelopeActive {
                    for shape in Qwen4ExpMTPPrewarm.extraGDNShapes(cohortRows: cohortRows) {
                        let batch = shape.rows
                        let steps = shape.width
                        let qkv = MLXArray.zeros([batch, steps, channels], dtype: .bfloat16)
                        let z = MLXArray.zeros(
                            [batch, steps, gdn.numVHeads, 128], dtype: .bfloat16)
                        let ab = MLXArray.zeros(
                            [batch, steps, gdn.numVHeads], dtype: .bfloat16)
                        let conv = MLXArray.zeros([batch, 3, channels], dtype: .bfloat16)
                        if batch == 1 {
                            if let out = Qwen4ExpGDNFusedStep.apply(
                                qkv: qkv, z: z, a: ab, b: ab, convState: conv,
                                convWeight: gdn.conv1d.weight, ssm: ssmOne, aLog: gdn.aLog,
                                dtBias: gdn.dtBias, qScale: qScale,
                                normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads)
                            {
                                warmed.append(out.normed)
                                Qwen4ExpMTPPrewarmInvocation.record(.targetGDN)
                            }
                        } else if let out = Qwen4ExpGDNFusedStep.apply(
                            qkv: qkv, z: z, a: ab, b: ab, convState: conv,
                            convWeight: gdn.conv1d.weight,
                            ssmRows: Array(repeating: ssmOne, count: batch), aLog: gdn.aLog,
                            dtBias: gdn.dtBias, qScale: qScale,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads)
                        {
                            warmed.append(out.normed)
                            Qwen4ExpMTPPrewarmInvocation.record(.targetGDN)
                        }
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
            if envelopeActive {
                for shape in Qwen4ExpMTPPrewarm.extendedWidthShapes(cohortRows: cohortRows) {
                    let y = ple(
                        MLXArray.zeros([shape.rows, shape.width, hcHidden], dtype: dtype),
                        inputIds: MLXArray.zeros(
                            [shape.rows, shape.width], dtype: .int32))
                    warmed.append(y)
                    Qwen4ExpMTPPrewarmInvocation.record(.targetPLE)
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
            if envelopeActive {
                for shape in Qwen4ExpMTPPrewarm.extraHyperConnectionShapes(
                    cohortRows: cohortRows)
                {
                    let hyper = MLXArray.zeros(
                        [shape.rows, shape.width, hcHidden], dtype: dtype)
                    let (attnMixed, _, _) = layer.attnHyperConnection(hyper)
                    warmed.append(attnMixed)
                    let branch = MLXArray.zeros([shape.rows, shape.width, h], dtype: dtype)
                    let injection = MLXArray.ones(
                        [shape.rows, shape.width, hc], dtype: dtype)
                    if layer.mlpHyperConnection.canInjectThenProject(
                        branch: branch, hyper: hyper, injection: injection)
                    {
                        let (_, mlpMixed, _) = layer.mlpHyperConnection.injectThenProject(
                            branch: branch, hyper: hyper, injection: injection)
                        warmed.append(mlpMixed)
                    }
                    Qwen4ExpMTPPrewarmInvocation.record(.targetHyperConnection)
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
            if envelopeActive {
                for shape in Qwen4ExpMTPPrewarm.extendedWidthShapes(cohortRows: cohortRows) {
                    let x = MLXArray.zeros([shape.rows, shape.width, h], dtype: dtype)
                    let y = SwitchGLUSortScope.$minimumAssignments.withValue(
                        shape.rows > 1 ? Int.max : nil
                    ) {
                        moe(x)
                    }
                    warmed.append(y)
                    Qwen4ExpMTPPrewarmInvocation.record(.targetMoE)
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
            if envelopeActive {
                for batch in Qwen4ExpMTPPrewarm.extraTopTwoBatches(cohortRows: cohortRows) {
                    let topTwo = cbv2MTPTopTwo(
                        MLXArray.zeros([batch, 2, head.weight.dim(0)], dtype: dtype))
                    warmed.append(topTwo.ids)
                    warmed.append(topTwo.values)
                    Qwen4ExpMTPPrewarmInvocation.record(.targetTopTwo)
                }
            }
        }

        if !warmed.isEmpty {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(warmed)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let message =
                "[qwen4-mtp-prepare] pre-warmed \(warmed.count) bounded MTP/multirow pipelines,"
                + " \(String(format: "%.0f", ms)) ms"
                + (envelopeActive
                    ? " envelope=on \(Qwen4ExpMTPPrewarm.summary(cohortRows: cohortRows))\n"
                    : "\n")
            FileHandle.standardError.write(Data(message.utf8))
        }
        return warmed.count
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
        typealias Gather = Qwen4ExpBatchedSparseQSA.Gather
        let env = Qwen4ExpEnvironment.snapshot
        if env[Gather.key] != nil {
            let banks = model.layers.compactMap(\.selfAttn)
            for bank in banks { bank.blockGather = nil }
            var status = "parent"
            if result.checked > 0, result.failed == 0,
                Qwen4ExpLongTopK.native(configuration), configuration.layerTypes.count == 40,
                configuration.layerTypes.enumerated().allSatisfy({
                    $0.element
                        == ($0.offset % 4 == 3 ? "qwen_sparse_attention" : "linear_attention")
                }),
                banks.count == 10, Set(banks.map { ObjectIdentifier($0) }).count == 10,
                banks.allSatisfy({
                    $0.batchedSparseRows && $0.batchedSparseSelect && $0.batchedSparseVerify
                        && $0.decodeSelector && $0.selectorV2 && $0.wideSparseSelect
                        && $0.sparseBatchOptimizations == .all
                        && Qwen4ExpNativeSparseGQA.activationType($0.qNorm.weight.dtype)
                            == .bfloat16
                }),
                Device.defaultDevice().deviceType == .gpu,
                let mode = Gather.requested(
                    env, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture),
                Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3),
                Qwen4ExpWideSelect.verified(dtype: .bfloat16, bindings: 4),
                let plan = PagedSelectedBlockBatch.BlockPlan.checked(
                    mode, compare: Qwen4ExpExpertFront.matches)
            {
                for (index, bank) in banks.enumerated() {
                    bank.blockGather = Gather(plan, bank: index, trace: env[Gather.traceKey] == "1")
                }
                status = mode.rawValue
            }
            let line = "[qwen4-block-gather-v1] load=\(status) banks=\(banks.count)\n"
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
        }
        let scoreKey = Qwen4ExpWideSelect.keyMajorKey
        if Qwen4ExpEnvironment.snapshot[scoreKey] == "1" {
            let banks = model.layers.compactMap(\.selfAttn)
            let ready = Qwen4ExpWideSelect.prepareKeyMajor(
                configuration, wide: attention.wideSparseSelect,
                parentOK: result.checked > 0 && result.failed == 0
                    && banks.count == 10
                    && banks.allSatisfy {
                        $0.batchedSparseRows && $0.batchedSparseSelect
                            && $0.wideSparseSelect == attention.wideSparseSelect
                            && Qwen4ExpNativeSparseGQA.activationType($0.qNorm.weight.dtype)
                                == .bfloat16
                    })
            for (index, bank) in banks.enumerated() {
                bank.keyMajorBank = ready ? index : nil
            }
            let status = ready ? "passed" : "parent"
            let line =
                "[qwen4-k-first-b3-v2] wide=\(attention.wideSparseSelect ? 1 : 0) load=\(status) banks=\(banks.count)\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        guard result.checked > 0 else { return }
        let ok = result.checked - result.failed
        let message: String =
            "[qwen4-sparse-rows] load-time self-check: \(result.checked) kinds, \(ok) ok, "
            + "\(result.failed) mismatched (those keep the per-row path), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// The exact streaming selector score kernels' self-check
    /// (`Qwen4ExpSelectorStream`; one activation dtype covers every layer), so
    /// serving never syncs on a first-use check. Nothing runs with the switch
    /// off.
    func prepareSelectorStreamSelfChecks() {
        guard Qwen4ExpSelectorStream.applies(modelType: configuration.modelType),
            Device.defaultDevice().deviceType == .gpu,
            GPU.deviceInfo().architecture == Qwen4ExpProductionArms.qualifiedArchitecture
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let dtype = Qwen4ExpActivation.hiddenDType(from: model.embedTokens)
        let result = Qwen4ExpSelectorStream.preCheck(dtypes: [dtype])
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        guard result.checked > 0 else { return }
        let ok = result.checked - result.failed
        let message: String =
            "[qwen4-selector-stream] load-time self-check: \(result.checked) kinds, \(ok) ok, "
            + "\(result.failed) mismatched (those keep the parent staged kernels), "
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

    /// `DARKBLOOM_QWEN4_HC_DOWN_TC2` (opt-in): the folded HC launch's
    /// token-pair kernel self-checks (tokens 2...6, with and without the act
    /// writer), before act once's so its probes run on the launches serving
    /// takes.
    func prepareHCFoldTC2SelfChecks() {
        guard let mixer = model.layers.first?.attnHyperConnection, mixer.hcFoldTC2 else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = mixer.preCheckFoldTC2()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        Qwen4ExpHCFoldTC2.log(
            "load-time self-check: \(result.checked) probes, \(result.checked - result.failed) ok, "
                + "\(result.failed) mismatched (those keep the earlier route), "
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
        verifyTile8.prepare(configuration) {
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
        }
        if CBv2Qwen4QSATile3.enabledInProcess && Qwen4ExpDenseIndexKeyOnly.isEnabled
            && Qwen4ExpQSAProjectionFold.isEnabled && Qwen4ExpTileQMV.qsaFoldEnabledInProcess
        {
            let banks = model.layers.compactMap(\.selfAttn)
            let failures = banks.filter { !$0.prepareTile3() }.count
            let message =
                "[qwen4-qsa-tile3] load-time self-check: \(banks.count) banks, "
                + "\(failures) mismatched or unavailable (those keep four projections)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        // The target head's kinds (its verify windows and batched rows), when
        // it scores through `Qwen4ExpMultirowHead` with its tile on.
        if multirowHead, Qwen4ExpMultirowHead.tileEnabledInProcess, let lmHead,
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_HEAD"] != "0"
        {
            let result = Qwen4ExpAffineQMM.preCheckTiles(lmHead)
            packedHead.prepare(lmHead)
            if masksReservedTokens, !Qwen4ExpReservedTokenMask.deferMaskToVerifyReduction {
                planeHead.prepare(
                    lmHead, limit: Qwen4ExpReservedTokenMask.reservedIDs.lowerBound,
                    threePairs: Qwen4ExpThreePairHead.requested(configuration)
                        && model.exactMultirow,
                    cohort: model.exactMultirow ? configuration : nil,
                    full: unmaskedHeadLogits)
            }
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
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            expertReuse.withWindow(inputs, width: inputEmbedding == nil ? 1 : 0) {
                longTopK.withWindow(inputs, width: inputEmbedding == nil ? 1 : 0) {
                    score3.withWindow(inputs, width: inputEmbedding == nil ? 1 : 0) {
                        batchExpertFront.withWindow(inputs, width: inputEmbedding == nil ? 1 : 0) {
                            positionedForwardBody(
                                inputs, inputEmbedding: inputEmbedding, cache: cache,
                                recurrentState: recurrentState, positionIds: positionIds)
                        }
                    }
                }
            }
        }
    }

    private func positionedForwardBody(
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
            recurrentState: recurrentState, positionIds: positionIds,
            lastLayerTailRows: Qwen4ExpLastLayerTail.rows(
                width: inputs.dim(1), batch: inputs.dim(0)),
            decodePLE: inputs.dim(1) == 1 && inputEmbedding == nil)
        let logits: MLXArray
        if Self.promptLastMaskEnabled, Qwen4ExpPromptTailHead.enabledInProcess,
            hidden.ndim == 3, hidden.dim(1) > Qwen4ExpPromptTailHead.rows,
            CBv2CertifiedTokenRequest.current == nil,
            Qwen4ExpStageRepeat.spec == nil
        {
            logits = maskReserved(
                Qwen4ExpPromptTailHead.logits(
                    hidden, linear: lmHead as? QuantizedLinear, head: unmaskedHeadLogits))
        } else {
            logits = Qwen4ExpPromptTailHead.logits(hidden, head: headLogits)
        }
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
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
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
                recurrentState: recurrentState, positionIds: positionIds,
                lastLayerTailRows: Qwen4ExpLastLayerTail.rows(
                    width: inputs.dim(1), batch: inputs.dim(0)))
            let result = prefillResult(hidden, requirement: requirement)
            if let sample {
                sample.modelNs = P.now() &- totalStart
                P.endFine(sample, logits: result, totalStart: totalStart)
            }
            return result
        }
    }

    func prefillResult(_ hidden: MLXArray, requirement: CBv2PrefillRequirement) -> MLXArray {
        switch requirement {
        case .evaluationOnly: return hidden[0..., -1, 0 ..< 1]
        case .lastPositionLogits: return headLogits(hidden[0..., -1, 0...])
        }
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
        withVerifyWindow(tokens) {
            hiddenCapture(
                tokens, caches: caches, recurrentState: recurrentState,
                positionIds: positionIds, captureRecurrentWindow: true)
        }
    }

    func withVerifyWindow<T>(_ tokens: MLXArray, _ body: () -> T) -> T {
        let window =
            model.exactMultirow && tokens.ndim == 2
                && Qwen4ExpMultirow.asOneWindow(rows: tokens.dim(0), width: tokens.dim(1))
            ? tokens.reshaped([1, -1]) : tokens
        return gdnReadiness.withWindow {
            Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
                hcWindow.withWindow(window) { verifyTile8.withWindow(window) { body() } }
            }
        }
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
        let historyTail = Qwen4ExpHistoryTail.active(
            width: tokens.dim(1), batch: tokens.dim(0), history: mtpHistory.rows)
        let residual = model.cbv2ForwardResidual(
            tokens, inputEmbeddings: nil, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds,
            captureRecurrentWindow: false, historyTailRows: historyTail)
        if recurrentState.first?.layerSlice?.pending != nil { return (residual, residual) }
        if historyTail > 0 {
            Qwen4ExpHistoryTail.record(width: tokens.dim(1), kept: historyTail)
        }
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
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            expertReuse.withWindow(tokens, width: captureRecurrentWindow ? 2 : 1) {
                longTopK.withWindow(tokens, width: captureRecurrentWindow ? 2 : 1) {
                    score3.withWindow(tokens, width: captureRecurrentWindow ? 2 : 1) {
                        hiddenCaptureBody(
                            tokens, caches: caches, recurrentState: recurrentState,
                            positionIds: positionIds,
                            captureRecurrentWindow: captureRecurrentWindow)
                    }
                }
            }
        }
    }

    /// Head logits of one verified position from its residual `[1, 1, HC * H]`,
    /// as a one-token decode step returns them.
    func verifiedLogits(residual: MLXArray) -> MLXArray {
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            headLogits(model.hyperConnectionMixer.mix(residual))
        }
    }

    private func hiddenCaptureBody(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        captureRecurrentWindow: Bool
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        batchExpertFront.withWindow(tokens, width: captureRecurrentWindow ? 2 : 1) {
            hiddenCaptureImpl(
                tokens, caches: caches, recurrentState: recurrentState,
                positionIds: positionIds, captureRecurrentWindow: captureRecurrentWindow)
        }
    }

    private func hiddenCaptureImpl(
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
            captureRecurrentWindow: captureRecurrentWindow, decodePLE: tokens.dim(1) == 1)
        let validLimit = Qwen4ExpReservedTokenMask.reservedIDs.lowerBound
        // Short round adopting a whole-model paired window whose greedy tokens
        // were already computed beside Window A in one 8-row NAX head pass.
        if masksReservedTokens, let deferredMask = CBv2ParallelArgMax.deferredValidVocab,
            P.dumpDirectory == nil, Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpReservedTokenMask.deferMaskToVerifyReduction,
            let adoption = CBv2MTPCopyPrefixScope.current, adoption.adopted,
            let staged = adoption.prefix as? Qwen4ExpSpeculativeVerifyPrefix,
            staged.isAdjacent, staged.layerCount == model.layers.count,
            !Qwen4ExpCopyPrefix.checkEnabled,
            !(Qwen4ExpCopyPrefix.leadCheckEnabled && staged.lead != nil),
            let prePicked = staged.pickedHead, prePicked.limit == validLimit
        {
            staged.pickedHead = nil
            deferredMask.picked = (prePicked.tokens, prePicked.nonFinite)
            if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
                Qwen4ExpMTPNextState.clearCachedTargetMixed()
            }
            return (MLXArray.zeros([1, residual.dim(1), 1], dtype: .bfloat16), residual)
        }
        let mixed = model.hyperConnectionMixer.mix(residual)
        if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
            Qwen4ExpMTPNextState.recordTargetMixed(residual: residual, mixed: mixed)
        }
        // Only a greedy verify window offers this scope, and it reads nothing
        // of the logits but their first maximum and the non-finite flag.
        if masksReservedTokens, let deferredMask = CBv2ParallelArgMax.deferredValidVocab,
            P.dumpDirectory == nil, Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpReservedTokenMask.deferMaskToVerifyReduction
        {
            if let adjacent = CBv2MTPCopyPrefixScope.adjacent,
                let adj = adjacent.prefix as? Qwen4ExpSpeculativeVerifyPrefix,
                adj.isAdjacent, adj.layerCount == model.layers.count,
                !Qwen4ExpCopyPrefix.checkEnabled,
                !(Qwen4ExpCopyPrefix.leadCheckEnabled && adj.lead != nil),
                planeHead.admitPair8(limit: validLimit),
                let last = model.layers.last
            {
                let residualB = last.materialize(adj.residual)
                let mixedB = model.hyperConnectionMixer.mix(residualB)
                let seed8: MLXArray? =
                    tokens.ndim == 2 && tokens.dim(0) == 1 && tokens.dim(1) == 4
                        && adj.expectedTokens.count == 4
                    ? concatenated(
                        [
                            tokens[0, 1...].asType(.int32),
                            MLXArray(adj.expectedTokens.map { Int32($0) }),
                            MLXArray([Int32(-1)]),
                        ], axis: 0)
                    : nil
                if let pickedPair = planeHead.pickPair8(
                    lmHead, a: mixed, b: mixedB, limit: validLimit, seedTokens: seed8)
                {
                    adj.materializedResidual = residualB
                    adj.pickedHead = (
                        tokens: pickedPair.b.tokens, nonFinite: pickedPair.b.nonFinite,
                        limit: validLimit
                    )
                    adjacent.extraRoots.append(contentsOf: [
                        residualB, pickedPair.b.tokens, pickedPair.b.nonFinite,
                    ])
                    deferredMask.picked = pickedPair.a
                    return (MLXArray.zeros([1, mixed.dim(1), 1], dtype: .bfloat16), residual)
                }
            }
            if deferredMask.permitsThreePairHead, captureRecurrentWindow,
                tokens.shape == [3, 2], CBv2MTPCopyPrefixScope.current == nil,
                Qwen4ExpThreePairHead.idle(CBv2MTPCopyPrefixScope.adjacent),
                let picked = planeHead.pickThreePairs(lmHead, x: mixed, limit: validLimit)
            {
                deferredMask.picked = picked
                return (MLXArray.zeros([3, 2, 1], dtype: .bfloat16), residual)
            }
            if deferredMask.permitsHead6, captureRecurrentWindow, model.exactMultirow,
                CBv2MTPCopyPrefixScope.current?.adopted != true,
                Qwen4ExpThreePairHead.idle(CBv2MTPCopyPrefixScope.adjacent),
                let picked = planeHead.pickSix(
                    lmHead, mixed: mixed, tokens: tokens, limit: validLimit)
            {
                deferredMask.picked = picked
                return (MLXArray.zeros([3, 2, 1], dtype: .bfloat16), residual)
            }
            let draftSeeds: MLXArray? =
                tokens.ndim == 2 && tokens.dim(0) == 1 && tokens.dim(1) == mixed.dim(1)
                    && mixed.dim(1) > 1
                ? concatenated(
                    [tokens[0, 1...].asType(.int32), MLXArray([Int32(-1)])], axis: 0)
                : nil
            if let picked = planeHead.pick(
                lmHead, x: mixed, limit: validLimit, seedTokens: draftSeeds)
            {
                deferredMask.picked = picked
                return (MLXArray.zeros([1, mixed.dim(1), 1], dtype: .bfloat16), residual)
            }
            if Qwen4ExpPlaneHead.cohortEnabled, model.exactMultirow, captureRecurrentWindow,
                mixed.ndim == 3, mixed.dim(0) > 1, tokens.shape == [mixed.dim(0), mixed.dim(1)],
                let picked = planeHead.pickCohort(
                    lmHead, x: mixed.reshaped([1, -1, mixed.dim(2)]),
                    limit: validLimit, seedTokens: Self.cohortSeeds(tokens))
            {
                CBv2WayCounts.took(.head, mixed.dim(0) * mixed.dim(1))
                deferredMask.picked = picked
                return (
                    MLXArray.zeros([mixed.dim(0), mixed.dim(1), 1], dtype: .bfloat16), residual
                )
            }
        }
        let headInput: MLXArray
        if mixed.ndim == 3, mixed.dim(0) == 1, (2 ... 4).contains(mixed.dim(1)),
            let payload = packedHead.warmablePayload(for: lmHead, rows: mixed.dim(1))
        {
            headInput = Qwen4ExpWeightWarm.warmPackedHead(mixed, payload: payload, anchor: residual)
        } else {
            headInput = mixed
        }
        let logits: MLXArray
        if masksReservedTokens,
            let deferredMask = CBv2ParallelArgMax.deferredValidVocab,
            P.dumpDirectory == nil,
            Qwen4ExpStageRepeat.spec == nil,
            !Qwen4ExpReservedTokenMask.deferMaskToVerifyReduction
        {
            let raw = unmaskedHeadLogits(headInput)
            if raw.ndim > 0, raw.dim(-1) == Qwen4ExpReservedTokenMask.vocabularySize,
                Qwen4ExpReservedTokenMask.lowestFinite(raw.dtype) != nil
            {
                deferredMask.limit = Qwen4ExpReservedTokenMask.reservedIDs.lowerBound
                logits = raw
            } else {
                logits = maskReserved(raw)
            }
        } else {
            logits = headLogits(headInput)
        }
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

extension Qwen4ExpTextModel: CBv2MTPPolicyTopTwoNonFiniteProviding {
    public var cbv2MTPTopTwoNonFiniteAvailable: Bool {
        Qwen4ExpFusedVerifyTopTwo.enabledInProcess
    }

    public func cbv2WithDeferredLogitsMask<R>(_ body: () throws -> R) rethrows -> R {
        guard masksReservedTokens, Qwen4ExpFusedVerifyTopTwo.enabledInProcess,
            Qwen4ExpDecodeProfile.dumpDirectory == nil, Qwen4ExpStageRepeat.spec == nil
        else {
            return try body()
        }
        return try Qwen4ExpReservedTokenMask.$deferMaskToVerifyReduction.withValue(
            true, operation: body)
    }

    public func cbv2MTPTopTwoAndNonFinite(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray, nonFinite: MLXArray) {
        precondition(logits.ndim == 3, "Qwen4 MTP policy logits must be [B,L,V]")
        let batch = logits.dim(0)
        let length = logits.dim(1)
        let vocabularySize = logits.dim(2)
        precondition(batch > 0 && length > 0 && vocabularySize >= 2)
        let rows = batch * length
        let reservedRange =
            masksReservedTokens && vocabularySize == Qwen4ExpReservedTokenMask.vocabularySize
            ? Qwen4ExpReservedTokenMask.reservedIDs
            : nil
        let fused = cbv2TopTwoAndNonFiniteRows(
            logits.reshaped([1, rows, vocabularySize]),
            maskReservedRange: reservedRange)
        return (
            fused.ids.reshaped([batch, length, 2]),
            fused.values.reshaped([batch, length, 2]),
            fused.nonFinite.reshaped([batch, length])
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

extension Qwen4ExpModel: CBv2MTPPolicyTopTwoNonFiniteProviding {
    public var cbv2MTPTopTwoNonFiniteAvailable: Bool {
        languageModel.cbv2MTPTopTwoNonFiniteAvailable
    }

    public func cbv2WithDeferredLogitsMask<R>(_ body: () throws -> R) rethrows -> R {
        try languageModel.cbv2WithDeferredLogitsMask(body)
    }

    public func cbv2MTPTopTwoAndNonFinite(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray, nonFinite: MLXArray) {
        languageModel.cbv2MTPTopTwoAndNonFinite(logits)
    }
}

/// Kill switch (`DARKBLOOM_QWEN4_PREFILL_HEAD_START=0`) for waking the GPU in
/// `newCacheV2` and submitting layer 0's DeltaNet branch before its MoE during
/// timed prefill windows.
enum Qwen4ExpPrefillHeadStart {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_HEAD_START"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
}

/// Kill switch (`DARKBLOOM_QWEN4_MTP_COPY_PREFIX=0`) for speculatively
/// pre-running leading layers (0..1, including layer 1's resident PLE recurrent
/// state; `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LAYERS=3` to `20` for more, attention
/// layers included from 4 on) of the next predicted long-match copy verify
/// window behind or beside verify N.
enum Qwen4ExpCopyPrefix {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_COPY_PREFIX"
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// 0 disables interleaved verification. Always leave the final layer,
    /// logits and the accept/reject decision for the actual next round.
    static let adjacentLayers: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LAYERS"]
        else { return 39 }
        guard let count = Int(raw), (4 ... 39).contains(count) else { return 0 }
        return count
    }()

    /// The paired window runs the model's last layer (39, attention) in step
    /// with the current window as well, as it runs 3..38 (`pairDepth`): one
    /// read of its weights for both, and the round that adopts the paired
    /// window is its final norm and head alone. Its K/V goes to an ahead view
    /// like every other paired attention layer's, adopted only with the whole
    /// prefix. After patternrecognition9-del (e78dde45). Kill:
    /// `DARKBLOOM_QWEN4_MTP_PAIR_LAST=0`.
    static let pairLast: Bool = {
        let on = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_LAST")
        if enabledByEnvironment, adjacentLayers > 0 {
            let msg =
                on
                ? "[qwen4-pair] last layer paired: the short round is the head alone\n"
                : "[qwen4-pair] last layer not paired (DARKBLOOM_QWEN4_MTP_PAIR_LAST=0)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }
        return on
    }()
    nonisolated(unsafe) private static var wholeNoted = false

    /// One line the first time a paired window of all `layers` layers is adopted.
    static func noteWholeAdopted(layers: Int, attention: Int) {
        guard !wholeNoted else { return }
        wholeNoted = true
        FileHandle.standardError.write(
            Data(
                ("[qwen4-pair] adopted a paired window of all \(layers) layers "
                    + "(\(attention) attention views): the round ran its head alone (first use)\n")
                    .utf8))
    }

    /// The paired window's last layer (38) runs behind the round's result, in
    /// the time the host reads it back, and not beside the round.
    /// Off by default since the pair lead fills that gap;
    /// `DARKBLOOM_QWEN4_MTP_PAIR_TAIL=1` turns it on.
    static let pairTail: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()

    /// The same BF16 bits, ready only once `root` is: an integer sum with zero,
    /// since adding a floating zero would turn -0 into +0.
    static func bits(_ x: MLXArray, behind root: MLXArray) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 3, x.dim(2) % 2 == 0 else { return nil }
        return ids(x.view(dtype: .int32), behind: root).view(dtype: .bfloat16)
    }

    /// The same ids, ready only once `root` is.
    static func ids(_ ids: MLXArray, behind root: MLXArray) -> MLXArray {
        ids + root.reshaped([-1])[0 ..< 1].asType(.int32) * Int32(0)
    }

    /// Run `ids(_:behind:)` once at load: with the default twenty early layers
    /// nothing else builds its small integer kernels before the first use.
    static func warmPairFill() {
        _ = pairLeadShare
        _ = pairLast
        guard enabledByEnvironment, adjacentLayers > 0,
            pairTail || pairLeadLayers > 0
                || (CBv2MTPCopyPrefixScope.pairFillLayers > 0
                    && CBv2MTPCopyPrefixScope.pairFillAfterVerify)
        else { return }
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        try? withError { fault in
            // The pair lead waits for the BF16 output of layer 38.
            for type in [DType.int32, .uint32] + (pairLeadLayers > 0 ? [.bfloat16] : []) {
                let root = MLXArray([Int32(5), 6, 7, 8]).asType(type)
                eval(root)
                eval(ids(tokens, behind: root))
            }
            try fault.check()
        }
    }

    /// Longest prefix without an attention layer.
    static let recurrentOnlyLayers = 3

    /// A paired pass also runs the first layers of the next two copied windows,
    /// behind its own result (or beside it, `pairLeadBeside`), for the pass after
    /// next (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD`, default 21, 1 to `maximumPairLead`
    /// layers; 0: off, and `pairFillLayers` fills the gap of the short round
    /// instead). From 4 on the lead holds attention layers (layer 3, 7, ...),
    /// whose K/V go two and three windows past the frontier. Mechanism and
    /// original 19-layer default by ArthurOstapenko (948da374, 2e3b1fe9).
    static let pairLeadLayers: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD"]?
                .trimmingCharacters(in: .whitespacesAndNewlines)
        else { return 19 }
        guard let count = Int(raw), (1 ... maximumPairLead).contains(count) else { return 0 }
        return count
    }()

    /// The deepest pair lead: it never reaches the paired window's last layers.
    static let maximumPairLead = 30

    /// The last n layers of the pair lead start behind the result of the short
    /// round, in which the GPU otherwise waits for the host, and not beside that
    /// round (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE=1` or `2`; defaults to one
    /// when some layers wait for the paired round, otherwise zero). At least one
    /// layer stays early. Any other value is 0.
    static let pairLeadLate: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let count = Int(raw)
        else { return pairLeadLayers > 1 && pairLeadBesideLayers < pairLeadLayers ? 1 : 0 }
        return count > 0 && count < pairLeadLayers ? count : 0
    }()

    /// The pair lead's early layers start beside the paired round in flight,
    /// in their own command buffers on the same queue, instead of behind its
    /// result (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_BESIDE=E`; 18 of 21 by default). Their
    /// inputs are the paired window's states of the lead layers, which the
    /// previous lead (or this round's own early layers) staged, so nothing but
    /// the order of submission puts them after the round. Late layers
    /// (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE`) default to one if the lead has more
    /// than one layer and some wait for the result. Any late layers
    /// still wait for the short round's result.
    ///
    /// `=E` (a number): only layers 0..<E start beside the round; the next ones
    /// up to the late layers wait for the round's result (the gap after the
    /// long round), so both gaps stay filled and the layers past them run
    /// beside. `on` / `true` / `yes`: every early layer beside (E = all; the
    /// late default is then 0). Note that `=1` means one layer from this
    /// version on.
    static let pairLeadBesideLayers: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_BESIDE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return max(0, pairLeadLayers - 2) }
        if ["true", "yes", "on", "all"].contains(raw) { return Int.max }
        return max(0, Int(raw) ?? 0)
    }()
    static var pairLeadBeside: Bool { pairLeadBesideLayers > 0 }

    /// Woven lead (`CBv2MTPCopyPrefixScope.pairLeadWeave`): the round's layer
    /// after which the lead's layer 0 is built
    /// (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE_START`, a model layer index;
    /// default: the round's first layer), and how many of the round's layers
    /// go between two of the lead's (`..._WEAVE_EVERY`, default 3 at depth 21, otherwise 2).
    /// Only the lead's beside layers (`pairLeadBesideLayers`) are woven.
    static let pairLeadWeaveStart: Int? = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE_START"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let value = Int(raw), value >= 0
        else { return nil }
        return value
    }()
    static let pairLeadWeaveEvery: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE_EVERY"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let value = Int(raw), value >= 1
        else { return 2 }
        return value
    }()

    /// The woven lead of the paired round just built, for the engine's lead
    /// step after the round (`cbv2BuildMTPPairLead`).
    nonisolated(unsafe) static var wovenLead: Qwen4ExpPairLeadBuild?

    /// `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MARK=1`: every submission of a lead
    /// layer carries one tiny launch named `qwen4_pair_lead_mark`, so that a
    /// GPU trace of command buffers (start, end, kernel names) tells the
    /// lead's buffers from the round's. Timing diagnostics only; no value of
    /// the model depends on it.
    static let leadMarkEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MARK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()
    private static let leadMarkKernel = MLXFast.metalKernel(
        name: "qwen4_pair_lead_mark", inputNames: ["x"], outputNames: ["y"],
        source: """
            if (thread_position_in_grid.x == 0) {
              y[0] = T(x[0]);
            }
            """)

    /// The mark launch for lead layer `layer`, or nothing.
    static func leadMarks(_ layer: Int) -> [MLXArray] {
        guard leadMarkEnabled else { return [] }
        let x = MLXArray([Int32(layer)])
        return leadMarkKernel(
            [x], template: [("T", DType.int32)], grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[1]], outputDTypes: [.int32])
    }

    /// A lead deeper than 3 layers only once the current copy has held for
    /// this many pairs in a row (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_HELD`, default
    /// 2; 0: always). Until then, and again after any break, the lead is the
    /// three-layer one in the two gaps, as with `DARKBLOOM_QWEN4_MTP_PAIR_LEAD=3`.
    static let pairLeadHeldPairs: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_HELD"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let count = Int(raw), count >= 0
        else { return 2 }
        return count
    }()

    /// Pairs held in a row by the current request (a pair held: the lead
    /// behind it was adopted, so both its windows were accepted whole).
    nonisolated(unsafe) private static var streak: (request: CBv2RequestID, held: Int)?
    /// Per request: leads built and adopted by depth.
    nonisolated(unsafe) private static var leadCounts:
        (request: CBv2RequestID, built: [Int: Int], adopted: [Int: Int])?
    private static let statsEnabled: Bool =
        logEnabled
        || ["1", "true", "yes", "on"].contains(
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_STATS"]?.lowercased() ?? "")
    nonisolated(unsafe) private static var exitHook = false

    /// The depth of the next lead for `request`.
    static func pairLeadDepth(for request: CBv2RequestID) -> Int {
        guard pairLeadLayers > recurrentOnlyLayers else { return pairLeadLayers }
        if pairLeadMatch > 0 {
            // The copy's backward match, read by the drafter for this lead's
            // windows just before (`noteLeadMatch`); none known: shallow.
            let match = leadMatch.flatMap {
                $0.request == nil || $0.request == request ? $0.length : nil
            }
            leadMatch = nil
            return (match ?? 0) >= pairLeadMatch ? pairLeadLayers : recurrentOnlyLayers
        }
        guard pairLeadHeldPairs > 0 else { return pairLeadLayers }
        let held = streak.map { $0.request == request ? $0.held : 0 } ?? 0
        return held >= pairLeadHeldPairs ? pairLeadLayers : recurrentOnlyLayers
    }

    /// Deep lead by the copy's backward match instead of held pairs
    /// (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MATCH=M`, default 0: off, then
    /// `pairLeadHeldPairs` decides): a lead is deep when the newest committed
    /// tokens match the copy source over at least M tokens (the matcher's
    /// `enterMatch` is 12, its cap 64). A copy enters at 12 to 15 and gains a
    /// token per token it holds, so M = 16 says "past its first window"
    /// without waiting for a whole pair. Replay on the 18 recorded texts
    /// (research note in the hand-over): M = 16 ahead of HELD = 1 and 2.
    static let pairLeadMatch: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_LEAD_MATCH"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let value = Int(raw)
        else { return 28 }
        return max(0, value)
    }()

    /// The backward match the drafter read for the next lead's windows.
    nonisolated(unsafe) private static var leadMatch: (request: CBv2RequestID?, length: Int)?

    /// Called by the copy matcher when it predicts a window two or more
    /// windows ahead (the pair lead's): the match length behind that copy.
    static func noteLeadMatch(_ length: Int) {
        guard pairLeadMatch > 0 else { return }
        leadMatch = (nil, length)
    }

    /// A lead of `request` was adopted (`held`) or a window that a lead or a
    /// pair stood on was not.
    static func recordPairLead(_ request: CBv2RequestID, held: Bool) {
        let before = streak.map { $0.request == request ? $0.held : 0 } ?? 0
        streak = (request, held ? before + 1 : 0)
    }

    static func countPairLead(_ request: CBv2RequestID, depth: Int, adopted: Bool) {
        guard statsEnabled else { return }
        if leadCounts?.request != request {
            flushPairLeadCounts()
            leadCounts = (request, [:], [:])
            if !exitHook {
                exitHook = true
                atexit { Qwen4ExpCopyPrefix.flushPairLeadCounts() }
            }
        }
        if adopted {
            leadCounts?.adopted[depth, default: 0] += 1
        } else {
            leadCounts?.built[depth, default: 0] += 1
        }
    }

    /// One line per request: leads built, adopted and dropped (built but not
    /// adopted, the last one possibly still pending) by depth.
    static func flushPairLeadCounts() {
        guard let counts = leadCounts else { return }
        leadCounts = nil
        let parts = counts.built.keys.sorted().map { depth -> String in
            let built = counts.built[depth] ?? 0
            let adopted = counts.adopted[depth] ?? 0
            return "depth \(depth): built \(built) adopted \(adopted) dropped \(built - adopted)"
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-pair-lead-stats] request \(counts.request) \(parts.joined(separator: "; "))\n"
                    .utf8))
    }

    /// The pair lead's layers 0 and 1 (the PLE layer) share the DeltaNet input
    /// projection, step and output projection of their two windows as layer 2
    /// does: the same paired launches (`pairedInputs`, `qwen4PairStep`,
    /// `pairOutput`, each checked at load) on the mixers each window makes
    /// alone (layer 1: after both windows' PLE additions). After
    /// patternrecognition9-del (e78dde45). Kill:
    /// `DARKBLOOM_QWEN4_MTP_PAIR_LEAD_SHARE=0`.
    static let pairLeadShare: Bool = {
        let on = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_LEAD_SHARE")
        if enabledByEnvironment, adjacentLayers > 0, pairLeadLayers > 0 {
            let msg =
                on
                ? "[qwen4-pair] lead layers 0 and 1 share their DeltaNet projections and step\n"
                : "[qwen4-pair] lead layers 0 and 1 per window (DARKBLOOM_QWEN4_MTP_PAIR_LEAD_SHARE=0)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }
        return on
    }()
    nonisolated(unsafe) private static var sharedLeadLayers: Set<Int> = []

    /// One line the first time lead layer `layer` (0 or 1) ran on the shared
    /// launches.
    static func notePairLeadShare(layer: Int) {
        guard !sharedLeadLayers.contains(layer) else { return }
        sharedLeadLayers.insert(layer)
        FileHandle.standardError.write(
            Data("[qwen4-pair-lead] layer \(layer) shared its DeltaNet launches (first use)\n".utf8)
        )
    }

    /// Half of the model's 40 layers, the limit set for this work.
    static let maximumLayers = 20

    /// Default 20: on an M5 Max 16 and 20 are 3.8 % and 4.5 % faster than 12 on
    /// copied text once the pages are untracked (`tracksPages`). 2 and 3 are the
    /// prefixes before the first attention layer. 4 to 20 include attention
    /// layers, which write K/V past the frontier of the window in flight.
    static let layerCount: Int = {
        if let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LAYERS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let parsed = Int(raw), (2 ... maximumLayers).contains(parsed)
        {
            return parsed
        }
        return 20
    }()

    /// Start behind the verify pass in flight, not beside it. Default for
    /// prefixes without attention layers, which only fill the idle gap; longer
    /// ones run beside the pass.
    static let afterVerify: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_AFTER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw, !raw.isEmpty else { return layerCount <= recurrentOnlyLayers }
        return !["0", "false", "no", "off"].contains(raw)
    }()

    /// Prefixes with attention layers: the last attention layer (and what
    /// follows it) waits for the end of the pass in flight, to run in the gap
    /// in which the host reads that pass back (`..._TAIL=0`: it does not wait).
    static let tailAfterVerify: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Prefixes with attention layers: submit after every n-th layer while the
    /// rest is built (`..._STRIDE`, default 2; 0: one submission at the end).
    static let submitStride: Int = {
        guard
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_STRIDE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), let parsed = Int(raw), parsed >= 0
        else { return 2 }
        return parsed
    }()

    /// Evaluate a layer's recurrent states with the submission that runs the
    /// layer, not with the window's last roots (`..._EARLY_STATES=0`: as before).
    /// Layer 1's small PLE state feeds nothing else in its own window, so it
    /// used to be computed in the window's LAST command buffer. The next early
    /// window starts with that layer: whenever that last buffer was still
    /// running, its first buffer had to wait, and the GPU then ran it behind the
    /// whole pass instead of beside it, round after round.
    nonisolated(unsafe) static var earlyStates: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_EARLY_STATES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `..._CHECK=1`: never adopt; run the ordinary pass and compare everything
    /// an adoption would have used with it, bit for bit. Not for timing.
    static let checkEnabled: Bool =
        checkFault != nil
        || ["1", "true", "yes", "on"].contains(checkSetting)

    /// `..._CHECK=lead`: adopt every window as usual except pair leads, which
    /// are compared bit for bit with the ordinary pass instead (the first window
    /// through this check, the second against the paired window that pass then
    /// starts from layer 0). Not for timing.
    static let leadCheckEnabled: Bool = checkSetting == "lead"

    private static let checkSetting: String =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_CHECK"]?
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""

    /// Check mode with a planted fault, to show that the check can fail
    /// (`..._CHECK=fault-kv`, `fault-index`, `fault-state`: the lowest bit of
    /// one early value flipped before the comparison; `fault-token`: the early
    /// layers really run on another last token; `fault-kv-last`,
    /// `fault-index-last`: on the window's last attention view, layer 39's for a
    /// paired window of all layers; `fault-residual`: on the residual after
    /// the window's last layer). Never adopts, as any check.
    static let checkFault: String? =
        [
            "fault-kv", "fault-index", "fault-state", "fault-token", "fault-kv-last",
            "fault-index-last", "fault-residual",
        ].contains(checkSetting)
        ? String(checkSetting.dropFirst("fault-".count)) : nil

    static let logEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()

    private static let statsLock = NSLock()
    nonisolated(unsafe) private static var builtCount = 0
    nonisolated(unsafe) private static var adoptedCount = 0
    nonisolated(unsafe) private static var missedCount = 0
    /// Built with fewer layers than asked for: an attention layer could not run ahead.
    nonisolated(unsafe) private static var shortCount = 0

    /// A prefix given up while it was built: an attention layer left the direct path.
    static func recordAbandoned() {
        FileHandle.standardError.write(
            Data("[qwen4-copy-prefix] ERROR: abandoned an early window while building it\n".utf8))
    }

    static func recordBuilt(layers: Int = 2, attentionLayers: Int = 0) {
        let snap = statsLock.withLock { () -> (Int, Int, Int) in
            builtCount += 1
            if layers < (CBv2MTPCopyPrefixScope.fillLayers ?? layerCount) { shortCount += 1 }
            return (builtCount, adoptedCount, missedCount)
        }
        if logEnabled {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-copy-prefix] built=\(snap.0) adopted=\(snap.1) missed=\(snap.2) "
                        + "layers=\(layers) attention=\(attentionLayers) "
                        + "short=\(statsLock.withLock { shortCount })\n").utf8))
        }
    }

    static func recordAdopted() {
        let snap = statsLock.withLock { () -> (Int, Int, Int) in
            adoptedCount += 1
            return (builtCount, adoptedCount, missedCount)
        }
        if logEnabled {
            FileHandle.standardError.write(
                Data(
                    "[qwen4-copy-prefix] built=\(snap.0) adopted=\(snap.1) missed=\(snap.2)\n".utf8)
            )
        }
    }

    static func recordMissed() {
        let snap = statsLock.withLock { () -> (Int, Int, Int) in
            missedCount += 1
            return (builtCount, adoptedCount, missedCount)
        }
        if logEnabled {
            FileHandle.standardError.write(
                Data(
                    "[qwen4-copy-prefix] built=\(snap.0) adopted=\(snap.1) missed=\(snap.2)\n".utf8)
            )
        }
    }

    static func snapshot() -> (built: Int, adopted: Int, missed: Int) {
        statsLock.withLock { (builtCount, adoptedCount, missedCount) }
    }

    static func resetCounters() {
        statsLock.withLock {
            builtCount = 0
            adoptedCount = 0
            missedCount = 0
            shortCount = 0
        }
    }
}

/// The second window of a pair lead: its first layers, computed with the
/// first window's, to continue as the paired window of a later pass.
final class Qwen4ExpPairLeadLane {
    let tokens: [Int]
    let position: Int
    let ids: MLXArray
    let residual: Qwen4ExpDecoderLayer.Residual
    let evaluation: CBv2RecurrentStateEvaluation
    let leadIndices: [Int]
    let laneIndices: [Int]
    let completed: Int
    /// Layers `completed ..< total` are still to be built (`finishPairLead`),
    /// with the first window's ids.
    let late: (firstIds: MLXArray, total: Int)?
    /// This window's views of the attention layers among its first `completed`
    /// layers, in order: each behind the first window's view of that layer.
    let views: [PagedLayerCache]

    init(
        tokens: [Int], position: Int, ids: MLXArray, residual: Qwen4ExpDecoderLayer.Residual,
        evaluation: CBv2RecurrentStateEvaluation, leadIndices: [Int], laneIndices: [Int],
        completed: Int, late: (firstIds: MLXArray, total: Int)? = nil,
        views: [PagedLayerCache] = []
    ) {
        self.late = late
        self.views = views
        self.tokens = tokens
        self.position = position
        self.ids = ids
        self.residual = residual
        self.evaluation = evaluation
        self.leadIndices = leadIndices
        self.laneIndices = laneIndices
        self.completed = completed
    }
}

/// A pair lead built in pieces (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_WEAVE`): its
/// early layers inside the paired round's forward, the rest after the round.
final class Qwen4ExpPairLeadBuild {
    let requestID: CBv2RequestID
    let first: [Int]
    let second: [Int]
    var firstIds: MLXArray
    var secondIds: MLXArray
    let firstPosition: Int
    let total: Int
    let count: Int
    let beside: Int
    let leadIndices: [Int]
    let laneIndices: [Int]
    let totalIndices: [Int]
    let firstState: CBv2RecurrentStateEvaluation
    let secondState: CBv2RecurrentStateEvaluation
    /// The paired window's states (its lane's `second`, later its prefix's).
    let source: CBv2RecurrentStateEvaluation
    let sortMinimumAssignments: Int?
    var a: Qwen4ExpDecoderLayer.Residual
    var b: Qwen4ExpDecoderLayer.Residual
    var views: (first: [PagedLayerCache], second: [PagedLayerCache]) = ([], [])
    /// Layers built.
    var done = 0
    /// Views of the first window joined into the page group's write chain.
    var joined = 0
    var seeded: Set<Int> = []
    var failed = false
    var submits = true
    /// The round's layer after which each woven layer was built (log).
    var woven: [Int] = []

    init(
        requestID: CBv2RequestID, first: [Int], second: [Int], firstIds: MLXArray,
        secondIds: MLXArray, firstPosition: Int, total: Int, count: Int, beside: Int,
        leadIndices: [Int], laneIndices: [Int], totalIndices: [Int],
        firstState: CBv2RecurrentStateEvaluation, secondState: CBv2RecurrentStateEvaluation,
        source: CBv2RecurrentStateEvaluation, sortMinimumAssignments: Int?,
        a: Qwen4ExpDecoderLayer.Residual, b: Qwen4ExpDecoderLayer.Residual
    ) {
        self.requestID = requestID
        self.first = first
        self.second = second
        self.firstIds = firstIds
        self.secondIds = secondIds
        self.firstPosition = firstPosition
        self.total = total
        self.count = count
        self.beside = beside
        self.leadIndices = leadIndices
        self.laneIndices = laneIndices
        self.totalIndices = totalIndices
        self.firstState = firstState
        self.secondState = secondState
        self.source = source
        self.sortMinimumAssignments = sortMinimumAssignments
        self.a = a
        self.b = b
    }
}

final class Qwen4ExpSpeculativeVerifyPrefix: CBv2MTPSpeculativeVerifyPrefix {
    let owner: Qwen4ExpTextModelInner
    let requestID: CBv2RequestID
    let expectedTokens: [Int]
    let expectedPosition: Int
    let layerIndices: [Int]
    let stateIndices: [Int]
    let residual: Qwen4ExpDecoderLayer.Residual
    let detachedEvaluation: CBv2RecurrentStateEvaluation
    let sortMinimumAssignments: Int?
    let hcWindowActive: Bool
    let verifyTile8Active: Bool
    let stream: MLX.Stream
    let evaluationRoots: [MLXArray]
    /// The caches the prefix's attention layers ran on, in layer order.
    let attentionViews: [PagedLayerCache]
    let attentionChain: PagedLayerCache.AheadChain?

    var isAdjacent = false
    var opensPair = false
    /// Materialized final residual (`[1, 4, 8192]` BF16) and greedy head picks
    /// computed alongside Window A when the paired 8-row NAX head ran.
    var materializedResidual: MLXArray?
    var pickedHead: (tokens: MLXArray, nonFinite: MLXArray, limit: Int)?
    /// The second window of a pair lead (`buildPairLead`).
    var lead: Qwen4ExpPairLeadLane?
    var carriesPairLead: Bool { lead != nil }
    var awaitsLateLayers: Bool { lead?.late != nil }
    var pairLead: (any CBv2MTPSpeculativeVerifyPrefix)?
    var layerCount: Int { layerIndices.count }
    static let fillerMissHolds =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_FILL_HOLDS"] == "1"
    var isFiller: Bool {
        !Self.fillerMissHolds && !isAdjacent
            && (lead != nil || layerCount <= CBv2MTPCopyPrefixScope.pairFillLayers)
    }

    init(
        owner: Qwen4ExpTextModelInner,
        requestID: CBv2RequestID,
        expectedTokens: [Int],
        expectedPosition: Int,
        layerIndices: [Int],
        stateIndices: [Int],
        residual: Qwen4ExpDecoderLayer.Residual,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        hcWindowActive: Bool,
        verifyTile8Active: Bool,
        stream: MLX.Stream,
        evaluationRoots: [MLXArray],
        attentionViews: [PagedLayerCache] = [],
        attentionChain: PagedLayerCache.AheadChain? = nil
    ) {
        self.owner = owner
        self.requestID = requestID
        self.expectedTokens = expectedTokens
        self.expectedPosition = expectedPosition
        self.layerIndices = layerIndices
        self.stateIndices = stateIndices
        self.residual = residual
        self.detachedEvaluation = detachedEvaluation
        self.sortMinimumAssignments = sortMinimumAssignments
        self.hcWindowActive = hcWindowActive
        self.verifyTile8Active = verifyTile8Active
        self.stream = stream
        self.evaluationRoots = evaluationRoots
        self.attentionViews = attentionViews
        self.attentionChain = attentionChain
    }
}

/// `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_CHECK=1`: one eligible early window against
/// the ordinary pass over the same layers. Not for timing. Nothing is evaluated
/// while the pass is built: waiting there would finish the pass's first layers
/// before the next early window starts, and a missing order between the two could
/// never show. The pairs are kept and compared when the next window is checked
/// (the last one of a process is reported as not compared). Every comparison
/// prints running totals per kind; a run that compared nothing prints nothing.
final class Qwen4ExpCopyPrefixCheck {
    let staged: Qwen4ExpSpeculativeVerifyPrefix
    private let earlyKV: [[MLXArray]]
    /// The previous window's comparison, run once its pass is over.
    nonisolated(unsafe) private static var waiting: (() -> Void)?

    private static let kinds = ["residual", "state", "kv", "index", "cursor", "joint"]
    /// Joint launches of two windows against one launch a window, on the live
    /// inputs of both; compared together with the next window's pairs.
    nonisolated(unsafe) private static var joints:
        [(detail: String, joint: [MLXArray], apart: [MLXArray])] = []

    static func recordJoint(_ detail: String, _ joint: [MLXArray], _ apart: [MLXArray]) {
        joints.append((detail, joint, apart))
    }
    nonisolated(unsafe) private static var windows = 0
    nonisolated(unsafe) private static var totals:
        [String: (arrays: Int, values: Int, differing: Int)] = [:]

    init(_ staged: Qwen4ExpSpeculativeVerifyPrefix, earlyKV taken: [[MLXArray]]? = nil) {
        self.staged = staged
        Self.waiting?()
        Self.waiting = nil
        // The gathers are copies. They join the pages' write chain, so they read
        // before the ordinary pass below writes there.
        earlyKV = taken ?? Self.storedKV(staged.attentionViews)
    }

    /// The K/V that windows computed ahead on `views` wrote, copied now.
    static func storedKV(_ views: [PagedLayerCache]) -> [[MLXArray]] {
        views.map { view in
            let window = view.aheadWindow!
            return view.storedKVForCheck(start: window.frontier, count: window.width)
        }
    }

    /// `arrays` with the lowest bit of the first array's middle element flipped
    /// where this process plants a fault of that kind.
    private static func planted(_ kind: String, _ arrays: [MLXArray]?) -> [MLXArray]? {
        guard Qwen4ExpCopyPrefix.checkFault == kind, var arrays, let first = arrays.first else {
            return arrays
        }
        let bits: DType = first.dtype.size == 2 ? .uint16 : .uint32
        let flat = contiguous(first).view(dtype: bits).reshaped([-1])
        let at = (MLXArray(0 ..< flat.size) .== MLXArray(flat.size / 2)).asType(bits)
        arrays[0] = (flat ^ at).reshaped(first.shape).view(dtype: first.dtype)
        return arrays
    }

    private static func note(_ kind: String, _ detail: String, values: Int, differing: Int) {
        var total = totals[kind] ?? (0, 0, 0)
        total.arrays += 1
        total.values += values
        total.differing += differing
        totals[kind] = total
        if differing > 0 {
            FileHandle.standardError.write(
                Data(
                    "[qwen4-copy-prefix-check] DIFFERENT \(kind) \(detail): \(differing) of \(values)\n"
                        .utf8))
        }
    }

    private static func arrays(
        _ kind: String, _ detail: String, _ early: [MLXArray]?, _ late: [MLXArray]?
    ) {
        guard let early, let late, early.count == late.count, !early.isEmpty else {
            return note(kind, detail + " (missing)", values: 1, differing: 1)
        }
        for (index, (stored, b)) in zip(early, late).enumerated() {
            let name = "\(detail)[\(index)]"
            // The second window of a paired step keeps the tape of all eight
            // steps (kaankolcu's lazy state); its own four are the last ones.
            var a = stored
            if a.ndim == b.ndim, a.ndim >= 2, a.dim(1) == 8, b.dim(1) == 4,
                a.shape.dropFirst(2) == b.shape.dropFirst(2)
            {
                a = a[0..., 4 ..< 8]
            }
            guard a.shape == b.shape, a.dtype == b.dtype, a.size > 0 else {
                note(
                    kind, name + " \(a.shape) \(a.dtype) / \(b.shape) \(b.dtype)", values: 1,
                    differing: 1)
                continue
            }
            let bits: DType = a.dtype.size == 2 ? .uint16 : a.dtype.size == 4 ? .uint32 : .uint8
            // Contiguous copies: a view of a strided slice would reread its parent.
            let x = contiguous(a).view(dtype: bits)
            let y = contiguous(b).view(dtype: bits)
            let differing = (x .!= y).asType(.int32).sum().item(Int.self)
            note(kind, name, values: x.size, differing: differing)
        }
    }

    private static func parts(_ residual: Qwen4ExpDecoderLayer.Residual) -> [MLXArray] {
        switch residual {
        case .hidden(let hidden): return [hidden]
        case .pending(let branch, let hyper, let injection): return [branch, hyper, injection]
        }
    }

    /// `laneViews`: the early windows ran two or more windows past the
    /// frontier, and the ordinary pass ran the same window as its paired one,
    /// on these views (one an attention layer): compare against those instead
    /// of the caches.
    func compare(
        residual: Qwen4ExpDecoderLayer.Residual, recurrentState: CBv2RecurrentStateEvaluation,
        caches: [any CBv2AttendingLayerCache], laneViews: [PagedLayerCache]? = nil
    ) {
        // Take every array of both sides now; look at values later.
        typealias Pair = (kind: String, detail: String, early: [MLXArray]?, late: [MLXArray]?)
        var pairs: [Pair] = [
            (
                "residual", "after layer \(staged.layerCount - 1)",
                Self.planted("residual", Self.parts(staged.residual)), Self.parts(residual)
            )
        ]
        for index in staged.stateIndices {
            let early = staged.detachedEvaluation.replayStageArrays(modelLayerIndex: index)
            pairs.append(
                (
                    "state", "layer \(index)",
                    index == staged.stateIndices.last ? Self.planted("state", early) : early,
                    recurrentState.replayStageArrays(modelLayerIndex: index)
                ))
        }
        var hosts: [(detail: String, early: [Int32], late: [Int32])] = []
        // Planted faults: the first view, or (`-last`) the last one.
        let lastView = staged.attentionViews.count - 1
        func plant(_ kind: String, _ index: Int, _ arrays: [MLXArray]?) -> [MLXArray]? {
            let first = index == 0 ? Self.planted(kind, arrays) : arrays
            return index == lastView ? Self.planted(kind + "-last", first) : first
        }
        for (index, view) in staged.attentionViews.enumerated() {
            let window = view.aheadWindow!
            let lane = laneViews.flatMap { index < $0.count ? $0[index] : nil }
            if laneViews != nil, lane == nil {
                pairs.append(("kv", "attention \(index) (no lane view)", nil, nil))
                continue
            }
            let cache = lane ?? (caches[index] as! PagedLayerCache)
            let range = window.frontier ..< window.frontier + window.width
            pairs.append(
                (
                    "kv", "attention \(index)", plant("kv", index, earlyKV[index]),
                    cache.storedKVForCheck(start: window.frontier, count: window.width)
                ))
            let rows = window.indexWindow.map { [$0.rawKeys, $0.positions] }
            let lateRows: [MLXArray]?
            if let lane {
                lateRows = lane.aheadWindow?.indexWindow.map { [$0.rawKeys, $0.positions] }
            } else {
                lateRows = cache.qwen4IndexKeys.flatMap { keys in
                    cache.qwen4IndexPositionIds.map {
                        [keys[0..., range, 0...], $0[0..., range]]
                    }
                }
            }
            pairs.append(
                (
                    "index", "attention \(index)", plant("index", index, rows), lateRows
                ))
            let early = view.rowStateForCheck
            let late = cache.rowStateForCheck
            pairs.append(
                ("cursor", "attention \(index) rope offsets", [early.device], [late.device]))
            let host: (Int, [Int32], [Int32]) -> [Int32] = { [Int32($0)] + $1 + $2 }
            hosts.append(
                (
                    "attention \(index) host state", host(early.offset, early.host, early.table),
                    host(late.offset, late.host, late.table)
                ))
        }
        let layers = staged.layerCount
        let attention = staged.attentionViews.count
        let joints = Self.joints
        Self.joints = []
        Self.waiting = {
            for joint in joints { Self.arrays("joint", joint.detail, joint.joint, joint.apart) }
            for pair in pairs { Self.arrays(pair.kind, pair.detail, pair.early, pair.late) }
            for host in hosts {
                Self.note(
                    "cursor", host.detail, values: max(host.early.count, host.late.count),
                    differing: host.early == host.late
                        ? 0
                        : max(
                            1, zip(host.early, host.late).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) })
                )
            }
            Self.report(layers: layers, attention: attention)
        }
    }

    private static func report(layers: Int, attention: Int) {
        Self.windows += 1
        let all = Self.totals.values.reduce((0, 0, 0)) {
            ($0.0 + $1.arrays, $0.1 + $1.values, $0.2 + $1.differing)
        }
        let split = Self.kinds.map { kind -> String in
            let total = Self.totals[kind] ?? (0, 0, 0)
            return "\(kind)=\(total.arrays)/\(total.values)/\(total.differing)"
        }.joined(separator: " ")
        FileHandle.standardError.write(
            Data(
                ("[qwen4-copy-prefix-check] windows=\(Self.windows) layers=\(layers) "
                    + "attention=\(attention) arrays=\(all.0) values=\(all.1) "
                    + "differing=\(all.2) | \(split) (arrays/values/differing)\n").utf8))
    }
}

extension Qwen4ExpTextModel: CBv2MTPCopyPrefixTargetProviding {
    package var cbv2MTPCopyPrefixEnabled: Bool {
        Qwen4ExpCopyPrefix.enabledByEnvironment
            && configuration.modelType.hasPrefix("qwen4_moe")
            && !mmapPLE
    }

    package var cbv2MTPCopyPrefixStateIndices: [Int] {
        guard !mmapPLE else { return [] }
        return model.copyPrefixStateIndices()
    }

    package var cbv2MTPCopyPrefixAttends: Bool {
        cbv2MTPCopyPrefixEnabled
            && Qwen4ExpCopyPrefix.layerCount > Qwen4ExpCopyPrefix.recurrentOnlyLayers
    }

    package func cbv2BuildMTPCopyVerifyPrefix(
        requestID: CBv2RequestID,
        tokens: [Int],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray?,
        caches: [any CBv2AttendingLayerCache]
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        guard Qwen4ExpCopyPrefix.enabledByEnvironment,
            configuration.modelType.hasPrefix("qwen4_moe"),
            !mmapPLE,
            (2 ... 6).contains(tokens.count)
        else { return nil }
        var tokenIDs: [Int32] = []
        tokenIDs.reserveCapacity(tokens.count)
        for token in tokens {
            guard let id = Int32(exactly: token), id >= 0 else { return nil }
            tokenIDs.append(id)
        }
        if Qwen4ExpCopyPrefix.checkFault == "token" { tokenIDs[tokenIDs.count - 1] ^= 1 }
        var inputIds = MLXArray(tokenIDs).reshaped([1, tokens.count])
        // Without a data dependency the GPU runs these layers beside the middle
        // of the verify pass in flight, and still idles while the host reads
        // that pass back. Adding zero times its last output keeps the ids and
        // makes the layers start when that pass ends, inside the idle time.
        let behind =
            CBv2MTPCopyPrefixScope.fillLayers == nil
            ? Qwen4ExpCopyPrefix.afterVerify : CBv2MTPCopyPrefixScope.pairFillAfterVerify
        if behind, let after {
            inputIds = Qwen4ExpCopyPrefix.ids(inputIds, behind: after)
        }
        return withVerifyWindow(inputIds) {
            model.buildSpeculativeCopyVerifyPrefix(
                requestID: requestID, tokens: tokens, inputIds: inputIds,
                expectedPosition: expectedPosition, detachedEvaluation: detachedEvaluation,
                sortMinimumAssignments: sortMinimumAssignments, after: after, caches: caches)
        }
    }

    package var cbv2MTPPairLeadLayers: Int {
        cbv2MTPCopyPrefixEnabled && Qwen4ExpCopyPrefix.adjacentLayers > 0
            ? Qwen4ExpCopyPrefix.pairLeadLayers : 0
    }

    package func cbv2BuildMTPPairLead(
        requestID: CBv2RequestID,
        first: [Int],
        second: [Int],
        source: any CBv2MTPSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        guard cbv2MTPPairLeadLayers > 0, first.count == 4, second.count == 4,
            let source = source as? Qwen4ExpSpeculativeVerifyPrefix, source.isAdjacent
        else { return nil }
        // Both windows' ids depend on `after`, so no layer of either runs beside
        // the pass in flight; with `pairLeadBeside` they do not, and the lead
        // starts as soon as the queue lets it.
        // Deep only once the copy has held (`pairLeadHeldPairs`); a shallow
        // lead keeps to the gaps.
        let total = Qwen4ExpCopyPrefix.pairLeadDepth(for: requestID)
        let beside =
            Qwen4ExpCopyPrefix.pairLeadBeside && total > Qwen4ExpCopyPrefix.recurrentOnlyLayers
        func ids(_ tokens: [Int]) -> MLXArray? {
            guard tokens.allSatisfy({ (0 ..< configuration.vocabularySize).contains($0) })
            else { return nil }
            var values = tokens.map { Int32($0) }
            if Qwen4ExpCopyPrefix.checkFault == "token" { values[values.count - 1] ^= 1 }
            let plain = MLXArray(values).reshaped([1, values.count])
            return beside ? plain : Qwen4ExpCopyPrefix.ids(plain, behind: after)
        }
        // A lead woven into the round (`pairLeadWeave`) is finished here, never
        // built a second time: its writes may still be in flight.
        if CBv2MTPCopyPrefixScope.pairLeadWeave, let build = Qwen4ExpCopyPrefix.wovenLead {
            Qwen4ExpCopyPrefix.wovenLead = nil
            guard build.requestID == requestID, build.first == first, build.second == second,
                build.firstPosition == source.expectedPosition + 4
            else {
                model.joinWovenLead(build)
                return nil
            }
            return withVerifyWindow(build.firstIds) {
                model.continueWovenLead(build, source: source, after: after)
            }
        }
        guard let firstIds = ids(first), let secondIds = ids(second) else { return nil }
        return withVerifyWindow(firstIds) {
            model.buildPairLead(
                requestID: requestID, first: first, firstIds: firstIds, second: second,
                secondIds: secondIds, source: source,
                sortMinimumAssignments: sortMinimumAssignments,
                total: total, hold: beside ? after : nil)
        }
    }
}

extension Qwen4ExpTextModel {
    package func cbv2FinishMTPPairLead(
        _ lead: any CBv2MTPSpeculativeVerifyPrefix, after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        guard let early = lead as? Qwen4ExpSpeculativeVerifyPrefix,
            let ids = early.lead?.late?.firstIds
        else { return nil }
        return withVerifyWindow(ids) { model.finishPairLead(early, behind: after) }
    }
}

extension Qwen4ExpModel: CBv2MTPCopyPrefixTargetProviding {
    package func cbv2FinishMTPPairLead(
        _ lead: any CBv2MTPSpeculativeVerifyPrefix, after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        languageModel.cbv2FinishMTPPairLead(lead, after: after)
    }

    package var cbv2MTPCopyPrefixEnabled: Bool {
        languageModel.cbv2MTPCopyPrefixEnabled
    }

    package var cbv2MTPCopyPrefixStateIndices: [Int] {
        languageModel.cbv2MTPCopyPrefixStateIndices
    }

    package var cbv2MTPCopyPrefixAttends: Bool { languageModel.cbv2MTPCopyPrefixAttends }

    package func cbv2BuildMTPCopyVerifyPrefix(
        requestID: CBv2RequestID,
        tokens: [Int],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray?,
        caches: [any CBv2AttendingLayerCache]
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        languageModel.cbv2BuildMTPCopyVerifyPrefix(
            requestID: requestID,
            tokens: tokens,
            expectedPosition: expectedPosition,
            detachedEvaluation: detachedEvaluation,
            sortMinimumAssignments: sortMinimumAssignments, after: after, caches: caches)
    }

    package var cbv2MTPPairLeadLayers: Int { languageModel.cbv2MTPPairLeadLayers }

    package func cbv2BuildMTPPairLead(
        requestID: CBv2RequestID,
        first: [Int],
        second: [Int],
        source: any CBv2MTPSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        languageModel.cbv2BuildMTPPairLead(
            requestID: requestID, first: first, second: second, source: source,
            sortMinimumAssignments: sortMinimumAssignments, after: after)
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

extension Qwen4ExpTextModel {
    /// Load-time run of the prompt MoE on this checkpoint's first MoE layer for
    /// the regular and short-tail schedules plus the standard schedule, so the
    /// first-use bit checks of `Qwen4ExpNAXGateUp` settle at load and any
    /// launch failure keeps the stock fallback.
    func preparePromptMoEChecks() {
        guard Qwen4ExpPrefillMoENax.gemmEnabled, let block = model.layers.first?.mlp else { return }
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        let start = DispatchTime.now().uptimeNanoseconds
        // `fast`: with REG_FAST's 32-row tiles where it applies; otherwise
        // the record's run, unchanged.
        // The model's width: the dispatch takes only 2048 (A3B) and declines the rest.
        let hidden = configuration.hiddenSize
        func run(fast: Bool) -> Bool {
            Qwen4ExpPrefillMoERegFast.$prepareOverride.withValue(fast) {
                (try? withError { _ -> Bool in
                    for tokens in [512, 1024, 128] {
                        let values: [Float] = (0 ..< tokens * hidden).map { _ in
                            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                            return Float(Int((state >> 33) % 2001) - 1000) / 500
                        }
                        let x = MLXArray(values).reshaped(1, tokens, hidden).asType(.bfloat16)
                        let result = Qwen4ExpPrefillMoENax.$preparing.withValue(true) {
                            Qwen4ExpSparseMoePrefill.apply(
                                block, x, panels: model.layers.first?.promptPanels)
                        }
                        guard let y = result else { continue }
                        try checkedEval(y)
                    }
                    return true
                }) ?? false
            }
        }
        var ok = run(fast: false)
        // REG_FAST checks and settles its first-use checks whatever its switch says.
        if ok, Qwen4ExpPrefillMoERegFast.prepare(block: block, layers: model.layers),
            !run(fast: true)
        {
            Qwen4ExpPrefillMoERegFast.disable("the load-time prompt MoE run failed")
            ok = run(fast: false)
        }
        if !ok { Qwen4ExpPrefillMoENax.loadFailed = true }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-pfmoe] load-time prompt MoE run (512, 1024, 128 tokens): "
                    + (ok ? "ok" : "ERROR: owned GEMMs off") + String(format: ", %.0f ms\n", ms))
                    .utf8))
    }
}
