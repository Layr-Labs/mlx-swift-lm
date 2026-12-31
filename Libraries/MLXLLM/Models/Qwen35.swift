//
//  Qwen35.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2026/2/9.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

private enum RopeParametersCodingKey: String, CodingKey {
    case ropeParameters = "rope_parameters"
}

public struct Qwen35TextConfiguration: Codable, Sendable {
    var modelType: String = ""
    var hiddenSize: Int = 4096
    var hiddenLayers: Int = 32
    var intermediateSize: Int = 14336
    var attentionHeads: Int = 32
    var kvHeads: Int = 8
    var linearNumValueHeads: Int = 64
    var linearNumKeyHeads: Int = 16
    var linearKeyHeadDim: Int = 192
    var linearValueHeadDim: Int = 128
    var linearConvKernelDim: Int = 4
    var rmsNormEps: Float = 1e-6
    var vocabularySize: Int = 151_936
    var ropeTheta: Float = 100000.0
    var partialRotaryFactor: Float = 0.25
    var maxPositionEmbeddings: Int = 131072
    var tieWordEmbeddings: Bool = false
    var attentionBias: Bool = false
    var headDim: Int?
    var ropeScaling: [String: StringOrNumber]?
    var fullAttentionInterval: Int = 4
    var mropeSection: [Int] = [11, 11, 10]
    var layerTypes: [String]?
    var resolvedLayerTypes: [String] = []
    var mtpUseDedicatedEmbeddings: Bool = false

    // MoE fields
    var numExperts: Int = 0
    var numExpertsPerTok: Int = 0
    var decoderSparseStep: Int = 1
    var sharedExpertIntermediateSize: Int = 0
    var moeIntermediateSize: Int = 0
    var normTopkProb: Bool = true

    // MTP — number of Multi-Token Prediction head layers.
    // Port of omlx commit 696d90a: patches/mlx_lm_mtp/qwen35_model.py
    // `_patch_text_model_args` attaches this from config.json at runtime.
    var mtpNumHiddenLayers: Int = 0
    public var outputHeadSize: Int? = nil

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case decoderSparseStep = "decoder_sparse_step"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopkProb = "norm_topk_prob"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaultRopeParameters: [String: StringOrNumber] = [
            "type": .string("default"),
            "mrope_section": .ints([11, 11, 10]),
            "rope_theta": .float(100000.0),
            "partial_rotary_factor": .float(0.25),
        ]

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4096
        self.hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 32
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 14336
        self.attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 32
        self.kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 8
        self.linearNumValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 64
        self.linearNumKeyHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        self.linearKeyHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 192
        self.linearValueHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        self.linearConvKernelDim =
            try container.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 151_936
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        self.fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
        let layerSchedule = try HybridAttentionSchedule(
            hiddenLayerCount: hiddenLayers,
            fullAttentionInterval: fullAttentionInterval,
            explicitLayerTypes: layerTypes
        )
        self.resolvedLayerTypes = layerSchedule.layerTypes
        self.mtpUseDedicatedEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings) ?? false

        // MoE fields
        self.numExperts = try container.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
        self.numExpertsPerTok =
            try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 0
        self.decoderSparseStep =
            try container.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1
        self.sharedExpertIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 0
        self.moeIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        self.mtpNumHiddenLayers =
            try container.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0

        let ropeContainer = try decoder.container(keyedBy: RopeParametersCodingKey.self)
        let ropeParameters = try ropeContainer.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        if var ropeParameters {
            if ropeParameters["type"] == nil, let ropeType = ropeParameters["rope_type"] {
                ropeParameters["type"] = ropeType
            }
            self.ropeTheta = ropeParameters["rope_theta"]?.asFloat() ?? 100000.0
            self.partialRotaryFactor =
                ropeParameters["partial_rotary_factor"]?.asFloat() ?? 0.25
            self.ropeScaling = ropeParameters
            self.mropeSection = ropeParameters["mrope_section"]?.asInts() ?? [11, 11, 10]
        } else {
            self.ropeTheta =
                try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100000.0
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
            self.ropeScaling =
                try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
                ?? defaultRopeParameters
            self.mropeSection = self.ropeScaling?["mrope_section"]?.asInts() ?? [11, 11, 10]
        }

        if self.headDim == nil {
            self.headDim = self.hiddenSize / self.attentionHeads
        }
    }

    /// True when `layerIndex` is a Gated DeltaNet layer in the resolved
    /// hybrid schedule (explicit `layer_types`, else the interval pattern).
    func isLinearLayer(_ layerIndex: Int) -> Bool {
        precondition(
            resolvedLayerTypes.count == hiddenLayers,
            "Qwen35 layer schedule does not describe every layer")
        return resolvedLayerTypes[layerIndex] == HybridAttentionSchedule.linearAttention
    }

    /// Compact CBv2 attention-storage layout. Recurrent layers are absent by
    /// design; `modelLayerIndex` maps each of the 10 full-attention KV rows
    /// back to its original transformer layer.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        let dimension = headDim ?? (hiddenSize / attentionHeads)
        return (0 ..< hiddenLayers).compactMap { modelLayerIndex in
            guard !isLinearLayer(modelLayerIndex) else { return nil }
            return CBv2LayerKind(
                attention: .full,
                headDim: dimension,
                kvHeads: kvHeads,
                queryHeads: attentionHeads,
                modelLayerIndex: modelLayerIndex)
        }
    }

    public func cbv2RecurrentStateSpec(
        activationDType: DType = .bfloat16
    ) -> CBv2RecurrentStateSpec {
        let keyDim = linearNumKeyHeads * linearKeyHeadDim
        let valueDim = linearNumValueHeads * linearValueHeadDim
        let convDim = 2 * keyDim + valueDim
        let layers: [CBv2RecurrentLayerStateSpec] = (0 ..< hiddenLayers).compactMap {
            modelLayerIndex -> CBv2RecurrentLayerStateSpec? in
            guard isLinearLayer(modelLayerIndex) else { return nil }
            return CBv2RecurrentLayerStateSpec(
                modelLayerIndex: modelLayerIndex,
                convShape: [1, max(0, linearConvKernelDim - 1), convDim],
                convDType: activationDType,
                ssmShape: [1, linearNumValueHeads, linearValueHeadDim, linearKeyHeadDim],
                ssmDType: .float32)
        }
        return CBv2RecurrentStateSpec(layers: layers)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        capabilities.supportsMTP = outputHeadSize == nil
        capabilities.supportsPagedKV = true
        capabilities.requiresNativePagedKV = true
        capabilities.supportsCompactRecurrentMTPReplay = true
        // Rectangular [B, L] prompt cohorts: one recurrent state row per
        // batch row; each packed row attends its own KV (see
        // `cbv2SupportsPackedPrefill` on the prefill conformance).
        capabilities.supportsPackedPrefill = true
        // Dense and MoE layers share the same attention/recurrent state.
        // Routed and shared experts are token-local and add no checkpoint state.
        capabilities.supportsRecurrentCheckpointReuse = true
        return capabilities
    }
}

enum QwenGDNQKNormalization: Sendable {
    /// Qwen 3.5: RMSNorm then 1/sqrt(d) on K and 1/d on Q.
    case qwen35RMSScaled
    /// Qwen 4 / Flash-Next: L2 normalize both, then 1/sqrt(d) on Q only.
    case qwen4L2
}

// MARK: - GatedDeltaNet

final class Qwen35GatedDeltaNet: Module, ParameterUpdateObserving {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int
    let qkNormalization: QwenGDNQKNormalization

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear

    // Inference-only cache. It is intentionally not registered in the module
    // topology, so checkpoint and adapter paths remain stable.
    private var fusedInProj: Linear?
    private var fusedInputSourceSignature: [MLXArray]?
    private var fusedInputPermanentlyIneligible = false
    private static let projectionCheck =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN35_GDN_PROJECTION_CHECK"] != "0"
    /// Qwen4 multirow decode: the last step's batched states and the row
    /// views it staged (see `cbv2Recurrent`). Not a module parameter.
    private let qwen4RowBatch = Qwen4GDNRowBatch()

    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray

    @ModuleInfo(key: "norm") var norm: Qwen3NextRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    /// Qwen4 (`qwen4_moe`) only: multi-row projection calls opt into the
    /// exact tile QMV (`Qwen4ExpTileQMV`). False for every other model.
    let qwen4Tile: Bool

    /// Qwen4 (`qwen4_moe`) only: one-row calls of the fused in-projection and
    /// `out_proj` take the narrow-tile QMV (`Qwen4ExpNarrowQMV`). False for
    /// every other model.
    let qwen4NarrowTile: Bool
    let inexactPrefill: Bool
    /// Set only on the model whose prompt norm passed preparation.
    var qwen4PromptNormStream: StreamOrDevice?

    init(
        _ args: Qwen35TextConfiguration,
        qkNormalization: QwenGDNQKNormalization = .qwen35RMSScaled,
        outputGate: QwenGatedNormActivation = .silu,
        qwen4Tile: Bool = false,
        qwen4NarrowTile: Bool = false, inexactPrefill: Bool = false
    ) {
        self.qwen4Tile = qkNormalization == .qwen4L2 && qwen4Tile
        self.inexactPrefill = inexactPrefill
        self.qwen4NarrowTile = qkNormalization == .qwen4L2 && qwen4NarrowTile
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim
        self.qkNormalization = qkNormalization

        precondition(
            numVHeads % numKHeads == 0,
            "num_v_heads (\(numVHeads)) must be divisible by num_k_heads (\(numKHeads))"
        )

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )

        _inProjQKV.wrappedValue = Linear(hiddenSize, keyDim * 2 + valueDim, bias: false)
        _inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        _inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self.fusedInProj = nil
        self.fusedInputSourceSignature = nil

        _dtBias.wrappedValue = MLXArray.ones([numVHeads])
        let a = MLXRandom.uniform(low: 0, high: 16, [numVHeads])
        _aLog.wrappedValue = log(a)

        _norm.wrappedValue = Qwen3NextRMSNormGated(
            dimensions: headVDim, eps: args.rmsNormEps, gateActivation: outputGate)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    private func exactQuantizedInputProjections() -> (
        qkv: QuantizedLinear, z: QuantizedLinear,
        b: QuantizedLinear, a: QuantizedLinear
    )? {
        guard let qkv = inProjQKV as? QuantizedLinear,
            let z = inProjZ as? QuantizedLinear,
            let b = inProjB as? QuantizedLinear,
            let a = inProjA as? QuantizedLinear,
            ObjectIdentifier(type(of: qkv)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: z)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: b)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: a)) == ObjectIdentifier(QuantizedLinear.self),
            qkv.bias == nil, z.bias == nil, b.bias == nil, a.bias == nil,
            qkv.bits == z.bits, qkv.bits == b.bits, qkv.bits == a.bits,
            qkv.groupSize == z.groupSize,
            qkv.groupSize == b.groupSize,
            qkv.groupSize == a.groupSize,
            qkv.mode == z.mode, qkv.mode == b.mode, qkv.mode == a.mode,
            qkv.globalScale == nil, z.globalScale == nil,
            b.globalScale == nil, a.globalScale == nil
        else { return nil }
        return (qkv, z, b, a)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        // Invalidate before the update: an update that throws part way may
        // already have replaced some source arrays.
        ancestorDidUpdateParameters(keys: parameters.flattened().map(\.0))
        return try super.update(
            parameters: parameters, verify: verify,
            path: path, modulePath: modulePath)
    }

    func ancestorDidUpdateParameters(keys: [String]) {
        let prefixes = ["in_proj_qkv.", "in_proj_z.", "in_proj_b.", "in_proj_a."]
        if keys.contains(where: { key in prefixes.contains(where: key.hasPrefix) }) {
            fusedInProj = nil
            fusedInputSourceSignature = nil
            fusedInputPermanentlyIneligible = false
        }
    }

    override func updateModule(key: String, _ value: Any) throws {
        if key == "in_proj_qkv" || key == "in_proj_z"
            || key == "in_proj_b" || key == "in_proj_a"
        {
            fusedInProj = nil
            fusedInputSourceSignature = nil
            fusedInputPermanentlyIneligible = false
        }
        try super.updateModule(key: key, value)
    }

    var hasFusedInputProjection: Bool { fusedInProj != nil }

    private func inputProjectionSourceSignature(
        _ projections: (
            qkv: QuantizedLinear, z: QuantizedLinear,
            b: QuantizedLinear, a: QuantizedLinear
        )
    ) -> [MLXArray] {
        [
            projections.qkv.weight, projections.qkv.scales,
            projections.z.weight, projections.z.scales,
            projections.b.weight, projections.b.scales,
            projections.a.weight, projections.a.scales,
        ]
            + [
                projections.qkv.biases, projections.z.biases,
                projections.b.biases, projections.a.biases,
            ].compactMap { $0 }
    }

    private func sourceSignatureMatches(_ current: [MLXArray], _ cached: [MLXArray]) -> Bool {
        current.count == cached.count
            && zip(current, cached).allSatisfy { $0 === $1 }
    }

    private func exactFrozenQuantizedInputProjections() -> (
        qkv: QuantizedLinear, z: QuantizedLinear,
        b: QuantizedLinear, a: QuantizedLinear
    )? {
        // Reject ineligible module types and policies before traversing the
        // trainable-parameter tree on hot decode forwards.
        guard let qkv = inProjQKV as? QuantizedLinear,
            let z = inProjZ as? QuantizedLinear,
            let b = inProjB as? QuantizedLinear,
            let a = inProjA as? QuantizedLinear,
            ObjectIdentifier(type(of: qkv)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: z)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: b)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: a)) == ObjectIdentifier(QuantizedLinear.self),
            qkv.bias == nil, z.bias == nil, b.bias == nil, a.bias == nil,
            qkv.bits == z.bits, qkv.bits == b.bits, qkv.bits == a.bits,
            qkv.groupSize == z.groupSize,
            qkv.groupSize == b.groupSize,
            qkv.groupSize == a.groupSize,
            qkv.mode == z.mode, qkv.mode == b.mode, qkv.mode == a.mode,
            // Port of upstream 1dc19efa: the fused matrix and the source views
            // carry no per-tensor global scale, so scaled NVFP4 stays separate.
            qkv.globalScale == nil, z.globalScale == nil,
            b.globalScale == nil, a.globalScale == nil
        else {
            fusedInputPermanentlyIneligible = true
            return nil
        }
        if qkNormalization != .qwen4L2, Self.projectionCheck {
            let frozen = noGrad()
            let projections: [(String, QuantizedLinear)] = [
                ("in_proj_qkv", qkv), ("in_proj_z", z), ("in_proj_b", b), ("in_proj_a", a),
            ]
            for (key, projection) in projections where !frozen.contains(key) {
                guard projection.trainableParameters().flattened().isEmpty else { return nil }
            }
            return (qkv, z, b, a)
        }
        guard
            Qwen35GDNFrozenCheck.usesNoGrad(qwen4: qkNormalization == .qwen4L2)
                ? inputProjectionsFrozenByNoGrad(qkv, z, b, a)
                : inputProjectionsFrozenByTreeWalk()
        else { return nil }
        return (qkv, z, b, a)
    }

    /// No trainable parameter under the four projections: each one's arrays
    /// (`weight`, `scales`, `biases`; the guards before exclude `bias` and a
    /// global scale) are in its own `noGrad` set, which is what
    /// `trainableParameters()` filters on. Checked on every forward without
    /// walking and flattening the layer's parameter tree.
    func inputProjectionsFrozenByNoGrad(
        _ qkv: QuantizedLinear, _ z: QuantizedLinear, _ b: QuantizedLinear,
        _ a: QuantizedLinear
    ) -> Bool {
        func frozen(_ projection: QuantizedLinear) -> Bool {
            let keys = projection.noGrad()
            return keys.contains("weight") && keys.contains("scales")
                && (projection.biases == nil || keys.contains("biases"))
        }
        return frozen(qkv) && frozen(z) && frozen(b) && frozen(a)
    }

    /// The original check: no key of the layer's flattened trainable
    /// parameters lies under an input projection.
    func inputProjectionsFrozenByTreeWalk() -> Bool {
        let prefixes = ["in_proj_qkv.", "in_proj_z.", "in_proj_b.", "in_proj_a."]
        return !trainableParameters().flattened().contains(where: { key, _ in
            prefixes.contains(where: key.hasPrefix)
        })
    }

    @discardableResult
    func prepareFusedInputProjection() -> Bool {
        if fusedInputPermanentlyIneligible { return false }
        if let fusedInputSourceSignature {
            guard let projections = exactFrozenQuantizedInputProjections(),
                sourceSignatureMatches(
                    inputProjectionSourceSignature(projections), fusedInputSourceSignature)
            else {
                fusedInProj = nil
                self.fusedInputSourceSignature = nil
                return false
            }
            return fusedInProj != nil
        }
        guard let projections = exactFrozenQuantizedInputProjections() else { return false }
        let fusedBiases: MLXArray?
        switch (
            projections.qkv.biases, projections.z.biases,
            projections.b.biases, projections.a.biases
        ) {
        case (.some(let qkv), .some(let z), .some(let b), .some(let a)):
            fusedBiases = concatenated([qkv, z, b, a], axis: 0)
        case (nil, nil, nil, nil):
            fusedBiases = nil
        default:
            return false
        }
        let fusedWeight = concatenated(
            [
                projections.qkv.weight, projections.z.weight,
                projections.b.weight, projections.a.weight,
            ], axis: 0)
        let fusedScales = concatenated(
            [
                projections.qkv.scales, projections.z.scales,
                projections.b.scales, projections.a.scales,
            ], axis: 0)
        eval(fusedWeight, fusedScales)
        if let fusedBiases { eval(fusedBiases) }

        let fused = QuantizedLinear(
            weight: fusedWeight, bias: nil,
            scales: fusedScales, biases: fusedBiases,
            groupSize: projections.qkv.groupSize,
            bits: projections.qkv.bits,
            mode: projections.qkv.mode)
        fused.freeze()

        let qkvRows = keyDim * 2 + valueDim
        let zRows = valueDim
        let bRows = numVHeads
        let ranges = [
            0 ..< qkvRows,
            qkvRows ..< (qkvRows + zRows),
            (qkvRows + zRows) ..< (qkvRows + zRows + bRows),
            (qkvRows + zRows + bRows) ..< (qkvRows + zRows + 2 * bRows),
        ]
        func sourceView(_ rows: Range<Int>) -> QuantizedLinear {
            let view = QuantizedLinear(
                weight: fusedWeight[rows], bias: nil,
                scales: fusedScales[rows],
                biases: fusedBiases.map { $0[rows] },
                groupSize: projections.qkv.groupSize,
                bits: projections.qkv.bits,
                mode: projections.qkv.mode)
            view.freeze()
            return view
        }
        // Preserve checkpoint/adaptor-facing module names as views into the
        // one fused physical allocation. A later module replacement invalidates
        // `fusedInProj` through updateModule before the next forward.
        try! update(
            modules: ModuleChildren(values: [
                "in_proj_qkv": .value(sourceView(ranges[0])),
                "in_proj_z": .value(sourceView(ranges[1])),
                "in_proj_b": .value(sourceView(ranges[2])),
                "in_proj_a": .value(sourceView(ranges[3])),
            ]), verify: [])
        // updateModule invalidates on source replacement; assign only after
        // the stable named views have been installed.
        fusedInProj = fused
        guard let current = exactFrozenQuantizedInputProjections() else {
            fusedInProj = nil
            return false
        }
        fusedInputSourceSignature = inputProjectionSourceSignature(current)
        return true
    }

    func projectInputs(_ inputs: MLXArray, B: Int, S: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        projectInputsWhole(inputs, B: B, S: S).0
    }

    /// `projectInputs` and the one array its four parts are slices of, nil where they are not.
    func projectInputsWhole(_ inputs: MLXArray, B: Int, S: Int) -> (PairedProjection, MLXArray?) {
        guard prepareFusedInputProjection(), let fusedInProj else {
            return (
                (
                    qwen4Linear(inProjQKV, inputs),
                    qwen4Linear(inProjZ, inputs).reshaped(B, S, numVHeads, headVDim),
                    qwen4Linear(inProjB, inputs),
                    qwen4Linear(inProjA, inputs)
                ), nil
            )
        }
        let outFused = qwen4Linear(fusedInProj, inputs)
        let qkvDim = keyDim * 2 + valueDim
        let zDim = valueDim
        let bDim = numVHeads
        let total = qkvDim + zDim + 2 * bDim
        return (
            (
                outFused[0..., 0..., 0 ..< qkvDim],
                outFused[0..., 0..., qkvDim ..< (qkvDim + zDim)].reshaped(
                    B, S, numVHeads, headVDim),
                outFused[0..., 0..., (qkvDim + zDim) ..< (qkvDim + zDim + bDim)],
                outFused[0..., 0..., (qkvDim + zDim + bDim) ..< total]
            ), outFused
        )
    }

    /// `qwen4Tile` only: the load-time self-check of the fused in-projection's
    /// and out-projection's tile kinds (`Qwen4ExpTileQMV.preCheck`), so no
    /// serving call checks on first use. Returns (kinds checked, failed).
    func qwen4PreCheckTiles() -> (checked: Int, failed: Int) {
        guard qwen4Tile else { return (0, 0) }
        var banks: [Linear] = [outProj]
        if prepareFusedInputProjection(), let fusedInProj { banks.insert(fusedInProj, at: 0) }
        return banks.reduce((0, 0)) { total, bank in
            let result = Qwen4ExpAffineQMM.preCheckTiles(bank)
            return (total.0 + result.checked, total.1 + result.failed)
        }
    }

    /// `qwen4NarrowTile` only: the load-time self-check of the narrow tile's
    /// kinds for the fused in-projection and `out_proj`
    /// (`Qwen4ExpNarrowQMV.preCheck`). Returns (kinds checked, failed).
    func qwen4PreCheckNarrowTile() -> (checked: Int, failed: Int) {
        guard qwen4NarrowTile else { return (0, 0) }
        var banks: [(Linear, Qwen4ExpNarrowQMV.Role)] = [(outProj, .outProjection)]
        if prepareFusedInputProjection(), let fusedInProj {
            banks.insert((fusedInProj, .inProjection), at: 0)
        }
        return banks.reduce((0, 0)) { total, bank in
            let result = Qwen4ExpNarrowProjection.preCheck(bank.0, role: bank.1)
            return (total.0 + result.checked, total.1 + result.failed)
        }
    }

    /// The narrow tile's role for `linear` (the fused in-projection or
    /// `out_proj`); nil for every other bank.
    private func qwen4NarrowRole(_ linear: Linear) -> Qwen4ExpNarrowQMV.Role? {
        if linear === outProj { return .outProjection }
        if let fusedInProj, linear === fusedInProj { return .inProjection }
        return nil
    }

    /// Qwen4 keeps its affine fusion. Ordinary Qwen 3.5 forwards keep the
    /// original linear; explicitly scoped batch decode preserves M1 per row.
    private func qwen4Linear(_ linear: Linear, _ x: MLXArray) -> MLXArray {
        qkNormalization == .qwen4L2
            ? qwen4AffineLinear(linear, x)
            : Qwen35BatchDecodeProjection.linear(linear, x)
    }

    /// Qwen4's projections: the narrow tile (`qwen4NarrowTile`) for one-row
    /// calls of the fused in-projection and `out_proj`, else its affine
    /// fusion. Qwen 3.5/3.6 never reach it.
    private func qwen4AffineLinear(_ linear: Linear, _ x: MLXArray) -> MLXArray {
        if qwen4NarrowTile, let role = qwen4NarrowRole(linear),
            let narrow = Qwen4ExpNarrowProjection.apply(linear, x, role: role)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(linear, x, tile: qwen4Tile ? true : nil)
    }

    private func normalizedQK(q: MLXArray, k: MLXArray) -> (MLXArray, MLXArray) {
        let dtype = q.dtype
        let invScale = pow(Float(headKDim), -0.5)
        switch qkNormalization {
        case .qwen35RMSScaled:
            // The scale constants are created once (the same values; a fresh
            // pair per forward cost two GPU casts per layer).
            let constants =
                Qwen35DecodeFusions.isEnabledV2
                ? Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: dtype)
                : (q: MLXArray(pow(invScale, 2)).asType(dtype), k: MLXArray(invScale).asType(dtype))
            let qNormed = constants.q * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
            let kNormed = constants.k * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
            return (qNormed, kNormed)
        case .qwen4L2:
            let scale = MLXArray(invScale).asType(dtype)
            if Qwen4ExpFusions.isEnabled {
                let (qNormed, kNormed) = Qwen4ExpFusions.l2QK(q: q, k: k, scale: scale)
                return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
            }
            let qNormed = q * rsqrt(q.square().sum(axis: -1, keepDims: true) + 1e-6) * scale
            let kNormed = k * rsqrt(k.square().sum(axis: -1, keepDims: true) + 1e-6)
            return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
        }
    }

    /// `norm(out, gate: z)`; on qwen4 the sigmoid-gate tail after the fast
    /// RMSNorm kernel is one compiled kernel (same ops and dtypes).
    func gatedOutputNorm(_ out: MLXArray, gate: MLXArray) -> MLXArray {
        if qkNormalization == .qwen4L2, case .sigmoid = norm.gateActivation,
            Qwen4ExpFusions.isEnabled
        {
            if let fused = Qwen4ExpGDNGatedNorm.apply(
                out: out, gate: gate, weight: norm.weight, eps: norm.eps)
            {
                return fused
            }
            let normed = MLXFast.rmsNorm(out, weight: norm.weight, eps: norm.eps)
            // rmsNorm may promote a low-precision activation when the norm
            // weight is float32. Match the ordinary norm's final cast; this is
            // a no-op for the selected checkpoint's BF16 weights/activations.
            return Qwen4ExpFusions.gatedNormFinish(normed, gate).asType(out.dtype)
        }
        if qkNormalization == .qwen35RMSScaled, case .silu = norm.gateActivation,
            Qwen35DecodeFusions.isEnabled
        {
            // qwen3_5: the norm and its silu tail as one kernel
            // (`GatedDeltaOutputNorm`) on decode-shaped calls, else the tail
            // as one compiled kernel after the fast RMSNorm; the same values.
            if Qwen35DecodeFusions.isEnabledV2,
                let fused = GatedDeltaOutputNorm.apply(
                    out, gate: gate, weight: norm.weight, eps: norm.eps)
            {
                return fused
            }
            let normed = MLXFast.rmsNorm(out, weight: norm.weight, eps: norm.eps)
            return Qwen35DecodeFusions.gatedSiluNormTail(
                normed: normed, gate: gate, dtype: out.dtype)
        }
        return norm(out, gate: gate)
    }

    /// `silu(conv)`: compiled on qwen4 (silu is two kernels otherwise).
    private func convActivation(_ conv: MLXArray) -> MLXArray {
        if qkNormalization == .qwen4L2, Qwen4ExpFusions.isEnabled {
            return Qwen4ExpFusions.silu(conv)
        }
        return silu(conv)
    }

    /// `[convState; qkv]` and `silu(conv1d(...))` of it in one kernel
    /// (`GatedDeltaConvolution`, the unfused ops' values) for the Qwen 3.5
    /// rows; nil elsewhere (the caller keeps the unfused ops).
    private func fusedConvolution(_ convState: MLXArray, _ qkv: MLXArray) -> (
        convInput: MLXArray, output: MLXArray
    )? {
        guard conv1d.bias == nil, !(inProjQKV is HadamardQuantizedLinear) else { return nil }
        switch qkNormalization {
        case .qwen35RMSScaled:
            break
        case .qwen4L2:
            // BF16 rows only: there `qwen4Keep` is the identity and the
            // compiled silu is `silu`'s own expression, so the kernel writes
            // the unfused ops' values (`Qwen4GDNFusedConvolutionTests`).
            guard Qwen4ExpGDNFusedConvolution.enabled(),
                convState.dtype == .bfloat16, qkv.dtype == .bfloat16
            else { return nil }
        }
        // Qwen4 takes MLX's precise sigmoid (its unfused ops' bits); Qwen
        // 3.5/3.6 keep the canonical kernel's.
        return GatedDeltaConvolution.apply(
            state: convState, inputs: qkv, weight: conv1d.weight,
            preciseSigmoid: qkNormalization == .qwen4L2)
    }

    /// `normalizedQK` of the convolution output's q and k heads in one
    /// kernel (`GatedDeltaQKNorm`, the same values) for decode-shaped Qwen 3.5
    /// steps; nil elsewhere.
    private func fusedNormalizedQK(_ convOut: MLXArray) -> (MLXArray, MLXArray)? {
        if qkNormalization == .qwen4L2 {
            // BF16 decode and verify rows: `Qwen4ExpGDNL2QK` writes
            // `normalizedQK`'s values (`Qwen4DecodeMoEGDNTests`).
            guard convOut.ndim == 3, convOut.dim(1) <= 16, convOut.dtype == .bfloat16,
                let fused = Qwen4ExpGDNL2QK.apply(
                    convOut: convOut, heads: numKHeads, dim: headKDim,
                    scale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k)
            else { return nil }
            return (fused.q, fused.k)
        }
        guard qkNormalization == .qwen35RMSScaled, Qwen35DecodeFusions.isEnabledV2,
            convOut.ndim == 3, convOut.dim(1) <= 8
        else { return nil }
        let constants = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: convOut.dtype)
        guard
            let fused = GatedDeltaQKNorm.apply(
                convOut: convOut, heads: numKHeads, dim: headKDim, qScale: constants.q,
                kScale: constants.k, eps: 1e-6)
        else { return nil }
        return (fused.q, fused.k)
    }

    /// `fusedConvolution` and `fusedNormalizedQK` as one kernel
    /// (`GatedDeltaConvolutionQKNorm`, the same values) for decode-shaped
    /// Qwen 3.5 chunks: the convolution input, the normalized q and k, and v
    /// `[B, S, Hv, Dv]`; nil elsewhere.
    private func fusedConvolutionNormalizedQK(_ convState: MLXArray, _ qkv: MLXArray) -> (
        convInput: MLXArray, q: MLXArray, k: MLXArray, v: MLXArray
    )? {
        guard qkNormalization == .qwen35RMSScaled, Qwen35DecodeFusions.isEnabledV2,
            conv1d.bias == nil, !(inProjQKV is HadamardQuantizedLinear),
            qkv.ndim == 3, convDim == 2 * keyDim + valueDim
        else { return nil }
        let constants = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: qkv.dtype)
        guard
            let fused = GatedDeltaConvolutionQKNorm.apply(
                state: convState, inputs: qkv, weight: conv1d.weight, heads: numKHeads,
                dim: headKDim, qScale: constants.q, kScale: constants.k, eps: 1e-6)
        else { return nil }
        return (
            fused.convInput, fused.q, fused.k,
            fused.v.reshaped(qkv.dim(0), qkv.dim(1), numVHeads, headVDim)
        )
    }

    // MARK: - _processChunk (MTP helper)

    /// Process one time-chunk of the linear-attention layer.
    ///
    /// Extracted from `callAsFunction` so the MTP verify cycle can run the prefix
    /// (n_confirmed tokens) and draft suffix separately, snapshotting the SSM/conv
    /// state in between for rollback on draft rejection.
    ///
    /// Port of omlx commit 696d90a:
    ///   patches/mlx_lm_mtp/qwen35_model.py `GatedDeltaNet._process_chunk`
    ///
    /// - Parameters:
    ///   - qkv: Already-masked QKV for this chunk [B, S_chunk, conv_dim]
    ///   - a, b: Input projections for this chunk [B, S_chunk, ...]
    ///   - convState: Initial conv state [B, conv_kernel_size-1, conv_dim]
    ///   - ssmState: Initial SSM state (nil on first token)
    ///   - mask: SSM mask for `gatedDeltaUpdate` (optional)
    /// - Returns: `(out, newConvState, newSsmState)`
    private func processChunk(
        qkv: MLXArray,
        a: MLXArray,
        b: MLXArray,
        convState: MLXArray,
        ssmState: MLXArray?,
        mask: MLXArray?
    ) -> (out: MLXArray, newConvState: MLXArray, newSsmState: MLXArray) {
        let B = qkv.dim(0)
        let S = qkv.dim(1)

        if let joint = fusedConvolutionNormalizedQK(convState, qkv) {
            let nKeep = convKernelSize - 1
            let newConvState = joint.convInput[0..., (joint.convInput.dim(1) - nKeep)...]
            let (out, newSsmState) = applyGatedDelta(
                q: joint.q, k: joint.k, v: joint.v, a: a, b: b,
                state: ssmState, mask: mask)
            return (out, newConvState, newSsmState)
        }

        typealias P = Qwen4ExpDecodeProfile
        let fused = P.substage(
            "gdn.conv", { fusedConvolution(convState, qkv) },
            arrays: { $0.map { [$0.convInput, $0.output] } ?? [] })
        let convInput =
            fused?.convInput ?? concatenated([qwen4Keep(convState), qwen4Keep(qkv)], axis: 1)
        let nKeep = convKernelSize - 1
        let convTail = convInput[0..., (convInput.dim(1) - nKeep)...]
        // Prism's FP32 prefill tail is only three rows, but Slice aliases the
        // entire chunk. Retaining that parent in every recurrent transaction
        // costs gigabytes. Contiguous materializes oversized backing without
        // changing any bits; leave other model families and decode untouched.
        let newConvState = qwen4Keep(
            S > 1 && inProjQKV is HadamardQuantizedLinear ? contiguous(convTail) : convTail)
        if S > 1 && inProjQKV is HadamardQuantizedLinear {
            PrismHadamardPrefillCarry.submit(newConvState)
        }
        let convOut = fused?.output ?? qwen4Keep(convActivation(conv1d(convInput)))

        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let v = qwen4Keep(convSplit[2].reshaped(B, S, numVHeads, headVDim))

        // Qwen4: the L2 q/k norm and the decay/beta gates in one launch.
        if qkNormalization == .qwen4L2, mask == nil, Qwen4ExpFusions.isEnabled,
            convOut.ndim == 3, convOut.dim(1) <= 16, convOut.dtype == .bfloat16,
            let fused = Qwen4ExpGDNL2QK.applyWithGates(
                convOut: convOut, heads: numKHeads, dim: headKDim,
                scale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                a: a, b: b, aLog: aLog, dtBias: dtBias)
        {
            let (out, newSsmState) = applyGatedDelta(
                q: fused.q, k: fused.k, v: v, a: a, b: b,
                state: ssmState, mask: mask, gates: (fused.g, fused.beta))
            return (out, newConvState, newSsmState)
        }

        let (qNormed, kNormed) = P.substage(
            "gdn.qk",
            {
                fusedNormalizedQK(convOut)
                    ?? normalizedQK(
                        q: convSplit[0].reshaped(B, S, numKHeads, headKDim),
                        k: convSplit[1].reshaped(B, S, numKHeads, headKDim))
            }, arrays: { [$0.0, $0.1, v] })

        let (out, newSsmState) = P.substage(
            "gdn.recur",
            {
                applyGatedDelta(
                    q: qNormed, k: kNormed, v: v, a: a, b: b,
                    state: ssmState, mask: mask)
            }, arrays: { [$0.0, $0.1] })
        return (out, newConvState, newSsmState)
    }

    /// The causal depthwise conv step of the recurrent and decode path: the
    /// pre-activation conv over `[convState; qkv]` and the new conv state (the
    /// last `convKernelSize - 1` rows). `processChunk` runs it for every chunk,
    /// including the one-token decode step. `Qwen35GDNDecodeBitwiseTests` pins
    /// it bit for bit against MLX's `Convolution` over the full window.
    func decodeConv(convState: MLXArray, qkv: MLXArray) -> (conv: MLXArray, state: MLXArray) {
        let convInput = concatenated([qwen4Keep(convState), qwen4Keep(qkv)], axis: 1)
        let nKeep = convKernelSize - 1
        return (conv1d(convInput), convInput[0..., (convInput.dim(1) - nKeep)...])
    }

    /// Qwen4-only. 27B `qwen3_5` leaves activations as the linear emitted them.
    private func qwen4Keep(_ x: MLXArray) -> MLXArray {
        qkNormalization == .qwen4L2 ? Qwen4ExpActivation.keep(x) : x
    }

    /// Qwen4 (`qwen4L2`) opts into Fusion blocked-seq prefill. Other GDN
    /// families take `gatedDeltaUpdate`'s prompt-window kernel
    /// (`GatedDeltaPrefill`), which equals the stock mlx-lm kernel bit for bit.
    private func applyGatedDelta(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        a: MLXArray,
        b: MLXArray,
        state: MLXArray?,
        mask: MLXArray?,
        gates: (g: MLXArray, beta: MLXArray)? = nil
    ) -> (MLXArray, MLXArray) {
        gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b,
            aLog: aLog, dtBias: dtBias,
            state: state, mask: mask,
            useBlockedSeq: qkNormalization == .qwen4L2,
            inexactPrefill: inexactPrefill,
            fuseQwen35Gates: qkNormalization == .qwen35RMSScaled && Qwen35DecodeFusions.isEnabled,
            precomputedGates: gates)
    }

    /// Run one legacy-cache verify chunk while retaining only the transformed
    /// recurrence inputs needed to rebuild a shorter committed prefix. The
    /// CBv2 rectangular path below uses the same tape and replay math.
    private func processChunkStashingPrefix(
        qkv: MLXArray,
        a: MLXArray,
        b: MLXArray,
        convState: MLXArray,
        ssmState: MLXArray?,
        mask: MLXArray?
    ) -> (
        out: MLXArray, newConvState: MLXArray, newSsmState: MLXArray,
        tape: ArraysCache.PrefixReplayTape
    ) {
        let B = qkv.dim(0)
        let S = qkv.dim(1)
        let fused = fusedConvolution(convState, qkv)
        let convInput =
            fused?.convInput ?? concatenated([qwen4Keep(convState), qwen4Keep(qkv)], axis: 1)
        let nKeep = convKernelSize - 1
        let newConvState = qwen4Keep(convInput[0..., (convInput.dim(1) - nKeep)...])
        let convOut = fused?.output ?? qwen4Keep(convActivation(conv1d(convInput)))

        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let v = qwen4Keep(convSplit[2].reshaped(B, S, numVHeads, headVDim))

        let (qNormed, kNormed) =
            fusedNormalizedQK(convOut)
            ?? normalizedQK(
                q: convSplit[0].reshaped(B, S, numKHeads, headKDim),
                k: convSplit[1].reshaped(B, S, numKHeads, headKDim))

        let recurrence = applyGatedDelta(
            q: qNormed, k: kNormed, v: v, a: a, b: b,
            state: ssmState, mask: mask)
        let tape = ArraysCache.PrefixReplayTape(
            convInput: convInput,
            q: qNormed,
            k: kNormed,
            v: v,
            a: a,
            b: b,
            ssmPre: ssmState.map { $0[.ellipsis] },
            mask: mask.map { $0[.ellipsis] },
            rowCount: S,
            convStateRows: nKeep
        )
        return (recurrence.0, newConvState, recurrence.1, tape)
    }

    private func canReplayPrefix(
        tape: ArraysCache.PrefixReplayTape, committedRows: Int
    ) -> Bool {
        guard committedRows > 0,
            committedRows < tape.rowCount,
            tape.convStateRows == convKernelSize - 1,
            tape.convInput.ndim == 3,
            tape.q.ndim == 4,
            tape.k.ndim == 4,
            tape.v.ndim == 4,
            tape.a.ndim == 3,
            tape.b.ndim == 3
        else { return false }

        let batch = tape.q.dim(0)
        guard
            tape.convInput.shape
                == [batch, tape.convStateRows + tape.rowCount, convDim],
            tape.q.shape == [batch, tape.rowCount, numKHeads, headKDim],
            tape.k.shape == [batch, tape.rowCount, numKHeads, headKDim],
            tape.v.shape == [batch, tape.rowCount, numVHeads, headVDim],
            tape.a.shape == [batch, tape.rowCount, numVHeads],
            tape.b.shape == [batch, tape.rowCount, numVHeads]
        else { return false }

        if let ssmPre = tape.ssmPre,
            ssmPre.shape != [batch, numVHeads, headVDim, headKDim]
        {
            return false
        }
        if let mask = tape.mask,
            mask.shape != [batch, tape.rowCount]
        {
            return false
        }
        return true
    }

    fileprivate func canReplayPrefix(
        cache: MambaCache, committedRows: Int
    ) -> Bool {
        guard let tape = cache.prefixReplayTape else { return false }
        return canReplayPrefix(tape: tape, committedRows: committedRows)
    }

    private func replayedPrefixState(
        tape: ArraysCache.PrefixReplayTape, committedRows: Int
    ) -> CBv2RecurrentLayerState {
        precondition(
            canReplayPrefix(tape: tape, committedRows: committedRows),
            "Qwen35 invalid compact recurrent prefix replay")
        let rows = 0 ..< committedRows
        let boundarySsm = applyGatedDelta(
            q: tape.q[0..., rows, 0...],
            k: tape.k[0..., rows, 0...],
            v: tape.v[0..., rows, 0...],
            a: tape.a[0..., rows, 0...],
            b: tape.b[0..., rows, 0...],
            state: tape.ssmPre,
            mask: tape.mask.map { $0[0..., rows] }
        ).1
        let boundaryConvView = tape.convInput[
            0...,
            committedRows ..< (committedRows + tape.convStateRows),
            0...]
        let boundaryConv =
            boundaryConvView
            + MLXArray.zeros(
                boundaryConvView.shape, dtype: boundaryConvView.dtype)
        return CBv2RecurrentLayerState(conv: boundaryConv, ssm: boundarySsm)
    }

    /// Reconstruct the fp32 recurrent state after `committedRows` verify rows
    /// from the exact pre-verify state and transformed recurrence inputs.
    /// Call only after every GDN layer has passed `canReplayPrefix`.
    fileprivate func replayPrefix(
        cache: MambaCache, committedRows: Int
    ) -> Bool {
        guard canReplayPrefix(cache: cache, committedRows: committedRows),
            let tape = cache.prefixReplayTape
        else { return false }

        let state = replayedPrefixState(tape: tape, committedRows: committedRows)
        cache[0] = state.conv
        cache[1] = state.ssm
        cache.clearMTPTransientState()
        return true
    }

    // MARK: - callAsFunction

    func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil,
        nConfirmed: Int = 0,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        // Port of omlx commit 696d90a:
        //   patches/mlx_lm_mtp/qwen35_model.py GatedDeltaNet.__call__
        //
        // `checkpointAfter` is the upstream speculative-decoding contract
        // (`mtpCacheCheckpointIndexKey`): run the first `checkpointAfter`
        // tokens as their own chunk and save that state on the cache so
        // `MambaCache.restoreSpeculativeCheckpoint()` can rewind a rejected
        // draft. The fork's `nConfirmed` rollback path is unchanged.
        let B = inputs.dim(0)
        let S = inputs.dim(1)

        // A verify tape belongs to exactly one forward. Starting another
        // forward consumes neither its values nor its state, so release it
        // before constructing this forward's transient rollback data.
        cache?.clearMTPTransientState()

        var (qkv, z, b, a) = projectInputs(inputs, B: B, S: S)

        let convState: MLXArray
        if let cacheState = cache?[0] {
            convState = cacheState
        } else {
            convState = MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: inputs.dtype)
        }

        // Apply mask to full qkv before any chunking.
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let ssmState = cache?[1]
        let out: MLXArray
        let finalConvState: MLXArray
        let finalSsmState: MLXArray
        var pendingPrefixTape: ArraysCache.PrefixReplayTape?
        var speculativeCheckpoint: (conv: MLXArray, ssm: MLXArray)?

        if nConfirmed == 1 && S >= 3 && mask == nil {
            // A wider MTP verify stays as one recurrence. Retain transformed
            // inputs instead of one full fp32 SSM checkpoint per boundary.
            let (o, c, s, tape) = processChunkStashingPrefix(
                qkv: qkv, a: a, b: b,
                convState: convState, ssmState: ssmState, mask: mask)
            out = o
            finalConvState = c
            finalSsmState = s
            pendingPrefixTape = tape
        } else if nConfirmed > 0 && nConfirmed < S {
            // Width-2 and masked verification retain the established rollback
            // snapshot path. CBv2 capture uses its separate request-state API.
            let maskC = mask.map { $0[0..., 0 ..< nConfirmed] }
            let maskD = mask.map { $0[0..., nConfirmed...] }

            let (outC, convC, ssmC) = processChunk(
                qkv: qkv[0..., 0 ..< nConfirmed, 0...],
                a: a[0..., 0 ..< nConfirmed, 0...],
                b: b[0..., 0 ..< nConfirmed, 0...],
                convState: convState,
                ssmState: ssmState,
                mask: maskC
            )
            cache?.rollbackState = (convC, ssmC)

            let (outD, convF, ssmF) = processChunk(
                qkv: qkv[0..., nConfirmed..., 0...],
                a: a[0..., nConfirmed..., 0...],
                b: b[0..., nConfirmed..., 0...],
                convState: convC,
                ssmState: ssmC,
                mask: maskD
            )
            out = concatenated([outC, outD], axis: 1)
            finalConvState = convF
            finalSsmState = ssmF
        } else if nConfirmed == 0, let split = checkpointAfter, split > 0, split < S {
            let prefixMask = mask.map { $0[0..., 0 ..< split] }
            let suffixMask = mask.map { $0[0..., split...] }

            let (prefixOut, prefixConv, prefixSsm) = processChunk(
                qkv: qkv[0..., 0 ..< split, 0...],
                a: a[0..., 0 ..< split, 0...],
                b: b[0..., 0 ..< split, 0...],
                convState: convState,
                ssmState: ssmState,
                mask: prefixMask
            )
            speculativeCheckpoint = (prefixConv, prefixSsm)

            let (suffixOut, suffixConv, suffixSsm) = processChunk(
                qkv: qkv[0..., split..., 0...],
                a: a[0..., split..., 0...],
                b: b[0..., split..., 0...],
                convState: prefixConv,
                ssmState: prefixSsm,
                mask: suffixMask
            )
            out = concatenated([prefixOut, suffixOut], axis: 1)
            finalConvState = suffixConv
            finalSsmState = suffixSsm
        } else {
            let (o, c, s) = processChunk(
                qkv: qkv, a: a, b: b,
                convState: convState,
                ssmState: ssmState,
                mask: mask
            )
            out = o
            finalConvState = c
            finalSsmState = s
        }

        if let cache {
            cache[0] = finalConvState
            cache[1] = finalSsmState
            cache.prefixReplayTape = pendingPrefixTape
            if let speculativeCheckpoint {
                // This layer does not advance the cache's padding counters,
                // so the checkpoint keeps the current ones.
                cache.saveSpeculativeCheckpoint(
                    convState: speculativeCheckpoint.conv,
                    recurrentState: speculativeCheckpoint.ssm,
                    advancedBy: 0)
            }
        }

        let normedOut = gatedOutputNorm(out, gate: z)
        return qwen4Linear(outProj, normedOut.reshaped(B, S, -1))
    }

    /// CBv2 target path. Request-owned conv/SSM rows are gathered into the
    /// active rectangle, evaluated once, then split back into their owning
    /// transactions. No recurrent tensor is represented as attention KV.
    func cbv2Forward(
        _ inputs: MLXArray,
        modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        let states = recurrentState.map { $0.inputState(modelLayerIndex: modelLayerIndex) }
        let (output, rows) =
            qwen4CompiledDecodeStep(inputs, states: states)
            ?? cbv2Recurrent(inputs, states: states)
        for (row, evaluation) in recurrentState.enumerated() {
            do {
                try evaluation.stage(modelLayerIndex: modelLayerIndex, state: rows[row])
            } catch {
                preconditionFailure(
                    "Qwen35 CBv2 recurrent stage failed at layer \(modelLayerIndex): \(error)")
            }
        }
        return output
    }

    private let compiledQwen4StepLock = NSLock()
    private var compiledQwen4Step: (@Sendable ([MLXArray]) -> [MLXArray])?

    /// Qwen4's prompt-window chain (`Qwen4ExpGDNPrefill`) drops the multirow
    /// batched states at the point the prompt path below does.
    func qwen4ClearRowBatch() { qwen4RowBatch.clear() }

    /// Tests: whether multirow batched states are held.
    var qwen4HoldsRowBatch: Bool { qwen4RowBatch.holdsBatch }

    /// Tests: whether a compiled Qwen4 decode step was built.
    var hasCompiledQwen4DecodeStep: Bool {
        compiledQwen4StepLock.withLock { compiledQwen4Step != nil }
    }

    /// The Qwen4 one-token decode step (`[1, 1, H]`, BF16, a carried conv and
    /// SSM state) through one `compile` trace of `cbv2Recurrent`: the host
    /// replays the traced graph instead of rebuilding it in Swift per layer.
    /// The traced nodes are the uncompiled step's (MLX fuses only elementwise
    /// chains, each op at its own dtype), so the output and both new states
    /// are bit-identical (`Qwen4DecodeMoEGDNTests`). Taken only once the
    /// fused input projection and the cached q/k scale exist (both evaluate
    /// on first use) and outside the routing overrides tests scope.
    func qwen4CompiledDecodeStep(
        _ inputs: MLXArray, states: [CBv2RecurrentLayerState?]
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        guard qkNormalization == .qwen4L2, Qwen4ExpCompiledGDN.isEnabled,
            inputs.ndim == 3, inputs.dim(0) == 1, inputs.dim(1) == 1,
            inputs.dtype == .bfloat16, states.count == 1,
            let conv = states[0]?.conv, let ssm = states[0]?.ssm,
            conv.dtype == .bfloat16, ssm.dtype == .float32,
            GatedDeltaConvolution.enabledOverride == nil,
            Qwen4ExpGDNL2QK.enabledOverride == nil,
            Qwen4ExpGDNGatedNorm.enabledOverride == nil,
            Qwen4ExpGDNL2QK.gatesOverride == nil,
            Qwen4ExpGDNFusedStep.enabledOverride == nil,
            Qwen35DecodeFusions.v2Override == nil,
            !CBv2ForwardShapeObservation.isActive,
            prepareFusedInputProjection()
        else { return nil }
        _ = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16)
        Qwen4ExpGDNGatedNorm.prepare(eps: norm.eps)
        Qwen4ExpGDNFusedStep.prepare(eps: norm.eps)
        let step = compiledQwen4StepLock.withLock { () -> @Sendable ([MLXArray]) -> [MLXArray] in
            if let compiledQwen4Step { return compiledQwen4Step }
            nonisolated(unsafe) let compiled = compile(inputs: [], outputs: []) {
                [unowned self] (args: [MLXArray]) -> [MLXArray] in
                let (output, rows) = self.cbv2Recurrent(
                    args[0], states: [CBv2RecurrentLayerState(conv: args[1], ssm: args[2])])
                return [output, rows[0].conv!, rows[0].ssm!]
            }
            // Serving (no evaluating profile armed): the plain call, as before.
            let fn: @Sendable ([MLXArray]) -> [MLXArray]
            if Qwen4ExpDecodeProfile.evaluatingHooksArmed {
                fn = { args in Qwen4ExpDecodeProfile.traced { compiled(args) } }
            } else {
                fn = { compiled($0) }
            }
            compiledQwen4Step = fn
            return fn
        }
        let out = step([inputs, conv, ssm])
        guard out.count == 3 else { return nil }
        return (out[0], [CBv2RecurrentLayerState(conv: out[1], ssm: out[2])])
    }

    /// `cbv2Forward` for given input states (nil: zeros); the caller stages the new states.
    /// When the rows are exactly the previous batched step's rows in order, the
    /// previous step's batched tensors are taken as they are instead of joining
    /// their one-row views again (`CBv2RecurrentBatchCarry`): same values, no
    /// copy of every row's state per layer per step.
    func cbv2Recurrent(_ inputs: MLXArray, states: [CBv2RecurrentLayerState?]) -> (
        output: MLXArray, states: [CBv2RecurrentLayerState]
    ) {
        let B = inputs.dim(0)
        let S = inputs.dim(1)
        precondition(states.count == B, "Qwen35 CBv2 recurrent row count mismatch")

        typealias P = Qwen4ExpDecodeProfile
        let projectionInput = Qwen4ExpStageRepeat.chained("gdn.in", inputs) {
            self.projectInputs($0, B: B, S: S).qkv
        }
        let (qkv, z, b, a) = P.substage(
            "gdn.proj", { projectInputs(projectionInput, B: B, S: S) },
            arrays: { [$0.0, $0.1, $0.2, $0.3] })

        // Qwen4 multirow decode: when every row hands back exactly the row
        // views the previous step staged, in the same order, that step's
        // batched states are these rows' states; reuse them instead of
        // concatenating copies (the same values).
        let reused =
            B > 1 && qkNormalization == .qwen4L2 && Qwen4GDNRowBatch.enabled
            ? qwen4RowBatch.batched(for: states) : nil
        var ssmRows: [MLXArray] = []
        let convState: MLXArray
        let ssmState: MLXArray
        if let reused {
            convState = reused.conv
            ssmState = reused.ssm
        } else if qkNormalization == .qwen35RMSScaled,
            let carried = CBv2RecurrentBatchCarry.carried(states)
        {
            convState = carried.conv
            ssmState = carried.ssm
        } else {
            var convRows: [MLXArray] = []
            convRows.reserveCapacity(B)
            ssmRows.reserveCapacity(B)
            for state in states {
                convRows.append(
                    state?.conv
                        ?? MLXArray.zeros(
                            [1, convKernelSize - 1, convDim], dtype: inputs.dtype))
                ssmRows.append(
                    state?.ssm
                        ?? MLXArray.zeros(
                            [1, numVHeads, headVDim, headKDim], dtype: .float32))
            }
            convState = convRows.count == 1 ? convRows[0] : concatenated(convRows, axis: 0)
            ssmState = ssmRows.count == 1 ? ssmRows[0] : concatenated(ssmRows, axis: 0)
        }
        // Qwen4 one-token step: conv, q/k norm, gates, recurrence and gated
        // norm in one launch (`Qwen4ExpGDNFusedStep`, the same values).
        // Rows whose batched states were not reused hand the launch their own
        // FP32 state arrays (no concatenation copy; that concatenation above
        // is then never evaluated).
        func fusedStep(_ qkv: MLXArray) -> Qwen4ExpGDNFusedStep.Output? {
            (reused == nil && B > 1
                ? Qwen4ExpGDNFusedStep.apply(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssmRows: ssmRows, aLog: aLog, dtBias: dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                    normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads) : nil)
                ?? Qwen4ExpGDNFusedStep.apply(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmState, aLog: aLog, dtBias: dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                    normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads)
        }
        // Exact multirow decode rows take the same launch: one threadgroup per
        // (row, value head), each row with its own state and the one-row
        // arithmetic (`Qwen4GDNRowBatch.fusedStep`).
        if qkNormalization == .qwen4L2, S == 1, B == 1 || Qwen4GDNRowBatch.fusedStep,
            Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear),
            let fused = fusedStep(
                Qwen4ExpStageRepeat.chained("gdn.step", qkv) { fusedStep($0)?.normed ?? $0 })
        {
            let conv = fused.convStack.reshaped(B, convKernelSize - 1, convDim)
            let ssm = fused.stateStack.reshaped(B, numVHeads, headVDim, headKDim)
            let rows: [CBv2RecurrentLayerState]
            if B == 1 {
                qwen4RowBatch.clear()
                rows = [CBv2RecurrentLayerState(conv: conv, ssm: ssm)]
            } else {
                rows = (0 ..< B).map { row in
                    CBv2RecurrentLayerState(conv: conv[row ..< row + 1], ssm: ssm[row ..< row + 1])
                }
                if Qwen4GDNRowBatch.enabled {
                    qwen4RowBatch.record(conv: conv, ssm: ssm, rows: rows)
                } else {
                    qwen4RowBatch.clear()
                }
            }
            let projectionInput = Qwen4ExpStageRepeat.chained(
                "gdn.out", fused.normed.reshaped(B, S, -1)
            ) { self.qwen4Linear(self.outProj, $0) }
            return (qwen4Linear(outProj, projectionInput), rows)
        }
        let (out, newConvState, newSsmState) = processChunk(
            qkv: qkv, a: a, b: b,
            convState: convState, ssmState: ssmState, mask: nil)
        let rows: [CBv2RecurrentLayerState]
        if qkNormalization == .qwen35RMSScaled, CBv2RecurrentBatchCarry.enabled, B > 1 {
            let origin = CBv2RecurrentBatchOrigin(conv: newConvState, ssm: newSsmState)
            rows = (0 ..< B).map { CBv2RecurrentLayerState(origin: origin, row: $0) }
        } else {
            rows = (0 ..< B).map { row in
                CBv2RecurrentLayerState(
                    conv: newConvState[row ..< row + 1], ssm: newSsmState[row ..< row + 1])
            }
        }
        if qkNormalization == .qwen4L2 {
            if B > 1 && Qwen4GDNRowBatch.enabled {
                qwen4RowBatch.record(conv: newConvState, ssm: newSsmState, rows: rows)
            } else {
                qwen4RowBatch.clear()
            }
        }

        let normedOut = P.substage("gdn.norm") { gatedOutputNorm(out, gate: z) }
        return (
            P.substage("gdn.out_proj") { qwen4Linear(outProj, normedOut.reshaped(B, S, -1)) },
            rows
        )
    }

    /// CBv2 MTP rectangular verify path. Widths one and two retain the
    /// established captured-boundary implementation. Wider windows run the
    /// recurrence once over the whole window and retain compact transformed
    /// inputs, allowing a strict accepted prefix to be replayed lazily without
    /// another target-model forward or a per-position fp32 SSM stack.
    func cbv2ForwardCaptured(
        _ inputs: MLXArray,
        modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation],
        exactTargetVerify: Bool = false,
        preferCapturedStacks: Bool = false
    ) -> MLXArray {
        let B = inputs.dim(0)
        let S = inputs.dim(1)
        precondition(recurrentState.count == B, "Qwen35 CBv2 recurrent row count mismatch")
        precondition(S >= 1, "Qwen35 capture-verify window must be non-empty")

        let qkv: MLXArray
        let z: MLXArray
        let b: MLXArray
        let a: MLXArray
        var whole: MLXArray?
        if exactTargetVerify {
            let exact = qwen35A3BExactW4G64ProjectionQuad(
                inProjQKV, inProjZ, inProjB, inProjA, inputs)
            qkv = exact.0
            z = exact.1.reshaped(B, S, numVHeads, headVDim)
            b = exact.2
            a = exact.3
        } else {
            // Preserve main's fused GDN projection construction and graph.
            let projectionInput = Qwen4ExpStageRepeat.chained("gdn.vin", inputs) {
                self.projectInputs($0, B: B, S: S).qkv
            }
            let projected = projectInputsWhole(projectionInput, B: B, S: S)
            (qkv, z, b, a) = projected.0
            whole = projected.1
        }

        var convRows: [MLXArray] = []
        var ssmRows: [MLXArray] = []
        convRows.reserveCapacity(B)
        ssmRows.reserveCapacity(B)
        for evaluation in recurrentState {
            let state = evaluation.inputState(modelLayerIndex: modelLayerIndex)
            convRows.append(
                state?.conv
                    ?? MLXArray.zeros(
                        [1, convKernelSize - 1, convDim], dtype: inputs.dtype))
            ssmRows.append(
                state?.ssm
                    ?? MLXArray.zeros(
                        [1, numVHeads, headVDim, headKDim], dtype: .float32))
        }
        let replayStacks =
            !exactTargetVerify && qkNormalization == .qwen4L2
            && Qwen4ExpGDNDeferred.replayWindow(rows: B, positions: S)
        if B > 1, replayStacks,
            let normed = qwen4MultirowDeferredVerify(
                qkv: qkv, z: z, a: a, b: b, modelLayerIndex: modelLayerIndex,
                recurrentState: recurrentState, preferCapturedStacks: preferCapturedStacks,
                whole: whole)
        {
            let projectionOutInput = Qwen4ExpStageRepeat.chained(
                "gdn.vout", normed
            ) { self.qwen4Linear(self.outProj, $0) }
            return qwen4Linear(outProj, projectionOutInput)
        }
        let convState = convRows.count == 1 ? convRows[0] : concatenated(convRows, axis: 0)
        let ssmState = ssmRows.count == 1 ? ssmRows[0] : concatenated(ssmRows, axis: 0)

        // Qwen4 verify window of one row: conv, q/k norm, gates, the stacked
        // recurrence (state after every position) and the gated norm in one
        // launch (`Qwen4ExpGDNFusedStep`): the values of the launches below.
        // An exact multirow cohort's rows take the same launch, each row's
        // threadgroups with its own state, and each row stages its own stacks
        // (`Qwen4GDNRowBatch.fusedStep`).
        // A cohort's rows hand the launch their own committed FP32 states (no
        // concatenation copy; that concatenation above is then never
        // evaluated).
        func windowStep(_ qkv: MLXArray) -> Qwen4ExpGDNFusedStep.Output? {
            (B > 1
                ? Qwen4ExpGDNFusedStep.apply(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssmRows: ssmRows, aLog: aLog, dtBias: dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                    normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads) : nil)
                ?? Qwen4ExpGDNFusedStep.apply(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmState, aLog: aLog, dtBias: dtBias,
                    qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                    normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads)
        }
        if !exactTargetVerify, preferCapturedStacks || S < 3, B == 1 || Qwen4GDNRowBatch.fusedStep,
            qkNormalization == .qwen4L2, Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled, Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear),
            let fused = windowStep(
                Qwen4ExpStageRepeat.chained("gdn.vstep", qkv) { windowStep($0)?.normed ?? $0 })
        {
            Qwen4ExpGDNStackedVerify.recordStacked()
            // Each row's stacks as views of the launch's outputs (a range
            // slice; an integer subscript would gather a copy of every stack).
            let convStacks = fused.convStack.reshaped(B, S, convKernelSize - 1, convDim)
            let ssmStacks = fused.stateStack.reshaped(B, S, numVHeads, headVDim, headKDim)
            for (row, evaluation) in recurrentState.enumerated() {
                let conv =
                    B == 1
                    ? fused.convStack.reshaped(S, convKernelSize - 1, convDim)
                    : convStacks[row ..< row + 1].reshaped(S, convKernelSize - 1, convDim)
                let ssm =
                    B == 1
                    ? fused.stateStack.reshaped(S, numVHeads, headVDim, headKDim)
                    : ssmStacks[row ..< row + 1].reshaped(S, numVHeads, headVDim, headKDim)
                do {
                    if replayStacks {
                        try Qwen4ExpGDNDeferred.stageAsReplay(
                            evaluation, modelLayerIndex: modelLayerIndex, positions: S,
                            convStack: conv, ssmStack: ssm)
                    } else {
                        try evaluation.stageCaptured(
                            modelLayerIndex: modelLayerIndex, conv: conv, ssm: ssm, positions: S)
                    }
                } catch {
                    preconditionFailure(
                        "Qwen35 CBv2 captured stage failed at layer \(modelLayerIndex): \(error)")
                }
            }
            let projectionOutInput = Qwen4ExpStageRepeat.chained(
                "gdn.vout", fused.normed.reshaped(B, S, -1)
            ) { self.qwen4Linear(self.outProj, $0) }
            return qwen4Linear(outProj, projectionOutInput)
        }

        // Conv over the whole window in one call (same as processChunk); the
        // per-position conv tail is a free slice of the padded input: after
        // consuming position s, the retained tail is convInput[:, s+1 ..<
        // s+1+nKeep].
        let nKeep = convKernelSize - 1
        let fused = exactTargetVerify ? nil : fusedConvolution(convState, qkv)
        let convInput = fused?.convInput ?? concatenated([convState, qkv], axis: 1)
        let convOut: MLXArray
        if let fused {
            convOut = fused.output
        } else if exactTargetVerify, S > 1 {
            convOut = silu(
                concatenated(
                    (0 ..< S).map { position in
                        conv1d(
                            convInput[
                                0..., position ..< (position + convKernelSize), 0...])
                    }, axis: 1))
        } else {
            convOut = convActivation(conv1d(convInput))
        }

        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let (qNormed, kNormed) =
            (exactTargetVerify ? nil : fusedNormalizedQK(convOut))
            ?? normalizedQK(
                q: convSplit[0].reshaped(B, S, numKHeads, headKDim),
                k: convSplit[1].reshaped(B, S, numKHeads, headKDim))

        let out: MLXArray
        if S >= 3 && !preferCapturedStacks {
            let recurrence = applyGatedDelta(
                q: qNormed, k: kNormed, v: v, a: a, b: b,
                state: ssmState, mask: nil)
            out = recurrence.0
            let finalSsmState = recurrence.1

            // A cohort row (B > 1) keeps no other row's recurrent state: its
            // pre-verify state is its own committed input (the values the
            // cohort concatenated) and a fully accepted state is copied out of
            // the cohort's [B, ...] final states at commit. Only the window's
            // small transformed inputs (conv input, q/k/v/a/b) stay views of
            // the cohort's arrays until the row's next round. Copies only:
            // every replayed or kept value is unchanged. One row has nothing
            // to separate.
            let separate = B > 1
            for (row, evaluation) in recurrentState.enumerated() {
                let rowRange = row ..< (row + 1)
                let finalConv = convInput[rowRange, S ..< (S + nKeep), 0...]
                let finalSSM = finalSsmState[rowRange]
                let tape = ArraysCache.PrefixReplayTape(
                    convInput: convInput[rowRange],
                    q: qNormed[rowRange],
                    k: kNormed[rowRange],
                    v: v[rowRange],
                    a: a[rowRange],
                    b: b[rowRange],
                    ssmPre: separate ? ssmRows[row] : ssmState[rowRange],
                    mask: nil,
                    rowCount: S,
                    convStateRows: nKeep)
                // Count unique additional buffers retained by this stage.
                // `finalConv` aliases `convInput` until full acceptance detaches
                // its exact tail at commit. `ssmPre` (a cohort row's own input,
                // or one row's) aliases the already-accounted committed
                // generation when it existed before this verify. `v` retains
                // the whole conv output backing.
                let convOutBacking = convOut[rowRange]
                var roots = [
                    tape.convInput, tape.q, tape.k, convOutBacking, tape.a, tape.b,
                ]
                let inputSSM =
                    evaluation.inputState(modelLayerIndex: modelLayerIndex)?.ssm
                // Every row's `ssmPre` is now its own input state (or zeros).
                if inputSSM == nil {
                    if let ssmPre = tape.ssmPre { roots.append(ssmPre) }
                }
                var strictReplayRoots = roots
                if let inputSSM {
                    // The pending baseline already charges this state. After
                    // strict acceptance it becomes an additional replay input.
                    strictReplayRoots.append(inputSSM)
                }

                func checkedByteCount(_ arrays: [MLXArray]) -> Int {
                    var total = 0
                    for array in arrays {
                        let (bytes, multiplyOverflow) =
                            array.size.multipliedReportingOverflow(by: array.dtype.size)
                        let (sum, addOverflow) = total.addingReportingOverflow(bytes)
                        guard !multiplyOverflow, !addOverflow else {
                            preconditionFailure(
                                "Qwen35 compact recurrent replay byte accounting overflow")
                        }
                        total = sum
                    }
                    return total
                }
                let materializedBytes = checkedByteCount(roots + [finalSSM])
                let strictReplayRetainedBytes = checkedByteCount(strictReplayRoots)
                let fullAcceptanceRetainedBytes = checkedByteCount([tape.convInput])
                do {
                    try evaluation.stagePrefixReplay(
                        modelLayerIndex: modelLayerIndex,
                        positions: S,
                        finalConv: finalConv,
                        finalSSM: finalSSM,
                        materializedByteCount: materializedBytes,
                        evaluationRoots: strictReplayRoots,
                        strictReplayRetainedByteCount: strictReplayRetainedBytes,
                        strictReplayRetainedRoots: strictReplayRoots,
                        fullAcceptanceRetainedByteCount: fullAcceptanceRetainedBytes,
                        fullAcceptanceRetainedRoots: [tape.convInput],
                        fullAcceptance: {
                            // A new buffer with the same values (one add of a
                            // scalar zero; no zero-filled tensor).
                            let detachedConv = finalConv + MLXArray(0, dtype: finalConv.dtype)
                            // A cohort row's kept state is its own exact copy,
                            // not a view of the cohort's [B, ...] final states.
                            return CBv2RecurrentLayerState(
                                conv: detachedConv, ssm: separate ? contiguous(finalSSM) : finalSSM)
                        },
                        replay: { [unowned self] keepPositions in
                            self.replayedPrefixState(
                                tape: tape, committedRows: keepPositions)
                        })
                } catch {
                    preconditionFailure(
                        "Qwen35 CBv2 compact replay stage failed at layer "
                            + "\(modelLayerIndex): \(error)")
                }
            }
        } else {
            // Qwen4: one stacked launch over the window yields the same y and
            // the same per-position fp32 states as the chained per-position
            // launches below (see Qwen4ExpGDNStackedVerify).
            let stacked: (y: MLXArray, stateStack: MLXArray)? =
                (qkNormalization == .qwen4L2 && Qwen4ExpGDNStackedVerify.isEnabled())
                ? gatedDeltaUpdateStacked(
                    q: qNormed, k: kNormed, v: v, a: a, b: b,
                    aLog: aLog, dtBias: dtBias, state: ssmState)
                : nil
            var ssmStates: [MLXArray] = []
            if let stacked {
                Qwen4ExpGDNStackedVerify.recordStacked()
                out = stacked.y
            } else {
                if qkNormalization == .qwen4L2 { Qwen4ExpGDNStackedVerify.recordChained() }
                var outs: [MLXArray] = []
                outs.reserveCapacity(S)
                ssmStates.reserveCapacity(S)
                var state = ssmState
                for s in 0 ..< S {
                    let (stepOut, next) = applyGatedDelta(
                        q: qNormed[0..., s ..< (s + 1)],
                        k: kNormed[0..., s ..< (s + 1)],
                        v: v[0..., s ..< (s + 1)],
                        a: a[0..., s ..< (s + 1)],
                        b: b[0..., s ..< (s + 1)],
                        state: state,
                        mask: nil)
                    outs.append(stepOut)
                    ssmStates.append(next)
                    state = next
                }
                out = outs.count == 1 ? outs[0] : concatenated(outs, axis: 1)
            }

            // A cohort (B > 1) builds every row's stacks with one copy each
            // ([B, S, ...]) and hands each row its own [S, ...] view, instead
            // of one concatenation per row; the staged values are the same.
            let cohortConvStacks: MLXArray? =
                B > 1
                ? MLX.stacked(
                    (0 ..< S).map { s in convInput[0..., (s + 1) ..< (s + 1 + nKeep)] },
                    axis: 1)
                : nil
            let cohortSSMStacks: MLXArray? =
                B > 1 && stacked == nil ? MLX.stacked(ssmStates, axis: 1) : nil
            for (row, evaluation) in recurrentState.enumerated() {
                let convStack =
                    cohortConvStacks?[row]
                    ?? concatenated(
                        (0 ..< S).map { s in
                            convInput[row ..< (row + 1), (s + 1) ..< (s + 1 + nKeep)]
                        }, axis: 0)
                // [S, Hv, Dv, Dk] either way: the stacked kernel's row is
                // already in position-major order.
                let ssmStack =
                    stacked?.stateStack[row]
                    ?? cohortSSMStacks?[row]
                    ?? concatenated(ssmStates.map { $0[row ..< (row + 1)] }, axis: 0)
                do {
                    if replayStacks {
                        try Qwen4ExpGDNDeferred.stageAsReplay(
                            evaluation, modelLayerIndex: modelLayerIndex, positions: S,
                            convStack: convStack, ssmStack: ssmStack)
                    } else {
                        try evaluation.stageCaptured(
                            modelLayerIndex: modelLayerIndex, conv: convStack, ssm: ssmStack,
                            positions: S)
                    }
                } catch {
                    preconditionFailure(
                        "Qwen35 CBv2 captured stage failed at layer "
                            + "\(modelLayerIndex): \(error)")
                }
            }
        }
        let normedOut = gatedOutputNorm(out, gate: z)
        let projectionInput = normedOut.reshaped(B, S, -1)
        if exactTargetVerify {
            return qwen35A3BExactW4G64Projection(outProj, projectionInput)
        }
        return qwen4Linear(outProj, projectionInput)
    }
}

// MARK: - Attention

final class Qwen35Attention: Module {
    let attentionHeads: Int
    let kvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer
    let mrope: Qwen35MRoPE

    init(_ args: Qwen35TextConfiguration) {
        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
        self.rope = initializeRope(
            dims: max(1, ropeDims),
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )
        self.mrope = Qwen35MRoPE(
            rope: self.rope, dim: max(1, ropeDims), base: args.ropeTheta,
            scalingConfig: args.ropeScaling,
            sections: args.mropeSection)

        super.init()
    }

    /// - Parameter positionOffset: an explicit RoPE position for callers whose
    ///   cache offset is not the token position (the upstream Qwen MTP
    ///   predictor). `nil` uses the cache offset.
    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        positionIds: MLXArray? = nil,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput = qProj(x)
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)

        var keys = kProj(x)
        var values = vProj(x)

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        if let positionIds {
            (queries, keys) = mrope.apply(
                queries: queries, keys: keys, positionIds: positionIds)
        } else if let positionOffset {
            queries = applyRotaryPosition(rope, to: queries, offset: .scalar(positionOffset))
            keys = applyRotaryPosition(rope, to: keys, offset: .scalar(positionOffset))
        } else {
            queries = applyRotaryPosition(rope, to: queries, cache: cache)
            keys = applyRotaryPosition(rope, to: keys, cache: cache)
        }

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return oProj(sigmoidMultiply(output, gate))
    }

    func cbv2Forward(
        _ x: MLXArray, cache: any CBv2AttendingLayerCache,
        positionIds: MLXArray? = nil,
        exactTargetVerify: Bool = false
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput =
            exactTargetVerify
            ? qwen35A3BExactW4G64Projection(qProj, x) : Qwen35BatchDecodeProjection.linear(qProj, x)
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        let gate = qSplit[1].reshaped(B, L, -1)
        let kProjection =
            exactTargetVerify
            ? qwen35A3BExactW4G64Projection(kProj, x) : Qwen35BatchDecodeProjection.linear(kProj, x)
        var keys = kNorm(kProjection.reshaped(B, L, kvHeads, -1))
            .transposed(0, 2, 1, 3)
        let vProjection =
            exactTargetVerify
            ? qwen35A3BExactW4G64Projection(vProj, x) : Qwen35BatchDecodeProjection.linear(vProj, x)
        let values = vProjection.reshaped(B, L, kvHeads, -1)
            .transposed(0, 2, 1, 3)

        // Text-only Qwen positions are ordinary scalar-equivalent positions,
        // but histories differ across rows. Capture the per-row device offsets
        // before the cache advances and use the array RoPE overload.
        if let positionIds {
            if Qwen35BatchDecodeProjection.applies(x),
                let explicitRows = Qwen35BatchDecodeScope.explicitPositionRows
            {
                precondition(explicitRows.count == B && positionIds.shape == [3, B, L])
                let offsets = cache.positionOffsets + 0
                var queryRows: [MLXArray] = []
                var keyRows: [MLXArray] = []
                for row in 0 ..< B {
                    let range = row ..< row + 1
                    let q = queries[range]
                    let k = keys[range]
                    if explicitRows[row] {
                        let rotated = mrope.apply(
                            queries: q, keys: k,
                            positionIds: positionIds[0..., range, 0...])
                        queryRows.append(rotated.0)
                        keyRows.append(rotated.1)
                    } else {
                        queryRows.append(rope(q, offset: offsets[range]))
                        keyRows.append(rope(k, offset: offsets[range]))
                    }
                }
                queries = concatenated(queryRows, axis: 0)
                keys = concatenated(keyRows, axis: 0)
            } else {
                (queries, keys) = mrope.apply(
                    queries: queries, keys: keys, positionIds: positionIds)
            }
        } else {
            let offsets = cache.positionOffsets + 0
            queries = rope(queries, offset: offsets)
            keys = rope(keys, offset: offsets)
        }

        let output = cache.updateAndAttend(
            queries: queries, keys: keys, values: values,
            scale: scale, sinks: nil
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)
        let projectionInput =
            Qwen35DecodeFusions.isEnabledV2
            ? Qwen35DecodeFusions.sigmoidGate(output, gate) : sigmoidMultiply(output, gate)
        return exactTargetVerify
            ? qwen35A3BExactW4G64Projection(oProj, projectionInput)
            : Qwen35BatchDecodeProjection.linear(oProj, projectionInput)
    }
}

/// Qwen3.5 interleaved 3-axis M-RoPE. Request positions arrive as function
/// inputs; the module retains configuration only.
final class Qwen35MRoPE {
    private let rope: RoPELayer
    private let rotaryDim: Int
    private let defaultInvFreq: MLXArray?
    private let sections: [Int]
    // Which of the three position planes (t/h/w) owns each frequency,
    // precomputed as [1, 1, 1, rotaryDim/2] so the default path interleaves
    // with one takeAlong instead of a per-frequency slice loop.
    private let mropeIndices: MLXArray

    init(
        rope: RoPELayer, dim: Int, base: Float,
        scalingConfig: [String: StringOrNumber]?, sections: [Int]
    ) {
        self.rope = rope
        self.rotaryDim = max(1, dim)
        let ropeType: String = {
            if let value = scalingConfig?["type"] ?? scalingConfig?["rope_type"],
                case .string(let type) = value
            {
                return type
            }
            return "default"
        }()
        if ropeType == "default" || ropeType == "mrope" {
            let exponents =
                MLXArray(stride(from: 0, to: self.rotaryDim, by: 2))
                .asType(.float32) / Float(self.rotaryDim)
            self.defaultInvFreq = 1 / pow(MLXArray(base), exponents)
        } else {
            self.defaultInvFreq = nil
        }
        let resolvedSections = sections.count >= 3 ? sections : [11, 11, 10]
        self.sections = resolvedSections
        let frequencyCount = max(1, self.rotaryDim / 2)
        var indices = [Int32](repeating: 0, count: frequencyCount)
        for (dimension, offset) in [(1, 1), (2, 2)] {
            let end = min(resolvedSections[dimension] * 3, frequencyCount)
            for index in stride(from: offset, to: end, by: 3) {
                indices[index] = Int32(dimension)
            }
        }
        self.mropeIndices = MLXArray(indices).reshaped(1, 1, 1, -1)
    }

    /// The default rotation's inverse frequencies `[rotaryDim / 2]` (FP32)
    /// and rotary width, for kernels that reproduce `apply` on text
    /// positions (one plane); nil for other rope types.
    var defaultRotation: (invFreq: MLXArray, rotaryDim: Int)? {
        defaultInvFreq.map { ($0, rotaryDim) }
    }

    /// The position plane that owns each frequency, `[rotaryDim / 2]` int32.
    var planeOfFrequency: MLXArray { mropeIndices.reshaped([-1]) }

    private func axis(forFrequency index: Int, frequencyCount: Int) -> Int {
        for (axis, offset) in [(1, 1), (2, 2)] {
            let length = min(sections[axis] * 3, frequencyCount)
            if index >= offset && index < length && (index - offset) % 3 == 0 {
                return axis
            }
        }
        return 0
    }

    func apply(
        queries: MLXArray, keys: MLXArray, positionIds: MLXArray
    ) -> (MLXArray, MLXArray) {
        var positions = positionIds
        if positions.ndim == 2 {
            positions = broadcast(
                positions[.newAxis, 0..., 0...],
                to: [3, positions.dim(0), positions.dim(1)])
        }
        precondition(positions.ndim == 3 && positions.dim(0) == 3)
        precondition(rotaryDim % 2 == 0 && rotaryDim <= queries.dim(-1))

        if let defaultInvFreq {
            let all =
                positions.asType(.float32)[0..., 0..., 0..., .newAxis]
                * defaultInvFreq[.newAxis, .newAxis, .newAxis, 0...]
            let frequency = takeAlong(all, mropeIndices, axis: 0).squeezed(axis: 0)
            let angles = concatenated([frequency, frequency], axis: -1)
            let cosine = cos(angles).asType(queries.dtype).expandedDimensions(axis: 1)
            let sine = sin(angles).asType(queries.dtype).expandedDimensions(axis: 1)
            func applyDefault(_ value: MLXArray) -> MLXArray {
                let rotating = value[.ellipsis, ..<rotaryDim]
                let half = rotating.dim(-1) / 2
                let rotatedHalf = concatenated(
                    [-rotating[.ellipsis, half...], rotating[.ellipsis, ..<half]], axis: -1)
                let rotated = rotating * cosine + rotatedHalf * sine
                return rotaryDim < value.dim(-1)
                    ? concatenated([rotated, value[.ellipsis, rotaryDim...]], axis: -1)
                    : rotated
            }
            return (applyDefault(queries), applyDefault(keys))
        }

        let queryHeads = queries.dim(1)
        let combined = concatenated([queries, keys], axis: 1)
        let batch = combined.dim(0)
        let heads = combined.dim(1)
        let length = combined.dim(2)
        let headDim = combined.dim(3)
        let flattened = combined.transposed(0, 2, 1, 3)
            .reshaped([batch * length, heads, 1, headDim])
        let byAxis = (0 ..< 3).map { axis in
            rope(flattened, offset: positions[axis, 0..., 0...].flattened())
                .reshaped([batch, length, heads, headDim])
                .transposed(0, 2, 1, 3)
        }
        let frequencyCount = rotaryDim / 2
        var firstHalf: [MLXArray] = []
        var secondHalf: [MLXArray] = []
        firstHalf.reserveCapacity(frequencyCount)
        secondHalf.reserveCapacity(frequencyCount)
        for index in 0 ..< frequencyCount {
            let rotated = byAxis[axis(forFrequency: index, frequencyCount: frequencyCount)]
            firstHalf.append(rotated[.ellipsis, index ..< index + 1])
            secondHalf.append(
                rotated[.ellipsis, frequencyCount + index ..< frequencyCount + index + 1])
        }
        var result = concatenated(firstHalf + secondHalf, axis: -1)
        if rotaryDim < combined.dim(-1) {
            result = concatenated([result, combined[.ellipsis, rotaryDim...]], axis: -1)
        }
        return (
            result[0..., ..<queryHeads, 0..., 0...],
            result[0..., queryHeads..., 0..., 0...]
        )
    }
}

func qwen35FlattenMoEInputs(
    x: MLXArray, indices: MLXArray, scores: MLXArray
) -> (x: MLXArray, indices: MLXArray, scores: MLXArray) {
    precondition(x.ndim >= 2 && indices.ndim >= 2 && scores.shape == indices.shape)
    return (
        x.reshaped([-1, x.dim(-1)]),
        indices.reshaped([-1, indices.dim(-1)]),
        scores.reshaped([-1, scores.dim(-1)])
    )
}

// MARK: - SparseMoeBlock

final class Qwen35SparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int
    private let qwen4ModelType: String?
    private let qwen4HiddenSize: Int
    private let qwen4MoeIntermediateSize: Int
    private let qwen4SharedExpertIntermediateSize: Int
    private let useQwen4AffineQMM: Bool
    private let routerFinalizer: Qwen35A3BRouterFinalizer
    private let compiledQwen4DecodeLock = NSLock()
    private var compiledQwen4Decode: (@Sendable ([MLXArray]) -> [MLXArray])?

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    /// - Parameter fuseGateUp: when true the routed experts use one fused
    ///   `gate_up_proj` SwitchLinear (one gather_qmm serves gate+up; the
    ///   sanitizers concatenate split checkpoints into the fused layout).
    ///   The inline MTP head passes false: its weights load through
    ///   `Qwen35InlineMTPAssistant` whose per-path quantization table is
    ///   keyed on the split `gate_proj`/`up_proj` module paths.
    /// - Parameter weightedReductionProfile: Gemma/Qwen3.5 keep their existing
    ///   profiles. Qwen4 passes `.qwen4ProductionSwiGLU` so qualified Qwen4
    ///   MoE prefill (top-10 and top-8) hits fused `weightedExpertUnsort`.
    init(
        _ args: Qwen35TextConfiguration,
        fuseGateUp: Bool = true,
        weightedReductionProfile: SwitchGLUWeightedReductionProfile = .qwen35ProductionSwiGLU,
        qwen4ModelType: String? = nil
    ) {
        self.normTopkProb = args.normTopkProb
        self.numExperts = args.numExperts
        self.topK = args.numExpertsPerTok
        self.qwen4ModelType = qwen4ModelType
        self.qwen4HiddenSize = args.hiddenSize
        self.qwen4MoeIntermediateSize = args.moeIntermediateSize
        self.qwen4SharedExpertIntermediateSize = args.sharedExpertIntermediateSize
        self.useQwen4AffineQMM = weightedReductionProfile == .qwen4ProductionSwiGLU
        self.routerFinalizer =
            weightedReductionProfile == .qwen4ProductionSwiGLU
            ? qwen4ExpRouterFinalizer(
                hidden: args.hiddenSize, experts: args.numExperts,
                topK: args.numExpertsPerTok, normalize: args.normTopkProb)
            : qwen35A3BRouterFinalizer(
                hidden: args.hiddenSize, experts: args.numExperts,
                topK: args.numExpertsPerTok, normalize: args.normTopkProb)

        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts,
            fuseGateUp: fuseGateUp,
            weightedReductionProfile: weightedReductionProfile
        )

        _sharedExpert.wrappedValue = Qwen3NextMLP(
            dimensions: args.hiddenSize,
            hiddenDimensions: args.sharedExpertIntermediateSize
        )
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, exactTargetVerify: false)
    }

    /// Qwen4 Lightning verify columns (B1, 2...16 tokens) must route with
    /// the same bits as serial decode. The router is a dense bf16 Linear and
    /// MLX's M>1 GEMM does not reproduce its M=1 GEMV (1 of 2,560 outputs
    /// differed in a direct check) — enough to flip a top-10 expert at a tie
    /// and diverge MTP from non-MTP output at temperature 0. The timewise
    /// projection is the M=1 kernel per column.
    private func qwen4RoutesTimewise(_ x: MLXArray) -> Bool {
        // DIAGNOSTIC ONLY (non-exact): DARKBLOOM_QWEN4_EXACT_ROUTER=0.
        if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_ROUTER"] == "0" { return false }
        return useQwen4AffineQMM && x.ndim == 3 && x.dim(0) == 1
            && (2 ... Qwen4ExpAffineQMV.maxTokens).contains(x.dim(1))
    }

    func callAsFunction(
        _ x: MLXArray, exactTargetVerify: Bool
    ) -> MLXArray {
        if Qwen35BatchDecodeProjection.applies(x) {
            if let rows = tensorParallelRows(x, exactTargetVerify: exactTargetVerify) {
                return rows
            }
            // Routing and gather sorting have their own width-dependent
            // arithmetic. Keep each sparse block on its original row path
            // until those kernels have independent singleton-parity evidence.
            return Qwen35BatchDecodeProjection.perRow(x) {
                self.callAsFunction($0, exactTargetVerify: exactTargetVerify)
            }
        }
        if !exactTargetVerify, qwen4CompiledDecodeEligible(x) {
            let out = qwen4CompiledDecode()([x])
            if out.count == 1 { return out[0] }
        }
        return forwardBody(x, exactTargetVerify: exactTargetVerify)
    }

    /// Qwen4 decode and short verify columns (`[1, S, H]`, S ≤ 7, BF16)
    /// run the block's own graph through one `compile` trace per width, so
    /// the host replays the traced graph instead of rebuilding ~25 nodes in
    /// Swift per layer. Every traced node is the uncompiled graph's (MLX
    /// fuses only elementwise chains, keeping each op's dtype), so the
    /// output is bit-identical (`Qwen4DecodeMoEGDNTests`). The width bound
    /// keeps every column below the 64-assignment sort threshold, and the
    /// trace is used only outside any scope that moves that threshold.
    /// The trace holds the checkpoint banks as constants; weights are final
    /// before the first decode.
    private func qwen4CompiledDecodeEligible(_ x: MLXArray) -> Bool {
        useQwen4AffineQMM && x.ndim == 3 && x.dim(0) == 1
            && x.dim(1) >= 1 && x.dim(1) * topK < 64
            && x.dtype == .bfloat16 && SwitchGLUSortScope.minimumAssignments == nil
            && !CBv2ForwardShapeObservation.isActive
            && Qwen4ExpCompiledMoE.isEnabled
    }

    private func qwen4CompiledDecode() -> @Sendable ([MLXArray]) -> [MLXArray] {
        compiledQwen4DecodeLock.withLock {
            if let compiledQwen4Decode { return compiledQwen4Decode }
            nonisolated(unsafe) let compiled = compile(inputs: [], outputs: []) {
                [unowned self] (args: [MLXArray]) -> [MLXArray] in
                [self.forwardBody(args[0], exactTargetVerify: false)]
            }
            // Serving (no evaluating profile armed): the plain call, as before.
            let fn: @Sendable ([MLXArray]) -> [MLXArray]
            if Qwen4ExpDecodeProfile.evaluatingHooksArmed {
                fn = { args in Qwen4ExpDecodeProfile.traced { compiled(args) } }
            } else {
                fn = { compiled($0) }
            }
            compiledQwen4Decode = fn
            return fn
        }
    }

    /// Tests: whether a compiled Qwen4 decode trace was built.
    var hasCompiledQwen4Decode: Bool {
        compiledQwen4DecodeLock.withLock { compiledQwen4Decode != nil }
    }

    private func forwardBody(_ x: MLXArray, exactTargetVerify: Bool) -> MLXArray {
        let qwen4BatchedDecode =
            useQwen4AffineQMM && x.ndim == 3
            && x.dim(0) > 1 && x.dim(1) == 1
            && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0"
        // Qwen4 MTP cohort verify `[B, S, H]` (exact multirow only; no other
        // caller sends several rows of a verify window): each row routes as
        // its own window does, one M = 1 projection per column.
        let qwen4CohortVerify =
            useQwen4AffineQMM && x.ndim == 3 && x.dim(0) > 1
            && (2 ... Qwen4ExpAffineQMV.maxTokens).contains(x.dim(1))
            && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0"
        var gates: MLXArray
        if qwen4BatchedDecode {
            gates =
                Qwen4ExpRouterGEMV.applyRows(gate, x)
                ?? qwen4CanonicalBatchedRouterProjection(gate, x)
        } else if qwen4CohortVerify {
            gates =
                Qwen4ExpRouterGEMV.applyRows(gate, x)
                ?? qwen4RowExactRouterProjection(gate, x)
                ?? concatenated(
                    (0 ..< x.dim(0)).map { row in
                        qwen35A3BExactTimewiseProjection(gate, x[row ..< row + 1])
                    }, axis: 0)
        } else {
            let routerInput = Qwen4ExpStageRepeat.chained("moe.router", x) { self.gate($0) }
            if useQwen4AffineQMM, !exactTargetVerify,
                let rows = Qwen4ExpRouterGEMV.apply(gate, routerInput)
            {
                // One SIMD group per (expert, row), each row with its M = 1 bits.
                gates = rows
            } else if qwen4RoutesTimewise(x), let rows = qwen4RowExactRouterProjection(gate, x) {
                // One gathered GEMV, every column with its M = 1 bits.
                gates = rows
            } else {
                gates =
                    exactTargetVerify || qwen4RoutesTimewise(x)
                    ? qwen35A3BExactTimewiseProjection(gate, x) : gate(routerInput)
            }
        }
        // Qwen4 decode, one or two rows: after the router GEMV, the whole
        // block in two launches (router softmax/top-8 folded into the front).
        if useQwen4AffineQMM, !exactTargetVerify, Qwen4ExpFusions.isEnabled,
            Qwen4ExpExactSharedGate.enabled(),
            numExperts == 256, topK == 8, normTopkProb, Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4ExpFusedRouter.isEnabled, x.ndim == 3,
            !Qwen4ExpMoEDecodeFolds.routesInOwnLaunch(
                multirow: qwen4BatchedDecode || qwen4CohortVerify,
                tokenRows: x.dim(0) * x.dim(1)),
            x.dim(0) * x.dim(1)
                <= Qwen4ExpMoEDecodeFolds.rowLimit(
                    multirow: qwen4BatchedDecode || qwen4CohortVerify),
            let block = Qwen4ExpMoEDecodeFolds.routedBlock(
                x, routerLogits: gates, gate: sharedExpert.gateProj, up: sharedExpert.upProj,
                sharedGate: sharedExpertGate, sharedDown: sharedExpert.downProj,
                switchMLP: switchMLP, outputShape: x.shape,
                multirow: qwen4BatchedDecode || qwen4CohortVerify)
        {
            return block
        }

        let inds: MLXArray
        let scores: MLXArray
        if useQwen4AffineQMM, numExperts == 256, topK == 8, normTopkProb,
            Qwen4ExpRowOwnedRouter.enabled(),
            let fused = Qwen4ExpFusedRouter.apply(gates)
        {
            // The precise softmax and the row-owned top-8 in one launch.
            (inds, scores) = (fused.expertIDs, fused.routeScores)
        } else {
            gates = MLX.softmax(gates, axis: -1, precise: true)
            (inds, scores) = routerFinalizer(gates)
        }

        let tokenShape = x.shape
        let flattened = qwen35FlattenMoEInputs(x: x, indices: inds, scores: scores)
        let flatX = flattened.x
        let flatIndices = flattened.indices
        let flatScores = flattened.scores
        // Flash-Next folds only where the parent takes the `weightedExpertSum`
        // branch (`flatIndices.size < 64`); wider rows stay on the parent path.
        // The switch is checked first so the off path does no geometry or
        // hardware-family lookup at all.
        let allowFlashNext =
            Qwen4ExpMoEDecodeFolds.isFlashNextEnabled
            && flatIndices.size < 64
            && (Qwen4ExpMoEDecodeFolds.flashNextQualificationOverride
                ?? Qwen4ExpMoEDecodeFolds.flashNextGeometryQualified(
                    modelType: qwen4ModelType, hidden: qwen4HiddenSize,
                    intermediate: qwen4MoeIntermediateSize, experts: numExperts, topK: topK,
                    sharedIntermediate: qwen4SharedExpertIntermediateSize))
        let foldIndices =
            allowFlashNext && flatIndices.dtype == .int32
            ? flatIndices.asType(.uint32) : flatIndices
        func routedExperts() -> MLXArray {
            switchMLP.callAndWeightedReduce(
                flatX, flatIndices, weights: flatScores.asType(x.dtype),
                fuseSortedReduction: true, isProductionPrefill: true
            ).reshaped(tokenShape)
        }

        // Qwen4 decode, one or two rows: the shared expert's front, the
        // routed experts' gate/up and SwiGLU in one launch, then the down
        // projections, weighted sum and gated shared combine in one more.
        if useQwen4AffineQMM, !exactTargetVerify, Qwen4ExpFusions.isEnabled,
            Qwen4ExpExactSharedGate.enabled(),
            flatIndices.size < 64 || qwen4BatchedDecode || qwen4CohortVerify,
            flatIndices.ndim == 2,
            flatIndices.dim(0)
                <= Qwen4ExpMoEDecodeFolds.rowLimit(
                    multirow: qwen4BatchedDecode || qwen4CohortVerify),
            let front = Qwen4ExpMoEDecodeFolds.moeFront(
                x, gate: sharedExpert.gateProj, up: sharedExpert.upProj,
                sharedGate: sharedExpertGate, switchMLP: switchMLP, flatIndices: foldIndices,
                multirow: qwen4BatchedDecode || qwen4CohortVerify,
                allowFlashNext: allowFlashNext),
            let tail = Qwen4ExpMoEDecodeFolds.tail(
                swiglu: front.swiglu, sharedDown: sharedExpert.downProj, routed: front.routed,
                down: front.down, flatIndices: foldIndices,
                weights: flatScores.asType(x.dtype), gateLogit: front.gateLogit,
                outputShape: tokenShape, multirow: qwen4BatchedDecode || qwen4CohortVerify,
                allowFlashNext: allowFlashNext)
        {
            return tail
        }

        // Qwen4 decode / short verify: the shared expert's gate, up, SwiGLU
        // and gate logit in one launch, and for one or two rows the routed
        // weighted sum and the shared combine in one more
        // (`Qwen4ExpMoEDecodeFolds`, the separate launches' values).
        if useQwen4AffineQMM, !exactTargetVerify, Qwen4ExpFusions.isEnabled,
            Qwen4ExpExactSharedGate.enabled(),
            flatIndices.size < 64,
            let front = Qwen4ExpMoEDecodeFolds.sharedExpertFront(
                x, gate: sharedExpert.gateProj, up: sharedExpert.upProj,
                sharedGate: sharedExpertGate, allowFlashNext: allowFlashNext)
        {
            let weights = flatScores.asType(x.dtype)
            if let tail = Qwen4ExpMoEDecodeFolds.tail(
                swiglu: front.swiglu, sharedDown: sharedExpert.downProj, switchMLP: switchMLP,
                flatX: flatX, flatIndices: foldIndices, weights: weights,
                gateLogit: front.gateLogit, outputShape: tokenShape,
                allowFlashNext: allowFlashNext)
            {
                return tail
            }
            let sharedY = Qwen4ExpAffineQMM.apply(sharedExpert.downProj, front.swiglu)
            let routedRows = switchMLP(flatX, flatIndices)
            if let folded = Qwen4ExpMoEDecodeFolds.combine(
                routed: routedRows, scores: weights, sharedGate: front.gateLogit,
                shared: sharedY, outputShape: tokenShape,
                allowFlashNext: allowFlashNext)
            {
                return folded
            }
            let combined = weightedExpertSum(routedRows, weights).reshaped(tokenShape)
            return Qwen4ExpFusions.sharedExpertCombine(combined, front.gateLogit, sharedY)
        }

        let combined: MLXArray
        var sharedY: MLXArray
        if !useQwen4AffineQMM,
            let routedDown = switchMLP.downProjection as? Qwen35TensorParallelSwitchLinear,
            let sharedDown = sharedExpert.downProj as? any Qwen35TensorParallelPackedPartial
        {
            // Tensor parallel: the shared expert's FP32 partial is packed after
            // the routed experts' rows in their one collective. Every value
            // keeps its own cross-rank sum and rounds where it did before.
            let shared = sharedExpert.qwen35TensorParallelPartial(
                x, exact: exactTargetVerify, down: sharedDown)
            let packed = routedDown.carrying(shared.partial, through: routedExperts)
            combined = packed.output
            sharedY = packed.rowsSum.asType(shared.dtype)
        } else {
            combined = Qwen4ExpDecodeProfile.substage("moe.experts") { routedExperts() }
            sharedY = Qwen4ExpDecodeProfile.substage("moe.shared") {
                useQwen4AffineQMM && !exactTargetVerify
                    ? sharedExpert.qwen4AffinePrefill(x)
                    : sharedExpert.qwen35TargetVerify(x, exact: exactTargetVerify)
            }
        }
        // Qwen4: the N=1 8-bit gate takes the exact affine QMV at every
        // width (equal to stock qmv at T=1, the same bits at verify width).
        let sharedGate =
            exactTargetVerify
            ? qwen35A3BExactTimewiseProjection(sharedExpertGate, x)
            : (useQwen4AffineQMM
                && Qwen4ExpExactSharedGate.enabled()
                ? Qwen4ExpAffineQMM.apply(sharedExpertGate, x) : sharedExpertGate(x))
        if useQwen4AffineQMM && Qwen4ExpFusions.isEnabled {
            return Qwen4ExpFusions.sharedExpertCombine(combined, sharedGate, sharedY)
        }
        // qwen3_5: the same compiled kernel (the same ops at their dtypes, so
        // the same values) in place of a sigmoid, a multiply and an add.
        if !useQwen4AffineQMM, Qwen35DecodeFusions.isEnabledV2 {
            return Qwen4ExpFusions.sharedExpertCombine(combined, sharedGate, sharedY)
        }
        sharedY = sigmoid(sharedGate) * sharedY

        return combined + sharedY
    }
}

extension Qwen35SparseMoeBlock {
    /// One-stream decode (`[1, 1, D]`): the block's output before its sum, for
    /// `Qwen35ExpertTail` to finish with the next residual norm; nil where the
    /// kernel does not cover the call (the caller runs `callAsFunction`). The
    /// routing and projections are `callAsFunction`'s, unchanged.
    func decodeTailParts(_ x: MLXArray) -> Qwen35ExpertTail.Parts? {
        guard !useQwen4AffineQMM, Qwen35DecodeFusions.isEnabledV2,
            x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1,
            !Qwen35BatchDecodeProjection.applies(x), !Qwen35BatchDecodeProjection.exactApplies(x),
            !(switchMLP.downProjection is Qwen35TensorParallelSwitchLinear),
            !(sharedExpert.downProj is any Qwen35TensorParallelPackedPartial),
            Qwen35ExpertTail.supports(width: x.dim(-1), experts: topK, dtype: x.dtype)
        else { return nil }
        let gates = MLX.softmax(gate(x), axis: -1, precise: true)
        let (inds, scores) = routerFinalizer(gates)
        let flattened = qwen35FlattenMoEInputs(x: x, indices: inds, scores: scores)
        // `callAndWeightedReduce`'s one-stream path is
        // `weightedExpertSum(callAsFunction(x, indices), weights)`.
        let rows = switchMLP(flattened.x, flattened.indices)
        let weights = flattened.scores.asType(x.dtype)
        guard rows.dtype == x.dtype, rows.dim(-1) == x.dim(-1), rows.size == topK * x.dim(-1)
        else { return nil }
        let shared = sharedExpert.qwen35TargetVerify(x, exact: false)
        let sharedGate = sharedExpertGate(x)
        guard shared.dtype == x.dtype, sharedGate.dtype == x.dtype else { return nil }
        return Qwen35ExpertTail.Parts(
            rows: rows, weights: weights, sharedGate: sharedGate, shared: shared)
    }
}

extension Qwen35SparseMoeBlock {
    /// Tensor parallel, a batched decode or verify rectangle `[B, S, H]`:
    /// each row's router, shared expert and selected experts compute exactly
    /// what that row's own call computes (`[1, S, H]`, routes unsorted below
    /// 64), and every row's packed FP32 partials (its selected experts' rows,
    /// then its shared expert's) cross in ONE collective, as a dense
    /// row-parallel projection's rows do (`Qwen35BatchDecodeProjecting`), not
    /// one collective per row. A collective adds every element across the
    /// ranks on its own, so each sum, and every value rounded from it, is
    /// bit-identical to the row's own call. Nil where the rows would sort
    /// their routes or the block has no tensor-parallel projections.
    fileprivate func tensorParallelRows(_ x: MLXArray, exactTargetVerify: Bool) -> MLXArray? {
        guard !useQwen4AffineQMM, x.ndim == 3, x.dim(1) * topK < 64,
            let routedDown = switchMLP.downProjection as? Qwen35TensorParallelSwitchLinear,
            let sharedDown = sharedExpert.downProj as? any Qwen35TensorParallelPackedPartial
        else { return nil }
        let width = routedDown.shape.outputDims
        var routedRows: [Int] = []
        var weights: [MLXArray] = []
        var partials: [MLXArray] = []
        var sharedPartials: [(partial: MLXArray, dtype: DType)] = []
        for index in 0 ..< x.dim(0) {
            let row = x[index ..< index + 1]
            var gates = exactTargetVerify ? qwen35A3BExactTimewiseProjection(gate, row) : gate(row)
            gates = MLX.softmax(gates, axis: -1, precise: true)
            let (inds, scores) = routerFinalizer(gates)
            let flattened = qwen35FlattenMoEInputs(x: row, indices: inds, scores: scores)
            let shared = sharedExpert.qwen35TensorParallelPartial(
                row, exact: exactTargetVerify, down: sharedDown)
            let routed = routedDown.withoutCollective { switchMLP(flattened.x, flattened.indices) }
            routedRows.append(routed.size / width)
            weights.append(flattened.scores.asType(row.dtype))
            partials += [routed.reshaped([-1, width]), shared.partial.reshaped([-1, width])]
            sharedPartials.append(shared)
        }
        let summed = routedDown.sum(concatenated(partials, axis: 0))
        var offset = 0
        let outputs = (0 ..< x.dim(0)).map { index -> MLXArray in
            let row = x[index ..< index + 1]
            let routedEnd = offset + routedRows[index]
            let sharedRows = sharedPartials[index].partial.size / width
            let routed = summed[offset ..< routedEnd].reshaped([-1, topK, width]).asType(row.dtype)
            var sharedY = summed[routedEnd ..< (routedEnd + sharedRows)]
                .reshaped(sharedPartials[index].partial.shape).asType(sharedPartials[index].dtype)
            offset = routedEnd + sharedRows
            let combined = weightedExpertSum(routed, weights[index]).reshaped(row.shape)
            let sharedGate =
                exactTargetVerify
                ? qwen35A3BExactTimewiseProjection(sharedExpertGate, row) : sharedExpertGate(row)
            sharedY = sigmoid(sharedGate) * sharedY
            return combined + sharedY
        }
        return concatenated(outputs, axis: 0)
    }
}

extension Qwen3NextMLP {
    func qwen35TargetVerify(_ x: MLXArray, exact: Bool) -> MLXArray {
        if Qwen35BatchDecodeProjection.applies(x) || Qwen35BatchDecodeProjection.exactApplies(x) {
            // Exact vectors: gate, up and the SwiGLU in one launch (the same
            // values as the two projections and `siluMultiply`).
            if Qwen35BatchDecodeProjection.exactApplies(x), Qwen35DecodeFusions.isEnabledV2,
                AffineQuantizedVectors.fusesSwiGLU(vectors: x.size / x.dim(-1)),
                type(of: gateProj) == QuantizedLinear.self,
                type(of: upProj) == QuantizedLinear.self,
                let gatePacked = gateProj as? QuantizedLinear,
                let upPacked = upProj as? QuantizedLinear,
                let hidden = AffineQuantizedVectors.projectSwiGLU(x, gate: gatePacked, up: upPacked)
            {
                return Qwen35BatchDecodeProjection.linear(downProj, hidden)
            }
            let gate = Qwen35BatchDecodeProjection.linear(gateProj, x)
            let up = Qwen35BatchDecodeProjection.linear(upProj, x)
            let hidden =
                Qwen35DecodeFusions.isEnabledV2
                ? Qwen35DecodeFusions.siluMultiply(gate, up) : silu(gate) * up
            return Qwen35BatchDecodeProjection.linear(downProj, hidden)
        }
        guard exact else { return self(x) }
        let (gate, up) = qwen35A3BExactW4G64ProjectionPair(
            gateProj, upProj, x)
        return qwen35A3BExactW4G64Projection(downProj, silu(gate) * up)
    }

    /// The FP32 partial a tensor-parallel down projection sums inside
    /// `qwen35TargetVerify` (the sparse block never reaches its batched-row
    /// branch: it splits a decode batch into rows first), from the same
    /// gate/up arithmetic, and the dtype that sum is rounded to.
    func qwen35TensorParallelPartial(
        _ x: MLXArray, exact: Bool, down: any Qwen35TensorParallelPackedPartial
    ) -> (partial: MLXArray, dtype: DType) {
        guard exact else {
            let hidden = silu(gateProj(x)) * upProj(x)
            return (down.qwen35TensorParallelPartial(hidden), hidden.dtype)
        }
        let (gate, up) = qwen35A3BExactW4G64ProjectionPair(gateProj, upProj, x)
        let hidden = silu(gate) * up
        return (
            qwen35A3BTimewiseProjection(hidden) { down.qwen35TensorParallelPartial($0) },
            hidden.dtype
        )
    }
}

// MARK: - Decoder Layer

final class Qwen35DecoderLayer: Module {

    // A recursive update reaches nested modules without their overrides.
    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer { notifyParameterUpdateObservers(of: parameters) }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    @ModuleInfo(key: "mlp") var mlp: Module

    /// - Parameters:
    ///   - forceFullAttention: build a full-attention layer whatever the
    ///     schedule says (the upstream MTP predictor's layers).
    ///   - fuseGateUp: forwarded to ``Qwen35SparseMoeBlock``. Heads whose
    ///     checkpoints keep split expert projections pass false.
    init(
        _ args: Qwen35TextConfiguration, layerIdx: Int, forceFullAttention: Bool = false,
        fuseGateUp: Bool = true
    ) {
        self.isLinear = forceFullAttention ? false : args.isLinearLayer(layerIdx)

        if isLinear {
            _linearAttn.wrappedValue = Qwen35GatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen35Attention(args)
        }

        if args.numExperts > 0 {
            _mlp.wrappedValue = Qwen35SparseMoeBlock(args, fuseGateUp: fuseGateUp)
        } else {
            _mlp.wrappedValue = Qwen3NextMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }

        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        nConfirmed: Int = 0,
        positionIds: MLXArray? = nil,
        positionOffset: Int? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        // Port of omlx commit 696d90a:
        //   patches/mlx_lm_mtp/qwen35_model.py DecoderLayer.__call__
        // Passes nConfirmed through to the linear-attention sublayer.
        let r: MLXArray
        if isLinear {
            r = linearAttn!(
                inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache,
                nConfirmed: nConfirmed, checkpointAfter: checkpointAfter)
        } else {
            r = selfAttn!(
                inputLayerNorm(x), mask: attentionMask, cache: cache,
                positionIds: positionIds, positionOffset: positionOffset)
        }

        let h = x + r
        return h + (mlp as! UnaryLayer)(postAttentionLayerNorm(h))
    }

    func cbv2Forward(
        _ x: MLXArray,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false,
        exactTargetVerify: Bool = false
    ) -> MLXArray {
        let r: MLXArray
        if isLinear {
            precondition(attentionCache == nil, "Qwen35 recurrent layer received attention KV")
            if captureRecurrentWindow {
                r = linearAttn!.cbv2ForwardCaptured(
                    inputLayerNorm(x), modelLayerIndex: modelLayerIndex,
                    recurrentState: recurrentState,
                    exactTargetVerify: exactTargetVerify)
            } else {
                r = linearAttn!.cbv2Forward(
                    inputLayerNorm(x), modelLayerIndex: modelLayerIndex,
                    recurrentState: recurrentState)
            }
        } else {
            guard let attentionCache else {
                preconditionFailure("Qwen35 full-attention layer is missing its CBv2 cache")
            }
            r = selfAttn!.cbv2Forward(
                inputLayerNorm(x), cache: attentionCache, positionIds: positionIds,
                exactTargetVerify: exactTargetVerify)
        }
        let h = x + r
        let normalized = postAttentionLayerNorm(h)
        let feedForward: MLXArray
        if let sparse = mlp as? Qwen35SparseMoeBlock {
            feedForward = sparse(
                normalized, exactTargetVerify: exactTargetVerify)
        } else if let dense = mlp as? Qwen3NextMLP {
            feedForward = dense.qwen35TargetVerify(
                normalized, exact: exactTargetVerify)
        } else {
            preconditionFailure("Qwen35 decoder has an unsupported MLP module")
        }
        return h + feedForward
    }
    /// `x + add` (`add` rounded to `x`'s dtype first: a tensor-parallel FP32
    /// sum, `Qwen35BatchDecodeScope.deferRowParallelCast`) and `norm` of it,
    /// in one kernel where `ResidualRMSNorm` covers them; the same values.
    ///
    /// A stream narrower than its normalizers (Prism/Bonsai: the packed
    /// embedding's FP16 rows under FP32 norms and projections) is promoted to
    /// FP32 by `cbv2Forward`'s first sum and stays FP32. Rounding the wider
    /// branch to the stream's dtype would keep every later value in FP16, so
    /// such a sum is the unfused `x + add`.
    static func residualNorm(_ x: MLXArray, _ add: MLXArray?, _ norm: RMSNorm) -> (
        MLXArray, MLXArray
    ) {
        guard let add else { return (x, norm(x)) }
        if norm.weight.dtype != x.dtype, add.dtype != x.dtype {
            let sum = x + add
            return (sum, norm(sum))
        }
        if type(of: norm) == RMSNorm.self,
            let fused = ResidualRMSNorm.apply(x, add, weight: norm.weight, eps: norm.eps)
        {
            return fused
        }
        let sum = x + add.asType(x.dtype)
        return (sum, norm(sum))
    }

    /// `cbv2Forward` with each residual sum fused into the RMSNorm after it:
    /// takes the residual stream and the previous layer's feed-forward output
    /// still to be added (nil before the first layer); returns this layer's
    /// residual stream and its own feed-forward output, still to be added by
    /// the next layer's input norm (or the final norm). Every value is the one
    /// `cbv2Forward` computes.
    /// A layer's output still to be added to the residual stream by the next
    /// residual norm: an array, or a sparse block's parts before their sum
    /// (`Qwen35ExpertTail` adds them in the norm's kernel).
    enum Pending {
        case add(MLXArray)
        case experts(Qwen35ExpertTail.Parts)

        /// The value to add, as the unfused ops write it.
        var value: MLXArray {
            switch self {
            case .add(let add): return add
            case .experts(let parts): return parts.output
            }
        }
    }

    /// `residualNorm` for a pending output of either kind.
    static func residualNorm(_ x: MLXArray, _ pending: Pending?, _ norm: RMSNorm) -> (
        MLXArray, MLXArray
    ) {
        switch pending {
        case .experts(let parts)
        where type(of: norm) == RMSNorm.self && norm.weight.dtype == x.dtype
            && parts.shared.dtype == x.dtype:
            return Qwen35ExpertTail.apply(x, parts, weight: norm.weight, eps: norm.eps)
        case .experts(let parts):
            return residualNorm(x, parts.output, norm)
        case .add(let add):
            return residualNorm(x, add, norm)
        case nil:
            return residualNorm(x, nil as MLXArray?, norm)
        }
    }

    func cbv2ForwardResidual(
        _ residual: MLXArray, pending: Pending?,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false,
        exactTargetVerify: Bool = false
    ) -> (residual: MLXArray, pending: Pending) {
        let (x, normalizedInput) = Self.residualNorm(residual, pending, inputLayerNorm)
        let r: MLXArray
        if isLinear {
            precondition(attentionCache == nil, "Qwen35 recurrent layer received attention KV")
            if captureRecurrentWindow {
                r = linearAttn!.cbv2ForwardCaptured(
                    normalizedInput, modelLayerIndex: modelLayerIndex,
                    recurrentState: recurrentState,
                    exactTargetVerify: exactTargetVerify)
            } else {
                r = linearAttn!.cbv2Forward(
                    normalizedInput, modelLayerIndex: modelLayerIndex,
                    recurrentState: recurrentState)
            }
        } else {
            guard let attentionCache else {
                preconditionFailure("Qwen35 full-attention layer is missing its CBv2 cache")
            }
            r = selfAttn!.cbv2Forward(
                normalizedInput, cache: attentionCache, positionIds: positionIds,
                exactTargetVerify: exactTargetVerify)
        }
        let (h, normalized) = Self.residualNorm(x, r, postAttentionLayerNorm)
        let feedForward: MLXArray
        if let sparse = mlp as? Qwen35SparseMoeBlock {
            if !exactTargetVerify, !captureRecurrentWindow,
                let parts = sparse.decodeTailParts(normalized)
            {
                return (h, .experts(parts))
            }
            feedForward = sparse(
                normalized, exactTargetVerify: exactTargetVerify)
        } else if let dense = mlp as? Qwen3NextMLP {
            feedForward = dense.qwen35TargetVerify(
                normalized, exact: exactTargetVerify)
        } else {
            preconditionFailure("Qwen35 decoder has an unsupported MLP module")
        }
        return (h, .add(feedForward))
    }

    /// A prompt chunk's stream between layer phases (`cbv2Forward` or `cbv2ForwardResidual`).
    enum PromptStream {
        case plain(MLXArray)
        case fused(residual: MLXArray, pending: MLXArray?)
    }

    /// Phase one of that forward: the input norm and the mixer through its output projection.
    /// A recurrent layer reads `carry` and replaces it.
    func promptMixer(
        _ stream: PromptStream, modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?, carry: inout CBv2RecurrentLayerState?
    ) -> (stream: PromptStream, mixed: MLXArray) {
        let normalizedInput: MLXArray
        let next: PromptStream
        switch stream {
        case .plain(let x):
            normalizedInput = inputLayerNorm(x)
            next = stream
        case .fused(let residual, let pending):
            let (x, normalized) = Self.residualNorm(residual, pending, inputLayerNorm)
            normalizedInput = normalized
            next = .fused(residual: x, pending: nil)
        }
        if isLinear {
            precondition(attentionCache == nil, "Qwen35 recurrent layer received attention KV")
            let (output, states) = linearAttn!.cbv2Recurrent(normalizedInput, states: [carry])
            carry = states[0]
            return (next, output)
        }
        guard let attentionCache else {
            preconditionFailure("Qwen35 full-attention layer is missing its CBv2 cache")
        }
        return (next, selfAttn!.cbv2Forward(normalizedInput, cache: attentionCache))
    }

    /// Phase two: the residual sum, the post-attention norm and the MLP.
    func promptFeedForward(_ stream: PromptStream, mixed: MLXArray) -> PromptStream {
        switch stream {
        case .plain(let x):
            let h = x + mixed
            return .plain(h + promptMLP(postAttentionLayerNorm(h)))
        case .fused(let x, _):
            let (h, normalized) = Self.residualNorm(x, mixed, postAttentionLayerNorm)
            return .fused(residual: h, pending: promptMLP(normalized))
        }
    }

    private func promptMLP(_ normalized: MLXArray) -> MLXArray {
        if let sparse = mlp as? Qwen35SparseMoeBlock {
            return sparse(normalized, exactTargetVerify: false)
        } else if let dense = mlp as? Qwen3NextMLP {
            return dense.qwen35TargetVerify(normalized, exact: false)
        }
        preconditionFailure("Qwen35 decoder has an unsupported MLP module")
    }
}

// MARK: - Text Model

public class Qwen35TextModelInner: Module {

    // A recursive update reaches nested modules without their overrides.
    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer { notifyParameterUpdateObservers(of: parameters) }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Qwen35DecoderLayer]

    /// Metadata-only inspection for packed variants whose normalizers promote
    /// activations. No tensor evaluation or serving arithmetic changes.
    var cbv2UniformLayerNormDType: DType? {
        guard let dtype = layers.first?.inputLayerNorm.weight.dtype,
            layers.allSatisfy({
                $0.inputLayerNorm.weight.dtype == dtype
                    && $0.postAttentionLayerNorm.weight.dtype == dtype
            })
        else { return nil }
        return dtype
    }
    let norm: RMSNorm

    /// First recurrent and first full-attention layer; `nil` when the
    /// schedule has no layer of that kind. Their caches carry the masks.
    let ssmIdx: Int?
    let faIdx: Int?
    let exactTargetVerify: Bool

    init(_ args: Qwen35TextConfiguration) {
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        let layers = (0 ..< args.hiddenLayers).map { layerIdx in
            Qwen35DecoderLayer(args, layerIdx: layerIdx)
        }
        self.layers = layers

        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.ssmIdx = layers.firstIndex(where: { $0.isLinear })
        self.faIdx = layers.firstIndex(where: { !$0.isLinear })
        self.exactTargetVerify =
            Qwen35A3BConstructionContext.targetVerifyArithmetic == .exactM1

        super.init()
    }

    /// Returns the pre-norm hidden state from the final layer.
    ///
    /// The caller (`Qwen35TextModel`) applies `norm` and the LM head on top.
    /// This split returns logits and raw capture rows in one pass; the bound
    /// Qwen MTP adapter applies this same final norm at trusted-history ingress.
    ///
    /// Port of omlx commit 696d90a:
    ///   patches/mlx_lm_mtp/qwen35_model.py `_patch_qwen3_5_text_model`
    ///   (returns hidden_states before self.model.norm so TextModel can apply it)
    func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache?]? = nil,
        nConfirmed: Int = 0,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        var hiddenStates = inputEmbeddings ?? embedTokens(inputs)

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let faMask =
            faIdx.map {
                createAttentionMask(h: hiddenStates, cache: cacheArray?[$0])
            } ?? .none
        let ssmMask = ssmIdx.flatMap {
            createSSMMask(h: hiddenStates, cache: cacheArray?[$0] as? MambaCache)
        }

        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask =
                layer.isLinear
                ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask,
                cache: cacheArray?[i], nConfirmed: nConfirmed, positionIds: positionIds,
                checkpointAfter: checkpointAfter)
        }

        // Return pre-norm hidden states. Norm is applied by Qwen35TextModel.
        return hiddenStates
    }

    /// Backbone hidden states with optional final normalization (the
    /// upstream entry point). `callAsFunction` returns the pre-norm rows.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache?]? = nil,
        applyFinalNorm: Bool,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        let hidden = self(inputs, cache: cache, checkpointAfter: checkpointAfter)
        return applyFinalNorm ? norm(hidden) : hidden
    }

    /// Rebuild every recurrent layer at the same committed verify boundary.
    /// Eligibility is checked for every layer before persistent state changes.
    /// Attention caches are intentionally untouched; the caller trims their
    /// rejected suffix after recurrent replay succeeds.
    func replayRecurrentPrefix(
        cache: [KVCache?], committedRows: Int
    ) -> Bool {
        guard cache.count == layers.count, committedRows > 0 else {
            clearRecurrentPrefixReplay(cache: cache)
            return false
        }

        var foundRecurrentLayer = false
        for (i, layer) in layers.enumerated() where layer.isLinear {
            foundRecurrentLayer = true
            guard let mamba = cache[i] as? MambaCache,
                let linear = layer.linearAttn,
                linear.canReplayPrefix(
                    cache: mamba, committedRows: committedRows)
            else {
                clearRecurrentPrefixReplay(cache: cache)
                return false
            }
        }
        guard foundRecurrentLayer else {
            clearRecurrentPrefixReplay(cache: cache)
            return false
        }

        for (i, layer) in layers.enumerated() where layer.isLinear {
            guard let mamba = cache[i] as? MambaCache,
                let linear = layer.linearAttn,
                linear.replayPrefix(
                    cache: mamba, committedRows: committedRows)
            else {
                clearRecurrentPrefixReplay(cache: cache)
                return false
            }
        }
        return true
    }

    /// Discard verify-only recurrent data without changing committed cache
    /// state. Used after full acceptance and by fallback/reset paths.
    func clearRecurrentPrefixReplay(cache: [KVCache?]) {
        for case let arrays as ArraysCache in cache.compactMap({ $0 }) {
            arrays.clearMTPTransientState()
        }
    }

    func cbv2Forward(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false
    ) -> MLXArray {
        precondition(
            caches.count == layers.filter({ !$0.isLinear }).count,
            "Qwen35 CBv2 requires only full-attention caches")
        let shapeCall =
            CBv2ForwardShapeObservation.isActive
            ? CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: inputs.dim(0), sequenceWidth: inputs.dim(1)) : nil
        defer { shapeCall?.end() }
        return PrismHadamardPrefillCarry.withScope(
            isPacked: embedTokens is HadamardQuantizedEmbedding,
            batch: inputs.dim(0), width: inputs.dim(1),
            hasEmbeddings: inputEmbeddings != nil, hasPositions: positionIds != nil,
            capturesState: captureRecurrentWindow, caches: caches
        ) {
            var hiddenStates = inputEmbeddings ?? embedTokens(inputs)
            var attentionIndex = 0
            let submissionStride = Qwen35LayerSubmission.stride
            let observer = Qwen35LayerSubmission.observer
            for (modelLayerIndex, layer) in layers.enumerated() {
                let attentionCache: (any CBv2AttendingLayerCache)?
                if layer.isLinear {
                    attentionCache = nil
                } else {
                    attentionCache = caches[attentionIndex]
                    precondition(
                        attentionCache!.kind.modelLayerIndex == nil
                            || attentionCache!.kind.modelLayerIndex == modelLayerIndex,
                        "Qwen35 CBv2 attention cache mapped to the wrong model layer")
                    attentionIndex += 1
                }
                hiddenStates = layer.cbv2Forward(
                    hiddenStates,
                    modelLayerIndex: modelLayerIndex,
                    attentionCache: attentionCache,
                    recurrentState: recurrentState,
                    positionIds: positionIds,
                    captureRecurrentWindow: captureRecurrentWindow,
                    exactTargetVerify: captureRecurrentWindow && exactTargetVerify)
                if let observer {
                    observer(modelLayerIndex, hiddenStates)
                } else if submissionStride > 0, (modelLayerIndex + 1) % submissionStride == 0,
                    modelLayerIndex + 1 < layers.count
                {
                    asyncEval(hiddenStates)
                }
            }
            return hiddenStates
        }
    }
    /// Whether decode-shaped forwards fuse each residual sum into the RMSNorm
    /// after it (`cbv2ForwardNormalized`). Diagnostic only:
    /// `DARKBLOOM_RESIDUAL_RMS_NORM=0` (`ResidualRMSNorm.isEnabled`).
    static var fusesResidualNorms: Bool { ResidualRMSNorm.isEnabled }

    /// `cbv2Forward` and the final norm of its hidden rows, with every
    /// residual sum fused into the RMSNorm that follows it (the next layer's
    /// input norm, or `norm`): `(hidden, norm(hidden))`, the same values as
    /// `cbv2Forward` then `norm`. A row-parallel projection inside may return
    /// its FP32 sum unrounded (`Qwen35BatchDecodeScope.deferRowParallelCast`):
    /// the fused step rounds it as the projection would have.
    func cbv2ForwardNormalized(
        _ inputs: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray? = nil,
        captureRecurrentWindow: Bool = false
    ) -> (hidden: MLXArray, normalized: MLXArray) {
        precondition(
            caches.count == layers.filter({ !$0.isLinear }).count,
            "Qwen35 CBv2 requires only full-attention caches")
        let shapeCall =
            CBv2ForwardShapeObservation.isActive
            ? CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: inputs.dim(0), sequenceWidth: inputs.dim(1)) : nil
        defer { shapeCall?.end() }
        return PrismHadamardPrefillCarry.withScope(
            isPacked: embedTokens is HadamardQuantizedEmbedding,
            batch: inputs.dim(0), width: inputs.dim(1),
            hasEmbeddings: inputEmbeddings != nil, hasPositions: positionIds != nil,
            capturesState: captureRecurrentWindow, caches: caches
        ) {
            Qwen35BatchDecodeScope.$deferRowParallelCast.withValue(true) {
                var residual = inputEmbeddings ?? embedTokens(inputs)
                var pending: Qwen35DecoderLayer.Pending?
                var attentionIndex = 0
                let submissionStride = Qwen35LayerSubmission.stride
                let observer = Qwen35LayerSubmission.observer
                for (modelLayerIndex, layer) in layers.enumerated() {
                    let attentionCache: (any CBv2AttendingLayerCache)?
                    if layer.isLinear {
                        attentionCache = nil
                    } else {
                        attentionCache = caches[attentionIndex]
                        precondition(
                            attentionCache!.kind.modelLayerIndex == nil
                                || attentionCache!.kind.modelLayerIndex == modelLayerIndex,
                            "Qwen35 CBv2 attention cache mapped to the wrong model layer")
                        attentionIndex += 1
                    }
                    (residual, pending) = layer.cbv2ForwardResidual(
                        residual, pending: pending,
                        modelLayerIndex: modelLayerIndex,
                        attentionCache: attentionCache,
                        recurrentState: recurrentState,
                        positionIds: positionIds,
                        captureRecurrentWindow: captureRecurrentWindow,
                        exactTargetVerify: captureRecurrentWindow && exactTargetVerify)
                    if let observer {
                        // The layer's output h = x + T(r), as the next residual norm sums it.
                        observer(modelLayerIndex, residual + pending!.value.asType(residual.dtype))
                    } else if submissionStride > 0, (modelLayerIndex + 1) % submissionStride == 0,
                        modelLayerIndex + 1 < layers.count
                    {
                        switch pending! {
                        case .add(let add): asyncEval(residual, add)
                        case .experts(let parts):
                            asyncEval(
                                residual, parts.rows, parts.weights, parts.sharedGate, parts.shared)
                        }
                    }
                }
                let (hidden, normalized) = Qwen35DecoderLayer.residualNorm(residual, pending, norm)
                return (hidden, normalized)
            }
        }
    }
}

public class Qwen35TextModel: Module, LLMModel, KVCacheDimensionProvider {

    // A recursive update reaches nested modules without their overrides.
    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer { notifyParameterUpdateObservers(of: parameters) }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: Qwen35TextModelInner
    let configuration: Qwen35TextConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    /// MTP head. Non-nil only when `_qwen35MTPEnabled == true` at init time
    /// AND `args.mtpNumHiddenLayers > 0`.
    /// omlx: patches/mlx_lm_mtp/qwen35_model.py TextModel.__init__ (MTPModule attachment)
    @ModuleInfo(key: "mtp") var mtp: Qwen35MTPModule?

    /// Checkpoint quantization policy staged by `loadWeights` (via
    /// `QuantizationPolicyReceiving`) before `sanitize` runs; drives the
    /// per-layer decision whether routed-expert gate/up halves may fuse.
    /// `nil` for unquantized checkpoints.
    public var checkpointPerLayerQuantization: BaseConfiguration.PerLayerQuantization?

    public init(_ args: Qwen35TextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen35TextModelInner(args)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                args.hiddenSize, args.outputHeadSize ?? args.vocabularySize, bias: false)
        }

        // Attach MTP head only when enabled and config declares MTP layers.
        // omlx: `if n_mtp > 0 and is_mtp_active(): self.mtp = q35.MTPModule(args)`
        if args.mtpNumHiddenLayers > 0 && _qwen35MTPEnabled && args.outputHeadSize == nil {
            _mtp.wrappedValue = Qwen35MTPModule(args)
        }
    }

    /// Lifecycle hook (`LanguageModel.prepare()`): build the fused GDN input
    /// projections eagerly, as upstream does, instead of on the first forward.
    public func prepare() throws {
        for layer in model.layers {
            layer.linearAttn?.prepareFusedInputProjection()
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        // Inner model now returns pre-norm hidden; apply norm + lm_head here.
        // omlx: TextModel.__call__ (normed = self.model.norm(hidden); out = lm_head(normed))
        let hidden = model(inputs, cache: cache)
        var out = model.norm(hidden)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: false)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: true)
    }

    /// The `LMInput` entry point of the upstream token iterators. It runs the
    /// same backbone, final norm, and head as `callAsFunction(_:cache:)`.
    /// When `mtpEmitFlagKey` is set, it also emits the drafter state that
    /// `MTPSpeculativeTokenIterator` reads and saves the recurrent checkpoint
    /// that `mtpCacheCheckpointIndexKey` asks for.
    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        let emitDrafterState = state?[mtpEmitFlagKey] ?? false
        let hiddenStates = model.forward(
            input.tokens, cache: cache, applyFinalNorm: true,
            checkpointAfter: emitDrafterState ? state?[mtpCacheCheckpointIndexKey] : nil)

        let projection: Module = lmHead ?? model.embedTokens
        let projectionInput =
            lastTokenOnly && !emitDrafterState
            ? quantizedVocabularyProjectionInput(hiddenStates, projection: projection)
            : hiddenStates
        let logits: MLXArray
        if let lmHead {
            logits = lmHead(projectionInput)
        } else {
            logits = model.embedTokens.asLinear(projectionInput)
        }

        guard emitDrafterState else {
            return LMOutput(logits: logits)
        }

        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hiddenStates
        outState[mtpSharedKVStatesKey] = qwen35SharedKVState(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVOffsetsKey] = qwen35SharedKVOffsets(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVSourceIndicesKey] =
            model.faIdx.map {
                ["full_attention": $0]
            } ?? [:]
        return LMOutput(logits: logits, state: outState)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            // Full-attention layers honor maxKVSize; GDN / linear layers keep
            // a fixed recurrent state that cannot be token-windowed.
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.cbv2LayerKinds }

    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        configuration.cbv2RecurrentStateSpec(
            activationDType: cbv2CheckpointActivationDType ?? model.embedTokens.weight.dtype)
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
        // Port of omlx commit 696d90a:
        //   patches/mlx_lm_mtp/qwen35_model.py TextModel.sanitize
        //
        // Key differences from stock mlx-lm:
        //  1. Gate norm shift on unsanitized conv1d shape ONLY (not on MTP key presence).
        //     Stock code uses `hasMTPWeights || hasUnsanitizedConv1d`, which double-shifts
        //     already-converted MLX checkpoints that have mtp.* keys.
        //  2. Keep mtp.* keys when the MTP head is attached; strip them otherwise.
        //  3. Extend norm-shift key set with MTP-specific norm names.

        let hasUnsanitizedConv1d = weights.contains { key, value in
            key.contains("conv1d.weight") && value.dim(-1) != 1
        }
        let shouldShiftNormWeights = hasUnsanitizedConv1d  // NOT hasMTPWeights

        var weights = weights

        // Routed experts are built fused (`SwitchGLU(fuseGateUp: true)`), and
        // the `qwen3_5_text` registry entry reaches this sanitizer directly —
        // without the MoE/VLM wrappers that call the fusion helper. Apply it
        // here so raw stacked `experts.gate_up_proj` exports and converted
        // split `switch_mlp.{gate,up}_proj.*` checkpoints both match the
        // module tree. Idempotent, so the wrapper paths that already fused
        // are unaffected; `mtp.*` keys stay split.
        if configuration.numExperts > 0 {
            weights = qwen35FuseSwitchMLPGateUp(
                weights: weights,
                perLayerQuantization: checkpointPerLayerQuantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: self) })
        }

        // Keep mtp.* keys if the head is attached; strip them otherwise.
        // omlx: `if not hasattr(self, "mtp"): weights = {k:v if "mtp." not in k}`
        if mtp == nil {
            weights = weights.filter { !$0.key.contains("mtp.") }
        } else if !weights.keys.contains(where: { $0.contains("mtp.") }) {
            // MTP enabled but no mtp.* keys in checkpoint → needs re-conversion.
            // omlx: raises ValueError with "weights are missing the mtp.* tensors"
            print(
                "[WARNING] Qwen35TextModel.sanitize: MTP head is enabled but no mtp.* "
                    + "weights found. Load will likely fail or produce garbage. "
                    + "Re-convert the checkpoint with a converter that preserves MTP weights.")
        }

        // Drops every tensor of a tied `lm_head` module, including the
        // `scales`/`biases` of a quantized head.
        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        // Extended norm key set includes MTP-specific names.
        // omlx: norm_keys tuple with ".pre_fc_norm_hidden.weight" etc.
        let normKeys = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            ".pre_fc_norm_hidden.weight",
            ".pre_fc_norm_embedding.weight",
            "mtp.norm.weight",
        ]

        for k in Array(weights.keys) {
            guard let v = weights[k] else { continue }
            if k.contains("conv1d.weight") && v.dim(-1) != 1 {
                weights[k] = v.movedAxis(source: 2, destination: 1)
                continue
            }
            if shouldShiftNormWeights
                && normKeys.contains(where: { k.hasSuffix($0) })
                && v.ndim == 1
            {
                weights[k] = v + MLXArray(1, dtype: v.dtype)
            }
        }

        return weights
    }
}

extension Qwen35TextModel: CBv2PositionAxisProviding {
    public var cbv2PositionAxisCount: Int? { 3 }
}

extension Qwen35TextModel: CBv2PositionedRecurrentLanguageModelForwardable,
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
        preconditionFailure("Qwen35 embedding prefill requires request-owned recurrent state")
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
        let caches = cache ?? []
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen35 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        return Qwen35BatchDecodeProjection.withModel(inputs) {
            let normalized: MLXArray
            if Qwen35TextModelInner.fusesResidualNorms {
                normalized =
                    model.cbv2ForwardNormalized(
                        inputs, inputEmbeddings: inputEmbedding, caches: attending,
                        recurrentState: recurrentState, positionIds: positionIds
                    ).normalized
            } else {
                let hidden = model.cbv2Forward(
                    inputs, inputEmbeddings: inputEmbedding, caches: attending,
                    recurrentState: recurrentState, positionIds: positionIds)
                normalized = model.norm(hidden)
            }
            return lmHead.map { Qwen35BatchDecodeProjection.linear($0, normalized) }
                ?? Qwen35BatchDecodeProjection.embedding(model.embedTokens, normalized)
        }
    }
}

// MARK: - ContinuousBatchingV2 prompt-only output narrowing

/// CBv2 consumes only the final prompt position, so the prompt path skips
/// the [B, L, 248320] vocabulary projection for discarded rows: intermediate
/// chunks return a one-element hidden handle, the frontier chunk projects
/// exactly one row. The trunk — every K/V write, every recurrent-state
/// stage, positions, embeddings — is byte-identical to `positionedForward`;
/// final RMSNorm is row-independent, so norm-after-slice equals
/// slice-after-norm for the surviving row. Decode, MTP draft/verify, and
/// capture paths keep their existing full contracts.
extension Qwen35TextModel: CBv2RecurrentLanguageModelPrefillForwardable {
    /// The Qwen trunk is shape-generic over `[B, L]` with one recurrent
    /// state row per batch row (`recurrentState.count == B` precondition),
    /// and CBv2 attention attends each packed row against its OWN KV — a
    /// packed row is semantically identical to running alone.
    public var cbv2SupportsPackedPrefill: Bool { true }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        let caches = cache ?? []
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen35 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        let hidden = model.cbv2Forward(
            inputs, inputEmbeddings: inputEmbedding, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds)
        switch requirement {
        case .evaluationOnly:
            // Small handle whose graph depends on the whole trunk — forcing
            // it commits every layer's K/V write and recurrent stage.
            return hidden[0..., -1, 0 ..< 1]
        case .lastPositionLogits:
            let last = model.norm(hidden[0..., -1, 0...])
            return lmHead.map { $0(last) } ?? model.embedTokens.asLinear(last)
        }
    }
}

extension Qwen35TextModel: CBv2RecurrentMTPForwardable {
    public func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen35 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        return Qwen35BatchDecodeProjection.withModel(tokens) {
            let hidden: MLXArray
            let normalized: MLXArray
            if Qwen35TextModelInner.fusesResidualNorms {
                (hidden, normalized) = model.cbv2ForwardNormalized(
                    tokens, inputEmbeddings: nil, caches: attending,
                    recurrentState: recurrentState, positionIds: positionIds)
            } else {
                hidden = model.cbv2Forward(
                    tokens, inputEmbeddings: nil, caches: attending,
                    recurrentState: recurrentState, positionIds: positionIds)
                normalized = model.norm(hidden)
            }
            let logits =
                lmHead.map { Qwen35BatchDecodeProjection.linear($0, normalized) }
                ?? Qwen35BatchDecodeProjection.embedding(model.embedTokens, normalized)
            return (logits, hidden)
        }
    }
}

extension Qwen35TextModel: CBv2RecurrentCaptureMTPForwardable {
    /// MTP capture-verify: identical to `cbv2ForwardWithHidden` except each
    /// GatedDeltaNet layer stages per-position captured conv/SSM stacks so
    /// finalize can commit the accepted position on device. Attention and
    /// MoE/projection layers are stateless over the window and run batched.
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen35 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        // A scoped batched rectangle (`Qwen35BatchDecodeScope.verifyRows`)
        // projects each row as its own verify window; unscoped calls are
        // unchanged.
        return Qwen35BatchDecodeProjection.withModel(tokens) {
            let hidden: MLXArray
            let normalized: MLXArray
            if Qwen35TextModelInner.fusesResidualNorms {
                (hidden, normalized) = model.cbv2ForwardNormalized(
                    tokens, inputEmbeddings: nil, caches: attending,
                    recurrentState: recurrentState, positionIds: positionIds,
                    captureRecurrentWindow: true)
            } else {
                hidden = model.cbv2Forward(
                    tokens, inputEmbeddings: nil, caches: attending,
                    recurrentState: recurrentState, positionIds: positionIds,
                    captureRecurrentWindow: true)
                normalized = model.norm(hidden)
            }
            let logits: MLXArray
            if let lmHead {
                logits =
                    model.exactTargetVerify
                    ? qwen35A3BExactW4G64Projection(lmHead, normalized)
                    : Qwen35BatchDecodeProjection.linear(lmHead, normalized)
            } else if model.exactTargetVerify, normalized.dim(1) > 1 {
                logits = qwen35A3BTimewiseProjection(normalized) {
                    model.embedTokens.asLinear($0)
                }
            } else {
                logits = Qwen35BatchDecodeProjection.embedding(model.embedTokens, normalized)
            }
            return (logits, hidden)
        }
    }
}

// MARK: - ContinuousBatchingV2 prompt-only output narrowing under MTP

/// Prompt chunk under an inline MTP assistant: the hidden row of every
/// position, but vocabulary logits only for the frontier's last position
/// (`cbv2ForwardWithHidden` projected every position). The trunk is
/// `cbv2RecurrentPrefill`'s, so K/V, recurrent state and hidden history equal
/// `cbv2ForwardWithHidden`'s, and the logits row equals the MTP-off prompt's.
extension Qwen35TextModel: CBv2RecurrentPrefillHiddenForwardable {
    public func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen35 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        let hidden = model.cbv2Forward(
            tokens, inputEmbeddings: nil, caches: attending,
            recurrentState: recurrentState, positionIds: positionIds)
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        switch requirement {
        case .evaluationOnly:
            // Small handle whose graph depends on the whole trunk.
            return (last[0..., 0..., 0 ..< 1], hidden)
        case .lastPositionLogits:
            let normalized = model.norm(last)
            let logits = lmHead.map { $0(normalized) } ?? model.embedTokens.asLinear(normalized)
            return (logits, hidden)
        }
    }
}

extension Qwen35TextModel: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        precondition(logits.ndim == 3, "Qwen35 MTP policy logits must be [B,L,V]")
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

// MARK: - Qwen35TextModel + MTPCapable

extension Qwen35TextModel: MTPCapable {
    public var hasMTPHead: Bool { mtp != nil }

    /// Run a backbone forward that also returns pre-final-norm hidden states.
    ///
    /// Returns `(logits, preNormHidden)` where `preNormHidden` is the raw
    /// backbone output before `model.norm`. Qwen MTP applies this exact final
    /// norm once at the target-to-assistant boundary, followed by the head's
    /// separately trained `pre_fc_norm_hidden`; recursive assistant hidden
    /// bypasses the target final norm.
    ///
    /// PR #990: `return out, hidden  # pre-norm hidden for MTP head`
    /// omlx: patches/mlx_lm_mtp/qwen35_model.py TextModel.__call__ with return_hidden=True
    public func callWithHidden(
        input: LMInput.Text, cache: [any KVCache], nConfirmed: Int
    ) -> (MLXArray, MLXArray) {
        let cacheOpt: [KVCache?] = cache.map { Optional($0) }
        let hidden = model(input.tokens, cache: cacheOpt, nConfirmed: nConfirmed)
        let normed = model.norm(hidden)
        let logits: MLXArray
        if let lmHead {
            logits = lmHead(normed)
        } else {
            logits = model.embedTokens.asLinear(normed)
        }
        // Return raw capture hidden. The bound Qwen MTP adapter owns the exact
        // target final-norm application when these rows enter trusted history.
        return (logits, hidden)
    }

    /// Commit a shorter accepted recurrent prefix from the most recent wide
    /// verify. On false, transient rollback data is cleared so a fallback
    /// repair cannot accidentally reuse an incompatible tape.
    public func replayRecurrentPrefix(
        cache: [any KVCache], committedRows: Int
    ) -> Bool {
        model.replayRecurrentPrefix(
            cache: cache.map { Optional($0) },
            committedRows: committedRows)
    }

    /// Release a verify tape after full acceptance or an external fallback.
    /// Persistent recurrent state and attention offsets are unchanged.
    public func clearRecurrentPrefixReplay(cache: [any KVCache]) {
        model.clearRecurrentPrefixReplay(cache: cache.map { Optional($0) })
    }

    /// Run the MTP head forward.
    /// omlx: patches/mlx_lm_mtp/qwen35_model.py TextModel.mtp_forward
    public func mtpForward(
        hidden: MLXArray, nextTokenIds: MLXArray, cache: [any KVCache]
    ) -> MLXArray {
        guard let mtp else {
            fatalError(
                "mtpForward called but MTP head is not attached. "
                    + "Set _qwen35MTPEnabled = true before loading the model.")
        }
        let mtpOut = mtp(
            hidden: hidden,
            nextTokenIds: nextTokenIds,
            embedTokens: model.embedTokens,
            cache: cache)
        if configuration.tieWordEmbeddings {
            return model.embedTokens.asLinear(mtpOut)
        }
        return lmHead!(mtpOut)
    }

    /// Allocate a fresh KV cache for the MTP head layers.
    /// omlx: patches/mlx_lm_mtp/qwen35_model.py TextModel.make_mtp_cache
    public func makeMTPCache() -> [any KVCache] {
        guard let mtp else { return [] }
        return mtp.layers.map { _ in KVCacheSimple() as any KVCache }
    }
}

private func qwen35SharedKVState(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: (MLXArray, MLXArray)] {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return [:]
    }
    let state = cache[fullAttentionIndex].state
    guard state.count == 2 else {
        return [:]
    }
    return ["full_attention": (state[0], state[1])]
}

private func qwen35SharedKVOffsets(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: Int]? {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return nil
    }
    return ["full_attention": cache[fullAttentionIndex].offset]
}

extension Qwen35TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen35TextModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

// MARK: - Top-level Model

public class Qwen35Model: Module, LLMModel, KVCacheDimensionProvider {

    // A recursive update reaches nested modules without their overrides.
    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer { notifyParameterUpdateObservers(of: parameters) }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "language_model") var languageModel: Qwen35TextModel

    public init(_ args: Qwen35Configuration) {
        let textModel = Qwen35TextModel(args.textConfig)
        self.vocabularySize = textModel.vocabularySize
        self.kvHeads = textModel.kvHeads
        _languageModel.wrappedValue = textModel
    }

    public func prepare() throws {
        try languageModel.prepare()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel(input, cache: cache, state: state)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel.nextTokenLogits(input, cache: cache, state: state)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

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

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try languageModel.sanitize(weights: wrappedTargetWeights(weights))
    }

    /// Map a wrapped (`language_model.*`) checkpoint onto this module tree.
    ///
    /// Vision tensors are dropped and competing aliases throw
    /// (`Qwen35CheckpointPolicy.prepareTarget`). The policy also drops the
    /// `mtp.*` tensors. When the legacy MTP head is attached
    /// (`_qwen35MTPEnabled`), they are kept under `language_model.mtp.*`.
    func wrappedTargetWeights(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        var mapped = try Qwen35CheckpointPolicy.prepareTarget(
            .init(weights: weights), layout: .wrappedText,
            tiedWordEmbeddings: languageModel.configuration.tieWordEmbeddings
        ).weights
        if languageModel.hasMTPHead {
            for (key, value) in weights
            where key.hasPrefix("mtp.") || key.hasPrefix("language_model.mtp.") {
                mapped[key.hasPrefix("language_model.") ? key : "language_model." + key] = value
            }
        }
        return mapped
    }
}

extension Qwen35Model: CBv2PositionedRecurrentLanguageModelForwardable,
    CBv2PositionedRecurrentEmbeddingForwardable
{
    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        languageModel.cbv2Forward(
            tokens, caches: caches, recurrentState: recurrentState)
    }

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        languageModel.cbv2Forward(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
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

extension Qwen35Model: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool {
        languageModel.cbv2SupportsPackedPrefill
    }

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

extension Qwen35Model: CBv2RecurrentMTPForwardable {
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

extension Qwen35Model: CBv2RecurrentCaptureMTPForwardable {
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        languageModel.cbv2ForwardWithHiddenCaptured(
            tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }
}

extension Qwen35Model: CBv2RecurrentPrefillHiddenForwardable {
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

extension Qwen35Model: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        languageModel.cbv2MTPTopTwo(logits)
    }
}

extension Qwen35Model: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Qwen35Model: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

// MARK: - Chat conventions

// `Qwen35MoEModel` subclasses `Qwen35Model` and inherits both declarations.
extension Qwen35Model {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

extension Qwen35TextModel {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

// MARK: - Qwen35Model + MTPCapable

/// VLM-outer-wrapper pass-through for MTPCapable.
/// Forwards all MTP calls to the inner `languageModel` (a Qwen35TextModel).
/// omlx: patches/mlx_lm_mtp/qwen35_model.py `_patch_outer_model`
extension Qwen35Model: MTPCapable {
    public var hasMTPHead: Bool { languageModel.hasMTPHead }

    public func callWithHidden(
        input: LMInput.Text, cache: [any KVCache], nConfirmed: Int
    ) -> (MLXArray, MLXArray) {
        languageModel.callWithHidden(input: input, cache: cache, nConfirmed: nConfirmed)
    }

    public func replayRecurrentPrefix(
        cache: [any KVCache], committedRows: Int
    ) -> Bool {
        languageModel.replayRecurrentPrefix(
            cache: cache, committedRows: committedRows)
    }

    public func clearRecurrentPrefixReplay(cache: [any KVCache]) {
        languageModel.clearRecurrentPrefixReplay(cache: cache)
    }

    public func mtpForward(
        hidden: MLXArray, nextTokenIds: MLXArray, cache: [any KVCache]
    ) -> MLXArray {
        languageModel.mtpForward(hidden: hidden, nextTokenIds: nextTokenIds, cache: cache)
    }

    public func makeMTPCache() -> [any KVCache] {
        languageModel.makeMTPCache()
    }
}

/// The batched recurrent states of a Qwen4 GDN layer's last multirow decode
/// step and the per-row views it staged. A following step whose rows hand
/// back exactly those view objects, in order, reads the batched arrays
/// directly (`cbv2Recurrent`); any other step concatenates its rows as
/// before. Identity, never values, decides a match, so a reused state is the
/// same values the concatenation would copy.
/// `DARKBLOOM_QWEN4_GDN_ROW_BATCH=0` always concatenates.
final class Qwen4GDNRowBatch {
    static let enabledByEnvironment: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_GDN_ROW_BATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var enabledOverride: Bool?
    static var enabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Exact multirow decode rows take the fused one-token GDN step
    /// (`Qwen4ExpGDNFusedStep`, one threadgroup per row and value head with
    /// the one-row arithmetic) instead of the separate conv, norm, gate,
    /// recurrence and gated-norm launches. `DARKBLOOM_QWEN4_MULTIROW_GDN_STEP=0`
    /// keeps the separate launches for several rows.
    static let fusedStepByEnvironment: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MULTIROW_GDN_STEP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var fusedStepOverride: Bool?
    static var fusedStep: Bool { fusedStepOverride ?? fusedStepByEnvironment }

    private var conv: MLXArray?
    private var ssm: MLXArray?
    private var convRows: [MLXArray] = []
    private var ssmRows: [MLXArray] = []

    /// Multirow lookups that reused (hit) or rebuilt (miss) a layer's batched
    /// states (tests and diagnostics).
    private static let statsLock = NSLock()
    nonisolated(unsafe) private static var hits = 0
    nonisolated(unsafe) private static var misses = 0
    static func snapshot() -> (hits: Int, misses: Int) { statsLock.withLock { (hits, misses) } }

    func batched(for states: [CBv2RecurrentLayerState?]) -> (conv: MLXArray, ssm: MLXArray)? {
        let found = lookUp(states)
        Self.statsLock.withLock {
            if found == nil { Self.misses += 1 } else { Self.hits += 1 }
        }
        return found
    }

    private func lookUp(_ states: [CBv2RecurrentLayerState?]) -> (conv: MLXArray, ssm: MLXArray)? {
        guard let conv, let ssm, states.count == convRows.count, states.count == ssmRows.count
        else { return nil }
        for (index, state) in states.enumerated() {
            guard let state, let rowConv = state.conv, let rowSSM = state.ssm,
                rowConv === convRows[index], rowSSM === ssmRows[index]
            else { return nil }
        }
        return (conv, ssm)
    }

    func record(conv: MLXArray, ssm: MLXArray, rows: [CBv2RecurrentLayerState]) {
        self.conv = conv
        self.ssm = ssm
        convRows = rows.compactMap(\.conv)
        ssmRows = rows.compactMap(\.ssm)
    }

    func clear() {
        conv = nil
        ssm = nil
        convRows = []
        ssmRows = []
    }

    /// Whether a batched state is held (tests).
    var holdsBatch: Bool { conv != nil || ssm != nil }
}

/// The Gated DeltaNet fused input projection's frozen-state check. Qwen 3.5
/// and 3.6 walk the layer's flattened trainable parameters (the original
/// check). Qwen4 (`qwen4L2`) reads each input projection's own `noGrad` set,
/// which avoids the walk on every decode forward.
/// `DARKBLOOM_QWEN_GDN_FROZEN_TREE_WALK=1` (read once) gives Qwen4 the walk
/// too.
enum Qwen35GDNFrozenCheck {
    static func usesNoGrad(qwen4: Bool) -> Bool { qwen4 && !treeWalk }

    static let treeWalkByEnvironment: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_GDN_FROZEN_TREE_WALK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var treeWalkOverride: Bool?
    static var treeWalk: Bool { treeWalkOverride ?? treeWalkByEnvironment }
}
