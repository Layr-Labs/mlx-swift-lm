// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion Lightning MTP for `qwen4_exp` (not Qwen 3.5 concat-FC).
// Source of truth: omlx `qwen4_exp/language.py` `Qwen4ExpMTPModule`.
//
// Hidden contract:
//   - Target capture is the pre-mixer residual `[B, T, hc·H]`.
//   - Logits come from the mixed `[B, T, H]` mixer output.
//   - There is no Qwen3.5 `targetFinalNorm` — oQ4e has no final RMSNorm.

import CoreFoundation
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol Qwen4ExpMTPTargeting: AnyObject {
    var qwen4ExpTextTarget: Qwen4ExpTextModel { get }
}

extension Qwen4ExpTextModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { self }
}

extension Qwen4ExpModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { languageModel }
}

public enum Qwen4ExpInlineMTPError: Error, LocalizedError, Sendable, Equatable {
    case invalidConfiguration(String)
    case incompatibleTarget(field: String, artifact: Int, target: Int)
    case invalidWeightIndex(String)
    case missingWeights
    case duplicateWeight(String)
    case missingQuantization(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail):
            return "Invalid inline Qwen4 Lightning MTP configuration: \(detail)."
        case .incompatibleTarget(let field, let artifact, let target):
            return
                "Inline Qwen4 Lightning MTP target mismatch at \(field): artifact=\(artifact), target=\(target)."
        case .invalidWeightIndex(let detail):
            return "Invalid inline Qwen4 Lightning MTP weight index: \(detail)."
        case .missingWeights:
            return "The checkpoint declares Lightning MTP but contains no matching tensors."
        case .duplicateWeight(let key):
            return "The Lightning MTP tensor \(key) appears more than once."
        case .missingQuantization(let path):
            return "The quantized Lightning MTP module \(path) has no matching quantization entry."
        }
    }
}

struct Qwen4ExpInlineMTPMetadata: Sendable {
    let textConfiguration: Qwen4ExpTextConfiguration
    let prefix: String
    let blockSize: Int
    let quantization: BaseConfiguration.PerLayerQuantization?

    func resolvedQuantization(
        for path: String
    ) -> BaseConfiguration.Quantization? {
        quantization?.quantization(layer: path)
    }
}

private func lightningMTPLayerConfiguration(
    _ args: Qwen4ExpTextConfiguration
) -> Qwen4ExpTextConfiguration {
    var copy = args
    copy.hiddenLayers = 1
    copy.layerTypes = ["qwen_sparse_attention"]
    copy.fullAttentionInterval = 1
    copy.pleLayerIds = []
    return copy
}

// MARK: - MTPModule

/// Fusion `Qwen4ExpMTPModule`: project embed and each residual stream,
/// add them, run one QSA decoder layer, mix for logits, keep residual.
final class Qwen4ExpMTPModule: Module {
    let hiddenSize: Int
    let hcCount: Int

    @ModuleInfo(key: "pre_fc_norm_embedding") var preFcNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFcNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration) throws {
        self.hiddenSize = args.hiddenSize
        self.hcCount = args.hcCount
        let hcHidden = args.hcCount * args.hiddenSize
        _preFcNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _preFcNormHidden.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        let layerConfig = lightningMTPLayerConfiguration(args)
        let layerCount = max(1, args.mtpNumHiddenLayers)
        _layers.wrappedValue = try (0 ..< layerCount).map { _ in
            try Qwen4ExpDecoderLayer(
                layerConfig, layerIdx: 0, mmapPLE: false, fuseGateUp: true)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            layerConfig, useCombine: false)
        super.init()
    }

    func fuseInputs(tokenEmbeddings: MLXArray, hiddenStates: MLXArray) -> MLXArray {
        let expectedWidth = hcCount * hiddenSize
        var hidden = hiddenStates
        if hidden.ndim == 4 {
            let prefix = Array(hidden.shape.dropLast(2))
            hidden = hidden.reshaped(prefix + [expectedWidth])
        }
        precondition(
            hidden.ndim == 3 && hidden.dim(-1) == expectedWidth,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]")
        let projectedEmbedding = fcEmbedding(preFcNormEmbedding(tokenEmbeddings))
        let streams = preFcNormHidden(hidden).reshaped(
            hidden.dim(0), hidden.dim(1), hcCount, hiddenSize)
        let projectedHidden = fcHidden(streams)
        return (projectedEmbedding.expandedDimensions(axis: -2) + projectedHidden)
            .reshaped(hidden.shape)
    }

    func callAsFunction(
        hidden: MLXArray,
        nextTokenIds: MLXArray,
        embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        // Stage hooks are no-ops unless a draft-step profile sample is active.
        var residual = Qwen4ExpDecodeProfile.stage("embed+mask") {
            fuseInputs(tokenEmbeddings: embedTokens(nextTokenIds), hiddenStates: hidden)
        }
        precondition(cache.count == layers.count, "Qwen4 Lightning MTP cache count mismatch")
        for (layer, layerCache) in zip(layers, cache) {
            residual = layer.cbv2Forward(
                residual,
                inputIds: nextTokenIds,
                modelLayerIndex: 0,
                attentionCache: layerCache,
                recurrentState: [],
                positionIds: nil)
        }
        let mixed = Qwen4ExpDecodeProfile.stage("final_hc") { hyperConnectionMixer.mix(residual) }
        return (mixed, residual)
    }
}

// MARK: - Artifact-scoped assistant

public final class Qwen4ExpInlineMTPAssistant: Module, @unchecked Sendable {
    static let cacheAllocationStep = 256

    private let mtp: Qwen4ExpMTPModule
    private let target: Qwen4ExpTextModel
    /// The draft-only low-bit head rows (`draftHeadBits`) and whether making
    /// them was refused; guarded by `draftHeadLock`.
    private final class DraftHeadStorage: @unchecked Sendable {
        var rows: DraftHeadRows?
        var refused = false
    }
    private let draftHeadStorage = DraftHeadStorage()
    private let draftHeadLock = NSLock()
    private let installedVerificationMode: CBv2MTPVerificationMode
    private let primeChunkTokens: Int
    /// Newest trusted pairs a cold head replays (0 = whole history).
    let primeTokenLimit: Int
    private let skipColdPromptReplay: Bool
    let skipUnprimedRestoredReplay: Bool

    public let blockSize: Int
    public var targetIdentity: ObjectIdentifier { ObjectIdentifier(target) }

    var prefixCheckpointGeometry:
        (width: Int, dtype: DType, vocabulary: Int, maximumLength: Int, verification: String)
    {
        (
            target.configuration.hcCount * target.configuration.hiddenSize,
            Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens),
            target.vocabularySize, target.configuration.maxPositionEmbeddings,
            installedVerificationMode.rawValue
        )
    }

    init(
        configuration: Qwen4ExpTextConfiguration,
        blockSize: Int,
        target: Qwen4ExpTextModel,
        verificationMode: CBv2MTPVerificationMode?,
        primeChunkTokens: Int? = nil,
        skipColdPromptReplay: Bool? = nil,
        primeTokenLimit: Int? = nil
    ) throws {
        precondition(
            Self.maximumChainedDraftTokens <= CBv2MTPConfig.testedMaxDraftTokens,
            "Qwen4 Lightning draft depth exceeds CBv2's verified rectangle")
        self.mtp = try Qwen4ExpMTPModule(configuration)
        self.blockSize = blockSize
        self.target = target
        self.primeTokenLimit = max(
            0,
            primeTokenLimit
                ?? Self.resolvedPrimeTokens(
                    modelType: target.configuration.modelType,
                    override: Self.primeTokensOverride))
        self.primeChunkTokens = Qwen4ExpMTPPriming.validatedChunkTokens(
            primeChunkTokens ?? Qwen4ExpMTPPriming.environmentChunkTokens())
        let replayPolicy =
            skipColdPromptReplay.map {
                $0 ? Qwen4ExpMTPPriming.ReplayPolicy.coldOnly : .full
            }
            ?? Qwen4ExpMTPPriming.replayPolicy(
                defaultPolicy: Qwen4ExpMTPPriming.defaultReplayPolicy(
                    modelType: target.configuration.modelType))
        self.skipColdPromptReplay = replayPolicy != .full
        self.skipUnprimedRestoredReplay = replayPolicy == .unprimed
        self.installedVerificationMode = Self.resolvedVerificationMode(
            requested: verificationMode,
            forceSerialEnvironment: Self.forceSerialVerification)
        super.init()
    }

    static func resolvedVerificationMode(
        requested: CBv2MTPVerificationMode?, forceSerialEnvironment: Bool
    ) -> CBv2MTPVerificationMode {
        if forceSerialEnvironment { return .serialTarget }
        return requested ?? .rectangular
    }

    public func makeCache() -> [any KVCache] {
        mtp.layers.enumerated().map { index, _ in
            let kind = CBv2LayerKind(
                attention: .full,
                headDim: target.configuration.headDim,
                kvHeads: target.configuration.kvHeads,
                queryHeads: target.configuration.attentionHeads,
                modelLayerIndex: 0,
                extraStorageBytesPerToken: Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
                    indexerHeadDim: target.configuration.indexerHeadDim,
                    compressRatio: target.configuration.indexerCompressRatio))
            let row = CBv2FullSequenceKV(
                promptLength: 0,
                maxLength: target.configuration.maxPositionEmbeddings,
                kvHeads: target.configuration.kvHeads,
                headDim: target.configuration.headDim)
            return CBv2LayerCache(layerIndex: index, kind: kind, rows: [row])
        }
    }

    public func forward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (logits: MLXArray, hidden: MLXArray) {
        let output = moduleForward(hidden: hidden, tokens: tokens, cache: cache)
        return (headLogits(output.mixed), output.residual)
    }

    func headLogits(_ mixed: MLXArray) -> MLXArray {
        // Draft rows see the target's reserved-token mask, so a draft never
        // proposes a token the verifier can't sample.
        if target.configuration.tieWordEmbeddings {
            return target.maskReserved(target.model.embedTokens.asLinear(mixed))
        }
        return target.maskReserved(target.lmHead!(mixed))
    }

    func moduleForward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        mtp(
            hidden: hidden,
            nextTokenIds: tokens,
            embedTokens: target.model.embedTokens,
            cache: attendingCaches(cache))
    }

    func shortlistLogits(hidden: MLXArray, ids: MLXArray) -> MLXArray {
        if target.configuration.tieWordEmbeddings {
            let embed = target.model.embedTokens
            if let quantized = embed as? QuantizedEmbedding {
                return quantizedMM(
                    hidden, quantized.weight[ids],
                    scales: quantized.scales[ids],
                    biases: quantized.biases.map { $0[ids] },
                    transpose: true,
                    groupSize: quantized.groupSize, bits: quantized.bits,
                    mode: quantized.mode)
            }
            return matmul(hidden, embed.weight[ids].transposed(1, 0))
        }
        let head = target.lmHead!
        if let quantized = head as? QuantizedLinear {
            var logits = quantizedMM(
                hidden, quantized.weight[ids],
                scales: quantized.scales[ids],
                biases: quantized.biases.map { $0[ids] },
                transpose: true,
                groupSize: quantized.groupSize, bits: quantized.bits,
                mode: quantized.mode)
            if let bias = quantized.bias { logits = logits + bias[ids] }
            return logits
        }
        var logits = matmul(hidden, head.weight[ids].transposed(1, 0))
        if let bias = head.bias { logits = logits + bias[ids] }
        return logits
    }

    public static func load(
        from modelDirectory: URL,
        target: any LanguageModel,
        verificationMode: CBv2MTPVerificationMode? = nil
    ) throws -> Qwen4ExpInlineMTPAssistant {
        let target = try qwen4TextTarget(target)
        let metadata = try loadMetadata(from: modelDirectory)
        try validate(metadata.textConfiguration, against: target.configuration)

        var indexed: [String: MLXArray]
        if metadata.prefix.isEmpty {
            indexed = try loadStandaloneWeights(from: modelDirectory)
        } else {
            indexed = try loadIndexedWeights(
                from: modelDirectory, prefix: metadata.prefix)
        }
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: metadata.textConfiguration,
            blockSize: metadata.blockSize,
            target: target,
            verificationMode: verificationMode)

        // Prefix-stripped official Q4 assistant experts retain their stacked
        // gate/up layout. Re-key the packed tensors with their scales/biases;
        // split compatible checkpoints use the same checked fusion helper.
        if metadata.textConfiguration.numExperts > 0 {
            indexed = qwen35FuseSwitchMLPGateUp(
                weights: indexed,
                perLayerQuantization: metadata.quantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: assistant.mtp) })
        }

        let scaledPaths = Set(
            indexed.keys.compactMap { key -> String? in
                guard key.hasSuffix(".scales") else { return nil }
                return String(key.dropLast(".scales".count))
            })
        for path in scaledPaths
        where metadata.resolvedQuantization(for: path) == nil {
            throw Qwen4ExpInlineMTPError.missingQuantization(path)
        }
        if !scaledPaths.isEmpty {
            quantize(model: assistant.mtp) { path, _ in
                guard scaledPaths.contains(path) else { return nil }
                return metadata.resolvedQuantization(for: path)?.asTuple
            }
        }

        try assistant.mtp.update(
            parameters: ModuleParameters.unflattened(indexed), verify: [.all])
        eval(assistant.mtp)
        return assistant
    }

    private static func qwen4TextTarget(
        _ target: any LanguageModel
    ) throws -> Qwen4ExpTextModel {
        if let targeting = target as? any Qwen4ExpMTPTargeting {
            return targeting.qwen4ExpTextTarget
        }
        throw Qwen4ExpInlineMTPError.invalidConfiguration(
            "target type \(String(describing: type(of: target))) is not Qwen4 Lightning")
    }

    private static let globalQuantizationKeys: Set<String> = [
        "group_size", "bits", "mode",
    ]

    private static let quantizationMetadataKeys =
        globalQuantizationKeys.union([
            "quant_method", "linear_class", "quantization_mode",
        ])

    private static func selectedJSONObject(
        in root: [String: Any],
        primaryKey: String,
        fallbackKey: String
    ) throws -> [String: Any]? {
        for key in [primaryKey, fallbackKey] {
            guard let raw = root[key], !(raw is NSNull) else { continue }
            guard let object = raw as? [String: Any] else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "Lightning MTP quantization must be an object")
            }
            return object
        }
        return nil
    }

    private static func decodeQuantization(
        _ rawQuantization: [String: Any]
    ) throws -> BaseConfiguration.PerLayerQuantization {
        var perLayer = [String: BaseConfiguration.QuantizationOption]()
        for (path, raw) in rawQuantization
        where !quantizationMetadataKeys.contains(path) {
            if CFGetTypeID(raw as CFTypeRef) == CFBooleanGetTypeID() {
                guard (raw as? Bool) == false else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                perLayer[path] = .skip
            } else {
                guard let object = raw as? [String: Any] else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                let data = try JSONSerialization.data(withJSONObject: object)
                perLayer[path] = .quantize(
                    try JSONDecoder().decode(
                        BaseConfiguration.Quantization.self, from: data))
            }
        }

        let hasGlobalQuantization = rawQuantization.keys.contains {
            globalQuantizationKeys.contains($0)
        }
        let global: BaseConfiguration.Quantization?
        if hasGlobalQuantization {
            let data = try JSONSerialization.data(withJSONObject: rawQuantization)
            global = try JSONDecoder().decode(
                BaseConfiguration.Quantization.self, from: data)
        } else {
            global = nil
        }
        return BaseConfiguration.PerLayerQuantization(
            quantization: global, perLayerQuantization: perLayer)
    }

    static func loadMetadata(from directory: URL) throws -> Qwen4ExpInlineMTPMetadata {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("config.json is not an object")
        }
        guard let text = root["text_config"] as? [String: Any] else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("text_config is required")
        }

        let prefix: String
        let blockSize: Int
        let rawQuantization: [String: Any]?
        if let inline = root["mtplx_mtp"] as? [String: Any],
            inline["included"] as? Bool == true
        {
            prefix = (inline["prefix"] as? String) ?? "mtp."
            guard prefix == "mtp." else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "only the mtp. prefix is supported")
            }
            blockSize = (inline["block_size"] as? NSNumber)?.intValue ?? 3
            guard let quantization = root["mtplx_mtp_quantization"] as? [String: Any]
            else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "mtplx_mtp_quantization is required")
            }
            rawQuantization = quantization
        } else if let inTree = try huggingFaceInTreeMTP(root: root, directory: directory) {
            prefix = inTree.prefix
            blockSize = inTree.blockSize
            rawQuantization = inTree.quantization
        } else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "Fusion in-tree mtp.* tensors or mtplx_mtp.included=true is required")
        }
        guard (2 ... 8).contains(blockSize) else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "block_size \(blockSize) is outside 2...8")
        }
        let textData = try JSONSerialization.data(withJSONObject: text)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpTextConfiguration.self, from: textData)
        guard configuration.mtpNumHiddenLayers > 0,
            configuration.mtpNumHiddenLayers <= 4
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "mtp_num_hidden_layers must be within 1...4")
        }

        let quantization: BaseConfiguration.PerLayerQuantization?
        if let rawQuantization, !rawQuantization.isEmpty {
            quantization = try decodeQuantization(rawQuantization)
        } else {
            quantization = nil
        }
        return Qwen4ExpInlineMTPMetadata(
            textConfiguration: configuration,
            prefix: prefix,
            blockSize: blockSize,
            quantization: quantization)
    }

    private static func huggingFaceInTreeMTP(
        root: [String: Any], directory: URL
    ) throws -> (prefix: String, blockSize: Int, quantization: [String: Any]?)? {
        let text = root["text_config"] as? [String: Any]
        let layers =
            (text?["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? (root["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? 0
        guard (1 ... 4).contains(layers) else { return nil }

        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path),
            let indexData = try? Data(contentsOf: indexURL),
            let index = try? JSONDecoder().decode(WeightIndex.self, from: indexData)
        else { return nil }

        let prefix: String
        if index.weightMap.keys.contains(where: { $0.hasPrefix("language_model.mtp.") }) {
            prefix = "language_model.mtp."
        } else if index.weightMap.keys.contains(where: { $0.hasPrefix("mtp.") }) {
            prefix = "mtp."
        } else {
            return nil
        }

        let blockSize =
            (root["block_size"] as? NSNumber)?.intValue
            ?? (text?["block_size"] as? NSNumber)?.intValue
            ?? 3
        var quantization = try selectedJSONObject(
            in: root, primaryKey: "mtplx_mtp_quantization", fallbackKey: "quantization")
        if quantization == nil {
            quantization = try selectedJSONObject(
                in: root, primaryKey: "quantization_config", fallbackKey: "quantization_config")
        }
        if let raw = quantization {
            var global: [String: Any] = [:]
            for key in globalQuantizationKeys where raw[key] != nil {
                global[key] = raw[key]
            }
            for (key, value) in raw
            where key.hasPrefix("language_model.mtp.") || key.hasPrefix("mtp.") {
                let stripped =
                    key.hasPrefix("language_model.mtp.")
                    ? String(key.dropFirst("language_model.mtp.".count))
                    : String(key.dropFirst("mtp.".count))
                global[stripped] = value
            }
            quantization = global.isEmpty ? nil : global
        }
        return (prefix, blockSize, quantization)
    }

    private struct WeightIndex: Decodable {
        let weightMap: [String: String]
        enum CodingKeys: String, CodingKey { case weightMap = "weight_map" }
    }

    private static func loadIndexedWeights(
        from directory: URL,
        prefix: String
    ) throws -> [String: MLXArray] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let index: WeightIndex
        do {
            index = try JSONDecoder().decode(WeightIndex.self, from: Data(contentsOf: indexURL))
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }

        var byFile: [String: [(source: String, destination: String)]] = [:]
        for (key, file) in index.weightMap where key.hasPrefix(prefix) {
            guard file == URL(fileURLWithPath: file).lastPathComponent,
                file.hasSuffix(".safetensors")
            else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                    "unsafe shard path for \(key)")
            }
            let destination = String(key.dropFirst(prefix.count))
            guard !destination.isEmpty else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex("empty stripped key")
            }
            byFile[file, default: []].append((key, destination))
        }
        guard !byFile.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }

        var weights: [String: MLXArray] = [:]
        for file in byFile.keys.sorted() {
            let url = directory.appendingPathComponent(file)
            let (shard, _) = try loadArraysAndMetadata(url: url)
            for entry in byFile[file]! {
                guard let value = shard[entry.source] else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "indexed tensor \(entry.source) is absent from \(file)")
                }
                guard weights.updateValue(value, forKey: entry.destination) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(entry.destination)
                }
            }
        }
        return weights
    }

    static func loadStandaloneWeights(
        from directory: URL
    ) throws -> [String: MLXArray] {
        let urls: [URL]
        do {
            urls = try FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }
        guard !urls.isEmpty, urls.count <= 64 else {
            throw Qwen4ExpInlineMTPError.missingWeights
        }

        var weights: [String: MLXArray] = [:]
        for url in urls {
            let (shard, _) = try loadArraysAndMetadata(url: url)
            for (key, value) in shard {
                guard !key.isEmpty, key.utf8.count <= 1024 else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "standalone tensor key is empty or oversized")
                }
                guard weights.updateValue(value, forKey: key) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(key)
                }
            }
        }
        guard !weights.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }
        return weights
    }

    private static func validate(
        _ artifact: Qwen4ExpTextConfiguration,
        against target: Qwen4ExpTextConfiguration
    ) throws {
        let fields: [(String, Int, Int)] = [
            ("hidden_size", artifact.hiddenSize, target.hiddenSize),
            ("vocab_size", artifact.vocabularySize, target.vocabularySize),
            ("num_attention_heads", artifact.attentionHeads, target.attentionHeads),
            ("num_key_value_heads", artifact.kvHeads, target.kvHeads),
            ("head_dim", artifact.headDim, target.headDim),
            ("num_experts", artifact.numExperts, target.numExperts),
            ("num_experts_per_tok", artifact.numExpertsPerTok, target.numExpertsPerTok),
            ("hc_count", artifact.hcCount, target.hcCount),
        ]
        for (field, artifactValue, targetValue) in fields
        where artifactValue != targetValue {
            throw Qwen4ExpInlineMTPError.incompatibleTarget(
                field: field, artifact: artifactValue, target: targetValue)
        }
    }

    private func attendingCaches(_ cache: [any KVCache]) -> [any CBv2AttendingLayerCache] {
        cache.map { entry in
            guard let attending = entry as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 Lightning MTP requires CBv2 QSA caches")
            }
            return attending
        }
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPRequestStatefulDrafter {
    final class RequestState: CBv2MTPRequestState {
        let owner: ObjectIdentifier
        var caches: [any KVCache]
        var backlogHidden: [MLXArray] = []
        var backlogTokens: [MLXArray] = []
        var targetHiddenFrontier: MLXArray?
        var roundBaseOffset = 0
        var roundValidHistoryOffset = 0
        var roundDraftSteps = 0
        var roundSkippedColdInputCount = 0
        var roundInFlight = false
        var isReleased = false
        /// Logical target inputs deliberately absent from the cold assistant
        /// cache. They remain part of the target-authoritative request cursor.
        var logicalInputBase = 0
        /// True only for a process-local, newly-created request state. Restored
        /// prefix/state checkpoints explicitly keep the established replay path.
        var coldPromptReplayEligible: Bool
        var roundTrustedHidden: [MLXArray] = []
        var roundTrustedTokens: [MLXArray] = []
        var roundRoots: [MLXArray] = []
        /// Largest committed target token id seen on the host
        /// (`observeCommittedHostTokens`); -1 before any.
        var maximumHostToken = -1
        /// Committed host tokens for context-copy drafts; nil when disabled.
        let contextCopy: Qwen4ExpMTPContextCopy?
        /// This round's copied drafts (empty: the head drafts).
        var roundCopy: [Int] = []
        /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG`: this round's carry and drafts.
        var roundLogTokens: [MLXArray] = []

        var cacheOffset: Int {
            guard let first = caches.first else { return 0 }
            precondition(
                caches.dropFirst().allSatisfy { $0.offset == first.offset },
                "Lightning MTP cache offsets diverged")
            return first.offset
        }

        var backlogInputCount: Int {
            backlogTokens.reduce(0) { total, tokens in
                let (next, overflow) = total.addingReportingOverflow(tokens.dim(1))
                return overflow ? Int.max : next
            }
        }

        var committedInputCount: Int {
            let committedCache =
                roundInFlight ? roundValidHistoryOffset : cacheOffset
            let inFlightColdBase = roundInFlight ? roundSkippedColdInputCount : 0
            let (base, baseOverflow) = logicalInputBase.addingReportingOverflow(
                inFlightColdBase)
            let (withCache, cacheOverflow) = base.addingReportingOverflow(
                committedCache)
            let (total, backlogOverflow) = withCache.addingReportingOverflow(
                backlogInputCount)
            return baseOverflow || cacheOverflow || backlogOverflow ? Int.max : total
        }

        /// Also true before a round whose drafts will be copied from the
        /// context: that round runs no head chain, so its wall time is not a
        /// sample of an ordinary round at its depth
        /// (`DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1` counts them again).
        var hasPendingPrefillForCostAccounting: Bool {
            Qwen4ExpMTPPriming.isPrefillCost(
                cacheTokens: cacheOffset, backlogTokens: backlogInputCount)
                || (!Qwen4ExpInlineMTPAssistant.copyRoundsAsSamples && !roundInFlight
                    && contextCopy.map {
                        !$0.isPaused
                            && !$0.propose(
                                limit: Qwen4ExpInlineMTPAssistant.defaultMaximumDraftTokens
                            )
                            .isEmpty
                    } == true)
        }

        var stagedInputCount: Int {
            guard roundInFlight else { return 0 }
            return max(0, cacheOffset - roundValidHistoryOffset)
        }

        /// `CBv2LayerCache.innerState()` includes Qwen4 index sidecars only
        /// for multi-row caches. The Lightning assistant is permanently B1,
        /// so its evaluation fence and live-byte accounting must name them
        /// explicitly before a round can finalize or roll back.
        var qwen4Sidecars: [MLXArray] {
            caches.compactMap { $0 as? CBv2LayerCache }.flatMap { layer in
                [
                    layer.qwen4IndexKeys, layer.qwen4IndexPositionIds,
                    layer.qwen4PooledIndexKeys,
                ].compactMap { $0 }
            }
        }

        var materializedBytes: Int {
            let arrays =
                caches.flatMap { $0.innerState() }
                + qwen4Sidecars
                + backlogHidden + backlogTokens
                + [targetHiddenFrontier].compactMap { $0 }
                + roundTrustedHidden + roundTrustedTokens + roundRoots
            return arrays.reduce(0) { total, array in
                let (next, overflow) = total.addingReportingOverflow(array.nbytes)
                return overflow ? Int.max : next
            }
        }

        init(
            owner: ObjectIdentifier, caches: [any KVCache],
            coldPromptReplayEligible: Bool, contextCopy: Bool = false
        ) {
            self.contextCopy = contextCopy ? Qwen4ExpMTPContextCopy() : nil
            self.owner = owner
            self.caches = caches
            self.coldPromptReplayEligible = coldPromptReplayEligible
        }

        func clearRound() {
            roundBaseOffset = cacheOffset
            roundValidHistoryOffset = cacheOffset
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            roundInFlight = false
            roundTrustedHidden.removeAll(keepingCapacity: true)
            roundTrustedTokens.removeAll(keepingCapacity: true)
            roundRoots.removeAll(keepingCapacity: true)
            roundCopy.removeAll(keepingCapacity: true)
            roundLogTokens.removeAll(keepingCapacity: true)
        }

        func clearAll() {
            caches.removeAll(keepingCapacity: false)
            backlogHidden.removeAll(keepingCapacity: false)
            backlogTokens.removeAll(keepingCapacity: false)
            targetHiddenFrontier = nil
            roundTrustedHidden.removeAll(keepingCapacity: false)
            roundTrustedTokens.removeAll(keepingCapacity: false)
            roundRoots.removeAll(keepingCapacity: false)
            roundCopy.removeAll(keepingCapacity: false)
            roundLogTokens.removeAll(keepingCapacity: false)
            roundBaseOffset = 0
            roundValidHistoryOffset = 0
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            logicalInputBase = 0
            coldPromptReplayEligible = false
            roundInFlight = false
            isReleased = true
        }
    }

    private final class UnusedPreparedCapture: CBv2MTPPreparedCapture {}

    public var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
    public var requiredVerificationMode: CBv2MTPVerificationMode? {
        installedVerificationMode
    }
    /// Five-step-capable Lightning chain. Production stays at the measured
    /// four-draft ceiling, three for `qwen4_moe` targets (the reference
    /// runtime's Lightning MTP default depth for Qwen4);
    /// `DARKBLOOM_QWEN_MTP_MAX_DRAFT=1...5` is the explicit
    /// qualification/rollback control. Verify columns past the accepted
    /// prefix are pure GPU cost on low-acceptance prose.
    static let maximumChainedDraftTokens = 5
    static let defaultMaximumDraftTokens = 4
    static let qwen4MoEMaximumDraftTokens = 3

    static func validatedMaxDraftOverride(
        environment: [String: String]
    ) -> Int? {
        guard let raw = environment["DARKBLOOM_QWEN_MTP_MAX_DRAFT"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            (1 ... maximumChainedDraftTokens).contains(value)
        else { return nil }
        return value
    }

    static let maxDraftOverride: Int? = {
        validatedMaxDraftOverride(environment: ProcessInfo.processInfo.environment)
    }()

    static func resolvedMaximumDraftTokens(
        forceDoubleForward: Bool, maxDraftOverride: Int?, modelType: String = ""
    ) -> Int {
        if forceDoubleForward { return 1 }
        if let maxDraftOverride { return maxDraftOverride }
        return isMoETarget(modelType: modelType)
            ? qwen4MoEMaximumDraftTokens : defaultMaximumDraftTokens
    }

    public var maximumDraftTokens: Int? {
        Self.resolvedMaximumDraftTokens(
            forceDoubleForward: Self.forceDoubleForward,
            maxDraftOverride: Self.maxDraftOverride,
            modelType: target.configuration.modelType)
    }
    /// Cohorts: on an exact multirow target (`Qwen4ExpMultirow`) up to eight
    /// decode rows speculate together. Each row drafts on its own history
    /// and one captured `[B, 1 + k]` verification scores every row's window
    /// with the bits of that row's own window, so each row commits its own
    /// accepted prefix. `DARKBLOOM_QWEN4_MTP_COHORTS=0` keeps one speculating
    /// row (any multirow plan then decodes target-only, as before);
    /// `DARKBLOOM_QWEN4_MTP_ROW_WIDTHS=0` keeps one common committed width.
    /// Flash-Next keeps one row.
    public var maximumSpeculativeBatch: Int? {
        target.model.exactMultirow && Self.cohorts ? Qwen4ExpMultirow.maximumRows : 1
    }
    public var commitsAcceptedPrefixPerRow: Bool {
        Self.rowWidths && (maximumSpeculativeBatch ?? 1) > 1
    }
    static let cohorts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORTS")
    static let rowWidths = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ROW_WIDTHS")
    /// Observation only queues lazy views of target rows (`backlogHidden`),
    /// and every committed position, prompt row, seed step or ordinary
    /// decode, hands over the same pre-mixer residual from the same target
    /// forward. So on an exact multirow target a plan the controller holds at
    /// depth zero runs as ordinary chained decode that feeds this history
    /// (instead of a synchronous seed step), and the final prompt row seeds
    /// the first carry. Committed tokens are the target's either way.
    /// `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0` keeps seed steps; Flash-Next
    /// keeps them too.
    public var supportsOrdinaryDecodeHistory: Bool {
        target.model.exactMultirow && Self.ordinaryHistory
    }
    public var supportsDepthZeroChaining: Bool { supportsOrdinaryDecodeHistory }
    static let ordinaryHistory = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY")
    /// A cohort's plain step is priced at its chained commit cadence for the
    /// marginal depth policy, so a cohort drafts only when a round beats the
    /// chained target-only steps it displaces.
    /// `DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE=0` keeps the isolated probe.
    public var pricesCohortPlainStepsAsChained: Bool {
        supportsDepthZeroChaining && Self.chainedBaseline
    }
    static let chainedBaseline = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE")
    /// A cohort bucket whose measured depth-one round costs at least two
    /// chained plain steps stays at depth zero (no acceptance can pay for it),
    /// rechecked periodically. `DARKBLOOM_QWEN4_MTP_COHORT_BREAKEVEN=0` keeps
    /// drafting and exploring there.
    public var holdsUnprofitableCohortsAtDepthZero: Bool {
        pricesCohortPlainStepsAsChained && Self.cohortBreakEven
    }
    static let cohortBreakEven = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORT_BREAKEVEN")

    static func enabledUnlessOff(
        _ key: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }
    public var supportsTargetPrefixAcceptance: Bool { true }

    static let forceSerialVerification: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SERIAL"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let forceDoubleForward: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment[
                "DARKBLOOM_QWEN_MTP_DOUBLE_FORWARD"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let shortlistSize: Int? = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SHORTLIST"],
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }()

    public var draftShortlistSize: Int? {
        Self.forceDoubleForward ? nil : Self.shortlistSize
    }

    /// `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS=1`: submit every chained draft
    /// step's graph as soon as it is built (`submitsEveryDraftStepEarly`),
    /// not only the first, so the GPU runs step k while the host builds step
    /// k + 1 and the target window. The graphs are the same; outputs and
    /// drafts are unchanged. Unset/`0`: only the first step (the old timing).
    /// Read once.
    static let earlyDrafts: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS"])
        ?? false

    public var submitsEveryDraftStepEarly: Bool { Self.earlyDrafts }

    /// `DARKBLOOM_QWEN4_MTP_COST_REFRESH`: whether the depth policy keeps
    /// its measured round costs fresh (`refreshesColdCostEstimates`). Without
    /// it one cold sample decides the depth for the engine's life: the first
    /// isolated plain step is the engine's first decode (92-120 ms against a
    /// warm 12 ms for Qwen4-35B-A3B on an M5 Ultra), so every round looked
    /// cheap and the policy drafted at the maximum depth; and a window
    /// width's first kernel compiles (56 ms against a warm 18 ms) can leave
    /// it never drafting. Unset: on for `qwen4_moe` targets, off (the previous
    /// behavior) for `qwen4_exp`; `1/true/yes/on` or `0/false/no/off` sets it
    /// for every Qwen4 target. Read once per process; tokens are unaffected.
    static let costRefreshOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COST_REFRESH"])

    static func parseSwitch(_ raw: String?) -> Bool? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(value) { return true }
        if ["0", "false", "no", "off"].contains(value) { return false }
        return nil
    }

    /// The Qwen4 MoE family (`qwen4_moe`, `qwen4_moe_text`) whose serving
    /// defaults this assistant may differ in from Flash-Next (`qwen4_exp`).
    static func isMoETarget(modelType: String) -> Bool {
        modelType.hasPrefix("qwen4_moe")
    }

    static func resolvedCostRefresh(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var refreshesColdCostEstimates: Bool {
        Self.resolvedCostRefresh(
            modelType: target.configuration.modelType, override: Self.costRefreshOverride)
    }

    /// `qwen4_moe`: a fully accepted two-draft round does not raise the third
    /// draft's acceptance estimate (`fullAcceptanceOptimismLimit` 2). On the
    /// bench text the third draft is accepted 24-44 % of the times it is
    /// reached against 57-80 % for the first two, and the optimism kept its
    /// estimate high enough to draft three in about half the rounds.
    /// `DARKBLOOM_QWEN4_MTP_D3_BUMP=1` restores the bump; Flash-Next keeps it.
    /// Read once.
    static let thirdDraftBumpOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_D3_BUMP"])

    static func resolvedOptimismLimit(modelType: String, thirdDraftBump: Bool?) -> Int? {
        if thirdDraftBump ?? !isMoETarget(modelType: modelType) { return nil }
        return 2
    }

    public var fullAcceptanceOptimismLimit: Int? {
        Self.resolvedOptimismLimit(
            modelType: target.configuration.modelType, thirdDraftBump: Self.thirdDraftBumpOverride)
    }
    public var requestStateBytesPerToken: Int {
        Self.stateBytesPerToken(
            configuration: target.configuration,
            layerCount: mtp.layers.count,
            cacheElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
            hiddenElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
    }
    public var requestStateTokenGranularity: Int { Self.cacheAllocationStep }
    public var requestStateTokenAllocationPadding: Int {
        Self.maximumChainedDraftTokens
    }

    static func cacheBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        elementBytes: Int
    ) -> Int {
        let (headsByDimension, geometryOverflow) = configuration.kvHeads
            .multipliedReportingOverflow(by: configuration.headDim)
        let (kvElements, kvOverflow) = headsByDimension.multipliedReportingOverflow(by: 2)
        let (layerElements, layerOverflow) = kvElements.multipliedReportingOverflow(
            by: layerCount)
        let (bytes, byteOverflow) = layerElements.multipliedReportingOverflow(
            by: elementBytes)
        guard !geometryOverflow, !kvOverflow, !layerOverflow, !byteOverflow else {
            return Int.max
        }
        let sidecar = Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
            indexerHeadDim: configuration.indexerHeadDim,
            compressRatio: configuration.indexerCompressRatio)
        let (withSidecar, sidecarOverflow) = bytes.addingReportingOverflow(
            sidecar * layerCount)
        return sidecarOverflow ? Int.max : withSidecar
    }

    static func stateBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        cacheElementBytes: Int,
        hiddenElementBytes: Int
    ) -> Int {
        let cacheBytes = cacheBytesPerToken(
            configuration: configuration, layerCount: layerCount,
            elementBytes: cacheElementBytes)
        let residualWidth = configuration.hcCount * configuration.hiddenSize
        let (hiddenBytes, hiddenOverflow) =
            residualWidth
            .multipliedReportingOverflow(by: hiddenElementBytes)
        guard cacheBytes != Int.max, !hiddenOverflow else { return Int.max }
        let (withHidden, hiddenAdditionOverflow) = cacheBytes.addingReportingOverflow(
            hiddenBytes)
        let (withToken, tokenAdditionOverflow) = withHidden.addingReportingOverflow(
            MemoryLayout<Int32>.stride)
        return hiddenAdditionOverflow || tokenAdditionOverflow ? Int.max : withToken
    }

    public func makeRequestState() -> any CBv2MTPRequestState {
        RequestState(
            owner: ObjectIdentifier(self), caches: makeCache(),
            coldPromptReplayEligible: skipColdPromptReplay,
            contextCopy: usesContextCopy)
    }

    public func snapshotRequestState(
        _ requestState: any CBv2MTPRequestState
    ) throws -> Qwen4ExpMTPStateSnapshot {
        guard let state = requestState as? RequestState else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning received foreign request state")
        }
        guard !state.isReleased, !state.roundInFlight else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning snapshot requires settled live state")
        }
        guard state.backlogHidden.count == state.backlogTokens.count else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning backlog arrays diverged")
        }
        var layers: [Qwen4ExpMTPSequenceSnapshot] = []
        layers.reserveCapacity(state.caches.count)
        for (index, cache) in state.caches.enumerated() {
            guard let layer = cache as? CBv2LayerCache, layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache layer \(index) is not snapshot-capable")
            }
            CBv2Qwen4IndexerBind.harvest(layer, into: row)
            let kv = row.snapshot()
            let qsa = kv.offset > 0 ? try row.snapshotQwen4Indexer() : nil
            layers.append(
                Qwen4ExpMTPSequenceSnapshot(
                    layerIndex: index,
                    keys: kv.keys,
                    values: kv.values,
                    offset: kv.offset,
                    qwen4Indexer: qsa))
        }
        try validateBacklog(
            hidden: state.backlogHidden,
            tokens: state.backlogTokens,
            frontier: state.targetHiddenFrontier)
        let snapshot = Qwen4ExpMTPStateSnapshot(
            cacheLayers: layers,
            backlogHidden: state.backlogHidden,
            backlogTokens: state.backlogTokens,
            targetHiddenFrontier: state.targetHiddenFrontier,
            committedInputCount: state.committedInputCount,
            logicalInputBase: state.logicalInputBase)
        guard snapshot.committedInputCount >= 0 else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning committed frontier overflowed")
        }
        return snapshot
    }

    public func restoreRequestState(
        from snapshot: Qwen4ExpMTPStateSnapshot
    ) throws -> any CBv2MTPRequestState {
        guard snapshot.cacheLayers.count == mtp.layers.count,
            snapshot.cacheLayers.enumerated().allSatisfy({ $0.offset == $0.element.layerIndex })
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning cache layer layout changed")
        }
        try validateBacklog(
            hidden: snapshot.backlogHidden,
            tokens: snapshot.backlogTokens,
            frontier: snapshot.targetHiddenFrontier)

        let caches = makeCache()
        var commonOffset: Int?
        for (layerSnapshot, cache) in zip(snapshot.cacheLayers, caches) {
            guard layerSnapshot.offset >= 0,
                layerSnapshot.offset <= target.configuration.maxPositionEmbeddings,
                layerSnapshot.keys.ndim == 4,
                layerSnapshot.values.ndim == 4,
                layerSnapshot.keys.shape == layerSnapshot.values.shape,
                layerSnapshot.keys.dim(0) == 1,
                layerSnapshot.keys.dim(1) == target.configuration.kvHeads,
                layerSnapshot.keys.dim(2) == layerSnapshot.offset,
                layerSnapshot.keys.dim(3) == target.configuration.headDim,
                let layer = cache as? CBv2LayerCache,
                layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache tensor geometry changed")
            }
            if let existing = commonOffset, existing != layerSnapshot.offset {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache offsets diverged")
            }
            commonOffset = layerSnapshot.offset
            if layerSnapshot.offset > 0 {
                guard let qsa = layerSnapshot.qwen4Indexer else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state is missing")
                }
                _ = row.update(keys: layerSnapshot.keys, values: layerSnapshot.values)
                // Direct row rehydration advances the row's host offset but
                // not the layer cache's device-side RoPE offset. Recompose
                // while the QSA sidecar is still empty, then install it.
                layer.setRows(layer.rows)
                try row.restoreQwen4Indexer(qsa)
                guard CBv2Qwen4IndexerBind.restore(layer, from: row) else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state could not be rebound")
                }
            } else if layerSnapshot.qwen4Indexer != nil {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning empty cache has QSA side-state")
            }
        }
        let state = RequestState(
            owner: ObjectIdentifier(self), caches: caches,
            coldPromptReplayEligible: skipUnprimedRestoredReplay
                && snapshot.logicalInputBase == 0 && commonOffset == 0,
            contextCopy: usesContextCopy)
        state.backlogHidden = snapshot.backlogHidden
        state.backlogTokens = snapshot.backlogTokens
        state.targetHiddenFrontier = snapshot.targetHiddenFrontier
        guard snapshot.logicalInputBase >= 0,
            snapshot.logicalInputBase <= snapshot.committedInputCount,
            snapshot.committedInputCount <= target.configuration.maxPositionEmbeddings
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning logical input frontier is invalid")
        }
        state.logicalInputBase = snapshot.logicalInputBase
        guard state.committedInputCount == snapshot.committedInputCount else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning committed input frontier changed")
        }
        return state
    }

    private func validateBacklog(
        hidden: [MLXArray],
        tokens: [MLXArray],
        frontier: MLXArray?
    ) throws {
        let width = target.configuration.hcCount * target.configuration.hiddenSize
        guard hidden.count == tokens.count else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning backlog pair count changed")
        }
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            guard hiddenRows.ndim == 3, tokenRows.ndim == 2,
                hiddenRows.dim(0) == 1, tokenRows.dim(0) == 1,
                hiddenRows.dim(1) == tokenRows.dim(1),
                hiddenRows.dim(1) > 0,
                hiddenRows.dim(2) == width
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning backlog tensor geometry changed")
            }
        }
        if let frontier {
            guard frontier.shape == [1, 1, width] else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning hidden frontier geometry changed")
            }
        }
    }

    public func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP observed released request state")
        precondition(!state.roundInFlight, "Lightning MTP observed target during a round")
        precondition(
            observation.tokens.ndim == 2 && observation.hidden.ndim == 3
                && observation.tokens.dim(0) == 1 && observation.hidden.dim(0) == 1
                && observation.tokens.dim(1) == observation.hidden.dim(1),
            "Lightning MTP target observation shape mismatch")
        precondition(
            observation.hidden.dim(-1) == target.configuration.hcCount
                * target.configuration.hiddenSize,
            "Lightning MTP target hidden must be the pre-mixer residual")

        let count = observation.tokens.dim(1)
        guard count > 0 else { return }

        if let frontier = state.targetHiddenFrontier {
            state.backlogHidden.append(frontier)
            state.backlogTokens.append(observation.tokens[0..., 0 ..< 1])
        }
        if count > 1 {
            state.backlogHidden.append(observation.hidden[0..., 0 ..< count - 1, 0...])
            state.backlogTokens.append(observation.tokens[0..., 1 ..< count])
        }
        state.targetHiddenFrontier =
            observation.hidden[0..., (count - 1) ..< count, 0...]
    }

    public func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        if let maximum = tokens.lazy.filter({ $0 < Self.qwen4ControlTokenStart }).max() {
            state.maximumHostToken = max(state.maximumHostToken, maximum)
        }
        state.contextCopy?.record(tokens, startingAt: start)
    }

    public func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int {
        guard let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, let copy = state.contextCopy, !copy.isPaused
        else { return 0 }
        return copy.propose(limit: min(limit, maximumDraftTokens ?? limit)).count
    }

    public func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool {
        guard let state = requestState as? RequestState else { return false }
        return state.roundInFlight && !state.roundCopy.isEmpty
    }

    /// `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY`: propose a round's drafts by
    /// copying from the request's own committed tokens when its newest tokens
    /// repeat an earlier stretch (`Qwen4ExpMTPContextCopy`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `1/true/yes/on` or
    /// `0/false/no/off` sets it for every Qwen4 target. Read once.
    /// `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1`: rounds whose drafts
    /// are copied from the context count as depth cost samples again (the
    /// behaviour before they were excluded). Read once.
    static let copyRoundsAsSamples: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES"])
        ?? false

    static let contextCopyOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_CONTEXT_COPY"])

    var usesContextCopy: Bool {
        Self.contextCopyOverride ?? Self.isMoETarget(modelType: target.configuration.modelType)
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        UnusedPreparedCapture()
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("Lightning MTP requires request-owned assistant state")
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP drafted with released request state")
        precondition(
            tokens.ndim == 2 && hidden.ndim == 3
                && tokens.dim(0) == 1 && tokens.dim(1) == 1
                && hidden.dim(0) == 1 && hidden.dim(1) == 1,
            "Lightning MTP draft input shape mismatch")

        if Self.forceDoubleForward {
            return legacyDoubleForwardDraftStep(tokens: tokens, hidden: hidden, state: state)
        }

        let isFirstStep = !state.roundInFlight
        if isFirstStep, let copy = state.contextCopy {
            // The same proposal the depth policy saw (`copiedDraftCount`).
            if copy.isPaused {
                copy.notePausedProposal()
                state.roundCopy = []
            } else {
                state.roundCopy = copy.propose(
                    limit: maximumDraftTokens ?? Self.defaultMaximumDraftTokens)
            }
        } else if !isFirstStep, state.roundDraftSteps < state.roundCopy.count {
            // A copied draft: the head's chain is not needed this round.
            precondition(
                state.roundDraftSteps < Self.maximumChainedDraftTokens,
                "Lightning MTP exceeded its five-step draft chain")
            let draft = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
            state.roundRoots.append(draft)
            if Self.roundLog { state.roundLogTokens.append(draft) }
            state.roundDraftSteps += 1
            return (draft, hidden)
        }
        if isFirstStep { Qwen4ExpMTPDraftProfile.beginRound() }
        let profiledStep = isFirstStep ? 0 : state.roundDraftSteps
        let profiledFeed = isFirstStep ? state.backlogInputCount + 1 : 1
        let (draft, lastResidual) = Qwen4ExpMTPDraftProfile.time(
            step: profiledStep, feedTokens: profiledFeed,
            {
                let output: (mixed: MLXArray, residual: MLXArray)
                if isFirstStep {
                    let skipsColdHistory = shouldSkipColdPromptReplay(state)
                    let dropped = skipsColdHistory ? 0 : boundedPrimingDrop(state)
                    if !skipsColdHistory
                        && (dropped > 0
                            || Qwen4ExpMTPPriming.needsChunking(
                                backlog: state.backlogTokens, chunkTokens: primeChunkTokens))
                    {
                        prepareRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skippedColdInputCount: dropped)
                        let feed = Self.trustedSuffix(
                            hidden: state.roundTrustedHidden, tokens: state.roundTrustedTokens,
                            dropping: dropped)
                        let feedCount = feed.tokens.reduce(0) { $0 + $1.dim(1) }
                        if Qwen4ExpMTPPriming.validatedChunkTokens(primeChunkTokens) > 0,
                            feedCount > primeChunkTokens
                        {
                            output = Qwen4ExpMTPPriming.forward(
                                hidden: feed.hidden, tokens: feed.tokens,
                                chunkTokens: primeChunkTokens,
                                forward: { hidden, tokens in
                                    self.moduleForward(
                                        hidden: hidden, tokens: tokens, cache: state.caches)
                                },
                                materialize: { output in
                                    // A chunk boundary must drain the graph, including the
                                    // sidecars omitted by CBv2LayerCache.innerState(). Original
                                    // trusted observations stay owned until round settlement.
                                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                                    eval(
                                        [output.mixed, output.residual]
                                            + state.caches.flatMap { $0.innerState() }
                                            + state.qwen4Sidecars)
                                })
                        } else {
                            output = moduleForward(
                                hidden: feed.hidden.count == 1
                                    ? feed.hidden[0] : concatenated(feed.hidden, axis: 1),
                                tokens: feed.tokens.count == 1
                                    ? feed.tokens[0] : concatenated(feed.tokens, axis: 1),
                                cache: state.caches)
                        }
                    } else {
                        let feed = beginRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skipColdPromptReplay: skipsColdHistory)
                        output = moduleForward(
                            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
                    }
                } else {
                    precondition(
                        state.roundDraftSteps < Self.maximumChainedDraftTokens,
                        "Lightning MTP exceeded its five-step draft chain")
                    output = moduleForward(hidden: hidden, tokens: tokens, cache: state.caches)
                }
                let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
                let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
                let draft =
                    isFirstStep && !state.roundCopy.isEmpty
                    ? MLXArray([Int32(state.roundCopy[0])])
                    : draftToken(
                        hidden: lastMixed, shortlist: shortlist, chained: !isFirstStep,
                        maximumHostToken: state.maximumHostToken)
                state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
                if Self.roundLog {
                    if isFirstStep { state.roundLogTokens.append(tokens.reshaped([-1])) }
                    state.roundLogTokens.append(draft)
                }
                state.roundDraftSteps += 1
                return (draft, lastResidual)
            },
            targets: { result in
                [result.0, result.1] + state.caches.flatMap { $0.innerState() }
                    + state.qwen4Sidecars
            })

        if isFirstStep {
            state.roundValidHistoryOffset = state.cacheOffset
        }
        return (draft, lastResidual)
    }

    /// A cohort draft step (`maximumSpeculativeBatch` > 1): a round's first
    /// step stays per row (each row replays its own trusted backlog, so the
    /// engine calls `draftStep`); later steps run the head's decoder layer
    /// once for every row over a transient bank of the rows' own caches, and
    /// rows without a shortlist take their proposals from one shared head
    /// product. Each row's history (cache rows, index side-state, round
    /// roots) advances as its own `draftStep` would advance it; a proposal may
    /// differ in bits (shared products), which changes only acceptance.
    /// `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS=0` drafts row by row.
    public func draftRowsStep(
        tokens: [MLXArray], hiddens: [MLXArray], shortlists: [MLXArray?],
        requestStates: [any CBv2MTPRequestState]
    ) -> (tokens: [MLXArray], hiddens: [MLXArray])? {
        let rows = tokens.count
        guard Self.cohortDrafts, !Self.forceDoubleForward, rows > 1,
            rows <= Qwen4ExpMultirow.maximumRows, target.model.exactMultirow,
            mtp.layers.count == 1, hiddens.count == rows, shortlists.count == rows,
            requestStates.count == rows
        else { return nil }
        var states: [RequestState] = []
        var layers: [CBv2LayerCache] = []
        states.reserveCapacity(rows)
        layers.reserveCapacity(rows)
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.roundInFlight,
                state.roundDraftSteps < Self.maximumChainedDraftTokens,
                state.caches.count == 1,
                let layer = state.caches[0] as? CBv2LayerCache, layer.rows.count == 1
            else { return nil }
            states.append(state)
            layers.append(layer)
        }
        guard Set(states.map { ObjectIdentifier($0) }).count == rows else { return nil }
        for (token, hidden) in zip(tokens, hiddens) {
            guard token.shape == [1, 1], hidden.ndim == 3, hidden.dim(0) == 1, hidden.dim(1) == 1
            else { return nil }
        }
        // Each request cache's index side-state lives on its row between calls.
        for layer in layers { CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0]) }
        let bank = CBv2LayerCache(
            layerIndex: layers[0].layerIndex, kind: layers[0].kind,
            rows: layers.map { $0.rows[0] })
        let output = mtp(
            hidden: concatenated(hiddens, axis: 0),
            nextTokenIds: concatenated(tokens, axis: 0),
            embedTokens: target.model.embedTokens,
            cache: [bank])
        bank.setRows([])
        // The rows advanced through the transient bank: rebuild each request
        // cache's offsets and index side-state from its own row.
        for layer in layers {
            _ = CBv2Qwen4IndexerBind.restore(layer, from: layer.rows[0])
            layer.setRows(layer.rows)
        }
        var drafts = [MLXArray?](repeating: nil, count: rows)
        var headRows: [Int] = []
        for row in 0 ..< rows {
            if let shortlist = shortlists[row] {
                drafts[row] = draftToken(
                    hidden: output.mixed[row ..< row + 1], shortlist: shortlist)
            } else {
                headRows.append(row)
            }
        }
        if !headRows.isEmpty {
            let mixed =
                headRows.count == rows
                ? output.mixed : concatenated(headRows.map { output.mixed[$0 ..< $0 + 1] }, axis: 0)
            let ids = argMax(headLogits(mixed)[0..., -1, 0...], axis: -1).asType(.int32)
            for (index, row) in headRows.enumerated() { drafts[row] = ids[index ..< index + 1] }
        }
        var residuals: [MLXArray] = []
        residuals.reserveCapacity(rows)
        for (row, state) in states.enumerated() {
            let residual = output.residual[row ..< row + 1]
            let mixed = output.mixed[row ..< row + 1]
            state.roundRoots.append(contentsOf: [residual, mixed, drafts[row]!])
            state.roundDraftSteps += 1
            residuals.append(residual)
        }
        Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
        return (drafts.map { $0! }, residuals)
    }

    static let cohortDrafts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS")

    private func beginRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skipColdPromptReplay: Bool
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let skipped = skipColdPromptReplay ? state.backlogInputCount : 0
        prepareRound(
            tokens: tokens, hidden: hidden, state: state,
            skippedColdInputCount: skipped)
        // Match the unprimed cold behavior: seed the empty assistant head with
        // only the current trusted carry. The full backlog remains round-owned
        // until commit so discard can restore it byte-for-byte.
        if skipped > 0 { return (tokens, hidden) }
        if state.roundTrustedTokens.count == 1 {
            return (state.roundTrustedTokens[0], state.roundTrustedHidden[0])
        }
        let feedTokens = concatenated(state.roundTrustedTokens, axis: 1)
        let feedHidden = concatenated(state.roundTrustedHidden, axis: 1)
        return (feedTokens, feedHidden)
    }

    private func prepareRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skippedColdInputCount: Int
    ) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        precondition(
            state.backlogHidden.count == state.backlogTokens.count,
            "Lightning MTP trusted backlog diverged")

        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.roundDraftSteps = 0
        state.roundSkippedColdInputCount = skippedColdInputCount
        state.roundInFlight = true
        state.roundTrustedHidden = state.backlogHidden
        state.roundTrustedTokens = state.backlogTokens
        state.backlogHidden.removeAll(keepingCapacity: true)
        state.backlogTokens.removeAll(keepingCapacity: true)

        state.roundTrustedHidden.append(hidden)
        state.roundTrustedTokens.append(tokens)
        state.targetHiddenFrontier = nil
    }

    /// `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS=<n>`: an empty (cold) assistant head
    /// replays at most the newest `n` trusted pairs; older ones count as
    /// skipped cold inputs exactly like the carry-only policy's. Bounds the
    /// head's one-time catch-up after a long prompt or a restored prefix (one
    /// head layer over the history, in `primeChunkTokens` chunks, delays the
    /// first round). `0` replays the whole history. Unset: 4,096 for
    /// `qwen4_moe` targets, whole history for Flash-Next. Read once.
    static let primeTokensOverride: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PRIME_TOKENS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return nil }
        return value
    }()
    static let qwen4MoEPrimeTokens = 4096

    static func resolvedPrimeTokens(modelType: String, override: Int?) -> Int {
        override ?? (isMoETarget(modelType: modelType) ? qwen4MoEPrimeTokens : 0)
    }

    /// Oldest trusted pairs a cold head skips under the priming bound.
    private func boundedPrimingDrop(_ state: RequestState) -> Int {
        let limit = primeTokenLimit
        guard limit > 0, state.cacheOffset == 0 else { return 0 }
        let (total, overflow) = state.backlogInputCount.addingReportingOverflow(1)
        guard !overflow, total > limit else { return 0 }
        return total - limit
    }

    /// The trusted fragments without their first `dropping` pairs.
    static func trustedSuffix(
        hidden: [MLXArray], tokens: [MLXArray], dropping: Int
    ) -> (hidden: [MLXArray], tokens: [MLXArray]) {
        var remaining = max(0, dropping)
        var hiddenParts: [MLXArray] = []
        var tokenParts: [MLXArray] = []
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            let count = tokenRows.dim(1)
            if remaining >= count {
                remaining -= count
                continue
            }
            if remaining > 0 {
                hiddenParts.append(hiddenRows[0..., remaining..., 0...])
                tokenParts.append(tokenRows[0..., remaining...])
                remaining = 0
            } else {
                hiddenParts.append(hiddenRows)
                tokenParts.append(tokenRows)
            }
        }
        return (hiddenParts, tokenParts)
    }

    private func shouldSkipColdPromptReplay(_ state: RequestState) -> Bool {
        skipColdPromptReplay
            && state.coldPromptReplayEligible
            && state.cacheOffset == 0
            && state.backlogInputCount > 0
    }

    private func draftToken(
        hidden: MLXArray, shortlist: MLXArray?, chained: Bool = false,
        maximumHostToken: Int = -1
    ) -> MLXArray {
        if let shortlist {
            let logits = shortlistLogits(hidden: hidden, ids: shortlist)
            return shortlist[argMax(logits[0..., -1, 0...], axis: -1)]
                .asType(.int32)
        }
        if let rows = draftVocabularyRows(maximumHostToken: maximumHostToken),
            chained || draftsEveryStepFromPrefix,
            let logits = leadingRowLogits(hidden: hidden, rows: rows)
        {
            return argMax(logits[0..., -1, 0...], axis: -1).asType(.int32)
        }
        return argMax(headLogits(hidden)[0..., -1, 0...], axis: -1)
            .asType(.int32)
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB`: a round's chained draft steps
    /// score only the first rows of the quantized head (a contiguous view:
    /// that share of the bytes a full-head draft reads) while every committed
    /// target token of the request so far is below that row count. A request
    /// that commits a later id moves to a larger prefix, then the whole head
    /// (control tokens, `qwen4ControlTokenStart...`, do not count).
    /// Committed tokens remain target tokens; only which drafts are proposed
    /// can change. Unset: the smallest of `qwen4MoEDraftVocabularyTiers`
    /// above every committed token, for `qwen4_moe` targets (token ids follow
    /// BPE merge order: the 151,643-id Qwen2-era vocabulary carries English,
    /// code and CJK, later ids other scripts); off for Flash-Next. `<n>`
    /// (>= 1024) sets one prefix; `0/off` disables it.
    /// The first draft step of a round scores the same prefix for `qwen4_moe`
    /// targets (`DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL=0` keeps the whole head
    /// for it; `=1` applies the prefix to the first step of any target).
    /// Read once.
    static let draftVocabularyOverride: Int?? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let rows = Int(value), rows >= 1024 else { return nil }
        return .some(rows)
    }()
    static let draftVocabularyEveryStepOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL"])

    static func resolvedDraftVocabularyEveryStep(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var draftsEveryStepFromPrefix: Bool {
        Self.resolvedDraftVocabularyEveryStep(
            modelType: target.configuration.modelType,
            override: Self.draftVocabularyEveryStepOverride)
    }
    /// Head-row prefixes (64-row multiples) a `qwen4_moe` draft may score.
    static let qwen4MoEDraftVocabularyTiers = [65_536, 131_072, 151_680]
    /// First control-token id of the Qwen3.5/Qwen4 tokenizer (248,044
    /// `<|endoftext|>` ... 248,076; ordinary BPE ids end at 248,043). Chat
    /// templates put `<|im_start|>` and friends in every prompt, so control
    /// tokens never select a head-row prefix (a draft scored on a prefix then
    /// cannot propose one; the target still commits it).
    static let qwen4ControlTokenStart = 248_044

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP`: once a `qwen4_moe` request
    /// commits an id past the last tier (151,680: the Qwen2-era vocabulary),
    /// its drafts keep scoring that tier instead of all 248,320 head rows, so
    /// one rare token does not raise every later draft step's head read from
    /// 310 MB to 508 MB for the rest of the request. Drafts cannot propose
    /// those later ids; the target still commits them. On unless
    /// `0/false/no/off` (the whole head, the old rule). Read once.
    static let draftVocabularyCap: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP"])
        ?? true

    static func resolvedDraftVocabularyRows(
        modelType: String, override: Int??, maximumHostToken: Int, capped: Bool = false
    ) -> Int? {
        if let override {
            guard let rows = override, maximumHostToken < rows else { return nil }
            return rows
        }
        guard isMoETarget(modelType: modelType) else { return nil }
        return qwen4MoEDraftVocabularyTiers.first { maximumHostToken < $0 }
            ?? (capped ? qwen4MoEDraftVocabularyTiers.last : nil)
    }

    private func draftVocabularyRows(maximumHostToken: Int) -> Int? {
        Self.resolvedDraftVocabularyRows(
            modelType: target.configuration.modelType, override: Self.draftVocabularyOverride,
            maximumHostToken: maximumHostToken, capped: Self.draftVocabularyCap)
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS=4`: draft steps that score a
    /// head-row prefix read a 4-bit (affine, group 64) copy of the head's
    /// first `qwen4MoEDraftVocabularyTiers.last` rows, made once from the
    /// quantized head (dequantize, requantize), instead of the head's own
    /// (8-bit) rows: half the bytes per draft step. Only drafts read it; the
    /// target verifies with its own head, so outputs are unchanged and only
    /// which drafts are proposed can change. Unset/other: the head's rows.
    /// Read once.
    static let draftHeadBits: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS"],
            let bits = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), bits == 4
        else { return nil }
        return bits
    }()
    static let draftHeadGroupSize = 64

    /// The draft-only low-bit head rows (`draftHeadBits`), made on first use.
    final class DraftHeadRows: @unchecked Sendable {
        let rows: Int
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        init(rows: Int, weight: MLXArray, scales: MLXArray, biases: MLXArray?) {
            self.rows = rows
            self.weight = weight
            self.scales = scales
            self.biases = biases
        }
    }

    /// Requantizes the head's first rows to `bits` once (chunked, evaluated
    /// before returning); nil when the head cannot be requantized (it is not
    /// affine-quantized, its width is not a multiple of the group).
    static func makeDraftHeadRows(_ head: QuantizedLinear, rows requested: Int, bits: Int)
        -> DraftHeadRows?
    {
        let rows = min(requested, head.weight.dim(0))
        let width = head.weight.dim(1) * 32 / head.bits
        guard rows > 0, head.mode == .affine, head.bias == nil, bits < head.bits,
            width % draftHeadGroupSize == 0
        else { return nil }
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        let chunk = 16_384
        var start = 0
        while start < rows {
            let end = min(start + chunk, rows)
            let dense = dequantized(
                head.weight[start ..< end], scales: head.scales[start ..< end],
                biases: head.biases.map { $0[start ..< end] },
                groupSize: head.groupSize, bits: head.bits, mode: head.mode)
            let q = quantized(dense, groupSize: draftHeadGroupSize, bits: bits, mode: .affine)
            guard let b = q.biases else { return nil }
            eval(q.wq, q.scales, b)
            weights.append(q.wq)
            scales.append(q.scales)
            biases.append(b)
            start = end
        }
        let w = concatenated(weights, axis: 0)
        let sc = concatenated(scales, axis: 0)
        let bi = concatenated(biases, axis: 0)
        eval(w, sc, bi)
        return DraftHeadRows(rows: rows, weight: w, scales: sc, biases: bi)
    }

    private func draftHeadRows(_ head: QuantizedLinear) -> DraftHeadRows? {
        guard let bits = Self.draftHeadBits else { return nil }
        draftHeadLock.lock()
        defer { draftHeadLock.unlock() }
        if let made = draftHeadStorage.rows { return made }
        if draftHeadStorage.refused { return nil }
        let made = Self.makeDraftHeadRows(
            head, rows: Self.qwen4MoEDraftVocabularyTiers.last!, bits: bits)
        draftHeadStorage.rows = made
        draftHeadStorage.refused = made == nil
        return made
    }

    private func leadingRowLogits(hidden: MLXArray, rows: Int) -> MLXArray? {
        guard !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear,
            head.bias == nil, rows < head.weight.dim(0)
        else { return nil }
        if let low = draftHeadRows(head), rows <= low.rows {
            return quantizedMM(
                hidden, low.weight[0 ..< rows],
                scales: low.scales[0 ..< rows],
                biases: low.biases.map { $0[0 ..< rows] },
                transpose: true, groupSize: Self.draftHeadGroupSize, bits: Self.draftHeadBits!,
                mode: .affine)
        }
        return quantizedMM(
            hidden, head.weight[0 ..< rows],
            scales: head.scales[0 ..< rows],
            biases: head.biases.map { $0[0 ..< rows] },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
    }

    private func legacyDoubleForwardDraftStep(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        let feed = beginRound(
            tokens: tokens, hidden: hidden, state: state,
            skipColdPromptReplay: shouldSkipColdPromptReplay(state))
        let output = moduleForward(
            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
        let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
        let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
        let draft = argMax(headLogits(lastMixed)[0..., -1, 0...], axis: -1).asType(.int32)
        state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
        state.roundDraftSteps = 1
        state.roundValidHistoryOffset = state.cacheOffset

        eval(
            [draft, lastResidual] + state.caches.flatMap { $0.innerState() }
                + state.qwen4Sidecars)
        _ = forward(
            hidden: lastResidual, tokens: draft.reshaped([1, 1]), cache: state.caches)
        return (draft, lastResidual)
    }

    public func evaluationTargets(
        for requestState: any CBv2MTPRequestState
    ) -> [MLXArray] {
        guard let state = requestState as? RequestState, !state.isReleased else {
            return []
        }
        return state.caches.flatMap { $0.innerState() } + state.qwen4Sidecars
            + state.backlogHidden + state.backlogTokens
            + [state.targetHiddenFrontier].compactMap { $0 }
            + state.roundTrustedHidden + state.roundTrustedTokens + state.roundRoots
    }

    public func finalizeRound(
        requestState: any CBv2MTPRequestState,
        confirmedInputTokens: Int,
        committedDraftTokens: MLXArray,
        committedTargetHidden: MLXArray
    ) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP finalized released request state")
        precondition(state.roundInFlight, "Lightning MTP finalized without a round")
        precondition(
            (0 ... state.roundDraftSteps + 1).contains(confirmedInputTokens),
            "Lightning MTP confirmed prefix exceeds the draft round")
        precondition(
            committedDraftTokens.ndim == 2 && committedTargetHidden.ndim == 3
                && committedDraftTokens.dim(0) == 1
                && committedTargetHidden.dim(0) == 1
                && committedDraftTokens.dim(1) == committedTargetHidden.dim(1),
            "Lightning MTP committed target rows mismatch")
        let committedDraftCount = committedDraftTokens.dim(1)
        precondition(
            committedDraftCount <= state.roundDraftSteps
                && committedDraftCount <= max(0, confirmedInputTokens - 1),
            "Lightning MTP committed drafts exceed confirmed target inputs")

        let (logicalInputBase, overflow) = state.logicalInputBase
            .addingReportingOverflow(state.roundSkippedColdInputCount)
        precondition(!overflow, "Lightning MTP logical input frontier overflowed")
        trim(state: state, to: state.roundValidHistoryOffset)
        if !state.roundCopy.isEmpty {
            state.contextCopy?.observe(accepted: committedDraftCount)
        }
        if committedDraftCount > 0 {
            state.backlogTokens.append(committedDraftTokens)
            state.backlogHidden.append(committedTargetHidden)
        }
        if Self.roundLog { logRound(state, kept: committedDraftCount, outcome: "final") }
        state.coldPromptReplayEligible = false
        state.clearRound()
        state.logicalInputBase = logicalInputBase
    }

    /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG=1` (diagnostic, DEBUG builds only): one
    /// stderr line per finalized or discarded round with its carry token, its
    /// drafts and how many drafts it kept, so drafting can be compared token by
    /// token with another runtime on the same text. Reads only arrays the
    /// round already evaluated. The lines carry generated token ids, so a
    /// release build refuses the variable (one stderr line) and never logs.
    /// Read once.
    static let roundLog: Bool = {
        let requested =
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_ROUND_LOG"] == "1"
        #if DEBUG
        return requested
        #else
        if requested {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-mtp-round] DARKBLOOM_QWEN4_MTP_ROUND_LOG refused: "
                        + "DEBUG-only diagnostic (it logs generated token ids)\n").utf8))
        }
        return false
        #endif
    }()

    private func logRound(_ state: RequestState, kept: Int, outcome: String) {
        let ids = state.roundLogTokens.map {
            $0.asArray(Int32.self).map(String.init).joined(separator: ",")
        }
        guard let carry = ids.first else { return }
        let line =
            "[qwen4-mtp-round] \(outcome) carry=\(carry) drafts=[\(ids.dropFirst().joined(separator: ","))]"
            + " kept=\(kept) copied=\(!state.roundCopy.isEmpty)\n"
        FileHandle.standardError.write(line.data(using: .utf8)!)
    }

    public func discardRound(requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight
        else { return }
        if Self.roundLog { logRound(state, kept: 0, outcome: "discard") }

        trim(state: state, to: state.roundBaseOffset)
        state.backlogHidden =
            state.roundTrustedHidden + state.backlogHidden
        state.backlogTokens =
            state.roundTrustedTokens + state.backlogTokens
        state.clearRound()
    }

    private func trim(state: RequestState, to offset: Int) {
        let rollback = state.cacheOffset - offset
        precondition(rollback >= 0, "Lightning MTP cache checkpoint moved forward")
        guard rollback > 0 else { return }
        for cache in state.caches {
            guard let layer = cache as? CBv2LayerCache else {
                preconditionFailure("Lightning MTP trim requires CBv2LayerCache")
            }
            let keys = layer.qwen4IndexKeys
            let positions = layer.qwen4IndexPositionIds
            for row in layer.rows {
                row.rollback(rollback)
            }
            layer.setRows(layer.rows)
            if offset > 0 {
                layer.qwen4IndexKeys = Qwen4ExpIndexCapacity.logicalTokens(
                    keys, length: offset)
                layer.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.logicalPositions(
                    positions, length: offset)
            }
        }
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState, !state.isReleased else {
            return
        }
        state.clearAll()
    }
}

/// Cohort draft steps built as shared launches (`draftRowsStep`). Witness only.
public enum Qwen4ExpMTPCohortDraftInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) { lock.withLock { (calls, rowCount) } }
}
