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
            dimensions: args.hiddenSize, eps: args.rmsNormEps,
            simdGroups: Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: args.modelType))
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
    /// Tests: this assistant's prefold choice (nil: `resolvedPrefold`).
    final class PrefoldStorage: @unchecked Sendable { var forTesting: Bool? }
    let prefoldStorage = PrefoldStorage()
    /// Tests: this assistant's step-history choices (nil: the resolved
    /// switches, `resolvedStepCompact` / `resolvedStepHistoryStorage`).
    final class StepHistoryStorage: @unchecked Sendable {
        var compactForTesting: Bool?
        var storageForTesting: Bool?
    }
    let stepHistoryStorage = StepHistoryStorage()
    /// Witness only: this assistant's history-maintenance calls.
    final class HistoryMaintenanceWitness: @unchecked Sendable {
        private let lock = NSLock()
        private var calls = 0
        private var compactions = 0
        private var maxTrailingViews = 0
        func record(trailingViews: Int, compacted: Bool) {
            lock.withLock {
                calls += 1
                if compacted { compactions += 1 }
                maxTrailingViews = max(maxTrailingViews, trailingViews)
            }
        }
        /// Calls, compactions, and the most trailing views a call found.
        var snapshot: (calls: Int, compactions: Int, maxTrailingViews: Int) {
            lock.withLock { (calls, compactions, maxTrailingViews) }
        }
    }
    let historyMaintenanceWitness = HistoryMaintenanceWitness()
    private let installedVerificationMode: CBv2MTPVerificationMode
    private let primeChunkTokens: Int
    /// Newest trusted pairs a cold head replays (0 = whole history).
    let primeTokenLimit: Int
    let checkpointPolicy: Qwen4CheckpointPolicy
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
        primeTokenLimit: Int? = nil,
        checkpointGPU: String = Qwen4ExpInexactOptIn.gpuName,
        checkpointEnvironment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) throws {
        precondition(
            Self.maximumChainedDraftTokens <= CBv2MTPConfig.testedMaxDraftTokens,
            "Qwen4 Lightning draft depth exceeds CBv2's verified rectangle")
        self.mtp = try Qwen4ExpMTPModule(configuration)
        self.blockSize = blockSize
        self.target = target
        let policy = Qwen4CheckpointPolicy(
            modelType: target.configuration.modelType, gpu: checkpointGPU,
            environment: checkpointEnvironment)
        self.checkpointPolicy = policy
        self.primeTokenLimit = max(
            0,
            primeTokenLimit
                ?? Self.resolvedPrimeTokens(
                    modelType: target.configuration.modelType,
                    override: Self.primeTokensOverride, shortPrime: policy.shortPrime))
        self.primeChunkTokens = Qwen4ExpMTPPriming.validatedChunkTokens(
            primeChunkTokens ?? Qwen4ExpMTPPriming.environmentChunkTokens())
        let replayPolicy =
            skipColdPromptReplay.map {
                $0 ? Qwen4ExpMTPPriming.ReplayPolicy.coldOnly : .full
            }
            ?? Qwen4ExpMTPPriming.replayPolicy(
                defaultPolicy: Qwen4ExpMTPPriming.defaultReplayPolicy(target.configuration))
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
                headDim: target.configuration.headDim,
                growthStep: compactsHistory ? Self.cacheAllocationStep : nil)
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
        assistant.prepareMTPModuleKernels()
        return assistant
    }

    /// Pre-compiles the MTP module's bounded forward shapes (B = 1 ... 4 x
    /// W = 1 ... 4 on both empty and offset > 0 caches, the cohort prefold's
    /// acceptance selection, plus prefix/full draft head logits) so cold
    /// Metal pipeline caches do not stall solo or concurrent rounds.
    func prepareMTPModuleKernels() {
        guard Qwen4ExpTextModel.prepareMTPKernelsEnabled,
            target.configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let dtype = Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens)
        let h = target.configuration.hiddenSize
        let hcHidden = target.configuration.hcCount * h
        var warmed: [MLXArray] = []
        let kind = CBv2LayerKind(
            attention: .full,
            headDim: target.configuration.headDim,
            kvHeads: target.configuration.kvHeads,
            queryHeads: target.configuration.attentionHeads,
            modelLayerIndex: 0)
        func makeSingleRowCaches() -> [CBv2LayerCache] {
            mtp.layers.enumerated().map { idx, _ in
                let row = CBv2FullSequenceKV(
                    promptLength: 0,
                    maxLength: 128,
                    kvHeads: target.configuration.kvHeads,
                    headDim: target.configuration.headDim,
                    growthStep: 64)
                return CBv2LayerCache(layerIndex: idx, kind: kind, rows: [row])
            }
        }
        // Warm B=1 (offset=16 -> widths 1...4) and B=2 with unequal per-row
        // offsets (16 vs 18 -> widths 1...4) so both solo and mixed-length
        // concurrent QSA decode/prefold paths compile at load time.
        let soloCaches = makeSingleRowCaches()
        let soloPrime = mtp(
            hidden: MLXArray.zeros([1, 16, hcHidden], dtype: dtype),
            nextTokenIds: MLXArray.zeros([1, 16], dtype: .int32),
            embedTokens: target.model.embedTokens, cache: soloCaches)
        warmed.append(soloPrime.mixed)
        for width in 1 ... 4 {
            let out = mtp(
                hidden: MLXArray.zeros([1, width, hcHidden], dtype: dtype),
                nextTokenIds: MLXArray.zeros([1, width], dtype: .int32),
                embedTokens: target.model.embedTokens, cache: soloCaches)
            warmed.append(out.mixed)
        }
        // Cohort banks of B = 2 ... 4 rows (the default cap's drafting
        // cohorts) at unequal offsets (16, 18, ...), widths 1 ... 4: the
        // chained draft steps and the cohort prefold with its acceptance
        // selection (`acceptedDrafts`, then each row's accepted column).
        // Only where cohorts exist: without exact multirow
        // (`DARKBLOOM_QWEN4_MULTIROW=0`) a multi-row bank traps in QSA.
        let cohortRows =
            (maximumSpeculativeBatch ?? 1) > 1 ? Qwen4ExpTextModel.preparedCohortRows : 1
        for batch in stride(from: 2, through: cohortRows, by: 1) {
            let rowCaches = (0 ..< batch).map { row -> [CBv2LayerCache] in
                let caches = makeSingleRowCaches()
                let prime = mtp(
                    hidden: MLXArray.zeros([1, 16 + 2 * row, hcHidden], dtype: dtype),
                    nextTokenIds: MLXArray.zeros([1, 16 + 2 * row], dtype: .int32),
                    embedTokens: target.model.embedTokens, cache: caches)
                warmed.append(prime.mixed)
                return caches
            }
            let bank: [CBv2LayerCache] = mtp.layers.indices.map { index in
                for caches in rowCaches {
                    CBv2Qwen4IndexerBind.harvest(caches[index], into: caches[index].rows[0])
                }
                return CBv2LayerCache(
                    layerIndex: index, kind: kind, rows: rowCaches.map { $0[index].rows[0] })
            }
            for width in 1 ... 4 {
                let out = mtp(
                    hidden: MLXArray.zeros([batch, width, hcHidden], dtype: dtype),
                    nextTokenIds: MLXArray.zeros([batch, width], dtype: .int32),
                    embedTokens: target.model.embedTokens, cache: bank)
                let accepted = Self.acceptedDrafts(
                    draftTokens: MLXArray.zeros([batch, width - 1], dtype: .int32),
                    targetTokens: MLXArray.zeros([batch, width], dtype: .int32)
                ).reshaped([batch, 1, 1])
                warmed.append(takeAlong(out.residual, accepted, axis: 1))
                warmed.append(takeAlong(out.mixed, accepted, axis: 1))
            }
        }
        // Warm solo quantizedMM prefix tiers and full-head multirow draft logits
        // (hit when a row's maximumHostToken crosses 151,680).
        for tier in Self.qwen4MoEDraftVocabularyTiers {
            if let y1 = leadingRowLogits(
                hidden: MLXArray.zeros([1, 1, h], dtype: dtype), rows: tier)
            {
                warmed.append(argMax(y1[0..., -1, 0...], axis: -1).asType(.int32))
            }
        }
        for rows in 1 ... cohortRows {
            let full = batchedHeadLogits(MLXArray.zeros([rows, 1, h], dtype: dtype))
            warmed.append(argMax(full[0..., -1, 0...], axis: -1).asType(.int32))
        }
        if !warmed.isEmpty {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(warmed)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let message =
                "[qwen4-mtp-prepare] pre-warmed \(warmed.count) MTP module/head shapes,"
                + " \(String(format: "%.0f", ms)) ms\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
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
        let data = try weightFileContents(of: directory.appendingPathComponent("config.json"))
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
            let indexData = try? weightFileContents(of: indexURL),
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
            index = try JSONDecoder().decode(
                WeightIndex.self, from: weightFileContents(of: indexURL))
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
        // A verified snapshot of the directory gives the files and their bytes.
        let files: [CheckpointFile]
        do {
            files =
                try verifiedTopLevelSafetensorFiles(in: directory)
                ?? FileManager.default.contentsOfDirectory(
                    at: directory, includingPropertiesForKeys: [.isRegularFileKey],
                    options: [.skipsHiddenFiles]
                )
                .filter { $0.pathExtension == "safetensors" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
                .map { CheckpointFile(url: $0) }
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }
        guard !files.isEmpty, files.count <= 64 else {
            throw Qwen4ExpInlineMTPError.missingWeights
        }

        var weights: [String: MLXArray] = [:]
        for file in files {
            let (shard, _) = try file.loadArraysAndMetadata()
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
    /// A verify window's target rows folded into the head behind the
    /// verification (`prefoldVerifyWindow`).
    final class Prefold {
        /// Head rows before the fold: the round's valid history.
        let baseOffset: Int
        /// Window columns folded (the seed and every draft).
        let width: Int
        /// The next round's first proposal and head residual at the accepted
        /// row, selected on the device.
        let draft: MLXArray
        let residual: MLXArray
        /// Set by `finalizeRound`: rows kept (the committed drafts' and the
        /// carry's), and the committed pairs the ordinary state would queue.
        var keptRows: Int?
        var committedTokens: MLXArray?
        var committedHidden: MLXArray?

        init(baseOffset: Int, width: Int, draft: MLXArray, residual: MLXArray) {
            self.baseOffset = baseOffset
            self.width = width
            self.draft = draft
            self.residual = residual
        }

        var arrays: [MLXArray] {
            [draft, residual] + [committedTokens, committedHidden].compactMap { $0 }
        }
    }

    final class RequestState: CBv2MTPRequestState {
        let owner: ObjectIdentifier
        var caches: [any KVCache]
        var backlogHidden: [MLXArray] = []
        var backlogTokens: [MLXArray] = []
        var targetHiddenFrontier: MLXArray?
        /// Newly detached `MLX.where` slices created by `trimColdBacklogIfNeeded`,
        /// drained by `historyMaintenanceTargets(requestState:)` so the engine's
        /// step `asyncEval` materializes them and releases old chunk buffers
        /// without any synchronous `eval()`.
        var pendingTrimDetaches: [MLXArray] = []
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
        /// The verify window folded into the head behind its verification
        /// (`prefoldVerifyWindow`), until the next round consumes it or any
        /// other use of the state reverts it (`revertPrefold`).
        var prefold: Prefold?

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
            // A finalized prefold also holds the next carry's row, which the
            // ordinary state keeps out of the head until the next round.
            let prefoldCarry = !roundInFlight && prefold?.keptRows != nil ? 1 : 0
            let committedCache =
                roundInFlight ? roundValidHistoryOffset : cacheOffset - prefoldCarry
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

        /// Legacy B1 caches omit the sidecars from innerState. V2 includes them.
        var cacheRoots: [MLXArray] {
            let roots = caches.flatMap { $0.innerState() }
            return roots + sidecars(omittedOnly: true)
        }

        var qwen4Sidecars: [MLXArray] {
            sidecars(omittedOnly: false)
        }

        private func sidecars(omittedOnly: Bool) -> [MLXArray] {
            caches.compactMap { $0 as? CBv2LayerCache }.flatMap { layer -> [MLXArray] in
                if omittedOnly && layer.qwen4IndexCapacityV2 { return [] }
                return [
                    layer.qwen4IndexKeys, layer.qwen4IndexPositionIds,
                    layer.qwen4PooledIndexKeys,
                ].compactMap { $0 }
            }
        }

        var materializedBytes: Int {
            let arrays =
                cacheRoots
                + backlogHidden + backlogTokens
                + [targetHiddenFrontier].compactMap { $0 }
                + roundTrustedHidden + roundTrustedTokens + roundRoots
                + (prefold?.arrays ?? [])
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
            pendingTrimDetaches.removeAll(keepingCapacity: true)
            roundTrustedHidden.removeAll(keepingCapacity: true)
            roundTrustedTokens.removeAll(keepingCapacity: true)
            roundRoots.removeAll(keepingCapacity: true)
            roundCopy.removeAll(keepingCapacity: true)
            roundLogTokens.removeAll(keepingCapacity: true)
        }

        func clearAll() {
            prefold = nil
            caches.removeAll(keepingCapacity: false)
            backlogHidden.removeAll(keepingCapacity: false)
            backlogTokens.removeAll(keepingCapacity: false)
            targetHiddenFrontier = nil
            pendingTrimDetaches.removeAll(keepingCapacity: false)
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
    /// Exact multirow cohorts of `cohortMaximumRows` or more decode rows run
    /// plain (depth zero): measured on sd2, a cohort round at c5/c8 costs
    /// about two plain steps, so drafting there runs slower than plain at any
    /// acceptance. Five for every Qwen4 target (one to four rows draft).
    /// `qwen4_moe` capped at four until its cohorts folded their verify
    /// windows ahead (`prefoldVerifyWindows`) and kept the exact tile past
    /// eight verify rows. Policy only (tokens are the target's at any depth).
    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=N` sets the cap for every Qwen4
    /// target (`4` restores the earlier A3B cap, `2` drafts single rows
    /// only); `0` removes it (cohorts draft at every size). Read once.
    public var cohortMaximumDraftRows: Int? {
        Self.cohortMaximumRows(
            modelType: target.configuration.modelType,
            environment: Self.cohortMaximumRowsEnvironment)
    }
    static let defaultCohortMaximumRows = 5
    /// Qwen4-35B-A3B (`qwen4_moe*`): batched prefold, prefix-tiered multirow
    /// draft logits, and exact-divisor TileQMV up to 16 rows keep MTP a net
    /// win through 4 concurrent decode rows (`rows < 5`).
    static let moeDefaultCohortMaximumRows = 5
    static let cohortMaximumRowsKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
    static let cohortMaximumRowsEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumRowsKey].map { [cohortMaximumRowsKey: $0] }
        ?? [:]
    static func cohortMaximumRows(modelType: String = "", environment: [String: String]) -> Int? {
        guard
            let raw = environment[cohortMaximumRowsKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw)
        else {
            return isMoETarget(modelType: modelType)
                ? moeDefaultCohortMaximumRows : defaultCohortMaximumRows
        }
        return value > 0 ? value : nil
    }

    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH=D` (off by default): exact
    /// multirow plans of `cohortDepthMinimumRows` or more decode rows draft
    /// at most D tokens per row, and the depth controller never offers,
    /// explores or probes deeper for them. Measured on sd2 (A3B, every row
    /// equal to plain): a c3/c4 depth-2 round or a c5+ depth-1 round runs
    /// past the eight-row verify kernels and costs more than the plain steps
    /// it displaces, while a c4 depth-1 round fits them. Policy only (tokens
    /// are the target's at any depth). Unset, `0`, negative or not a number:
    /// no cap. Applies to every Qwen4 target when set. Read once.
    public func cohortMaximumDraftDepth(decodeRows: Int) -> Int? {
        Self.cohortMaximumDepth(
            decodeRows: decodeRows, environment: Self.cohortMaximumDepthEnvironment)
    }
    static let cohortDepthMinimumRows = 3
    static let cohortMaximumDepthKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
    static let cohortMaximumDepthEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumDepthKey].map {
            [cohortMaximumDepthKey: $0]
        } ?? [:]
    static func cohortMaximumDepth(decodeRows: Int, environment: [String: String]) -> Int? {
        guard decodeRows >= cohortDepthMinimumRows,
            let raw = environment[cohortMaximumDepthKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }

    /// `qwen4_moe`: a grammar-verified row (held tool-call frame, constrained
    /// answer) drafts only in a plan of at most `constrainedRowsMaximumDraftRows`
    /// decode rows (alone, or beside one neighbour); a larger cohort holding
    /// one runs plain, as with grammar-aware MTP off. Measured on sd2, a c3/c4
    /// cohort drafting with such a row cost its neighbours 3-10 % of their
    /// decode speed, while the row alone ran 22-24 % faster. Policy only
    /// (tokens are the target's at any depth).
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE=0` lets such rows draft in cohorts
    /// of any size; Flash-Next never takes the rule. Read once.
    public var constrainedRowsDraftOnlyAlone: Bool {
        Self.grammarAloneApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarAlone)
    }
    static let grammarAlone = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE")
    static func grammarAloneApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

    /// `qwen4_moe`, with the alone rule: a grammar-verified row also drafts
    /// beside exactly one decoding neighbour; three or more rows still run
    /// plain. Measured on sd2 (warm), drafting at c2 beside a forced
    /// tool-call frame, a constrained JSON answer or an auto call left the
    /// neighbour as fast or faster and the cohort 2-13 % faster.
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR=0` restores alone only. Read once.
    public var constrainedRowsMaximumDraftRows: Int {
        Self.grammarPairApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarPair) ? 2 : 1
    }
    static let grammarPair = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR")
    static func grammarPairApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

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

    /// `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS`: submit every chained draft step's
    /// graph as soon as it is built (`submitsEveryDraftStepEarly`), not only
    /// the first, so the GPU runs step k while the host builds step k + 1 and
    /// the target window. The graphs are the same; outputs and drafts are
    /// unchanged. With the prefold (`DARKBLOOM_QWEN4_MTP_PREFOLD`) a round's
    /// first draft step is already on the GPU behind the previous
    /// verification, so the chained step was the round's first new GPU work,
    /// and it waited for the target window's first commit (~0.3 ms of host
    /// build) while the GPU idled once the fold finished (~0.25 ms a round on
    /// sd2). Unset: on for `qwen4_moe` targets, off for Flash-Next; `1` on,
    /// `0` only the first step (the old timing), for any target. Read once.
    static let earlyDraftsOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS"])

    static func resolvedEarlyDrafts(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var submitsEveryDraftStepEarly: Bool {
        Self.resolvedEarlyDrafts(
            modelType: target.configuration.modelType, override: Self.earlyDraftsOverride)
    }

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
        if let specs = requestStateAllocationSpecs {
            return Self.declaredBytesPerToken(specs)
        }
        return Self.stateBytesPerToken(
            configuration: target.configuration,
            layerCount: mtp.layers.count,
            cacheElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
            hiddenElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
    }

    /// `DARKBLOOM_QWEN4_MTP_STATE_SPECS`: the request state declares its
    /// buffer families (`requestStateAllocationSpecs`, built by
    /// `stateAllocationSpecs`), so admission prices each at its own growth
    /// and live copies. Undeclared, admission prices
    /// `requestStateBytesPerToken` as that many one-byte allocations, each
    /// at the allocator's worst ratio (×4 under 16 KiB pages). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let stateSpecsOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STATE_SPECS"])

    static func resolvedStateSpecs(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Declared only where `stateAllocationSpecs` bounds the state: the
    /// chained drafter with a chunked cold-head replay (an unchunked replay
    /// holds a whole-backlog head output until the round settles) and its
    /// history compacted (`compactsHistory`; without it a queued decode row
    /// keeps its whole batch's buffer alive after the batch's other requests
    /// finish, which no per-request rate bounds). Element
    /// bytes: the wider of the head's norm weights and the target's
    /// activation dtype, four when `DARKBLOOM_QWEN4_BF16_HIDDEN=0` lets the
    /// residual widen to float32.
    public var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        guard
            Self.resolvedStateSpecs(
                modelType: target.configuration.modelType, override: Self.stateSpecsOverride),
            !Self.forceDoubleForward, primeChunkTokens > 0, compactsHistory
        else { return nil }
        let elementBytes =
            Qwen4ExpActivation.isEnabled()
            ? max(
                mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
                Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens).size)
            : max(4, mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
        let index =
            Self.resolvedDeclareNative(
                modelType: target.configuration.modelType, override: Self.declareNativeOverride)
            ? headIndexPricing(activationBytes: elementBytes) : .envelope
        return Self.stateAllocationSpecs(
            configuration: target.configuration, layerCount: mtp.layers.count,
            elementBytes: elementBytes, contextCopy: usesContextCopy, index: index,
            backlog: backlogPricing)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`: the trusted hidden backlog is
    /// declared at what its buffers can hold (`BacklogPricing.tight`) instead
    /// of as a partitioned family at the allocator's worst ratio per row (2×
    /// for a 16 KiB row). Only where that bound holds: history compacted
    /// (`compactsHistory`, required by `requestStateAllocationSpecs`), every
    /// prompt cut on the target's fixed chunk grid
    /// (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`), and the decode
    /// rows of MTP steps compacted as well (`compactsStepObservedHistory`,
    /// which also requires `compactsHistory`). Unset: on
    /// for `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it
    /// for every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let backlogTightOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT"])

    /// The allocator's bound on one buffer (`AllocationFootprintPolicy`):
    /// what a buffer of n bytes can occupy, at most n + `maximumExtraBytes`.
    struct BufferBound: Sendable {
        let upperBound: @Sendable (Int) -> Int?
        let maximumExtraBytes: Int

        init(upperBound: @escaping @Sendable (Int) -> Int?, maximumExtraBytes: Int) {
            self.upperBound = upperBound
            self.maximumExtraBytes = maximumExtraBytes
        }

        init?(policy: AllocationFootprintPolicy?) {
            guard let policy, let extra = policy.maximumExtraBytes, extra >= 0 else { return nil }
            self.init(upperBound: { policy.upperBound(byteCount: $0) }, maximumExtraBytes: extra)
        }
    }

    /// How `stateAllocationSpecs` declares the trusted hidden backlog.
    enum BacklogPricing: Sendable {
        /// A partitioned family: each row at the allocator's worst ratio for
        /// one row's bytes, padded by the queued views' foreign rows.
        case partitioned
        /// One family at what the backlog's buffers can hold under `bound`
        /// (`tightBacklogSpec`).
        case tight(BufferBound)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED`: the tight backlog
    /// (`DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`) only while the target's prompt
    /// mirror keeps its bytes inside admission
    /// (`Qwen4ExpPrefillMirror.reservesItsBytes`: charged, or off). A3B's
    /// tighter line leaves a mirrored prompt's 2,048 B a token per QSA layer
    /// to the charged mirror's own reservation (PROVIDER, b1 + b3 build: held
    /// memory 0.65 GiB above the line for one 128K prompt, 1.8 GiB at a 72 GiB
    /// cap, 8.0 GiB at 1M, each covered by that reservation). The charge's
    /// `off` rollback (`DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED=0`, an uncharged
    /// mirror of up to 1/8 of memory across the 10 QSA layers) then declares
    /// the partitioned backlog again, the line before the tight backlog,
    /// instead of leaving that margin to a runbook pairing. Unset or an `on`
    /// word: wherever the tight backlog applies (it only ever narrows it);
    /// `0/off`: the tight backlog regardless of the mirror. Admission only:
    /// tokens and allocations are unchanged. Read once.
    static let backlogMirrorCoupledOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED"])

    /// `.tight` when the switch (`override`, else the target family), the
    /// fixed prompt grid and both history compactions hold, the allocator's
    /// bound is known and, coupled (`mirrorCoupled`), the target's prompt
    /// mirror reserves its own bytes; otherwise `.partitioned`.
    static func resolvedBacklogPricing(
        modelType: String, override: Bool?, fixedPrefillGrid: Bool,
        stepHistoryCompacts: Bool, bufferBound: BufferBound?,
        mirrorCoupled: Bool = true, mirrorReservesItsBytes: Bool = true
    ) -> BacklogPricing {
        guard override ?? isMoETarget(modelType: modelType), fixedPrefillGrid,
            stepHistoryCompacts, let bufferBound,
            !mirrorCoupled || mirrorReservesItsBytes
        else { return .partitioned }
        return .tight(bufferBound)
    }

    var backlogPricing: BacklogPricing {
        Self.resolvedBacklogPricing(
            modelType: target.configuration.modelType, override: Self.backlogTightOverride,
            fixedPrefillGrid: target.configuration.cbv2Capabilities.prefillPartitionIgnoresCompany,
            stepHistoryCompacts: compactsStepObservedHistory,
            bufferBound: BufferBound(policy: Memory.allocationFootprintPolicy()),
            mirrorCoupled: Self.backlogMirrorCoupledOverride ?? true,
            mirrorReservesItsBytes: Qwen4ExpPrefillMirror.reservesItsBytes(
                modelType: target.configuration.modelType))
    }

    /// `DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE`: the head's QSA index side-state
    /// is declared at the dtypes it stores (`headIndexPricing`), as the
    /// target's is (`Qwen4ExpQSAStateDeclaration`); off, at float32 keys and
    /// three int64 position planes (`IndexPricing.envelope`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let declareNativeOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE"])

    static func resolvedDeclareNative(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Per-token bytes one head QSA layer's index side-state is priced at.
    struct IndexPricing: Equatable, Sendable {
        /// One raw index key value.
        var rawElementBytes: Int
        /// One pooled index value.
        var pooledElementBytes: Int
        /// A token's position ids.
        var positionBytes: Int

        /// Float32 keys and three int64 position planes, whatever the build
        /// stores.
        static let envelope = IndexPricing(
            rawElementBytes: 4, pooledElementBytes: 4,
            positionBytes: Qwen4ExpPrefillMemory.mropeCoordinateBytes)
    }

    /// The dtypes the head's QSA layers store (`Qwen4ExpQSAStateDeclaration`):
    /// raw keys at the wider of the head's activations (`activationBytes`)
    /// and each indexer projection's output dtype, the pooled bank also at
    /// the k-LayerNorm weights' dtype (a quantized module counts its scales,
    /// non-float scales count as float32), and positions at three int32
    /// planes, whatever the request.
    func headIndexPricing(activationBytes: Int) -> IndexPricing {
        let floor = max(DType.bfloat16.size, activationBytes)
        var raw = floor
        var pooled = floor
        for layer in mtp.layers {
            guard let indexer = layer.selfAttn?.indexer else { continue }
            let projection = Qwen4ExpQSAStateDeclaration.dtypeSources(indexer.indexQKProj)
            let keys = max(floor, Qwen4ExpQSAStateDeclaration.elementBytes(projection))
            raw = max(raw, keys)
            pooled = max(
                pooled, keys,
                Qwen4ExpQSAStateDeclaration.elementBytes(projection + [indexer.kLayerNorm.weight]))
        }
        return IndexPricing(
            rawElementBytes: raw, pooledElementBytes: pooled,
            positionBytes: Qwen4ExpQSAStateDeclaration.positionBytesPerToken)
    }

    /// `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT`: keep the request state within
    /// its own rows. (1) Ordinary-decode history queues each row as a view of
    /// its step's whole `[B, 1, W]` hidden, and a cohort round's committed
    /// rows as a view of its whole verify output: while a row goes without a
    /// round (a held grammar frame, depth zero, or any plan at the cohort cap)
    /// those views keep every batch neighbour's rows alive, also after the
    /// neighbours finish. Every `historyCompactViews` queued views are copied
    /// into one buffer of their own (`historyMaintenanceTargets`; the same
    /// rows in the same order, so drafts and tokens are unchanged). (2) The
    /// head's K/V rows grow in `cacheAllocationStep` steps instead of
    /// doubling. Unset: on for `qwen4_moe` targets, off for Flash-Next;
    /// `0/off` or `1/on` sets it for every Qwen4 target. Read once.
    static let historyCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT"])

    static func resolvedHistoryCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var compactsHistory: Bool {
        Self.resolvedHistoryCompact(
            modelType: target.configuration.modelType, override: Self.historyCompactOverride)
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_COMPACT`: the engine also compacts the queued
    /// history of rows an MTP step observed outside a round
    /// (`compactsStepObservedHistory`): seeds, non-drafting decode neighbours
    /// and prompt chunks. A seed or neighbour's row is a one-row view of the
    /// step's shared decode buffer, which it keeps alive; a row that seeds
    /// step after step queued one such view a step until its next round,
    /// beyond the declared backlog. With ordinary-decode history off
    /// (`DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0`, `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0`)
    /// every row of a cohort held at depth zero does (cohort cap, a protected
    /// span with grammar-aware MTP off: a Qwen4 target decodes no ineligible
    /// row beside speculation); with it on, decode rows of mixed prefill
    /// steps held at depth zero, until the next ordinary step. With it, those
    /// views are copied together every `historyCompactViews` as ordinary-decode
    /// history's are. Same rows in the same order; drafts are unchanged.
    /// Needs `compactsHistory`. Unset: on for `qwen4_moe` targets, off for
    /// Flash-Next; `1/on` any Qwen4 target, `0/off` off. Read once.
    static let stepCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_COMPACT"])

    static func resolvedStepCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var compactsStepObservedHistory: Bool {
        compactsHistory
            && (stepHistoryStorage.compactForTesting
                ?? Self.resolvedStepCompact(
                    modelType: target.configuration.modelType, override: Self.stepCompactOverride))
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE`: a decode row inside an MTP
    /// step feeds history only when its KV takes speculative writes
    /// (`stepHistoryRequiresSpeculativeStorage`), as ordinary-decode history
    /// requires: such a row never drafts, so its history would only queue.
    /// Unset: on for `qwen4_moe` targets, off for Flash-Next; `1/on` any
    /// Qwen4 target, `0/off` off. Read once.
    static let stepHistoryStorageOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE"])

    static func resolvedStepHistoryStorage(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var stepHistoryRequiresSpeculativeStorage: Bool {
        stepHistoryStorage.storageForTesting
            ?? Self.resolvedStepHistoryStorage(
                modelType: target.configuration.modelType,
                override: Self.stepHistoryStorageOverride)
    }

    /// Queued history fragments of at most this many rows are views a target
    /// step handed over (one decode row, or a round's committed rows).
    static let historyViewRows = maximumChainedDraftTokens + 1
    /// Queued views copied together into one buffer (`historyMaintenanceTargets`).
    static let historyCompactViews = 8
    /// Rows of one target buffer a queued view can keep alive: a decode batch
    /// (the provider qualifies at most 16 rows) or a cohort round's verify
    /// output (at most 8 rows of 6 columns).
    static let historySharedRowsBound = 48

    public func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        guard let state = requestState as? RequestState, !state.isReleased, !state.roundInFlight
        else { return [] }
        var targets: [MLXArray] = []
        if !state.pendingTrimDetaches.isEmpty {
            targets.append(contentsOf: state.pendingTrimDetaches)
            state.pendingTrimDetaches.removeAll(keepingCapacity: true)
        }
        guard compactsHistory else { return targets }
        let views = Self.trailingHistoryViews(state.backlogTokens)
        let compacts =
            views >= Self.historyCompactViews
            && state.backlogHidden.count == state.backlogTokens.count
        historyMaintenanceWitness.record(trailingViews: views, compacted: compacts)
        guard compacts else { return targets }
        let start = state.backlogTokens.count - views
        let hidden = concatenated(Array(state.backlogHidden[start...]), axis: 1)
        let tokens = concatenated(Array(state.backlogTokens[start...]), axis: 1)
        state.backlogHidden.replaceSubrange(start..., with: [hidden])
        state.backlogTokens.replaceSubrange(start..., with: [tokens])
        Qwen4ExpHistoryCompaction.record(views: views)
        targets.append(contentsOf: [hidden, tokens])
        return targets
    }

    /// Trailing queued fragments short enough to be a step's views.
    static func trailingHistoryViews(_ tokens: [MLXArray]) -> Int {
        var count = 0
        for fragment in tokens.reversed() {
            guard fragment.dim(1) <= historyViewRows else { break }
            count += 1
        }
        return count
    }

    /// Host bytes a token can cost the context-copy index
    /// (`Qwen4ExpMTPContextCopy`) at worst: its token (4) and one end position
    /// (4), each in an array grown by doubling (16), and, when every 3-gram is
    /// new, a dictionary slot (16 at a load under 0.75 in a power-of-two
    /// table, 43), an array object (32 bytes of header, 48 allocated) and the
    /// table's growth copy (43): 150, rounded up.
    static let contextCopyBytesPerToken = 160

    /// The request state's buffer families, per request, with its history
    /// compacted (`compactsHistory`):
    /// - K and V of each head layer (`CBv2FullSequenceKV`): one allocation
    ///   each, grown in `cacheAllocationStep` steps, so it stays within the
    ///   rows held rounded up to a step plus one step; a growth keeps the old
    ///   and the new buffer live, and an append that cannot donate its buffer
    ///   copies it. Two allocations of `kvHeads × headDim` elements a token
    ///   in those steps, padded by a step and the in-flight drafts.
    /// - The QSA index side-state of each head layer: raw keys and position
    ///   ids grow in `Qwen4ExpPooledIndex.tokenStep` steps with at most one
    ///   step of headroom (`Qwen4ExpIndexCapacity.growthCapacity`), and a
    ///   rollback leaves a logical view whose next append rebuilds the bank:
    ///   current, successor and a non-donated copy. Pooled keys double from
    ///   one step of blocks: four. Priced at `index`: the dtypes the head
    ///   stores (`headIndexPricing`), or float32 keys and three int64
    ///   position planes (`IndexPricing.envelope`).
    /// - The trusted hidden backlog: committed target residual rows
    ///   (`hcCount × hiddenSize`) queued for the head as views of the
    ///   target's prefill-chunk, decode and verify outputs. Each committed row
    ///   is held at most once. `backlog`:
    ///   - `.partitioned`: independent buffers of any size, each row at the
    ///     allocator's worst ratio for its bytes. The padding covers the
    ///     target buffers still behind views: up to `historyCompactViews`
    ///     queued views, the frontier, the carry and a round's committed rows,
    ///     each at most `historySharedRowsBound` rows.
    ///   - `.tight(bound)` (`backlogPricing`): what the buffers hold. Prompt
    ///     rows are views of their own `[1, c, W]` chunk residual, and on the
    ///     fixed grid every chunk is whole (at least `historyCompactViews`
    ///     rows) but the prompt's last and a restore's first. Decode rows of
    ///     ordinary and MTP steps are copied into buffers of at least
    ///     `historyCompactViews` rows once that many queue
    ///     (`historyMaintenanceTargets`), and a restored prefix is one buffer.
    ///     So a row costs at most what a row of a buffer of at least
    ///     `historyCompactViews` rows can occupy (`tightBacklogSpec`). The
    ///     padding covers the rest: `historyCompactViews + 3` buffers behind
    ///     views (queued views, one being compacted, the frontier, the carry,
    ///     a round's committed rows), each of at most `historySharedRowsBound`
    ///     rows, and three short buffers' extra (the two partial chunks and a
    ///     restored prefix). One allocation. An MTP step can queue two views
    ///     for a row (a pending history carry, then the step's own row), so a
    ///     maintenance call can find `historyCompactViews + 1`: the extra one
    ///     is the carry moved into the backlog, which takes the carry's place
    ///     among the three rather than adding a buffer. The bound needs every
    ///     step that observes a row outside a round to compact it
    ///     (`compactsStepObservedHistory`).
    /// - Their token ids (int32), partitioned.
    /// - With `contextCopy`, the host context-copy index
    ///   (`contextCopyBytesPerToken`).
    /// Excluded, as the round's activations: the round's head outputs (at
    /// most one replay chunk of residual and mixed rows until the round
    /// settles) and a cold replay's feed (one chunk of at most
    /// `primeChunkTokens` rows joined at a time, freed before the next).
    static func stateAllocationSpecs(
        configuration c: Qwen4ExpTextConfiguration, layerCount: Int, elementBytes: Int,
        contextCopy: Bool, index: IndexPricing = .envelope, backlog: BacklogPricing = .partitioned
    ) -> [CBv2AuxiliaryAllocationSpec]? {
        let drafts = maximumChainedDraftTokens
        let step = Qwen4ExpPooledIndex.tokenStep
        let (kvElements, kvOverflow) = c.kvHeads.multipliedReportingOverflow(by: c.headDim)
        let (kvRow, kvRowOverflow) = kvElements.multipliedReportingOverflow(by: elementBytes)
        let (indexElements, indexOverflow) = max(1, c.indexerKVHeads)
            .multipliedReportingOverflow(by: c.indexerHeadDim)
        let (indexRow, indexRowOverflow) = indexElements.multipliedReportingOverflow(
            by: index.rawElementBytes)
        let (pooledValues, pooledOverflow) = indexElements.multipliedReportingOverflow(
            by: index.pooledElementBytes)
        let ratio = max(1, c.indexerCompressRatio)
        let (width, widthOverflow) = c.hcCount.multipliedReportingOverflow(by: c.hiddenSize)
        let (hiddenRow, hiddenRowOverflow) = width.multipliedReportingOverflow(by: elementBytes)
        guard layerCount > 0, elementBytes > 0, kvRow > 0, indexRow > 0, pooledValues > 0,
            hiddenRow > 0, index.positionBytes > 0,
            !kvOverflow, !kvRowOverflow, !indexOverflow, !indexRowOverflow, !pooledOverflow,
            !widthOverflow, !hiddenRowOverflow
        else { return nil }
        let pooledRow = (pooledValues + ratio - 1) / ratio
        let historyPadding = (historyCompactViews + 3) * historySharedRowsBound
        var specs: [CBv2AuxiliaryAllocationSpec] = []
        for _ in 0 ..< layerCount {
            for _ in 0 ..< 2 {
                specs.append(
                    .init(
                        bytesPerToken: kvRow, allocationCount: 2,
                        tokenGranularity: cacheAllocationStep,
                        tokenPadding: cacheAllocationStep + drafts))
            }
            specs.append(
                .init(
                    bytesPerToken: indexRow, allocationCount: 3, tokenGranularity: step,
                    tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: index.positionBytes,
                    allocationCount: 3, tokenGranularity: step, tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: pooledRow, allocationCount: 4, tokenGranularity: step,
                    tokenPadding: step + drafts))
        }
        switch backlog {
        case .partitioned:
            specs.append(
                .init(bytesPerToken: hiddenRow, tokenPadding: historyPadding, partitioned: true))
        case .tight(let bound):
            guard let backlog = tightBacklogSpec(hiddenRow: hiddenRow, bound: bound)
            else { return nil }
            specs.append(backlog)
        }
        specs.append(
            .init(
                bytesPerToken: MemoryLayout<Int32>.stride, tokenPadding: historyPadding,
                partitioned: true))
        if contextCopy {
            specs.append(.init(bytesPerToken: contextCopyBytesPerToken))
        }
        return declaredBytesPerToken(specs) == Int.max ? nil : specs
    }

    /// The backlog family under `.tight` (see `stateAllocationSpecs`). Rate:
    /// the most a row costs in a buffer of at least `historyCompactViews`
    /// rows under `bound`, scanned until `B(n) <= n + extra` rules out any
    /// larger buffer. Padding: `historyCompactViews + 3` buffers of
    /// `historySharedRowsBound` rows plus three buffers' extra, in rows of the
    /// rate. nil on overflow or an unknown bound.
    static func tightBacklogSpec(hiddenRow: Int, bound: BufferBound) -> CBv2AuxiliaryAllocationSpec?
    {
        let extra = bound.maximumExtraBytes
        guard hiddenRow > 0, extra >= 0 else { return nil }
        func ceilDiv(_ a: Int, _ b: Int) -> Int { a / b + (a % b == 0 ? 0 : 1) }
        var rate = hiddenRow
        var rows = historyCompactViews
        while true {
            let (bytes, overflow) = rows.multipliedReportingOverflow(by: hiddenRow)
            guard !overflow, let held = bound.upperBound(bytes) else { return nil }
            rate = max(rate, ceilDiv(held, rows))
            if hiddenRow + ceilDiv(extra, rows) <= rate { break }
            if rows > extra {
                // Every larger buffer costs at most one byte a row more.
                rate = max(rate, hiddenRow + 1)
                break
            }
            rows += 1
        }
        let (shared, sharedOverflow) = hiddenRow.multipliedReportingOverflow(
            by: historySharedRowsBound)
        guard !sharedOverflow, let buffer = bound.upperBound(shared) else { return nil }
        let (views, viewsOverflow) = buffer.multipliedReportingOverflow(by: historyCompactViews + 3)
        let (short, shortOverflow) = extra.multipliedReportingOverflow(by: 3)
        let (fixed, fixedOverflow) = views.addingReportingOverflow(short)
        guard !(viewsOverflow || shortOverflow || fixedOverflow) else { return nil }
        return .init(bytesPerToken: rate, tokenPadding: ceilDiv(fixed, rate))
    }

    /// Σ bytesPerToken × allocationCount: the linear rate beside the
    /// declared families. `Int.max` on overflow.
    static func declaredBytesPerToken(_ specs: [CBv2AuxiliaryAllocationSpec]) -> Int {
        var total = 0
        for spec in specs {
            let (bytes, overflow) = spec.bytesPerToken.multipliedReportingOverflow(
                by: spec.allocationCount)
            let (sum, sumOverflow) = total.addingReportingOverflow(bytes)
            if overflow || sumOverflow { return Int.max }
            total = sum
        }
        return total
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
        revertPrefold(state)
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
            coldPromptReplayEligible: skipUnprimedRestoredReplay && commonOffset == 0
                && (checkpointPolicy.tailCodec || snapshot.logicalInputBase == 0),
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
        revertPrefold(state)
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
        if checkpointPolicy.trim { trimColdBacklogIfNeeded(state, observationCount: count) }
    }

    /// Trims a cold (`cacheOffset == 0`) request's backlog past `primeTokenLimit`
    /// as prompt chunks commit, advancing `logicalInputBase` by the dropped count
    /// so `committedInputCount` stays exact while releasing old prefill chunk
    /// residual buffers immediately instead of pinning full-prompt history.
    private func trimColdBacklogIfNeeded(_ state: RequestState, observationCount: Int) {
        let limit = primeTokenLimit
        guard limit > 0, state.cacheOffset == 0 else { return }
        let backlogCount = state.backlogInputCount
        let drop = backlogCount - limit
        guard drop > 0 else { return }
        let (nextBase, overflow) = state.logicalInputBase.addingReportingOverflow(drop)
        precondition(!overflow, "Lightning MTP logical input frontier overflowed")
        var remaining = drop
        var hiddenParts: [MLXArray] = []
        var tokenParts: [MLXArray] = []
        var detached: [MLXArray] = []
        for (hiddenRows, tokenRows) in zip(state.backlogHidden, state.backlogTokens) {
            let count = tokenRows.dim(1)
            if remaining >= count {
                remaining -= count
                continue
            }
            if remaining > 0 {
                // Detach the partial leading slice so it cannot pin an entire
                // multi-thousand-token prefill chunk residual buffer.
                let slicedHidden = hiddenRows[0..., remaining..., 0...]
                let slicedTokens = tokenRows[0..., remaining...]
                let detachedHidden = MLX.where(MLXArray(true), slicedHidden, slicedHidden)
                let detachedTokens = MLX.where(MLXArray(true), slicedTokens, slicedTokens)
                hiddenParts.append(detachedHidden)
                tokenParts.append(detachedTokens)
                detached.append(contentsOf: [detachedHidden, detachedTokens])
                remaining = 0
            } else {
                hiddenParts.append(hiddenRows)
                tokenParts.append(tokenRows)
            }
        }
        state.backlogHidden = hiddenParts
        state.backlogTokens = tokenParts
        state.logicalInputBase = nextBase
        if observationCount > 1, let frontier = state.targetHiddenFrontier {
            // Detach the 1-row frontier slice so it does not keep the chunk
            // residual buffer alive after the leading rows were dropped.
            let detachedFrontier = MLX.where(MLXArray(true), frontier, frontier)
            state.targetHiddenFrontier = detachedFrontier
            detached.append(detachedFrontier)
        }
        if !detached.isEmpty {
            state.pendingTrimDetaches = detached
        }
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
        if isFirstStep {
            // The same proposal the depth policy saw (`copiedDraftCount`).
            prepareRoundCopyIfNeeded(state)
        } else if state.roundDraftSteps < state.roundCopy.count {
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
        if isFirstStep, state.prefold != nil {
            if let consumed = consumePrefold(tokens: tokens, hidden: hidden, state: state) {
                return consumed
            }
            revertPrefold(state)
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
                                    // Drain the graph including B1 sidecars at chunk boundaries.
                                    // Original trusted observations stay owned until settlement.
                                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                                    eval(
                                        [output.mixed, output.residual]
                                            + state.cacheRoots)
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
                [result.0, result.1] + state.cacheRoots
            })

        if isFirstStep {
            state.roundValidHistoryOffset = state.cacheOffset
        }
        return (draft, lastResidual)
    }

    /// A cohort draft step (`maximumSpeculativeBatch` > 1): on step 0, when
    /// every row holds a finalized prefold from the prior round's verify
    /// window, consumes all prefolds in place (zero new GPU work); otherwise
    /// falls back to per-row `draftStep` without reverting any row's prefold.
    /// On later steps, runs the head's decoder layer once for every row over a
    /// transient bank of the rows' own caches and scores proposals through the
    /// shared draft vocabulary prefix (or multi-row target head) instead of the
    /// full-vocab stock linear.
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

        // Step 0 fast path: consume every row's finalized prefold together so
        // concurrent cohorts skip serial backlog replay and step-0 head reads.
        if states.allSatisfy({ !$0.roundInFlight }) {
            guard
                zip(states, shortlists).allSatisfy({ state, shortlist in
                    shortlist == nil && consumablePrefold(for: state) != nil
                })
            else { return nil }
            var drafts: [MLXArray] = []
            var residuals: [MLXArray] = []
            drafts.reserveCapacity(rows)
            residuals.reserveCapacity(rows)
            for row in 0 ..< rows {
                let state = states[row]
                prepareRoundCopyIfNeeded(state)
                guard
                    let consumed = consumePrefold(
                        tokens: tokens[row], hidden: hiddens[row], state: state)
                else {
                    preconditionFailure(
                        "Lightning MTP cohort prefold consumption failed after precheck")
                }
                drafts.append(consumed.tokens)
                residuals.append(consumed.hidden)
            }
            Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
            return (drafts, residuals)
        }

        for state in states {
            guard state.roundInFlight,
                state.roundDraftSteps < Self.maximumChainedDraftTokens
            else { return nil }
        }
        // If every row is covered by its context-copy sequence, emit directly
        // without running the MTP layer or LM head.
        if states.allSatisfy({ $0.roundDraftSteps < $0.roundCopy.count }) {
            var drafts: [MLXArray] = []
            drafts.reserveCapacity(rows)
            for state in states {
                let draft = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
                state.roundRoots.append(draft)
                if Self.roundLog { state.roundLogTokens.append(draft) }
                state.roundDraftSteps += 1
                drafts.append(draft)
            }
            Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
            return (drafts, hiddens)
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
        let drafts = draftRowsTokens(
            mixed: output.mixed, shortlists: shortlists, states: states, chained: true)
        var residuals: [MLXArray] = []
        residuals.reserveCapacity(rows)
        for (row, state) in states.enumerated() {
            let residual = output.residual[row ..< row + 1]
            let mixed = output.mixed[row ..< row + 1]
            state.roundRoots.append(contentsOf: [residual, mixed, drafts[row]])
            if Self.roundLog { state.roundLogTokens.append(drafts[row]) }
            state.roundDraftSteps += 1
            residuals.append(residual)
        }
        Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
        return (drafts, residuals)
    }

    private func prepareRoundCopyIfNeeded(_ state: RequestState) {
        guard let copy = state.contextCopy else { return }
        if copy.isPaused {
            copy.notePausedProposal()
            state.roundCopy = []
        } else {
            state.roundCopy = copy.propose(
                limit: maximumDraftTokens ?? Self.defaultMaximumDraftTokens)
        }
    }

    private func consumablePrefold(for state: RequestState) -> Prefold? {
        guard let prefold = state.prefold, let kept = prefold.keptRows,
            !state.roundInFlight, state.backlogTokens.isEmpty, state.backlogHidden.isEmpty,
            state.targetHiddenFrontier == nil,
            state.cacheOffset == prefold.baseOffset + kept,
            (prefold.committedTokens?.dim(1) ?? 0) == kept - 1
        else { return nil }
        return prefold
    }

    private func batchedHeadLogits(_ mixed: MLXArray) -> MLXArray {
        if target.configuration.tieWordEmbeddings {
            return target.maskReserved(target.model.embedTokens.asLinear(mixed))
        }
        if let head = target.lmHead {
            if Qwen4ExpMultirowHead.applies(modelType: target.configuration.modelType) {
                return target.maskReserved(
                    Qwen4ExpMultirowHead.logits(head, mixed, multiToken: true))
            }
            return target.maskReserved(head(mixed))
        }
        return headLogits(mixed)
    }

    private func draftRowsTokens(
        mixed: MLXArray, shortlists: [MLXArray?], states: [RequestState], chained: Bool
    ) -> [MLXArray] {
        let rows = states.count
        var drafts = [MLXArray?](repeating: nil, count: rows)
        var headRows: [Int] = []
        headRows.reserveCapacity(rows)
        for row in 0 ..< rows {
            let state = states[row]
            if chained && state.roundDraftSteps < state.roundCopy.count {
                drafts[row] = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
            } else if let shortlist = shortlists[row] {
                drafts[row] = draftToken(
                    hidden: mixed[row ..< row + 1], shortlist: shortlist, chained: chained,
                    maximumHostToken: state.maximumHostToken)
            } else {
                headRows.append(row)
            }
        }
        if !headRows.isEmpty {
            let subMixed =
                headRows.count == rows
                ? mixed : concatenated(headRows.map { mixed[$0 ..< $0 + 1] }, axis: 0)
            let tiers = headRows.map {
                draftVocabularyRows(maximumHostToken: states[$0].maximumHostToken)
            }
            let logits: MLXArray
            if chained || draftsEveryStepFromPrefix,
                tiers.allSatisfy({ $0 != nil }),
                let sharedRows = tiers.compactMap({ $0 }).max(),
                let prefix = leadingRowLogits(hidden: subMixed, rows: sharedRows)
            {
                logits = prefix
            } else {
                logits = batchedHeadLogits(subMixed)
            }
            let ids = argMax(logits[0..., -1, 0...], axis: -1).asType(.int32)
            for (index, row) in headRows.enumerated() {
                drafts[row] = ids[index ..< index + 1]
            }
        }
        return drafts.map { draft in
            guard let draft else {
                preconditionFailure("Lightning MTP cohort draft missing token for row")
            }
            return draft
        }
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
    /// first round). `0` replays the whole history. Read once.
    static let primeTokensOverride: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PRIME_TOKENS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return nil }
        return value
    }()
    static func resolvedPrimeTokens(
        modelType: String, override: Int?, shortPrime: Bool = false
    ) -> Int {
        override ?? (isMoETarget(modelType: modelType) ? (shortPrime ? 512 : 4096) : 0)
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
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let bits: Int
        let groupSize: Int
        let mode: QuantizationMode
        if let low = draftHeadRows(head), let draftBits = Self.draftHeadBits, rows <= low.rows {
            weight = low.weight[0 ..< rows]
            scales = low.scales[0 ..< rows]
            biases = low.biases.map { $0[0 ..< rows] }
            bits = draftBits
            groupSize = Self.draftHeadGroupSize
            mode = .affine
        } else {
            weight = head.weight[0 ..< rows]
            scales = head.scales[0 ..< rows]
            biases = head.biases.map { $0[0 ..< rows] }
            bits = head.bits
            groupSize = head.groupSize
            mode = head.mode
        }
        let vectorCount = hidden.dim(-1) > 0 ? hidden.size / hidden.dim(-1) : 0
        if vectorCount >= 2, mode == .affine, let biases,
            let fast = Qwen4ExpAffineQMV.tryMatmul(
                x: hidden, weight: weight, scales: scales, biases: biases,
                bits: bits, groupSize: groupSize,
                multiToken: true,
                multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup,
                tile: false)
        {
            return fast
        }
        return quantizedMM(
            hidden, weight, scales: scales, biases: biases,
            transpose: true, groupSize: groupSize, bits: bits, mode: mode)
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

        eval([draft, lastResidual] + state.cacheRoots)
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
        return state.cacheRoots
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
        if let prefold = state.prefold, prefold.keptRows == nil,
            committedDraftCount + 1 <= prefold.width,
            state.cacheOffset == prefold.baseOffset + prefold.width
        {
            // The fold already holds the committed drafts' rows and the next
            // carry's: keep exactly those.
            let kept = committedDraftCount + 1
            trim(state: state, to: prefold.baseOffset + kept)
            prefold.keptRows = kept
            if committedDraftCount > 0 {
                prefold.committedTokens = committedDraftTokens
                prefold.committedHidden = committedTargetHidden
            }
        } else {
            state.prefold = nil
            trim(state: state, to: state.roundValidHistoryOffset)
            if committedDraftCount > 0 {
                state.backlogTokens.append(committedDraftTokens)
                state.backlogHidden.append(committedTargetHidden)
            }
        }
        if !state.roundCopy.isEmpty {
            state.contextCopy?.observe(accepted: committedDraftCount)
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

        state.prefold = nil
        trim(state: state, to: state.roundBaseOffset)
        state.backlogHidden =
            state.roundTrustedHidden + state.backlogHidden
        state.backlogTokens =
            state.roundTrustedTokens + state.backlogTokens
        state.clearRound()
    }

    /// `DARKBLOOM_QWEN4_MTP_PREFOLD`: fold each one-request verify window
    /// into the head behind its verification (`prefoldVerifyWindow`), so the
    /// next round's first proposal is on the GPU before the engine has read
    /// the acceptance back; the next round starts drafting from it instead of
    /// folding its committed rows then. Unset: on for `qwen4_moe` targets,
    /// off for Flash-Next; `1` on, `0` the ordinary fold at the next round's
    /// first draft step, for any target. Read once.
    static let prefoldOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD"])

    static func resolvedPrefold(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public func prefoldVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]? {
        guard
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
            !Self.forceDoubleForward,
            Self.shortlistSize == nil,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            state.prefold == nil, state.roundSkippedColdInputCount == 0,
            targetHidden.ndim == 3, targetHidden.dim(0) == 1,
            targetHidden.dim(-1) == target.configuration.hcCount * target.configuration.hiddenSize,
            targetTokens.ndim == 2, targetTokens.dim(0) == 1,
            targetTokens.dim(1) == targetHidden.dim(1),
            draftTokens.ndim == 2, draftTokens.dim(0) == 1,
            draftTokens.dim(1) == targetTokens.dim(1) - 1,
            draftTokens.dim(1) == state.roundDraftSteps,
            targetHidden.dim(1) <= Self.maximumChainedDraftTokens + 1,
            state.cacheOffset >= state.roundValidHistoryOffset
        else { return nil }
        let width = targetHidden.dim(1)
        let base = state.roundValidHistoryOffset
        // This round's chained proposals' rows go; the window's target rows
        // take their place (the verification read them already).
        trim(state: state, to: base)
        // An invalidated target column (non-finite logits) fails the step;
        // keep its embedding lookup in range regardless.
        let tokens = maximum(targetTokens.asType(.int32), MLXArray(Int32(0)))
        let output = moduleForward(hidden: targetHidden, tokens: tokens, cache: state.caches)
        let accepted: MLXArray
        if width == 1 {
            accepted = MLXArray([Int32(0)])
        } else {
            let matches = (draftTokens.asType(.int32) .== tokens[0..., 0 ..< (width - 1)])
                .asType(.int32)
            accepted = cumprod(matches, axis: 1).sum(axis: 1).asType(.int32)
        }
        let residual = take(output.residual, accepted, axis: 1)
        let mixed = take(output.mixed, accepted, axis: 1)
        // This proposal starts the next round, just like a cohort prefold.
        let draft = draftToken(
            hidden: mixed, shortlist: nil, chained: false,
            maximumHostToken: state.maximumHostToken)
        state.prefold = Prefold(baseOffset: base, width: width, draft: draft, residual: residual)
        return [draft, residual] + state.cacheRoots
    }

    /// Cohort prefold (`B > 1`): folds all `B` rows' verify windows through the
    /// MTP head in one batched call behind verification readback and computes
    /// every row's next-round step-0 proposal in one batched prefix-head call.
    public func prefoldVerifyWindows(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState]
    ) -> [MLXArray]? {
        let rows = requestStates.count
        guard
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
            Self.cohortDrafts, !Self.forceDoubleForward, Self.shortlistSize == nil,
            rows > 1, rows <= Qwen4ExpMultirow.maximumRows, target.model.exactMultirow,
            mtp.layers.count == 1,
            targetHidden.ndim == 3, targetHidden.dim(0) == rows,
            targetHidden.dim(-1) == target.configuration.hcCount * target.configuration.hiddenSize,
            targetTokens.ndim == 2, targetTokens.dim(0) == rows,
            targetTokens.dim(1) == targetHidden.dim(1),
            draftTokens.ndim == 2, draftTokens.dim(0) == rows,
            draftTokens.dim(1) == targetTokens.dim(1) - 1,
            targetHidden.dim(1) <= Self.maximumChainedDraftTokens + 1
        else { return nil }
        let width = targetHidden.dim(1)
        var states: [RequestState] = []
        var layers: [CBv2LayerCache] = []
        states.reserveCapacity(rows)
        layers.reserveCapacity(rows)
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.roundInFlight, state.prefold == nil,
                state.roundSkippedColdInputCount == 0,
                draftTokens.dim(1) == state.roundDraftSteps,
                state.cacheOffset >= state.roundValidHistoryOffset,
                state.caches.count == 1,
                let layer = state.caches[0] as? CBv2LayerCache, layer.rows.count == 1
            else { return nil }
            states.append(state)
            layers.append(layer)
        }
        guard Set(states.map { ObjectIdentifier($0) }).count == rows else { return nil }
        var bases: [Int] = []
        bases.reserveCapacity(rows)
        for state in states {
            let base = state.roundValidHistoryOffset
            bases.append(base)
            trim(state: state, to: base)
        }
        for layer in layers { CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0]) }
        let bank = CBv2LayerCache(
            layerIndex: layers[0].layerIndex, kind: layers[0].kind,
            rows: layers.map { $0.rows[0] })
        let tokens = maximum(targetTokens.asType(.int32), MLXArray(Int32(0)))
        let output = mtp(
            hidden: targetHidden, nextTokenIds: tokens,
            embedTokens: target.model.embedTokens, cache: [bank])
        bank.setRows([])
        for layer in layers {
            _ = CBv2Qwen4IndexerBind.restore(layer, from: layer.rows[0])
            layer.setRows(layer.rows)
        }
        let accepted = Self.acceptedDrafts(draftTokens: draftTokens, targetTokens: tokens)
        let gatherIndex = accepted.reshaped([rows, 1, 1])
        let pickedResidual = takeAlong(output.residual, gatherIndex, axis: 1)
        let pickedMixed = takeAlong(output.mixed, gatherIndex, axis: 1)
        let drafts = draftRowsTokens(
            mixed: pickedMixed, shortlists: Array(repeating: nil, count: rows),
            states: states, chained: false)
        var targets: [MLXArray] = drafts + [pickedResidual]
        for (row, state) in states.enumerated() {
            state.prefold = Prefold(
                baseOffset: bases[row], width: width,
                draft: drafts[row], residual: pickedResidual[row ..< row + 1])
            targets.append(contentsOf: state.cacheRoots)
        }
        return targets
    }

    /// Each row's accepted drafts `[B]` (int32, on the device): the leading
    /// drafts (`[B, W - 1]`) equal to the window's target tokens (`[B, W]`).
    /// The cohort prefold and its load-time warm-up share it.
    static func acceptedDrafts(draftTokens: MLXArray, targetTokens: MLXArray) -> MLXArray {
        let rows = targetTokens.dim(0)
        let width = targetTokens.dim(1)
        guard width > 1 else { return MLXArray.zeros([rows], dtype: .int32) }
        let matches = (draftTokens.asType(.int32) .== targetTokens[0..., 0 ..< (width - 1)])
            .asType(.int32)
        return cumprod(matches, axis: 1).sum(axis: 1).asType(.int32)
    }

    /// The first draft step of a round that follows a finalized prefold: the
    /// committed rows and this carry's are in the head already, so the
    /// round's state is set as `prepareRound` plus the fold would have left
    /// it (a discard restores the same trusted pairs) and the folded
    /// proposal is returned. nil when the state does not match (the caller
    /// reverts the prefold and folds as usual).
    private func consumePrefold(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray)? {
        guard let prefold = consumablePrefold(for: state) else { return nil }
        state.prefold = nil
        state.roundBaseOffset = prefold.baseOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.roundSkippedColdInputCount = 0
        state.roundInFlight = true
        state.roundTrustedHidden = [prefold.committedHidden].compactMap { $0 } + [hidden]
        state.roundTrustedTokens = [prefold.committedTokens].compactMap { $0 } + [tokens]
        state.targetHiddenFrontier = nil
        let draft =
            state.roundCopy.isEmpty ? prefold.draft : MLXArray([Int32(state.roundCopy[0])])
        state.roundRoots.append(contentsOf: [prefold.residual, draft])
        if Self.roundLog {
            state.roundLogTokens.append(tokens.reshaped([-1]))
            state.roundLogTokens.append(draft)
        }
        state.roundDraftSteps = 1
        Qwen4ExpPrefoldInvocation.record(consumed: true)
        return (draft, prefold.residual)
    }

    /// Undo a finalized prefold: the head drops the folded rows and the
    /// committed pairs return to the backlog, exactly the state an ordinary
    /// finalize leaves. A prefold still in its round is left to the round.
    func revertPrefold(_ state: RequestState) {
        guard let prefold = state.prefold, prefold.keptRows != nil, !state.roundInFlight else {
            return
        }
        state.prefold = nil
        trim(state: state, to: prefold.baseOffset)
        if let tokens = prefold.committedTokens, let hidden = prefold.committedHidden {
            state.backlogTokens.append(tokens)
            state.backlogHidden.append(hidden)
        }
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        Qwen4ExpPrefoldInvocation.record(consumed: false)
    }

    private func trim(state: RequestState, to offset: Int) {
        let preRollbackOffset = state.cacheOffset
        let rollback = preRollbackOffset - offset
        precondition(rollback >= 0, "Lightning MTP cache checkpoint moved forward")
        guard rollback > 0 else { return }
        let ratio = max(1, target.configuration.indexerCompressRatio)
        for cache in state.caches {
            guard let layer = cache as? CBv2LayerCache else {
                preconditionFailure("Lightning MTP trim requires CBv2LayerCache")
            }
            let keys = layer.qwen4IndexKeys
            let positions = layer.qwen4IndexPositionIds
            let previousTokenCount = layer.qwen4IndexTokenCount
            let pooled = layer.qwen4PooledIndexKeys
            let pooledBlocks = layer.qwen4PooledIndexBlocks
            for row in layer.rows {
                row.rollback(rollback)
            }
            layer.setRows(layer.rows)
            if !layer.qwen4IndexCapacityV2 {
                if offset > 0 {
                    layer.qwen4IndexKeys = Qwen4ExpIndexCapacity.logicalTokens(keys, length: offset)
                    layer.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.logicalPositions(
                        positions, length: offset)
                }
                continue
            }
            if offset > 0 {
                // Keep capacity buffers intact on rollback only when the
                // pre-rollback initialized frontier already covers `offset`
                // (never promoting uninitialized tail slots); clear pooled
                // keys whenever raw sidecars cannot be retained.
                let effectiveCount: Int? =
                    previousTokenCount
                    ?? (keys?.dim(1) == preRollbackOffset
                        && positions?.dim(-1) == preRollbackOffset
                        ? preRollbackOffset : nil)
                let hasCapacity = CBv2Qwen4IndexerFrontier.covers(
                    offset, count: effectiveCount, keys: keys, positions: positions)
                if hasCapacity {
                    layer.qwen4IndexKeys = keys
                    layer.qwen4IndexPositionIds = positions
                    layer.qwen4IndexTokenCount = offset
                    let committedBlocks = min(pooledBlocks, offset / ratio)
                    if committedBlocks > 0, let pooled, pooled.ndim == 3,
                        pooled.dim(1) >= committedBlocks
                    {
                        layer.qwen4PooledIndexKeys = pooled
                        layer.qwen4PooledIndexBlocks = committedBlocks
                    } else {
                        layer.qwen4PooledIndexKeys = nil
                        layer.qwen4PooledIndexBlocks = 0
                    }
                } else {
                    layer.qwen4IndexKeys = nil
                    layer.qwen4IndexPositionIds = nil
                    layer.qwen4IndexTokenCount = nil
                    layer.qwen4PooledIndexKeys = nil
                    layer.qwen4PooledIndexBlocks = 0
                }
            } else {
                layer.qwen4IndexKeys = nil
                layer.qwen4IndexPositionIds = nil
                layer.qwen4IndexTokenCount = nil
                layer.qwen4PooledIndexKeys = nil
                layer.qwen4PooledIndexBlocks = 0
            }
            if layer.rows.count == 1 {
                CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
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

/// Queued history views compacted (`historyMaintenanceTargets`). Witness only.
public enum Qwen4ExpHistoryCompaction {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var compactions = 0
    nonisolated(unsafe) private static var viewCount = 0
    static func record(views: Int) {
        lock.withLock {
            compactions += 1
            viewCount += views
        }
    }
    public static func snapshot() -> (compactions: Int, views: Int) {
        lock.withLock { (compactions, viewCount) }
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

/// Prefolded verify windows the next round consumed or reverted.
public enum Qwen4ExpPrefoldInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var consumed = 0
    nonisolated(unsafe) private static var reverted = 0

    static func record(consumed wasConsumed: Bool) {
        lock.withLock {
            if wasConsumed { consumed += 1 } else { reverted += 1 }
        }
    }

    public static func snapshot() -> (consumed: Int, reverted: Int) {
        lock.withLock { (consumed, reverted) }
    }
}
