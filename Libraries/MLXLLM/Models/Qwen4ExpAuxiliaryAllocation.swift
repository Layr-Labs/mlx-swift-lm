import MLX
import MLXLMCommon
import MLXNN

/// What a Qwen4 QSA layer's indexer side-state is priced at, per token.
///
/// Each QSA layer of a row keeps raw index keys (`indexerHeadDim` values a
/// token, at the indexer projection's output dtype), their positions (int32:
/// one plane for text, three once a multimodal window promotes the history,
/// `Qwen4ExpIndexCapacity.alignPositionRanks`) and the pooled bank (one
/// `indexerHeadDim` row a block of `indexerCompressRatio` tokens, at the dtype
/// of the k-LayerNorm's output). They are priced at the dtypes this build
/// stores: positions always at three int32 planes (12 B, whatever the
/// request); keys at the wider of the activations' dtype (the embeddings'
/// output) and the indexer projection's weights (MLX promotes the two), and
/// the pooled bank also at the k-LayerNorm weights' dtype. A quantized module
/// counts its scales; non-float scales (packed formats) count as float32, so
/// a build can only be priced above what it stores. A float32 build prices
/// itself at float32.
///
/// The envelope: current/successor plus two rolling retained states (four
/// buffers). Each is a capacity buffer grown by
/// `Qwen4ExpIndexCapacity.growthCapacity`, which is bounded by
/// `roundUp(needed, 8192) + 8192`, i.e. `roundUp(tokens + 16,384, 8,192)`
/// rows: raw keys and positions in token steps, the pooled bank in
/// `8192 / ratio`-block steps, the dense multirow cohort bank (rows below the
/// QSA budget) the same; a rollback trim or a snapshot keeps a view of such a
/// buffer, and a restore starts from the exact length. So four allocations a
/// buffer, at 8,192-token granularity and 16,384 tokens of padding
/// (`tightApplies`). Before, each state was priced at 2 × (length + one
/// step): eight allocations with 8,192 tokens of padding, from when growth
/// doubled. The checkpoint exporter separately reserves copies it
/// materializes.
///
/// `qwen4_moe` (A3B) prices its stored dtypes by default; the other Qwen4
/// families (Flash-Next) keep the float32 / int64 envelope unless the switch
/// is on. Kill: DARKBLOOM_QWEN4_QSA_DECLARE_NATIVE=0 prices float32 keys and
/// three int64 position planes for every family, as before.
enum Qwen4ExpQSAStateDeclaration {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_DECLARE_NATIVE"
    static let positionBytesPerToken = 3 * MemoryLayout<Int32>.size
    static let allocationCount = 8
    static let tokenGranularity = 8192
    static let tokenPadding = 8192
    /// The envelope at the real growth bound (see the type's comment): four
    /// states, each at most `roundUp(tokens + tightTokenPadding, 8192)` rows.
    /// `qwen4_moe` by default (`tightApplies`); an on word extends it to
    /// Flash-Next. Kill: DARKBLOOM_QWEN4_QSA_DECLARE_TIGHT=0 (eight
    /// allocations, 8,192 tokens of padding).
    static let tightEnvFlag = "DARKBLOOM_QWEN4_QSA_DECLARE_TIGHT"
    static let tightAllocationCount = 4
    static let tightTokenPadding = 2 * Qwen4ExpPooledIndex.tokenStep

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func tightApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[tightEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func enabled(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// Bytes of one value computed from `arrays`: the widest float dtype
    /// among them, at least bfloat16's 2; a non-float array (packed weights
    /// or scales) counts as float32.
    static func elementBytes(_ arrays: [MLXArray]) -> Int {
        arrays.reduce(DType.bfloat16.size) {
            max($0, $1.dtype.isFloatingPoint ? $1.dtype.size : DType.float32.size)
        }
    }

    /// The arrays a module's output dtype follows: a quantized module's
    /// scales, otherwise its weight (and bias).
    static func dtypeSources(_ module: Module) -> [MLXArray] {
        if let quantized = module as? QuantizedLinear { return [quantized.scales] }
        if let quantized = module as? QuantizedEmbedding { return [quantized.scales] }
        if let linear = module as? Linear {
            return [linear.weight] + (linear.bias.map { [$0] } ?? [])
        }
        if let embedding = module as? Embedding { return [embedding.weight] }
        return []
    }

    /// Per-token bytes of one QSA layer's raw keys, positions and pooled
    /// bank, in that order; nil where the configuration has no QSA layer.
    static func bytesPerToken(
        headDim: Int, compressRatio: Int, rawElementBytes: Int, pooledElementBytes: Int
    ) -> [Int]? {
        guard headDim > 0, compressRatio > 0 else { return nil }
        let (raw, rawOverflow) = headDim.multipliedReportingOverflow(by: rawElementBytes)
        let (pooledRow, pooledOverflow) = headDim.multipliedReportingOverflow(
            by: pooledElementBytes)
        guard !rawOverflow, !pooledOverflow else { return nil }
        let pooled = pooledRow / compressRatio + (pooledRow % compressRatio == 0 ? 0 : 1)
        return [raw, positionBytesPerToken, pooled]
    }
}

extension Qwen4ExpTextModel {
    /// Bytes of one stored raw index key value and one pooled value, over
    /// every QSA layer (`Qwen4ExpQSAStateDeclaration`).
    var qsaIndexElementBytes: (raw: Int, pooled: Int) {
        let embeddings = Qwen4ExpQSAStateDeclaration.dtypeSources(model.embedTokens)
        var raw = Qwen4ExpQSAStateDeclaration.elementBytes(embeddings)
        var pooled = raw
        for layer in model.layers {
            guard let indexer = layer.selfAttn?.indexer else { continue }
            let projection = Qwen4ExpQSAStateDeclaration.dtypeSources(indexer.indexQKProj)
            let keys = Qwen4ExpQSAStateDeclaration.elementBytes(embeddings + projection)
            raw = max(raw, keys)
            pooled = max(
                pooled,
                Qwen4ExpQSAStateDeclaration.elementBytes(
                    embeddings + projection + [indexer.kLayerNorm.weight]))
        }
        return (raw, pooled)
    }

    /// Bytes of one K/V value a QSA layer writes: the wider of the
    /// activations' dtype and the K and V projections' (as for index keys).
    var qsaKVElementBytes: Int {
        let embeddings = Qwen4ExpQSAStateDeclaration.dtypeSources(model.embedTokens)
        var bytes = Qwen4ExpQSAStateDeclaration.elementBytes(embeddings)
        for layer in model.layers {
            guard let attention = layer.selfAttn else { continue }
            bytes = max(
                bytes,
                Qwen4ExpQSAStateDeclaration.elementBytes(
                    embeddings + Qwen4ExpQSAStateDeclaration.dtypeSources(attention.kProj)
                        + Qwen4ExpQSAStateDeclaration.dtypeSources(attention.vProj)))
        }
        return bytes
    }

    /// The prompt-chunk gather a mirror-less chunk takes
    /// (`Qwen4ExpPrefillMirror.boundedGatherEnvFlag`): one QSA layer's K and V
    /// for the row's range, `2 x kvHeads x headDim` values a token (2,048 B for
    /// A3B in bfloat16), three times that when the gather is not bounded.
    /// Declared once a request, one allocation at token granularity; nil
    /// where the model's family does not declare it (Flash-Next by default).
    /// Short ranges that go on ahead (`Qwen4ExpPrefillMirror.aheadBytes`) add
    /// theirs as padding: up to that length further ranges, above it none.
    var prefillGatherAllocationSpec: CBv2AuxiliaryAllocationSpec? {
        let c = configuration
        let gather = Qwen4ExpPrefillMirror.gatherDeclared(modelType: c.modelType)
        guard gather.declared, c.qsaLayerCount > 0, c.kvHeads > 0, c.headDim > 0 else {
            return nil
        }
        let values = 2 * c.kvHeads * c.headDim * (gather.bounded ? 1 : 3)
        let (perToken, overflow) = values.multipliedReportingOverflow(by: qsaKVElementBytes)
        guard !overflow else { return nil }
        return CBv2AuxiliaryAllocationSpec(
            bytesPerToken: perToken, allocationCount: 1, tokenGranularity: 1,
            tokenPadding: gather.bounded ? Qwen4ExpPrefillMirror.aheadBytes / perToken : 0)
    }
}

extension Qwen4ExpTextModel: CBv2TargetAuxiliaryAllocationProviding {
    public var cbv2TargetAuxiliaryAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        let c = configuration
        guard c.indexerHeadDim > 0, c.indexerCompressRatio > 0, c.qsaLayerCount > 0 else {
            return nil
        }
        let perToken: [Int]?
        if Qwen4ExpQSAStateDeclaration.enabled(modelType: c.modelType) {
            let element = qsaIndexElementBytes
            perToken = Qwen4ExpQSAStateDeclaration.bytesPerToken(
                headDim: c.indexerHeadDim, compressRatio: c.indexerCompressRatio,
                rawElementBytes: element.raw, pooledElementBytes: element.pooled)
        } else {
            // Before: float32 prices either native key dtype; positions cover
            // all three int64 axes.
            perToken = Qwen4ExpQSAStateDeclaration.bytesPerToken(
                headDim: c.indexerHeadDim, compressRatio: c.indexerCompressRatio,
                rawElementBytes: 4, pooledElementBytes: 4
            ).map { [$0[0], 3 * 8, $0[2]] }
        }
        guard let perToken else { return nil }
        let tight = Qwen4ExpQSAStateDeclaration.tightApplies(modelType: c.modelType)
        let indexState = (0 ..< c.qsaLayerCount).flatMap { _ in
            perToken.map {
                CBv2AuxiliaryAllocationSpec(
                    bytesPerToken: $0,
                    allocationCount: tight
                        ? Qwen4ExpQSAStateDeclaration.tightAllocationCount
                        : Qwen4ExpQSAStateDeclaration.allocationCount,
                    tokenGranularity: Qwen4ExpQSAStateDeclaration.tokenGranularity,
                    tokenPadding: tight
                        ? Qwen4ExpQSAStateDeclaration.tightTokenPadding
                        : Qwen4ExpQSAStateDeclaration.tokenPadding)
            }
        }
        return indexState + (prefillGatherAllocationSpec.map { [$0] } ?? [])
    }
}

extension Qwen4ExpModel: CBv2TargetAuxiliaryAllocationProviding {
    public var cbv2TargetAuxiliaryAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        languageModel.cbv2TargetAuxiliaryAllocationSpecs
    }
}
