import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// One tensor-parallel rank. The caller supplies an ordered sum across all ranks.
/// Keep the original head dimension and split whole GQA groups and MLP channels.
public final class LlamaModelTP: Module {
    public enum Failure: Error { case unsupported, invalidShard, invalidReduction }
    public let rank: Int
    public let world: Int
    public let model: LlamaModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: LlamaConfiguration, rank: Int, world: Int) throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_LLAMA_TP"] != "0",
            world > 0, (0 ..< world).contains(rank), config.kvHeads > 0,
            config.attentionHeads > 0, config.attentionHeads % config.kvHeads == 0,
            config.kvHeads % world == 0, config.intermediateSize % world == 0,
            !config.attentionBias, !config.mlpBias
        else { throw Failure.unsupported }
        self.rank = rank
        self.world = world
        var local = config
        local.headDimensions = config.resolvedHeadDimensions
        local.attentionHeads /= world
        local.kvHeads /= world
        local.intermediateSize /= world
        model = LlamaModelInner(local)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }

    /// Slice packed weights, scales and affine offsets on the same projection axis.
    public func shard(key: String, value: MLXArray) throws -> MLXArray {
        let path = key.split(separator: ".")
        guard path.count >= 2, ["weight", "scales", "biases"].contains(String(path.last!))
        else { return value }
        let axis: Int
        switch path[path.count - 2] {
        case "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj": axis = 0
        case "o_proj", "down_proj": axis = 1
        default: return value
        }
        guard value.ndim == 2, value.dim(axis) % world == 0 else { throw Failure.invalidShard }
        let width = value.dim(axis) / world
        let slice = (rank * width) ..< ((rank + 1) * width)
        return axis == 0 ? value[slice] : value[0..., slice]
    }

    public func callAsFunction(
        _ tokens: MLXArray, cache: [KVCache]? = nil, allSum: (MLXArray) throws -> MLXArray
    ) throws -> MLXArray {
        guard cache == nil || cache?.count == model.layers.count else { throw Failure.invalidShard }
        func reduce(_ value: MLXArray) throws -> MLXArray {
            let result = try allSum(value)
            guard result.shape == value.shape, result.dtype == value.dtype else {
                throw Failure.invalidReduction
            }
            return result
        }
        var h = model.embedTokens(tokens)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in model.layers.enumerated() {
            let attention = layer.attention(layer.inputLayerNorm(h), mask: mask, cache: cache?[i])
            h = h + (try reduce(attention))
            h = h + (try reduce(layer.mlp(layer.postAttentionLayerNorm(h))))
        }
        let output = model.norm(h)
        if let lmHead { return lmHead(output) }
        return model.embedTokens.asLinear(output)
    }
}
