// LongContextAttentionPlan+CBv2.swift
//
// Bridges the model-independent long-context core to CBv2 layer kinds.

import Foundation
import MLX

extension CBv2LongContextLayerDescriptor {
    init(_ kind: CBv2LayerKind) {
        let attention: Self.Attention
        switch kind.attention {
        case .full:
            attention = .full
        case .slidingWindow(let window):
            attention = .slidingWindow(window)
        }
        self.init(
            attention: attention,
            sharesKVWithLayer: kind.sharesKVWithLayer != nil,
            isBidirectional: kind.isBidirectional,
            hasExtraStorage: kind.extraStorageBytesPerToken > 0,
            hasQwen4Indexer: kind.qwen4IndexerCompressRatio != nil)
    }
}

extension CBv2LongContextAttentionPlan {
    /// Owning full-attention layer indices that receive streaming rows, or
    /// nil when this plan is unqualified or the layout must stay on the
    /// parent path unchanged.
    public func streamingLayerIndices(layerKinds: [CBv2LayerKind]) -> [Int]? {
        guard isQualified else { return nil }
        return CBv2LongContextEligibility.streamingLayerIndices(
            layerKinds: layerKinds.map { CBv2LongContextLayerDescriptor($0) })
    }
}
