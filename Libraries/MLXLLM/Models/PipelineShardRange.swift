// Copyright © 2026 Eigen Labs.
//
// PipelineShardRange -- the contiguous half-open layer interval [start, end) a
// single rank owns in a pipeline-parallel cluster, plus head/tail predicates.
// Architecture-agnostic: shared by every per-rank shard (GPT-OSS, Gemma 4, …).

import Foundation

public enum PipelineShardError: Error { case unsupported, invalidRange, wrongStage }

public struct PipelineShardRange: Sendable, Equatable {
    public let start: Int
    public let end: Int
    public let totalLayers: Int
    public init(start: Int, end: Int, totalLayers: Int) throws {
        guard start >= 0, start < end, end <= totalLayers else { throw PipelineShardError.invalidRange }
        self.start = start
        self.end = end
        self.totalLayers = totalLayers
    }
    public var isHead: Bool { start == 0 }
    public var isTail: Bool { end == totalLayers }
    /// Map a canonical checkpoint key to this shard's local layer namespace.
    public func localKey(_ key: String, tied: Bool) -> String? {
        let name = key.hasPrefix("model.") ? String(key.dropFirst(6)) : key
        let parts = name.split(separator: ".", maxSplits: 2)
        if parts.first == "layers", parts.count == 3, let index = Int(parts[1]),
            (start ..< end).contains(index) {
            return "layers.\(index - start).\(parts[2])"
        }
        if parts.first == "embed_tokens", isHead || (isTail && tied) { return name }
        if isTail, parts.first == "norm" || (!tied && parts.first == "lm_head") { return name }
        return nil
    }

    public var count: Int { end - start }
}
