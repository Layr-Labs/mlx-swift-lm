// LongContextAttentionCore.swift
//
// Model-independent core for the opt-in long-context attention architecture:
// a unified ring storage that preserves a fixed sink prefix and keeps the
// recent window in modular slots. Sliding-window attention is the sinkTokens
// == 0 special case; streaming attention keeps sinkTokens > 0.
//
// This file imports Foundation only so the addressing/mask/policy core can be
// compiled and exercised on CPU without MLX (scripts/long_context_attention_harness.swift).

import Foundation

/// Ring geometry for one streaming/sliding row.
public struct CBv2StreamingRingGeometry: Sendable, Equatable {
    /// Absolute positions [0, sinkTokens) are never overwritten.
    public let sinkTokens: Int
    /// Recent non-sink positions kept in the modular ring.
    public let recentWindow: Int

    public init(sinkTokens: Int = 4, recentWindow: Int = 1024) {
        precondition(sinkTokens >= 0, "CBv2StreamingRingGeometry: sinkTokens must be >= 0")
        precondition(recentWindow > 0, "CBv2StreamingRingGeometry: recentWindow must be > 0")
        self.sinkTokens = sinkTokens
        self.recentWindow = recentWindow
    }

    /// Physical slots: [0, sinkTokens) sinks, [sinkTokens, capacity) ring.
    public var capacity: Int { sinkTokens + recentWindow }

    public var cacheIdentity: String {
        "cbv2-streaming-sink\(sinkTokens)-window\(recentWindow)"
    }

    /// Physical slot holding position. Sinks map to themselves; later
    /// positions wrap through the modular ring.
    public func slot(forPosition position: Int) -> Int {
        precondition(position >= 0, "CBv2StreamingRingGeometry: negative position")
        if position < sinkTokens { return position }
        return sinkTokens + (position - sinkTokens) % recentWindow
    }

    /// Oldest recent (non-sink) position still physically valid after a write
    /// through absoluteOffset. Monotonically non-decreasing in the caller.
    public func recentLowerBound(oldestValidRecent: Int, absoluteOffset: Int) -> Int {
        precondition(oldestValidRecent >= sinkTokens, "oldestValidRecent below sink prefix")
        guard absoluteOffset > sinkTokens else { return sinkTokens }
        return max(oldestValidRecent, absoluteOffset - recentWindow)
    }

    /// Retained absolute positions in temporal order: sinks then recent ring.
    public func retainedPositions(absoluteOffset: Int, oldestValidRecent: Int) -> [Int] {
        precondition(absoluteOffset >= 0, "negative absoluteOffset")
        let sinkCount = min(sinkTokens, absoluteOffset)
        var positions = Array(0 ..< sinkCount)
        let lower = recentLowerBound(
            oldestValidRecent: oldestValidRecent, absoluteOffset: absoluteOffset)
        if lower < absoluteOffset {
            positions.append(contentsOf: lower ..< absoluteOffset)
        }
        return positions
    }

    public func retainedCount(absoluteOffset: Int, oldestValidRecent: Int) -> Int {
        precondition(absoluteOffset >= 0, "negative absoluteOffset")
        let sinkCount = min(sinkTokens, absoluteOffset)
        let lower = recentLowerBound(
            oldestValidRecent: oldestValidRecent, absoluteOffset: absoluteOffset)
        return sinkCount + max(0, absoluteOffset - lower)
    }

    /// One multi/single-token update plan. keyPositions is the temporal
    /// position vector of the views update returns to attention. Write
    /// fields address the trailing token slices in the new K/V tensors.
    public struct UpdatePlan: Sendable, Equatable {
        public let chunkStart: Int
        public let chunkEnd: Int
        public let sinkHistoryCount: Int
        public let recentHistoryStart: Int
        public let recentHistoryCount: Int
        public let keyPositions: [Int]
        public let sinkWriteCount: Int
        public let recentWriteCount: Int
        public let recentWriteFirstPosition: Int
        public let tokenSkipForRecentWrite: Int
        public let oldestValidRecentAfter: Int
    }

    public func updatePlan(
        chunkStart: Int, count n: Int, oldestValidRecent: Int
    ) -> UpdatePlan {
        precondition(chunkStart >= 0, "negative chunkStart")
        precondition(n > 0, "empty update")
        precondition(oldestValidRecent >= sinkTokens, "oldestValidRecent below sink prefix")
        let chunkEnd = chunkStart + n
        let sinkHistoryCount = min(sinkTokens, chunkStart)
        let recentHistoryStart: Int
        if chunkStart > sinkTokens {
            let lower = max(sinkTokens, oldestValidRecent, chunkStart - (recentWindow - 1))
            recentHistoryStart = min(lower, chunkStart)
        } else {
            recentHistoryStart = chunkStart
        }
        let recentHistoryCount = max(0, chunkStart - recentHistoryStart)
        let keyPositions =
            Array(0 ..< sinkHistoryCount)
            + Array(recentHistoryStart ..< chunkStart)
            + Array(chunkStart ..< chunkEnd)
        let sinkWriteCount = max(0, min(chunkEnd, sinkTokens) - chunkStart)
        let recentCount = max(0, chunkEnd - max(chunkStart, sinkTokens))
        let recentWriteCount = min(recentCount, recentWindow)
        let recentWriteFirstPosition = chunkEnd - recentWriteCount
        let tokenSkipForRecentWrite = n - recentWriteCount
        let oldestAfter = recentLowerBound(
            oldestValidRecent: oldestValidRecent, absoluteOffset: chunkEnd)
        return UpdatePlan(
            chunkStart: chunkStart, chunkEnd: chunkEnd,
            sinkHistoryCount: sinkHistoryCount,
            recentHistoryStart: recentHistoryStart,
            recentHistoryCount: recentHistoryCount,
            keyPositions: keyPositions,
            sinkWriteCount: sinkWriteCount,
            recentWriteCount: recentWriteCount,
            recentWriteFirstPosition: recentWriteFirstPosition,
            tokenSkipForRecentWrite: tokenSkipForRecentWrite,
            oldestValidRecentAfter: oldestAfter)
    }

    /// Whether a query at absolute queryPosition attends a key at absolute
    /// keyPosition: causal, always visible for sink positions, and within
    /// recentWindow positions (inclusive of the query) for later keys.
    public func attends(queryPosition: Int, keyPosition: Int) -> Bool {
        precondition(queryPosition >= 0 && keyPosition >= 0, "negative position")
        guard keyPosition <= queryPosition else { return false }
        return keyPosition < sinkTokens || keyPosition > queryPosition - recentWindow
    }

    /// Reference boolean mask (true == attend) over absolute positions.
    public func visibleMask(queryPositions: [Int], keyPositions: [Int]) -> [[Bool]] {
        queryPositions.map { query in
            keyPositions.map { attends(queryPosition: query, keyPosition: $0) }
        }
    }
}

/// Decoded structure of one layer, independent of the MLX layer-kind type.
public struct CBv2LongContextLayerDescriptor: Sendable, Equatable {
    public enum Attention: Sendable, Equatable {
        case full
        case slidingWindow(Int)
    }

    public var attention: Attention
    public var sharesKVWithLayer: Bool
    public var isBidirectional: Bool
    public var hasExtraStorage: Bool
    public var hasQwen4Indexer: Bool

    public init(
        attention: Attention, sharesKVWithLayer: Bool = false, isBidirectional: Bool = false,
        hasExtraStorage: Bool = false, hasQwen4Indexer: Bool = false
    ) {
        self.attention = attention
        self.sharesKVWithLayer = sharesKVWithLayer
        self.isBidirectional = isBidirectional
        self.hasExtraStorage = hasExtraStorage
        self.hasQwen4Indexer = hasQwen4Indexer
    }
}

public enum CBv2LongContextEligibility {
    /// Owning full-attention layer indices that become streaming rows, or nil
    /// when the layout must run the parent path unchanged. Any KV-sharing,
    /// bidirectional, Qwen4-indexer or extra-storage layout falls back whole:
    /// the architecture never partially rewrites a hybrid layout.
    public static func streamingLayerIndices(
        layerKinds: [CBv2LongContextLayerDescriptor]
    ) -> [Int]? {
        guard !layerKinds.isEmpty else { return nil }
        var indices: [Int] = []
        for (index, kind) in layerKinds.enumerated() {
            guard !kind.sharesKVWithLayer, !kind.isBidirectional else { return nil }
            switch kind.attention {
            case .slidingWindow(let window):
                guard window > 0 else { return nil }
            case .full:
                guard !kind.hasExtraStorage, !kind.hasQwen4Indexer else { return nil }
                indices.append(index)
            }
        }
        return indices.isEmpty ? nil : indices
    }
}

/// Plan attached to an explicitly constructed contiguous backend.
public struct CBv2LongContextAttentionPlan: Sendable, Equatable {
    public let modelType: String
    public let chipFamily: String
    public let geometry: CBv2StreamingRingGeometry

    public init(
        modelType: String, chipFamily: String,
        geometry: CBv2StreamingRingGeometry = CBv2LongContextAttentionArchitecture.defaultGeometry
    ) {
        self.modelType = modelType
        self.chipFamily = chipFamily
        self.geometry = geometry
    }

    public var isQualified: Bool {
        CBv2LongContextAttentionArchitecture.isQualified(
            modelType: modelType, chipFamily: chipFamily)
    }

    /// Numeric switches belong to cache/checkpoint identity. The streaming
    /// plan disables prefix reuse, and this identity makes the geometry
    /// explicit for any future checkpoint format.
    public var cacheIdentity: String {
        "\(modelType):\(geometry.cacheIdentity)"
    }
}

public enum CBv2LongContextAttentionArchitecture {
    public static let environmentKey = "DARKBLOOM_CBV2_LONG_CONTEXT_ATTENTION"
    /// Explicit model-type scope. Only GPT-OSS qualifies today: owning
    /// full-attention layers, contiguous backend, no KV sharing, no QSA
    /// side-state. Every other model runs the parent path unchanged.
    public static let qualifiedModelTypes: Set<String> = ["gpt_oss"]
    /// Chip families with standard SDPA masks and MLX array ops (M3/M4/M5).
    /// Unknown architectures fall back to the parent path.
    public static let qualifiedChipFamilyCodes: Set<Int> = [15, 16, 17]
    public static let defaultGeometry = CBv2StreamingRingGeometry(
        sinkTokens: 4, recentWindow: 1024)

    public static func isEnabledValue(_ raw: String?) -> Bool {
        guard let raw else { return false }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on": return true
        default: return false
        }
    }

    /// Parse applegpu_g15d to 15. Unknown names return nil.
    public static func chipFamilyCode(for architecture: String) -> Int? {
        let prefix = "applegpu_g"
        guard architecture.hasPrefix(prefix) else { return nil }
        let suffix = architecture.dropFirst(prefix.count)
        var digits = ""
        for character in suffix {
            if character.isNumber { digits.append(character) } else { break }
        }
        return Int(digits)
    }

    public static func isQualified(modelType: String, chipFamily: String) -> Bool {
        guard qualifiedModelTypes.contains(modelType),
            let code = chipFamilyCode(for: chipFamily),
            qualifiedChipFamilyCodes.contains(code)
        else { return false }
        return true
    }

    /// Resolve the opt-in plan. Default-off: returns nil unless the switch is
    /// exactly enabled, the caller declared a qualified model type and the
    /// device architecture maps to a qualified chip family.
    public static func resolve(
        modelType: String?, chipFamily: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        geometry: CBv2StreamingRingGeometry = defaultGeometry
    ) -> CBv2LongContextAttentionPlan? {
        guard isEnabledValue(environment[environmentKey]),
            let modelType, let chipFamily,
            isQualified(modelType: modelType, chipFamily: chipFamily)
        else { return nil }
        return CBv2LongContextAttentionPlan(
            modelType: modelType, chipFamily: chipFamily, geometry: geometry)
    }
}
