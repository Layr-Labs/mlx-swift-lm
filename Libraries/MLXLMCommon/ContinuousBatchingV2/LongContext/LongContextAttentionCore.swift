// Full-history streaming. The storage growth step is never a visibility limit.
import Foundation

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
            guard !kind.sharesKVWithLayer, !kind.isBidirectional,
                !kind.hasExtraStorage, !kind.hasQwen4Indexer
            else { return nil }
            switch kind.attention {
            case .slidingWindow(let window):
                guard window > 0 else { return nil }
            case .full:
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
    /// Grow storage in bounded increments after the prompt. All keys remain addressable.
    public static let growthStep = 4096

    public init(modelType: String, chipFamily: String) {
        self.modelType = modelType
        self.chipFamily = chipFamily
    }

    /// Stream completed groups without splitting any parent reduction. The last group
    /// stays on the usual output dependency chain, including the one-block case.
    static func shouldSubmit(completed: Int, remainingQueries: Int) -> Bool {
        completed > 0 && completed.isMultiple(of: 2) && remainingQueries > 0
    }

    public var isQualified: Bool {
        CBv2LongContextAttentionArchitecture.isQualified(
            modelType: modelType, chipFamily: chipFamily)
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
        guard ["d", "s", "c", "p", "g"].contains(String(suffix.dropFirst(digits.count))) else { return nil }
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
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> CBv2LongContextAttentionPlan? {
        guard isEnabledValue(environment[environmentKey]),
            let modelType, let chipFamily,
            isQualified(modelType: modelType, chipFamily: chipFamily)
        else { return nil }
        return CBv2LongContextAttentionPlan(
            modelType: modelType, chipFamily: chipFamily)
    }
}
