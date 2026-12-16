import Foundation
import MLX

/// A model that evaluates plain decode steps (every row one token, no
/// speculative round) with larger Metal command buffers than MLX's per-device
/// defaults, so the CPU encodes further ahead of the GPU. Such steps keep few
/// and small temporaries alive per buffer; prefill chunks (which may decode
/// weight tiles) and speculative rounds keep MLX's defaults and their memory
/// unless the model also declares `speculativeCommandBufferLimits`,
/// `singleTokenSpeculativeCommandBufferLimits` for depth-zero target-only rounds,
/// or `prefillCommandBufferLimits`.
public protocol CBv2DecodeCommandBufferLimitsProviding: AnyObject {
    var decodeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry at most
    /// `EngineLoopV2.speculativeCommandBufferRowTokens` tokens (decode and
    /// verification rows, or a prompt chunk that short); rounds with a longer
    /// row use `prefillCommandBufferLimits`.
    var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry one token
    /// (a depth-zero target-only round). Defaults to nil, keeping MLX's
    /// defaults; models that declare `decodeCommandBufferLimits` can opt in
    /// without changing their multi-token verify rounds.
    var singleTokenSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for prefill chunks (rows carrying more than one token on the
    /// non-speculative path, or more than `speculativeCommandBufferRowTokens`
    /// on the speculative path). Defaults to `nil` (MLX's per-device defaults)
    /// so sibling models are unaffected unless they opt in.
    var prefillCommandBufferLimits: GPU.CommandBufferLimits? { get }
}

extension CBv2DecodeCommandBufferLimitsProviding {
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
    public var singleTokenSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
    public var prefillCommandBufferLimits: GPU.CommandBufferLimits? { nil }
}

extension EngineLoopV2 {
    /// Longest row of a speculative round that takes the speculative limits.
    static let speculativeCommandBufferRowTokens = 8

    enum SpeculativeCommandBufferOpsOverride: Equatable {
        case useDefault
        case mlxDefaults
        case operations(Int)
    }

    static func parseSpeculativeCommandBufferOps(_ raw: String?)
        -> SpeculativeCommandBufferOpsOverride
    {
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return .useDefault }
        return value > 0 ? .operations(value) : .mlxDefaults
    }

    /// Process-level override for speculative (MTP) command buffer op counts,
    /// read once from `DARKBLOOM_INKLING2_MTP_CB_OPS`.
    /// - Positive integer: `GPU.CommandBufferLimits(operations: N, megabytes: ...)`
    /// - `<= 0`: use MLX's per-device defaults (`nil`)
    /// - Unset / non-integer: inherit the model provider's `speculativeCommandBufferLimits`.
    private static let envSpeculativeCommandBufferOps: SpeculativeCommandBufferOpsOverride =
        parseSpeculativeCommandBufferOps(
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP_CB_OPS"])

    /// Bounded default megabyte ceiling for speculative command buffers when
    /// `DARKBLOOM_INKLING2_MTP_CB_OPS` overrides op count without specifying
    /// `DARKBLOOM_INKLING2_MTP_CB_MB` (1,024 MiB instead of 1 TiB).
    static let defaultSpeculativeCommandBufferMegabytes = 1024

    /// Optional megabyte ceiling override for speculative command buffers
    /// (`DARKBLOOM_INKLING2_MTP_CB_MB`, default `1024` MiB).
    static func parseSpeculativeCommandBufferMegabytes(_ raw: String?) -> Int {
        guard let raw,
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value > 0
        else { return defaultSpeculativeCommandBufferMegabytes }
        return value
    }

    private static let speculativeCommandBufferMegabytes: Int =
        parseSpeculativeCommandBufferMegabytes(
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP_CB_MB"])

    private static func resolvedSpeculativeCommandBufferLimits(
        provider: CBv2DecodeCommandBufferLimitsProviding
    ) -> GPU.CommandBufferLimits? {
        switch envSpeculativeCommandBufferOps {
        case .mlxDefaults:
            return nil
        case .operations(let operations):
            return GPU.CommandBufferLimits(
                operations: operations, megabytes: speculativeCommandBufferMegabytes)
        case .useDefault:
            return provider.speculativeCommandBufferLimits
        }
    }

    /// The limits selected for a step's rows: a single-token speculative round
    /// uses `singleTokenSpeculativeCommandBufferLimits` when declared, other
    /// speculative rounds up to `speculativeCommandBufferRowTokens` use
    /// `speculativeCommandBufferLimits` (or env override), plain decode rounds
    /// use `decodeCommandBufferLimits`, and prompt chunks use
    /// `prefillCommandBufferLimits`.
    static func commandBufferLimits(
        provider: CBv2DecodeCommandBufferLimitsProviding, tokenCounts: [Int],
        speculative: Bool
    ) -> GPU.CommandBufferLimits? {
        guard !tokenCounts.isEmpty else { return nil }
        if speculative {
            if tokenCounts.allSatisfy({ $0 == 1 }),
                let single = provider.singleTokenSpeculativeCommandBufferLimits
            {
                return single
            }
            return tokenCounts.allSatisfy({ $0 <= speculativeCommandBufferRowTokens })
                ? resolvedSpeculativeCommandBufferLimits(provider: provider)
                : provider.prefillCommandBufferLimits
        }
        return tokenCounts.allSatisfy({ $0 == 1 })
            ? provider.decodeCommandBufferLimits
            : provider.prefillCommandBufferLimits
    }

    /// Runs one step's graph construction and evaluation with the model's
    /// decode command-buffer limits when `plan` is a plain decode step, its
    /// speculative limits when `plan` is a speculative round whose rows each
    /// carry at most `speculativeCommandBufferRowTokens` tokens (single-token
    /// speculative rounds prefer `singleTokenSpeculativeCommandBufferLimits`),
    /// or its prefill limits for prompt chunks.
    func withDecodeCommandBuffers<R>(
        _ plan: CBv2StepPlan, speculative: Bool = false, _ body: () throws -> R
    ) rethrows -> R {
        guard let provider = model as? CBv2DecodeCommandBufferLimitsProviding,
            let limits = Self.commandBufferLimits(
                provider: provider, tokenCounts: plan.assignments.map(\.numTokens),
                speculative: speculative)
        else { return try body() }
        return try GPU.withCommandBufferLimits(limits, body)
    }

    /// Runs a standalone speculative submission (such as a pre-launched MTP
    /// draft block or post-verify device-outcome speculation) under the model's
    /// speculative command-buffer limits.
    func withSpeculativeCommandBuffers<R>(_ body: () throws -> R) rethrows -> R {
        guard let provider = model as? CBv2DecodeCommandBufferLimitsProviding,
            let limits = Self.resolvedSpeculativeCommandBufferLimits(provider: provider)
        else { return try body() }
        return try GPU.withCommandBufferLimits(limits, body)
    }
}
