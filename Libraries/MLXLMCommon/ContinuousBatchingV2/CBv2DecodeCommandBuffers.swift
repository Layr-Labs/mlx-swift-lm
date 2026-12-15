import MLX

/// A model that evaluates plain decode steps (every row one token, no
/// speculative round) with larger Metal command buffers than MLX's per-device
/// defaults, so the CPU encodes further ahead of the GPU. Such steps keep few
/// and small temporaries alive per buffer; prefill chunks (which may decode
/// weight tiles) and speculative rounds keep MLX's defaults and their memory
/// unless the model also declares `speculativeCommandBufferLimits`, or
/// `singleTokenSpeculativeCommandBufferLimits` for depth-zero target-only rounds.
public protocol CBv2DecodeCommandBufferLimitsProviding: AnyObject {
    var decodeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry at most
    /// `EngineLoopV2.speculativeCommandBufferRowTokens` tokens (decode and
    /// verification rows, or a prompt chunk that short); rounds with a longer
    /// row keep MLX's defaults.
    var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry one token
    /// (a depth-zero target-only round). Defaults to nil, keeping MLX's
    /// defaults; models that declare `decodeCommandBufferLimits` can opt in
    /// without changing their multi-token verify rounds.
    var singleTokenSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
}

extension CBv2DecodeCommandBufferLimitsProviding {
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
    public var singleTokenSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
}

extension EngineLoopV2 {
    /// Longest row of a speculative round that takes the speculative limits.
    static let speculativeCommandBufferRowTokens = 8

    /// The limits selected for a step's rows: a single-token speculative round
    /// uses `singleTokenSpeculativeCommandBufferLimits` when declared, other
    /// speculative rounds up to `speculativeCommandBufferRowTokens` use
    /// `speculativeCommandBufferLimits`, and plain decode rounds use
    /// `decodeCommandBufferLimits`.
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
                ? provider.speculativeCommandBufferLimits : nil
        }
        return tokenCounts.allSatisfy({ $0 == 1 }) ? provider.decodeCommandBufferLimits : nil
    }

    /// Runs one step's graph construction and evaluation with the model's
    /// decode command-buffer limits when `plan` is a plain decode step, or its
    /// speculative limits when `plan` is a speculative round whose rows each
    /// carry at most `speculativeCommandBufferRowTokens` tokens (single-token
    /// speculative rounds prefer `singleTokenSpeculativeCommandBufferLimits`).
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
}
