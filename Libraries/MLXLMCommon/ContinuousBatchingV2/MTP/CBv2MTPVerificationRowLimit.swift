import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
}

/// The target captures this lazy scalar while building one verification graph.
public enum CBv2MTPVerificationRowLimit {
    /// The engine publishes an immutable graph reference without suspending;
    /// consumers only bind it as a kernel input on that same engine queue.
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}
