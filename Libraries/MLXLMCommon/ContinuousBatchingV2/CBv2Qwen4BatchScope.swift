import MLX

/// Load-time serving policy. Providers install this before backend probes or
/// request admission and derive capacity from the installed capability. An
/// already constructed target must not retain a different process-env choice.
public protocol CBv2Qwen4BatchCapabilityConfiguring: AnyObject {
    var cbv2Qwen4BatchedAttentionEnabled: Bool { get }
    var cbv2Qwen4MaximumBatchRows: Int { get }
    /// Whether the target batches when the provider makes no explicit
    /// choice: true for exact multirow targets (batched rows keep their
    /// one-row bytes), false for the experimental four-row candidate.
    var cbv2Qwen4BatchesByDefault: Bool { get }
    func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws
    func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws
}

public enum CBv2Qwen4BatchPolicyError: Error, Equatable {
    case alreadySealed
    case unavailable
}

public enum CBv2Qwen4BatchPolicy {
    /// Each decode row adds top-k expert assignments. At 64 (the SwitchGLU
    /// sort threshold) a step sorts its rows by expert and the fused gate/up
    /// leaves the per-row path: B7 at top-10 (Flash-Next), B8 at top-8
    /// (A3B), outside the bounded candidate's qualification. Four rows stay
    /// below it for both (40 and 32 assignments), and four six-token verify
    /// windows stay within the indexed QMV's 256 (240 and 192).
    public static let maximumCandidateRows = 4
}

extension CBv2Qwen4BatchCapabilityConfiguring {
    public var cbv2Qwen4MaximumBatchRows: Int {
        cbv2Qwen4BatchedAttentionEnabled ? CBv2Qwen4BatchPolicy.maximumCandidateRows : 1
    }

    public var cbv2Qwen4BatchesByDefault: Bool { false }
}

/// QSA decomposes attention after the batched projections. These views borrow
/// the actual sequence owners; they never copy KV, rebind the shared bank, or
/// replace the paged pool's write/read fence chain.
public protocol CBv2Qwen4BatchScopeProviding: CBv2AttendingLayerCache {
    func qwen4BeginBatchScope() -> CBv2Qwen4BatchScope
}

public final class CBv2Qwen4BatchScope {
    public let caches: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache]
    private let rows: [CBv2SequenceKV]
    private let offsets: [Int]
    private let commit: (Int) -> Void
    private let release: () -> Void
    private var finished = false

    init(
        rows: [CBv2SequenceKV],
        caches: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache],
        commit: @escaping (Int) -> Void,
        release: @escaping () -> Void = {}
    ) {
        precondition(rows.count > 1 && rows.count == caches.count)
        self.rows = rows
        self.offsets = rows.map(\.absoluteOffset)
        self.caches = caches
        self.commit = commit
        self.release = release
    }

    /// The bank itself attended every row (one multirow `updateAndAttend`,
    /// which advanced its own offsets); the views only carried each row's
    /// index side-state. Check every row advanced exactly once and drop the
    /// bank's transient index state without advancing it again.
    @discardableResult
    public func finishAfterBankAttention(length: Int) -> Bool {
        precondition(!finished && length > 0)
        finished = true
        guard !caches.contains(where: { $0.qwen4HasWriteFault }) else { return false }
        precondition(
            zip(rows, offsets).allSatisfy { $0.absoluteOffset == $1 + length },
            "Qwen4 bank attention did not advance every KV owner exactly once")
        release()
        return true
    }

    /// The original bank remains bound to its entire cohort. Advance its
    /// device offsets exactly once after the singleton views wrote each row.
    @discardableResult
    public func finish(length: Int) -> Bool {
        precondition(!finished && length > 0)
        finished = true
        // A paged dtype/write failure deliberately stops later row writes.
        // Leave the parent offsets unchanged and retain the original fault;
        // checkedModelForward will reject the graph and retire the cohort.
        guard !caches.contains(where: { $0.qwen4HasWriteFault }) else { return false }
        precondition(
            zip(rows, offsets).allSatisfy { $0.absoluteOffset == $1 + length },
            "Qwen4 row scope did not advance every KV owner exactly once")
        commit(length)
        return true
    }
}

/// Capacity is not a committed token count. Exact-width legacy/checkpoint
/// sidecars may establish a frontier; a padded bank always needs an explicit
/// one. The count can temporarily exceed KV while a verify window is built.
public enum CBv2Qwen4IndexerFrontier {
    static func evaluationState(_ row: CBv2SequenceKV) -> [MLXArray] {
        guard let row = row as? any CBv2Qwen4IndexerRow else { return [] }
        return [row.qwen4IndexKeys, row.qwen4IndexPositionIds, row.qwen4PooledIndexKeys].compactMap
        { $0 }
    }

    public static func covers(
        _ tokens: Int, count: Int?, keys: MLXArray?, positions: MLXArray?
    ) -> Bool {
        guard tokens >= 0 else { return false }
        if tokens == 0 { return true }
        guard let keys, let positions,
            keys.ndim == 3, positions.ndim == 2 || positions.ndim == 3,
            keys.dim(1) >= tokens, positions.dim(-1) >= tokens
        else { return false }
        if let count {
            return count >= tokens && count <= keys.dim(1) && count <= positions.dim(-1)
        }
        return keys.dim(1) == tokens && positions.dim(-1) == tokens
    }
}
