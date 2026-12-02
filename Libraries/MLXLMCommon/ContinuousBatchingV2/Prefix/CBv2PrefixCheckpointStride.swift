// Copyright © 2026 Eigen Labs.

import Foundation

/// Which prompt-chunk boundaries of a prefill take a complete prefix
/// checkpoint (`EngineLoopV2.prepareHistoricalCheckpoints`).
///
/// `all` (the default) keeps today's behaviour: a checkpoint at every chunk
/// boundary below the prompt's end. `last` keeps the deepest one, the
/// boundary whose next chunk reaches the prompt's end: the checkpoint a
/// follow-up turn of the same conversation restores, so it still hits on its
/// full prior prefix, while a long prefill pays one capture instead of one
/// per chunk. `every(n)` keeps every n-th boundary as well. Every stride also
/// keeps the fork target, the deepest boundary at or below the coordinator's
/// shared-prefix length (`prefixCheckpointTargetTokens`), which other
/// conversations restore. A conversation that shares only some other
/// shallower prefix can lose its hit under `last`.
///
/// `DARKBLOOM_PREFIX_CHECKPOINT_STRIDE`: `all`, `last`, or a whole number n
/// (`1` = `all`); unset, empty or anything else is `all`. Trimmed, any
/// letter case. Read once per process.
public enum CBv2PrefixCheckpointStride: Sendable, Equatable {
    case all
    case last
    case every(Int)

    public static let environmentKey = "DARKBLOOM_PREFIX_CHECKPOINT_STRIDE"

    /// This process's stride, read once.
    public static let current = parse(ProcessInfo.processInfo.environment[environmentKey])

    public static func parse(_ value: String?) -> CBv2PrefixCheckpointStride {
        guard let word = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !word.isEmpty
        else { return .all }
        if word == "last" { return .last }
        if let n = Int(word), n > 1 { return .every(n) }
        return .all
    }

    /// Whether a checkpoint is taken at `boundary`, a chunk end below the
    /// prompt's end, for a prefill of `promptLength` tokens in chunks of
    /// `chunk`. The deepest boundary and the fork target (the deepest
    /// boundary at or below `forkTarget`) are always kept.
    public func admits(
        boundary: Int, chunk: Int, promptLength: Int, forkTarget: Int? = nil
    ) -> Bool {
        if case .all = self { return true }
        if chunk <= 0 || boundary + chunk >= promptLength { return true }
        if let forkTarget, boundary <= forkTarget, forkTarget < boundary + chunk { return true }
        if case .every(let n) = self { return n <= 1 || (boundary / chunk) % n == 0 }
        return false
    }
}
