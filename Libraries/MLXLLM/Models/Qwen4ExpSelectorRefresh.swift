// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Default-OFF L1 numeric opt-in (`DARKBLOOM_QWEN4_QSA_SELECT_REFRESH=2`;
/// unset, `1` or any other value keeps the parent exact selection on every
/// step): plain width-1 compact decode and compact verify windows (`width`
/// 2...6) reuse the previous step's selected blocks for one step and recompute
/// the exact selector on the next. Stride 2 halves the selector score scan and
/// top-k work, the two context-linear terms of the QSA selector, at the cost
/// of one-step-stale block sets on the reused steps.
///
/// Scope: exact `qwen4_moe` / `qwen4_moe_text` on the Apple M5 family with the
/// compact decode selector active, width 1...6. Every other model, chip,
/// window, selector path or batched sparse deferral (stage A and stage B)
/// keeps the parent selection unchanged.
///
/// The state is per QSA layer cache object and forward-only. A step that is
/// not the immediate successor of the cached window (offset, width, block
/// count or shape mismatch), an owner change, or
/// `Qwen4ExpPooledIndex.reconcileCommittedFrontier` seeing a rewind clears the
/// entry and recomputes the parent selection; this type never changes the
/// selector's own arithmetic. With the switch off no state, lock, key lookup
/// or counter runs.
enum Qwen4ExpSelectorRefresh {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_SELECT_REFRESH"
    static let parentStride = 1
    static let reuseStride = 2

    /// Only the trimmed token `2` enables reuse. Reject signed and padded integers.
    static func parsedStride(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        guard
            let raw = environment[environmentKey]?.trimmingCharacters(
                in: .whitespacesAndNewlines),
            raw == String(reuseStride)
        else { return parentStride }
        return reuseStride
    }

    static func enabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        parsedStride(environment: environment) == reuseStride
    }

    /// Exact model + chip scope: `qwen4_moe` / `qwen4_moe_text` on the M5
    /// family only; unknown chips and other models keep the parent path.
    static func applies(
        modelType: String,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        enabled(environment: environment)
            && Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
    }

    /// Dispatch qualification for one selector call: the opt-in is on, the
    /// model/chip is in scope, the decode selector is active and the window is
    /// a compact single-query or verify window (width 1...6).
    static func qualifies(
        modelType: String, decodeSelector: Bool, width: Int,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        decodeSelector
            && (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).contains(width)
            && applies(modelType: modelType, gpu: gpu, environment: environment)
    }

    /// Whether one compact selection may use refresh: the opt-in is on, the
    /// decode selector is active and the row is not deferred into a batched
    /// sparse call. Stage A (`deferral != nil`, `selects == false`) and stage B
    /// rows keep the parent selection; stage B returns before selection.
    static func refreshActive(
        selectorRefresh: Bool, decodeSelector: Bool, deferred: Bool
    ) -> Bool {
        selectorRefresh && decodeSelector && !deferred
    }

    /// Parsed once from the process environment; with the switch off the
    /// cache-state hooks skip every lock, map and counter.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    struct Entry {
        weak var owner: AnyObject?
        var width: Int
        var offset: Int
        var keyTokens: Int
        var maxBlocks: Int
        var blockBudget: Int
        var sinceRefresh: Int
        var selection: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [ObjectIdentifier: Entry] = [:]

    /// Whether `entry` may serve the current call: the same window geometry,
    /// the immediate forward successor of the cached window (width 1: exactly
    /// one token; verify windows: 1...`width` tokens), a non-shrinking block
    /// count within the verify window's block growth, and the cached selection
    /// shape.
    static func isSuccessor(
        _ entry: Entry, width: Int, offset: Int, keyTokens: Int, maxBlocks: Int,
        blockBudget: Int
    ) -> Bool {
        guard entry.width == width, entry.blockBudget == blockBudget,
            width >= 1, keyTokens == offset + width,
            entry.offset >= 0, entry.keyTokens == entry.offset + entry.width,
            offset > entry.offset, offset <= entry.offset + entry.width,
            entry.maxBlocks >= 0,
            maxBlocks >= entry.maxBlocks, maxBlocks <= entry.maxBlocks + 2,
            entry.selection.ndim == 3, entry.selection.dim(0) == 1,
            entry.selection.dim(1) == width, entry.selection.dim(2) == blockBudget
        else { return false }
        return true
    }

    static func borrow(
        owner: AnyObject, key: ObjectIdentifier,
        width: Int, offset: Int, keyTokens: Int, maxBlocks: Int, blockBudget: Int,
        stride: Int = reuseStride
    ) -> MLXArray? {
        let outcome: (selection: MLXArray?, invalidated: Bool, detail: (Int, Int, Int)) =
            lock.withLock {
                entries = entries.filter { $0.value.owner != nil }
                guard var entry = entries[key], entry.owner === owner else {
                    return (nil, false, (width, keyTokens, maxBlocks))
                }
                guard isSuccessor(
                    entry, width: width, offset: offset, keyTokens: keyTokens,
                    maxBlocks: maxBlocks, blockBudget: blockBudget)
                else {
                    entries.removeValue(forKey: key)
                    return (nil, true, (entry.width, entry.keyTokens, entry.maxBlocks))
                }
                guard stride > 1, entry.sinceRefresh + 1 < stride else {
                    entries.removeValue(forKey: key)
                    return (nil, false, (entry.width, entry.keyTokens, entry.maxBlocks))
                }
                entry.sinceRefresh += 1
                entry.offset = offset
                entry.keyTokens = keyTokens
                entry.maxBlocks = maxBlocks
                entries[key] = entry
                return (entry.selection, false, (entry.width, keyTokens, maxBlocks))
            }
        if outcome.invalidated {
            Qwen4ExpSelectorRefreshInvocation.recordInvalidated(
                width: outcome.detail.0, keyTokens: outcome.detail.1, blocks: outcome.detail.2)
        }
        if let selection = outcome.selection {
            Qwen4ExpSelectorRefreshInvocation.recordReuse(
                width: outcome.detail.0, keyTokens: outcome.detail.1, blocks: outcome.detail.2)
            return selection
        }
        return nil
    }

    static func store(
        owner: AnyObject, key: ObjectIdentifier,
        width: Int, offset: Int, keyTokens: Int, maxBlocks: Int, blockBudget: Int,
        selection: MLXArray
    ) {
        lock.withLock {
            entries = entries.filter { $0.value.owner != nil }
            entries[key] = Entry(
                owner: owner, width: width, offset: offset, keyTokens: keyTokens,
                maxBlocks: maxBlocks, blockBudget: blockBudget, sinceRefresh: 0,
                selection: selection)
        }
        Qwen4ExpSelectorRefreshInvocation.recordFresh(
            width: width, keyTokens: keyTokens, blocks: maxBlocks)
    }

    /// The serving entry point: reuse when the cached window is the immediate
    /// predecessor and the refresh budget allows, otherwise run `compute` and
    /// cache its exact selection. Returns the selection and whether `compute`
    /// ran (`fresh`).
    static func select(
        owner: AnyObject, key: ObjectIdentifier,
        width: Int, offset: Int, keyTokens: Int, maxBlocks: Int, blockBudget: Int,
        stride: Int = reuseStride,
        compute: () -> MLXArray
    ) -> (selection: MLXArray, fresh: Bool) {
        if let reused = borrow(
            owner: owner, key: key, width: width, offset: offset, keyTokens: keyTokens,
            maxBlocks: maxBlocks, blockBudget: blockBudget, stride: stride)
        {
            return (reused, false)
        }
        let fresh = compute()
        store(
            owner: owner, key: key, width: width, offset: offset, keyTokens: keyTokens,
            maxBlocks: maxBlocks, blockBudget: blockBudget, selection: fresh)
        return (fresh, true)
    }

    /// `Qwen4ExpPooledIndex.reconcileCommittedFrontier` hook: a committed
    /// frontier at or before the cached window's start is a rewind, trim or
    /// restore; drop the entry so the next call recomputes the exact selector.
    static func reconcile(cache: AnyObject, committedTokens: Int) {
        let owner = cache
        let key = ObjectIdentifier(cache)
        let dropped: (Int, Int, Int)? = lock.withLock {
            entries = entries.filter { $0.value.owner != nil }
            guard let entry = entries[key], entry.owner === owner else { return nil }
            guard committedTokens <= entry.offset else { return nil }
            entries.removeValue(forKey: key)
            return (entry.width, entry.keyTokens, entry.maxBlocks)
        }
        if let dropped {
            Qwen4ExpSelectorRefreshInvocation.recordInvalidated(
                width: dropped.0, keyTokens: dropped.1, blocks: dropped.2)
        }
    }

    /// Tests only: clear every cached window.
    static func resetForTesting() {
        lock.withLock { entries = [:] }
    }

    /// Tests only: number of live entries.
    static func entryCountForTesting() -> Int {
        lock.withLock {
            entries = entries.filter { $0.value.owner != nil }
            return entries.count
        }
    }
}

/// Serving activity counters and power-of-two stderr receipts for
/// `Qwen4ExpSelectorRefresh`. Only calls made while the opt-in is in scope
/// touch this type.
enum Qwen4ExpSelectorRefreshInvocation {
    struct Snapshot: Equatable {
        var fresh: Int
        var reused: Int
        var invalidated: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var fresh = 0
    nonisolated(unsafe) private static var reused = 0
    nonisolated(unsafe) private static var invalidated = 0

    static func snapshot() -> Snapshot {
        lock.withLock { Snapshot(fresh: fresh, reused: reused, invalidated: invalidated) }
    }

    static func reset() {
        lock.withLock {
            fresh = 0
            reused = 0
            invalidated = 0
        }
    }

    private static func isPowerOfTwo(_ value: Int) -> Bool {
        value > 0 && (value & (value - 1)) == 0
    }

    private static func log(
        event: String, snapshot: Snapshot, width: Int, keyTokens: Int, blocks: Int
    ) {
        let message =
            "[qwen4-qsa-select-refresh] event=\(event) stride=\(Qwen4ExpSelectorRefresh.reuseStride) "
            + "fresh=\(snapshot.fresh) reused=\(snapshot.reused) "
            + "invalidated=\(snapshot.invalidated) width=\(width) "
            + "key_tokens=\(keyTokens) blocks=\(blocks)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    static func recordFresh(width: Int, keyTokens: Int, blocks: Int) {
        let (count, snapshot) = lock.withLock { () -> (Int, Snapshot) in
            fresh += 1
            return (fresh, Snapshot(fresh: fresh, reused: reused, invalidated: invalidated))
        }
        if isPowerOfTwo(count) {
            log(
                event: "fresh", snapshot: snapshot, width: width, keyTokens: keyTokens,
                blocks: blocks)
        }
    }

    static func recordReuse(width: Int, keyTokens: Int, blocks: Int) {
        let (count, snapshot) = lock.withLock { () -> (Int, Snapshot) in
            reused += 1
            return (reused, Snapshot(fresh: fresh, reused: reused, invalidated: invalidated))
        }
        if isPowerOfTwo(count) {
            log(
                event: "reuse", snapshot: snapshot, width: width, keyTokens: keyTokens,
                blocks: blocks)
        }
    }

    static func recordInvalidated(width: Int, keyTokens: Int, blocks: Int) {
        let (count, snapshot) = lock.withLock { () -> (Int, Snapshot) in
            invalidated += 1
            return (invalidated, Snapshot(fresh: fresh, reused: reused, invalidated: invalidated))
        }
        if isPowerOfTwo(count) {
            log(
                event: "invalidate", snapshot: snapshot, width: width, keyTokens: keyTokens,
                blocks: blocks)
        }
    }
}
