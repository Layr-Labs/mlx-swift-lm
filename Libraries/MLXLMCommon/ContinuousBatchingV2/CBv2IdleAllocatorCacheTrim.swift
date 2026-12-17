// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// Process-wide idle-gated trim of MLX's freed-buffer cache for CBv2 engines.
///
/// MLX keeps freed buffers in a process-wide cache up to `Memory.cacheLimit`.
/// Clearing that cache returns only unowned buffers to the OS: active weights,
/// KV storage and in-flight graphs are untouched. Because the cache is shared,
/// a trim waits until every registered CBv2 engine has been continuously idle
/// for the delay, so a co-resident engine that is serving never loses its
/// reusable buffers to an idle sibling.
///
/// Default on. `DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM` accepts `0`,
/// `false`, `no` or `off` (trimmed, any case) to disable; unset, empty or any
/// other value leaves idle trimming enabled. Read once per process.
public enum CBv2IdleAllocatorCacheTrimConfig {
    public static let environmentKey = "DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM"
    /// Whole-process CBv2 idle time before the first trim.
    public static let idleDelayNanoseconds: UInt64 = 5_000_000_000

    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "false", "no", "off"].contains(raw)
    }

    /// The process environment's choice, read once at first use.
    static let processEnabled: Bool = enabled(environment: ProcessInfo.processInfo.environment)
}

/// What an idle engine should do this recheck.
enum CBv2IdleAllocatorCacheTrimDecision: Equatable {
    case notDue
    case claimed
    case alreadyClaimed
}

/// Pure whole-process idle tracker behind `CBv2IdleAllocatorCacheTrimCoordinator`.
/// Engine state is keyed by the engine object's identity; `busy` is true from
/// the first step with scheduled, in-flight or draining work until its idle
/// branch observes none. Only one trim is claimed per continuous all-idle span.
struct CBv2IdleAllocatorCacheTrimLedger {
    private var busy: [ObjectIdentifier: Bool] = [:]
    private var allIdleSince: UInt64?
    private var trimmedInIdleSpan = false

    mutating func register(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        busy[engine] = false
        if busy.values.allSatisfy({ !$0 }) {
            if allIdleSince == nil {
                allIdleSince = nowNanos
                trimmedInIdleSpan = false
            }
        } else {
            allIdleSince = nil
            trimmedInIdleSpan = false
        }
    }

    mutating func unregister(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        busy.removeValue(forKey: engine)
        if busy.isEmpty {
            allIdleSince = nil
            trimmedInIdleSpan = false
            return
        }
        if busy.values.allSatisfy({ !$0 }) {
            if allIdleSince == nil {
                allIdleSince = nowNanos
                trimmedInIdleSpan = false
            }
        } else {
            allIdleSince = nil
            trimmedInIdleSpan = false
        }
    }

    /// Freed KV backing reached the allocator cache during an already-trimmed
    /// idle span (for example the 30 s retained-segment release): start a fresh
    /// delay window so the next idle trim returns those buffers too.
    mutating func resetIdleSpan(nowNanos: UInt64) {
        guard !busy.isEmpty, busy.values.allSatisfy({ !$0 }) else { return }
        allIdleSince = nowNanos
        trimmedInIdleSpan = false
    }

    mutating func markBusy(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        guard busy[engine] != nil else { return }
        busy[engine] = true
        allIdleSince = nil
        trimmedInIdleSpan = false
    }

    mutating func markIdle(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        guard busy[engine] == true else { return }
        busy[engine] = false
        if busy.values.allSatisfy({ !$0 }) {
            allIdleSince = nowNanos
            trimmedInIdleSpan = false
        }
    }

    func decision(
        for engine: ObjectIdentifier, nowNanos: UInt64, delayNanos: UInt64
    ) -> CBv2IdleAllocatorCacheTrimDecision {
        guard !busy.isEmpty, busy[engine] != nil, busy.values.allSatisfy({ !$0 }),
            let since = allIdleSince, nowNanos &- since >= delayNanos
        else { return .notDue }
        return trimmedInIdleSpan ? .alreadyClaimed : .claimed
    }

    mutating func claim(
        for engine: ObjectIdentifier, nowNanos: UInt64, delayNanos: UInt64
    ) -> CBv2IdleAllocatorCacheTrimDecision {
        let value = decision(for: engine, nowNanos: nowNanos, delayNanos: delayNanos)
        if value == .claimed { trimmedInIdleSpan = true }
        return value
    }
}

/// Lock-protected process-wide coordinator. Engine queues call it on their
/// idle rechecks; the lock is held only for dictionary arithmetic, never across
/// `Memory.clearCache()`.
final class CBv2IdleAllocatorCacheTrimCoordinator: @unchecked Sendable {
    static let shared = CBv2IdleAllocatorCacheTrimCoordinator()

    private let lock = NSLock()
    private var ledger = CBv2IdleAllocatorCacheTrimLedger()

    func register(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        lock.withLock { ledger.register(engine, nowNanos: nowNanos) }
    }

    func unregister(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        lock.withLock { ledger.unregister(engine, nowNanos: nowNanos) }
    }

    func markBusy(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        lock.withLock { ledger.markBusy(engine, nowNanos: nowNanos) }
    }

    func markIdle(_ engine: ObjectIdentifier, nowNanos: UInt64) {
        lock.withLock { ledger.markIdle(engine, nowNanos: nowNanos) }
    }

    func claimTrim(
        for engine: ObjectIdentifier, nowNanos: UInt64, delayNanos: UInt64
    ) -> CBv2IdleAllocatorCacheTrimDecision {
        lock.withLock { ledger.claim(for: engine, nowNanos: nowNanos, delayNanos: delayNanos) }
    }

    func resetIdleSpan(nowNanos: UInt64) {
        lock.withLock { ledger.resetIdleSpan(nowNanos: nowNanos) }
    }
}

extension EngineLoopV2 {
    /// Register this engine with the process-wide idle tracker once the switch
    /// enabled the trim. No-op when disabled or already registered.
    func ensureIdleAllocatorCacheTrimRegistered(nowNanos: UInt64) {
        guard idleAllocatorCacheTrimNanos > 0, !idleAllocatorCacheTrimRegistered else { return }
        CBv2IdleAllocatorCacheTrimCoordinator.shared.register(
            ObjectIdentifier(self), nowNanos: nowNanos)
        idleAllocatorCacheTrimRegistered = true
    }

    func unregisterIdleAllocatorCacheTrim() {
        guard idleAllocatorCacheTrimRegistered else { return }
        CBv2IdleAllocatorCacheTrimCoordinator.shared.unregister(
            ObjectIdentifier(self), nowNanos: DispatchTime.now().uptimeNanoseconds)
        idleAllocatorCacheTrimRegistered = false
    }

    /// Called before a step with scheduled, in-flight or draining work. Marks
    /// the engine busy and restarts its one-trim-per-idle-span latch.
    func noteIdleAllocatorCacheTrimBusy(nowNanos: UInt64) {
        guard idleAllocatorCacheTrimNanos > 0 else { return }
        ensureIdleAllocatorCacheTrimRegistered(nowNanos: nowNanos)
        CBv2IdleAllocatorCacheTrimCoordinator.shared.markBusy(
            ObjectIdentifier(self), nowNanos: nowNanos)
    }

    /// Engine-queue idle hook. Marks this engine idle (or busy while draining
    /// or finalizing), then trims the process-wide MLX buffer cache once when
    /// every registered engine has been idle for the delay.
    func idleAllocatorCacheTrimIfDue(draining: Bool, hasInFlight: Bool, nowNanos: UInt64) {
        guard idleAllocatorCacheTrimNanos > 0 else { return }
        ensureIdleAllocatorCacheTrimRegistered(nowNanos: nowNanos)
        if draining || hasInFlight {
            CBv2IdleAllocatorCacheTrimCoordinator.shared.markBusy(
                ObjectIdentifier(self), nowNanos: nowNanos)
            return
        }
        CBv2IdleAllocatorCacheTrimCoordinator.shared.markIdle(
            ObjectIdentifier(self), nowNanos: nowNanos)
        let delay = idleAllocatorCacheTrimDelayForTesting ?? idleAllocatorCacheTrimNanos
        let decision = CBv2IdleAllocatorCacheTrimCoordinator.shared.claimTrim(
            for: ObjectIdentifier(self), nowNanos: nowNanos, delayNanos: delay)
        if decision == .claimed {
            if let trim = idleAllocatorCacheTrimForTesting {
                trim()
            } else {
                StreamOrDevice.default.stream.synchronize()
                Memory.clearCache()
            }
            idleAllocatorCacheTrimCount += 1
        }
    }

    /// Tests: shorten the delay and observe/replace the trim action without
    /// clearing the real MLX cache. Safe from any thread; runs on the engine queue.
    func installIdleAllocatorCacheTrimForTesting(
        delayNanoseconds: UInt64, trim: @escaping () -> Void
    ) {
        onEngineQueueSync {
            idleAllocatorCacheTrimNanos = max(1, delayNanoseconds)
            idleAllocatorCacheTrimDelayForTesting = max(1, delayNanoseconds)
            idleAllocatorCacheTrimForTesting = trim
            ensureIdleAllocatorCacheTrimRegistered(nowNanos: DispatchTime.now().uptimeNanoseconds)
        }
    }

    /// Tests: trims performed by this loop. Safe from any thread.
    var idleAllocatorCacheTrimCountForTesting: Int {
        onEngineQueueSync { idleAllocatorCacheTrimCount }
    }
}
