// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// Process-wide allocator pressure governor for ContinuousBatchingV2.
///
/// SW-37's idle trim returns MLX's freed-buffer cache once every CBv2 engine has
/// been idle. This governor covers the complementary regime: engines that stay
/// busy. At sampled finalized step boundaries it reads the allocator snapshot and,
/// when a configurable high-water is crossed, clears the unowned freed-buffer
/// cache under a cooldown and asks segmented KV pools to drop retained free
/// backing. It also releases the finalized step's lazy graph roots
/// deterministically at that boundary. A finalized step keeps those roots on
/// the step object until deallocation, and native completion tracking also
/// retains the step as an owner during finalization; non-paged paths did not
/// clear the holders before finalize returned.
///
/// Opt in with `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` set to `1`, `true`, `yes`
/// or `on` before startup. Default off until B4/64K decode and TTFT A/B.
public enum CBv2AllocatorGovernorConfig {
    public static let environmentKey = "DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR"
    public static let cacheHighWaterEnvironmentKey =
        "DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB"
    public static let resourceHighWaterEnvironmentKey =
        "DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT"
    public static let cooldownEnvironmentKey =
        "DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS"

    /// Under allocator pressure reclaim at least 2 GiB of cached buffers.
    public static let defaultCacheHighWaterBytes = 2 * 1024 * 1024 * 1024
    /// Clear when live Metal resources reach 80% of `Memory.resourceLimit`.
    public static let defaultResourceHighWaterPercent = 80
    /// At most one pressure reclaim per second.
    public static let defaultCooldownNanoseconds: UInt64 = 1_000_000_000

    static let minimumCacheHighWaterMegabytes = 1
    static let maximumCacheHighWaterMegabytes = 1_048_576
    static let maximumCooldownMilliseconds = 600_000

    static func unsignedInteger(_ raw: String?, in range: ClosedRange<Int>) -> Int? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
            trimmed.allSatisfy({ $0 >= "0" && $0 <= "9" }),
            let value = Int(trimmed), range.contains(value)
        else { return nil }
        return value
    }

    static func parse(environment: [String: String]) -> CBv2AllocatorGovernorLimits? {
        guard let raw = environment[environmentKey],
            ["1", "true", "yes", "on"].contains(
                raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        else { return nil }
        let highWaterMegabytes =
            unsignedInteger(
                environment[cacheHighWaterEnvironmentKey],
                in: minimumCacheHighWaterMegabytes ... maximumCacheHighWaterMegabytes)
        let resourcePercent =
            unsignedInteger(
                environment[resourceHighWaterEnvironmentKey], in: 1 ... 100)
            ?? defaultResourceHighWaterPercent
        let cooldownMilliseconds =
            unsignedInteger(
                environment[cooldownEnvironmentKey], in: 0 ... maximumCooldownMilliseconds)
            ?? Int(defaultCooldownNanoseconds / 1_000_000)
        return CBv2AllocatorGovernorLimits(
            cacheHighWaterBytes: highWaterMegabytes.map { $0 * 1024 * 1024 }
                ?? defaultCacheHighWaterBytes,
            resourceHighWaterPercent: resourcePercent,
            cooldownNanoseconds: UInt64(cooldownMilliseconds) * 1_000_000,
            requiresMemoryPressure: highWaterMegabytes == nil)
    }

    static let processConfiguration: CBv2AllocatorGovernorLimits? = parse(
        environment: ProcessInfo.processInfo.environment)
}

/// Parsed limits for one governor. Internal: the process environment is the
/// supported configuration surface; tests construct limits directly.
struct CBv2AllocatorGovernorLimits: Equatable, Sendable {
    let cacheHighWaterBytes: Int
    let resourceHighWaterPercent: Int
    let cooldownNanoseconds: UInt64
    var requiresMemoryPressure = false

    /// `floor(resourceLimit * percent / 100)` with checked arithmetic and at
    /// least 1. nil when either input disables the resource rule (non-Metal
    /// backends report limit 0).
    func resourceHighWaterCount(resourceLimit: Int) -> Int? {
        guard resourceLimit > 0, resourceHighWaterPercent > 0 else { return nil }
        let (quotient, remainder) = resourceLimit.quotientAndRemainder(dividingBy: 100)
        let (scaledQuotient, quotientOverflow) = quotient.multipliedReportingOverflow(
            by: resourceHighWaterPercent)
        let (scaledRemainder, remainderOverflow) = remainder.multipliedReportingOverflow(
            by: resourceHighWaterPercent)
        guard !quotientOverflow, !remainderOverflow else { return nil }
        let (value, addOverflow) = scaledQuotient.addingReportingOverflow(scaledRemainder / 100)
        guard !addOverflow else { return nil }
        return max(1, value)
    }
}

/// One allocator reading, captured once per governed step boundary. MLX's
/// snapshot is a consistent allocator-lock read; retained KV bytes are live
/// allocator-active backing outside every grant, which a cache flush cannot
/// reach.
struct CBv2AllocatorGovernorSnapshot: Equatable, Sendable {
    var activeBytes: Int = 0
    var cacheBytes: Int = 0
    var peakBytes: Int = 0
    var resourceCount: Int = 0
    var resourceLimit: Int = 0
    var retainedKVBytes: Int = 0
    var memoryLimitBytes: Int = 0

    // Avoid overflow in active + cache and in limit * 4 / 5. A backend
    // without a limit can still trip the independent resource-count rule.
    var underPressure: Bool {
        guard memoryLimitBytes > 0 else { return false }
        let threshold = memoryLimitBytes - memoryLimitBytes / 5
        return activeBytes >= threshold || cacheBytes >= threshold - max(0, activeBytes)
    }
}

/// What the governor does after one finalized step. A pressure decision can
/// both clear the freed-buffer cache and request a retained-KV release; the
/// follow-up sweep fires on the step that observes the retained drop, without
/// waiting for the cooldown.
struct CBv2AllocatorGovernorDecision: Equatable, Sendable {
    var clearCache = false
    var releaseRetainedSegments = false
    var cacheHighWater = false
    var resourceHighWater = false
    var retainedSweep = false

    static let none = CBv2AllocatorGovernorDecision()
    var isNoop: Bool { !clearCache && !releaseRetainedSegments }
}

struct CBv2AllocatorGovernorStats: Equatable, Sendable {
    var reclaimCount = 0
    var cacheReclaimCount = 0
    var resourceReclaimCount = 0
    var retainedSweepCount = 0
    var releaseRetainedRequestCount = 0
    var cooldownSuppressedCount = 0
    var pendingRetainedSweep = false
    var lastReclaimNanos: UInt64?
}

/// Pure pressure policy. The caller serializes calls; `evaluate` both decides
/// and records the decision's cooldown window and counters.
struct CBv2AllocatorGovernorPolicy {
    let limits: CBv2AllocatorGovernorLimits
    private(set) var stats = CBv2AllocatorGovernorStats()
    private var lastReclaimNanos: UInt64?
    private var pendingRetainedBaseline: Int?

    init(limits: CBv2AllocatorGovernorLimits) {
        self.limits = limits
    }

    mutating func evaluate(
        nowNanos: UInt64, snapshot: CBv2AllocatorGovernorSnapshot
    ) -> CBv2AllocatorGovernorDecision {
        let resourceHighWater =
            limits.resourceHighWaterCount(resourceLimit: snapshot.resourceLimit)
            .map { snapshot.resourceCount >= $0 } ?? false
        let cacheHighWater =
            limits.cacheHighWaterBytes > 0
            && snapshot.cacheBytes >= limits.cacheHighWaterBytes
            && (!limits.requiresMemoryPressure || snapshot.underPressure)

        // Phase two of a pressure reclaim: the pools honored the previous
        // request and their backing entered the freed-buffer cache. Sweep it
        // now, unrelated to the pressure cooldown (at most once per request).
        if let baseline = pendingRetainedBaseline {
            if snapshot.retainedKVBytes < baseline {
                pendingRetainedBaseline = nil
                lastReclaimNanos = nowNanos
                stats.retainedSweepCount += 1
                stats.reclaimCount += 1
                stats.pendingRetainedSweep = false
                stats.lastReclaimNanos = nowNanos
                return CBv2AllocatorGovernorDecision(
                    clearCache: true, releaseRetainedSegments: false,
                    cacheHighWater: cacheHighWater, resourceHighWater: resourceHighWater,
                    retainedSweep: true)
            }
            if snapshot.retainedKVBytes > baseline {
                pendingRetainedBaseline = snapshot.retainedKVBytes
            }
        }

        guard cacheHighWater || resourceHighWater else { return .none }
        let clearCache = cacheHighWater || snapshot.cacheBytes > 0
        let releaseRetained = snapshot.retainedKVBytes > 0
        // A resource count over high water with zero cached buffers and no
        // retained backing has nothing reclaimable; do not burn the cooldown.
        guard clearCache || releaseRetained else { return .none }

        if let last = lastReclaimNanos,
            nowNanos < last || nowNanos - last < limits.cooldownNanoseconds
        {
            stats.cooldownSuppressedCount += 1
            return .none
        }

        lastReclaimNanos = nowNanos
        stats.reclaimCount += 1
        if cacheHighWater { stats.cacheReclaimCount += 1 }
        if resourceHighWater { stats.resourceReclaimCount += 1 }
        if releaseRetained {
            stats.releaseRetainedRequestCount += 1
            pendingRetainedBaseline = snapshot.retainedKVBytes
            stats.pendingRetainedSweep = true
        }
        stats.lastReclaimNanos = nowNanos
        return CBv2AllocatorGovernorDecision(
            clearCache: clearCache, releaseRetainedSegments: releaseRetained,
            cacheHighWater: cacheHighWater, resourceHighWater: resourceHighWater,
            retainedSweep: false)
    }
}

/// Lock-protected process governor. The lock covers policy arithmetic only,
/// never `Memory.clearCache()`, `CBv2RetainedKVSegments.requestRelease()` or
/// step graph release.
final class CBv2AllocatorGovernor: @unchecked Sendable {
    struct Hooks {
        var snapshot: @Sendable () -> CBv2AllocatorGovernorSnapshot
        var clearCache: @Sendable () -> Void
        var requestRetainedRelease: @Sendable () -> Void
        var nowNanos: @Sendable () -> UInt64
    }

    static let liveHooks = Hooks(
        snapshot: {
            let snapshot = Memory.snapshot()
            return CBv2AllocatorGovernorSnapshot(
                activeBytes: snapshot.activeMemory, cacheBytes: snapshot.cacheMemory,
                peakBytes: snapshot.peakMemory, resourceCount: Memory.numResources,
                resourceLimit: Memory.resourceLimit,
                retainedKVBytes: CBv2RetainedKVSegments.retainedBytes,
                memoryLimitBytes: Memory.memoryLimit)
        },
        clearCache: { Memory.clearCache() },
        requestRetainedRelease: { CBv2RetainedKVSegments.requestRelease() },
        nowNanos: { DispatchTime.now().uptimeNanoseconds })

    static let shared: CBv2AllocatorGovernor? = CBv2AllocatorGovernorConfig.processConfiguration
        .map { CBv2AllocatorGovernor(limits: $0, hooks: liveHooks) }

    private let hooks: Hooks
    private let lock = NSLock()
    private var policy: CBv2AllocatorGovernorPolicy
    private var lastSample: UInt64?

    init(limits: CBv2AllocatorGovernorLimits, hooks: Hooks) {
        self.hooks = hooks
        self.policy = CBv2AllocatorGovernorPolicy(limits: limits)
    }

    @discardableResult
    func afterStep(_ step: CBv2InFlightStep? = nil) -> CBv2AllocatorGovernorDecision {
        // Drop this step's lazy graph roots before reading the allocator so
        // any buffers they release into the cache are visible to this sweep.
        step?.releaseRetainedGraphRoots()
        let now = hooks.nowNanos()
        // Sample once per 50 ms across engines. Keep explicit cache targets
        // and pending pool sweeps step-accurate. Never call MLX under lock.
        let sample = lock.withLock {
            if policy.limits.requiresMemoryPressure, !policy.stats.pendingRetainedSweep,
                let lastSample, now < lastSample || now - lastSample < 50_000_000
            { return false }
            lastSample = now
            return true
        }
        guard sample else { return .none }
        let snapshot = hooks.snapshot()
        lock.lock()
        let decision = policy.evaluate(nowNanos: now, snapshot: snapshot)
        lock.unlock()
        if decision.releaseRetainedSegments { hooks.requestRetainedRelease() }
        if decision.clearCache { hooks.clearCache() }
        return decision
    }

    func stats() -> CBv2AllocatorGovernorStats {
        lock.withLock { policy.stats }
    }
}

extension EngineLoopV2 {
    /// Engine-finalize hook, called by the finalize defer after the native
    /// commit lock is released. Off is an inert finalize defer that never
    /// enters this method: no step change, lock, snapshot, MLX call or new work
    /// runs.
    func finishAllocatorGovernorStep(_ step: CBv2InFlightStep) {
        guard let governor = CBv2AllocatorGovernor.shared else { return }
        governor.afterStep(step)
    }
}

extension CBv2InFlightStep {
    /// Release every lazy graph root this finalized step still owns.
    /// Idempotent. The scalar readback, token accounting, checkpoint copies and
    /// deferred releases have already been consumed at the finalize boundary;
    /// attention packet/metadata holders are normally already nil and paged
    /// work is normally already closed by finalize, so those are defensive.
    /// Native retirement roots live in `nativeShutdownState`, not here.
    func releaseRetainedGraphRoots() {
        evalTargets.removeAll()
        sampledTokens = nil
        sampledReadback = nil
        constrainedRedraw = nil
        logprobSegments.removeAll()
        logitDiagnostics.removeAll()
        pagedAttentionWork?.closeGraph()
        pagedAttentionWork = nil
        nativePagedMTPWork?.closeAfterStep()
        nativePagedMTPWork = nil
        attentionPacket = nil
        attentionMetadata = nil
        mtpRound = nil
        mtpOrdinaryHistory = nil
        mimoKeyRangeWork.removeAll()
    }

    /// Retained lazy graph-root holder count; audit/test probe for the release
    /// above. Native root IDs are scalar bookkeeping and are not counted.
    var retainedGraphRootCount: Int {
        (sampledTokens == nil ? 0 : 1)
            + (sampledReadback == nil ? 0 : 1)
            + evalTargets.count
            + (constrainedRedraw == nil ? 0 : 2)
            + logprobSegments.reduce(0) { $0 + $1.evalTargets.count }
            + logitDiagnostics.reduce(0) { $0 + $1.evaluationTargets.count }
            + (pagedAttentionWork == nil ? 0 : 1)
            + (nativePagedMTPWork == nil ? 0 : 1)
            + (attentionPacket == nil ? 0 : 1)
            + (attentionMetadata == nil ? 0 : 1)
            + (mtpRound == nil ? 0 : 1)
            + (mtpOrdinaryHistory == nil ? 0 : 1)
            + mimoKeyRangeWork.count
    }
}
