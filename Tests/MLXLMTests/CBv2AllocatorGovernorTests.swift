import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private func governorLimits(
    cache: Int = 1_000, percent: Int = 80, cooldown: UInt64 = 100
) -> CBv2AllocatorGovernorLimits {
    CBv2AllocatorGovernorLimits(
        cacheHighWaterBytes: cache, resourceHighWaterPercent: percent,
        cooldownNanoseconds: cooldown)
}

private func governorSnapshot(
    active: Int = 0, cache: Int = 0, peak: Int = 0, resources: Int = 0,
    resourceLimit: Int = 0, retained: Int = 0
) -> CBv2AllocatorGovernorSnapshot {
    CBv2AllocatorGovernorSnapshot(
        activeBytes: active, cacheBytes: cache, peakBytes: peak,
        resourceCount: resources, resourceLimit: resourceLimit, retainedKVBytes: retained)
}

private final class GovernorHookRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var _events: [String] = []
    var snapshot: CBv2AllocatorGovernorSnapshot
    var now: UInt64
    var watchedStep: CBv2InFlightStep?

    init(snapshot: CBv2AllocatorGovernorSnapshot = governorSnapshot(), now: UInt64 = 10) {
        self.snapshot = snapshot
        self.now = now
    }

    var events: [String] { lock.withLock { _events } }

    func record(_ event: String) { lock.withLock { _events.append(event) } }

    func recordSnapshot() {
        lock.withLock {
            let roots = watchedStep?.retainedGraphRootCount ?? -1
            _events.append("snapshot(roots:\(roots))")
        }
    }

    func currentSnapshot() -> CBv2AllocatorGovernorSnapshot {
        lock.withLock { snapshot }
    }

    func currentNow() -> UInt64 { lock.withLock { now } }

    func set(snapshot: CBv2AllocatorGovernorSnapshot, now: UInt64) {
        lock.withLock {
            self.snapshot = snapshot
            self.now = now
        }
    }
}

@Suite("CBv2 allocator pressure governor", .serialized)
struct CBv2AllocatorGovernorTests {
    @Test func switchDefaultsOffAndOptInKeepsPressureGate() {
        let config = CBv2AllocatorGovernorConfig.self
        let key = config.environmentKey
        #expect(config.parse(environment: [:]) == nil)
        #expect(config.parse(environment: [key: "1"])?.requiresMemoryPressure == true)
        #expect(
            config.parse(environment: [
                key: "1",
                config.cacheHighWaterEnvironmentKey: "64",
                config.resourceHighWaterEnvironmentKey: "95",
                config.cooldownEnvironmentKey: "0",
            ])?.requiresMemoryPressure == false)
        for value in ["", " ", "2", "enabled", "0", "false", "no", "off", " FALSE ", "\tOff\n"] {
            #expect(config.parse(environment: [key: value]) == nil, "\(value)")
        }
        for value in ["1", "true", "yes", "on", " On ", "\tTRUE\n"] {
            let limits = config.parse(environment: [key: value])
            #expect(limits != nil, "\(value)")
            #expect(limits?.cacheHighWaterBytes == config.defaultCacheHighWaterBytes)
            #expect(limits?.resourceHighWaterPercent == config.defaultResourceHighWaterPercent)
            #expect(limits?.cooldownNanoseconds == config.defaultCooldownNanoseconds)
        }
        if ProcessInfo.processInfo.environment[key] == nil {
            #expect(config.processConfiguration == nil)
            #expect(CBv2AllocatorGovernor.shared == nil)
        }
    }

    @Test func busyCacheStaysHotUntilPressureAndSkippedSamplesStillReleaseRoots() throws {
        let limits = try #require(CBv2AllocatorGovernorConfig.parse(environment: [CBv2AllocatorGovernorConfig.environmentKey: "1"]))
        let gib = 1 << 30
        let hot = CBv2AllocatorGovernorSnapshot(
            activeBytes: 32 * gib, cacheBytes: 8 * gib, memoryLimitBytes: 100 * gib)
        let recorder = GovernorHookRecorder(snapshot: hot, now: 0)
        let governor = CBv2AllocatorGovernor(
            limits: limits, hooks: .init(
                snapshot: { recorder.recordSnapshot(); return recorder.currentSnapshot() },
                clearCache: { recorder.record("clear") },
                requestRetainedRelease: { recorder.record("release") },
                nowNanos: { recorder.currentNow() }))
        #expect(governor.afterStep() == .none)
        let step = CBv2InFlightStep(
            assignments: [], participants: [], sampledRows: [], sampledTokens: nil,
            evalTargets: [MLXArray([Int32(1)])], wallStartedNanos: 0)
        weak var root = step.evalTargets.first
        var high = hot
        high.activeBytes = 72 * gib
        recorder.set(snapshot: high, now: 49_999_999)
        #expect(governor.afterStep(step) == .none)
        #expect(root == nil)
        #expect(recorder.events.count == 1)
        recorder.set(snapshot: high, now: 50_000_000)
        #expect(governor.afterStep().clearCache)
        #expect(recorder.events == ["snapshot(roots:-1)", "snapshot(roots:-1)", "clear"])
        #expect(governor.stats().reclaimCount == 1)
    }

    @Test func resourcePressureIsIndependentOfBytePressure() throws {
        let limits = try #require(CBv2AllocatorGovernorConfig.parse(environment: [CBv2AllocatorGovernorConfig.environmentKey: "1"]))
        var policy = CBv2AllocatorGovernorPolicy(limits: limits)
        var snapshot = governorSnapshot(cache: 1, resources: 80, resourceLimit: 100)
        snapshot.memoryLimitBytes = Int.max
        #expect(!snapshot.underPressure)
        #expect(policy.evaluate(nowNanos: 1, snapshot: snapshot).clearCache)
        snapshot.activeBytes = Int.max
        #expect(snapshot.underPressure)
    }

    @Test func knobsParseAndInvalidValuesKeepDefaults() throws {
        let config = CBv2AllocatorGovernorConfig.self
        let custom = try #require(
            config.parse(environment: [
                config.environmentKey: "1",
                config.cacheHighWaterEnvironmentKey: " 64 ",
                config.resourceHighWaterEnvironmentKey: "95",
                config.cooldownEnvironmentKey: "0",
            ]))
        #expect(custom.cacheHighWaterBytes == 64 * 1024 * 1024)
        #expect(custom.resourceHighWaterPercent == 95)
        #expect(custom.cooldownNanoseconds == 0)

        let customCooldown = try #require(
            config.parse(environment: [
                config.environmentKey: "on",
                config.cooldownEnvironmentKey: "250",
            ]))
        #expect(customCooldown.cooldownNanoseconds == 250_000_000)
        #expect(customCooldown.cacheHighWaterBytes == config.defaultCacheHighWaterBytes)
        #expect(customCooldown.resourceHighWaterPercent == config.defaultResourceHighWaterPercent)

        for invalid in ["0", "-1", "+5", "1.5", "5x", "", "1048577", "abc"] {
            let limits = try #require(
                config.parse(environment: [
                    config.environmentKey: "1",
                    config.cacheHighWaterEnvironmentKey: invalid,
                ]))
            #expect(limits.cacheHighWaterBytes == config.defaultCacheHighWaterBytes, "\(invalid)")
        }
        for invalid in ["0", "101", "+80", "80.5", "eighty", ""] {
            let limits = try #require(
                config.parse(environment: [
                    config.environmentKey: "1",
                    config.resourceHighWaterEnvironmentKey: invalid,
                ]))
            #expect(
                limits.resourceHighWaterPercent == config.defaultResourceHighWaterPercent,
                "\(invalid)")
        }
        for invalid in ["-1", "600001", "+100", "1.5", "soon", ""] {
            let limits = try #require(
                config.parse(environment: [
                    config.environmentKey: "1",
                    config.cooldownEnvironmentKey: invalid,
                ]))
            #expect(limits.cooldownNanoseconds == config.defaultCooldownNanoseconds, "\(invalid)")
        }
    }

    @Test func resourceHighWaterUsesCheckedFloorMath() {
        let limits = governorLimits(cache: 1, percent: 80, cooldown: 0)
        #expect(limits.resourceHighWaterCount(resourceLimit: 1000) == 800)
        #expect(limits.resourceHighWaterCount(resourceLimit: 99) == 79)
        #expect(limits.resourceHighWaterCount(resourceLimit: 101) == 80)
        #expect(limits.resourceHighWaterCount(resourceLimit: 1) == 1)
        #expect(limits.resourceHighWaterCount(resourceLimit: 0) == nil)
        #expect(limits.resourceHighWaterCount(resourceLimit: -1) == nil)
        let disabled = governorLimits(cache: 1, percent: 0, cooldown: 0)
        #expect(disabled.resourceHighWaterCount(resourceLimit: 1000) == nil)
        let full = governorLimits(cache: 1, percent: 100, cooldown: 0)
        #expect(full.resourceHighWaterCount(resourceLimit: Int.max) == Int.max)
    }

    @Test func belowHighWaterDoesNothing() {
        var policy = CBv2AllocatorGovernorPolicy(limits: governorLimits())
        let decision = policy.evaluate(
            nowNanos: 10,
            snapshot: governorSnapshot(
                active: 9_000, cache: 999, peak: 20_000, resources: 799, resourceLimit: 1000))
        #expect(decision == .none)
        #expect(decision.isNoop)
        #expect(policy.stats == CBv2AllocatorGovernorStats())
    }

    @Test func cacheHighWaterClearsCacheAndRespectsCooldown() {
        var policy = CBv2AllocatorGovernorPolicy(limits: governorLimits(cooldown: 100))
        let first = policy.evaluate(
            nowNanos: 50, snapshot: governorSnapshot(cache: 1_000))
        #expect(first.clearCache && first.cacheHighWater)
        #expect(!first.releaseRetainedSegments && !first.resourceHighWater && !first.retainedSweep)
        #expect(policy.stats.reclaimCount == 1)
        #expect(policy.stats.cacheReclaimCount == 1)
        #expect(policy.stats.lastReclaimNanos == 50)

        let suppressed = policy.evaluate(nowNanos: 149, snapshot: governorSnapshot(cache: 2_000))
        #expect(suppressed == .none)
        #expect(policy.stats.cooldownSuppressedCount == 1)
        #expect(policy.stats.reclaimCount == 1)

        let second = policy.evaluate(nowNanos: 150, snapshot: governorSnapshot(cache: 2_000))
        #expect(second.clearCache && second.cacheHighWater)
        #expect(policy.stats.reclaimCount == 2)
        #expect(policy.stats.cacheReclaimCount == 2)

        // Active/peak bytes are never a pressure signal, and a non-Metal
        // resource limit of 0 disables the count rule.
        let quiet = policy.evaluate(
            nowNanos: 1_000,
            snapshot: governorSnapshot(
                active: 1_000_000, cache: 0, peak: 1_000_000, resources: 900, resourceLimit: 0))
        #expect(quiet == .none)
        #expect(policy.stats.reclaimCount == 2)
    }

    @Test func resourceHighWaterClearsOnlyWhenCacheHasBuffers() {
        var policy = CBv2AllocatorGovernorPolicy(
            limits: governorLimits(cache: 1_000_000, percent: 80, cooldown: 0))
        let clear = policy.evaluate(
            nowNanos: 10,
            snapshot: governorSnapshot(cache: 64, resources: 800, resourceLimit: 1000))
        #expect(clear.clearCache && clear.resourceHighWater)
        #expect(!clear.cacheHighWater && !clear.releaseRetainedSegments && !clear.retainedSweep)
        #expect(policy.stats.reclaimCount == 1)
        #expect(policy.stats.resourceReclaimCount == 1)
        #expect(policy.stats.cacheReclaimCount == 0)

        var noopPolicy = CBv2AllocatorGovernorPolicy(
            limits: governorLimits(cache: 1_000_000, percent: 80, cooldown: 0))
        let allActive = noopPolicy.evaluate(
            nowNanos: 10,
            snapshot: governorSnapshot(cache: 0, resources: 900, resourceLimit: 1000))
        #expect(allActive == .none)
        #expect(noopPolicy.stats == CBv2AllocatorGovernorStats())

        let below = noopPolicy.evaluate(
            nowNanos: 11,
            snapshot: governorSnapshot(cache: 64, resources: 799, resourceLimit: 1000))
        #expect(below == .none)
    }

    @Test func pressureRequestsRetainedReleaseAndFollowUpSweepBypassesCooldown() {
        var policy = CBv2AllocatorGovernorPolicy(
            limits: governorLimits(cache: 1_000, percent: 80, cooldown: 1_000))
        let first = policy.evaluate(
            nowNanos: 10,
            snapshot: governorSnapshot(cache: 1_000, retained: 5_000))
        #expect(first.clearCache && first.releaseRetainedSegments)
        #expect(first.cacheHighWater && !first.resourceHighWater && !first.retainedSweep)
        #expect(policy.stats.releaseRetainedRequestCount == 1)
        #expect(policy.stats.pendingRetainedSweep)

        let waiting = policy.evaluate(
            nowNanos: 20, snapshot: governorSnapshot(cache: 100, retained: 5_000))
        #expect(waiting == .none)

        let sweep = policy.evaluate(
            nowNanos: 30, snapshot: governorSnapshot(cache: 900, retained: 2_000))
        #expect(sweep.clearCache && sweep.retainedSweep)
        #expect(!sweep.releaseRetainedSegments && !sweep.cacheHighWater)
        #expect(policy.stats.retainedSweepCount == 1)
        #expect(policy.stats.reclaimCount == 2)
        #expect(policy.stats.releaseRetainedRequestCount == 1)
        #expect(!policy.stats.pendingRetainedSweep)

        let after = policy.evaluate(
            nowNanos: 40, snapshot: governorSnapshot(cache: 900, retained: 2_000))
        #expect(after == .none)
        #expect(policy.stats.reclaimCount == 2)
    }

    @Test func growingRetainedBackingUpdatesFollowUpBaseline() {
        var policy = CBv2AllocatorGovernorPolicy(
            limits: governorLimits(cache: 1_000, cooldown: 1_000))
        _ = policy.evaluate(nowNanos: 10, snapshot: governorSnapshot(cache: 1_000, retained: 5_000))
        let grown = policy.evaluate(
            nowNanos: 20, snapshot: governorSnapshot(cache: 100, retained: 7_000))
        #expect(grown == .none)
        let stillWaiting = policy.evaluate(
            nowNanos: 30, snapshot: governorSnapshot(cache: 100, retained: 7_000))
        #expect(stillWaiting == .none)
        let sweep = policy.evaluate(
            nowNanos: 40, snapshot: governorSnapshot(cache: 100, retained: 4_000))
        #expect(sweep.clearCache && sweep.retainedSweep)
        #expect(policy.stats.retainedSweepCount == 1)
    }

    @Test func resourcePressureWithOnlyRetainedBackingRequestsReleaseThenSweeps() {
        var policy = CBv2AllocatorGovernorPolicy(
            limits: governorLimits(cache: 10_000, percent: 80, cooldown: 1_000))
        let release = policy.evaluate(
            nowNanos: 10,
            snapshot: governorSnapshot(
                cache: 0, resources: 900, resourceLimit: 1000, retained: 4_096))
        #expect(!release.clearCache && release.releaseRetainedSegments)
        #expect(release.resourceHighWater && !release.cacheHighWater)
        let sweep = policy.evaluate(
            nowNanos: 20,
            snapshot: governorSnapshot(
                cache: 2_048, resources: 700, resourceLimit: 1000, retained: 1_000))
        #expect(sweep.clearCache && sweep.retainedSweep)
        #expect(policy.stats.resourceReclaimCount == 1)
        #expect(policy.stats.retainedSweepCount == 1)
    }

    @Test func governorExecutorReleasesStepRootsBeforeSnapshotAndCallsHooksInOrder() {
        let recorder = GovernorHookRecorder(
            snapshot: governorSnapshot(cache: 1_000, retained: 4_096), now: 42)
        let governor = CBv2AllocatorGovernor(
            limits: governorLimits(cache: 1_000, cooldown: 100),
            hooks: CBv2AllocatorGovernor.Hooks(
                snapshot: {
                    recorder.recordSnapshot()
                    return recorder.currentSnapshot()
                },
                clearCache: { recorder.record("clearCache") },
                requestRetainedRelease: { recorder.record("requestRetainedRelease") },
                nowNanos: {
                    recorder.record("now")
                    return recorder.currentNow()
                }))
        let step = CBv2InFlightStep(
            assignments: [], participants: [], sampledRows: [],
            sampledTokens: nil, evalTargets: [MLXArray([Int32(1), Int32(2)])],
            wallStartedNanos: 0)
        #expect(step.retainedGraphRootCount == 1)
        recorder.watchedStep = step

        let decision = governor.afterStep(step)
        #expect(decision.clearCache && decision.releaseRetainedSegments)
        #expect(step.retainedGraphRootCount == 0)
        #expect(
            recorder.events == [
                "now", "snapshot(roots:0)", "requestRetainedRelease", "clearCache",
            ])
        #expect(governor.stats().reclaimCount == 1)
        #expect(governor.stats().releaseRetainedRequestCount == 1)

        // Inside the cooldown, a still-high cache runs no reclaim hook.
        let eventsBeforeSuppression = recorder.events
        recorder.set(snapshot: governorSnapshot(cache: 2_000, retained: 4_096), now: 50)
        recorder.watchedStep = nil
        let suppressed = governor.afterStep()
        #expect(suppressed == .none)
        #expect(recorder.events == eventsBeforeSuppression + ["now", "snapshot(roots:-1)"])
        #expect(governor.stats().cooldownSuppressedCount == 1)
    }

    @Test func stepGraphRootReleaseIsCompleteIdempotentAndKeepsNativeRootIDs() {
        let step = CBv2InFlightStep(
            assignments: [], participants: [], sampledRows: [],
            sampledTokens: nil, evalTargets: [MLXArray([Int32(1), Int32(2)])],
            wallStartedNanos: 0)
        step.sampledTokens = MLXArray([Int32(3)])
        step.sampledReadback = MLXArray([Int32(3), Int32(0)])
        step.constrainedRedraw = (
            logits: MLXArray([Float(1), Float(2)]),
            nonFinite: MLXArray([Int32(0), Int32(0)])
        )
        step.mtpRound = CBv2MTPRoundInFlight(
            verify: nil, seedRows: [], seedHidden: nil, seedPolicyTopTwoValues: nil,
            committedObservationRows: [], committedObservationArrays: [],
            prefillCarries: [], prefillCarryTopTwoValues: nil)
        step.mtpOrdinaryHistory = CBv2MTPOrdinaryDecodeHistory(
            tokens: MLXArray([Int32(1)]), hidden: MLXArray([Float(1)]),
            rows: [])
        step.nativeRootIDs = [11, 12]
        #expect(step.retainedGraphRootCount == 7)

        step.releaseRetainedGraphRoots()
        #expect(step.retainedGraphRootCount == 0)
        #expect(
            step.evalTargets.isEmpty && step.sampledTokens == nil && step.sampledReadback == nil)
        #expect(step.constrainedRedraw == nil && step.logprobSegments.isEmpty)
        #expect(step.logitDiagnostics.isEmpty && step.pagedAttentionWork == nil)
        #expect(step.nativePagedMTPWork == nil && step.attentionPacket == nil)
        #expect(step.attentionMetadata == nil && step.mtpRound == nil)
        #expect(step.mtpOrdinaryHistory == nil && step.mimoKeyRangeWork.isEmpty)
        #expect(step.nativeRootIDs == [11, 12])

        step.releaseRetainedGraphRoots()
        #expect(step.retainedGraphRootCount == 0)
        #expect(step.nativeRootIDs == [11, 12])
    }
}
