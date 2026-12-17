import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

private final class AllocatorTrimCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    var count: Int { lock.withLock { value } }
    func record() { lock.withLock { value += 1 } }
}

/// `CBv2IdleAllocatorCacheTrimConfig` / the process-wide idle tracker: default
/// off, trims only after every registered CBv2 engine has been idle for the
/// delay, once per continuous all-idle span, and resets when work returns.
@Suite("CBv2 idle allocator cache trim", .serialized)
struct CBv2IdleAllocatorCacheTrimTests {
    private func engine(seed: UInt64) throws -> EngineV2 {
        let model = TinyTestModel.make(seed: seed, headDim: 64, fullAttentionOnly: true)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        let kinds = model.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        return EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: seed),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 8, maxWaiting: 4, enablePrefixCache: false))
    }

    private func request(_ id: UInt64, tokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: [3, 1, 4, 1, 5, 9, 2, 6],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: tokens,
            prefixCacheEnabled: false)
    }

    private func sleep(milliseconds: UInt64) async throws {
        try await Task.sleep(nanoseconds: milliseconds * 1_000_000)
    }

    @Test func switchDefaultsOnAndHonorsKillSwitch() {
        let key = CBv2IdleAllocatorCacheTrimConfig.environmentKey
        #expect(CBv2IdleAllocatorCacheTrimConfig.enabled(environment: [:]))
        for value in ["", "   ", "1", "true", "yes", "on", " TRUE ", "On\n"] {
            #expect(
                CBv2IdleAllocatorCacheTrimConfig.enabled(environment: [key: value]),
                "\(value)")
        }
        for value in ["0", "false", "no", "off", " FALSE ", "Off\n"] {
            #expect(
                !CBv2IdleAllocatorCacheTrimConfig.enabled(environment: [key: value]),
                "\(value)")
        }
    }

    @Test func ledgerWaitsForWholeProcessIdleAndTrimsOncePerIdleSpan() {
        let aObject = NSObject()
        let bObject = NSObject()
        let a = ObjectIdentifier(aObject)
        let b = ObjectIdentifier(bObject)
        var ledger = CBv2IdleAllocatorCacheTrimLedger()
        let delay: UInt64 = 5_000_000_000
        ledger.register(a, nowNanos: 1_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 5_999_999_999, delayNanos: delay) == .notDue)
        #expect(ledger.claim(for: a, nowNanos: 6_000_000_000, delayNanos: delay) == .claimed)
        #expect(
            ledger.decision(for: a, nowNanos: 6_000_000_001, delayNanos: delay)
                == .alreadyClaimed)

        // A busy engine, or a second engine joining after a trim, restarts the span.
        ledger.register(b, nowNanos: 6_100_000_000)
        ledger.markBusy(a, nowNanos: 6_200_000_000)
        #expect(ledger.decision(for: b, nowNanos: 11_000_000_000, delayNanos: delay) == .notDue)
        ledger.markIdle(a, nowNanos: 12_000_000_000)
        #expect(ledger.decision(for: b, nowNanos: 16_999_999_999, delayNanos: delay) == .notDue)
        #expect(ledger.claim(for: b, nowNanos: 17_000_000_000, delayNanos: delay) == .claimed)
        #expect(
            ledger.decision(for: a, nowNanos: 17_000_000_001, delayNanos: delay)
                == .alreadyClaimed)

        // A busy engine in the process holds back every idle engine's trim.
        ledger.markBusy(b, nowNanos: 18_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 25_000_000_000, delayNanos: delay) == .notDue)
        ledger.markBusy(a, nowNanos: 25_000_000_000)
        ledger.unregister(b, nowNanos: 26_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 30_999_999_999, delayNanos: delay) == .notDue)
        ledger.markIdle(a, nowNanos: 30_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 34_999_999_999, delayNanos: delay) == .notDue)
        #expect(ledger.claim(for: a, nowNanos: 35_000_000_000, delayNanos: delay) == .claimed)
    }

    @Test func releasedBuffersStartAFreshIdleWindow() {
        let aObject = NSObject()
        let a = ObjectIdentifier(aObject)
        var ledger = CBv2IdleAllocatorCacheTrimLedger()
        let delay: UInt64 = 5_000_000_000
        ledger.register(a, nowNanos: 1_000_000_000)
        #expect(ledger.claim(for: a, nowNanos: 6_000_000_000, delayNanos: delay) == .claimed)

        // Retained KV segments released at 30 s add buffers during an
        // already-trimmed span: wait a fresh delay, then trim once more.
        ledger.resetIdleSpan(nowNanos: 30_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 34_999_999_999, delayNanos: delay) == .notDue)
        #expect(ledger.claim(for: a, nowNanos: 35_000_000_000, delayNanos: delay) == .claimed)
        #expect(
            ledger.decision(for: a, nowNanos: 40_000_000_000, delayNanos: delay)
                == .alreadyClaimed)

        // A release while another engine is busy does not arm a trim.
        let bObject = NSObject()
        let b = ObjectIdentifier(bObject)
        ledger.register(b, nowNanos: 40_000_000_000)
        ledger.markBusy(b, nowNanos: 40_100_000_000)
        ledger.resetIdleSpan(nowNanos: 41_000_000_000)
        ledger.markIdle(a, nowNanos: 41_000_000_000)
        ledger.markIdle(b, nowNanos: 42_000_000_000)
        #expect(ledger.decision(for: a, nowNanos: 46_999_999_999, delayNanos: delay) == .notDue)
        #expect(ledger.claim(for: a, nowNanos: 47_000_000_000, delayNanos: delay) == .claimed)
    }

    @Test func defaultOnArmsIdleTrimAndKillSwitchDisablesIt() async throws {
        let engine = try engine(seed: 0x4EA5)
        #expect(
            engine.loopForTesting.onEngineQueueSync {
                engine.loopForTesting.idleAllocatorCacheTrimNanos
                    == CBv2IdleAllocatorCacheTrimConfig.idleDelayNanoseconds
            })
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.idleAllocatorCacheTrimNanos = 0
            engine.loopForTesting.unregisterIdleAllocatorCacheTrim()
        }
        let collected = await cbv2SchedCollect(try engine.submit(request(5, tokens: 8)))
        #expect(collected.finishReason == .length)
        try await sleep(milliseconds: 250)
        #expect(engine.loopForTesting.idleAllocatorCacheTrimCountForTesting == 0)
        await engine.shutdown()
    }

    /// One trim after a whole-process idle span; a later request resets the
    /// latch so a fresh idle span trims again; extra idle rechecks do not.
    @Test func idleTrimsOncePerSpanAndKeepsTokensIdentical() async throws {
        var tokens: [[[Int]]] = []
        for on in [false, true] {
            let counter = AllocatorTrimCounter()
            let engine = try engine(seed: 0x4EA6)
            if on {
                engine.loopForTesting.installIdleAllocatorCacheTrimForTesting(
                    delayNanoseconds: 100_000_000
                ) { counter.record() }
            } else {
                engine.loopForTesting.onEngineQueueSync {
                    engine.loopForTesting.idleAllocatorCacheTrimNanos = 0
                    engine.loopForTesting.unregisterIdleAllocatorCacheTrim()
                }
            }
            var generated: [[Int]] = []
            for id in UInt64(0) ..< 3 {
                if on, id > 0 { try await sleep(milliseconds: 250) }
                generated.append(
                    await cbv2SchedCollect(try engine.submit(request(20 + id, tokens: 12)))
                        .tokens)
            }
            try await sleep(milliseconds: 280)
            if on {
                let performed = engine.loopForTesting.idleAllocatorCacheTrimCountForTesting
                #expect(performed == counter.count)
                #expect(performed >= 2, "\(performed) trims across three idle gaps")
                let settled = counter.count
                try await sleep(milliseconds: 150)
                #expect(counter.count == settled, "repeated idle rechecks must not re-trim")
            } else {
                #expect(counter.count == 0)
                #expect(engine.loopForTesting.idleAllocatorCacheTrimCountForTesting == 0)
            }
            await engine.shutdown()
            tokens.append(generated)
        }
        #expect(tokens[0] == tokens[1])
    }

    /// Co-residency: an idle engine does not flush the shared MLX buffer cache
    /// while a sibling CBv2 engine has queued or running work; once both idle,
    /// exactly one engine claims the trim.
    @Test func coResidentBusyEngineHoldsBackTheTrim() async throws {
        let busy = try engine(seed: 0x4EA7)
        let peer = try engine(seed: 0x4EA8)
        let busyCounter = AllocatorTrimCounter()
        let peerCounter = AllocatorTrimCounter()
        busy.loopForTesting.installIdleAllocatorCacheTrimForTesting(delayNanoseconds: 500_000_000) {
            busyCounter.record()
        }
        peer.loopForTesting.installIdleAllocatorCacheTrimForTesting(delayNanoseconds: 500_000_000) {
            peerCounter.record()
        }
        busy.loopForTesting.onEngineQueueSync {
            busy.loopForTesting.suspendStepExecutionAtCountForTesting = 0
        }
        let stream = try busy.submit(request(41, tokens: 10))
        try await sleep(milliseconds: 600)
        #expect(busy.loopForTesting.onEngineQueueSync { busy.loopForTesting.scheduler.hasWork })
        #expect(busyCounter.count == 0 && peerCounter.count == 0)

        busy.loopForTesting.onEngineQueueSync {
            busy.loopForTesting.suspendStepExecutionAtCountForTesting = nil
        }
        _ = await cbv2SchedCollect(stream)
        try await sleep(milliseconds: 600)
        #expect(busyCounter.count + peerCounter.count == 1)
        await busy.shutdown()
        await peer.shutdown()
    }

    /// Memory proof (GPU-only, run alone with
    /// `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`): a freed large buffer remains
    /// in `Memory.cacheMemory` until the idle trim clears it; active memory
    /// does not grow and greedy tokens are unchanged.
    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1",
            "Set DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 and run this allocator check alone"))
    func idleTrimReleasesFreedBufferCache() async throws {
        let engine = try engine(seed: 0x4EA9)
        let expected = await cbv2SchedCollect(try engine.submit(request(70, tokens: 10))).tokens
        let seeded = 64 * 1024 * 1024
        do {
            let buffer = MLXArray.zeros([seeded], dtype: .uint8) + 1
            eval(buffer)
            StreamOrDevice.default.stream.synchronize()
        }
        StreamOrDevice.default.stream.synchronize()
        let before = Memory.snapshot()
        #expect(before.cacheMemory >= seeded / 4, "cacheMemory \(before.cacheMemory)")
        let counter = AllocatorTrimCounter()
        engine.loopForTesting.installIdleAllocatorCacheTrimForTesting(
            delayNanoseconds: 100_000_000
        ) {
            StreamOrDevice.default.stream.synchronize()
            Memory.clearCache()
            counter.record()
        }
        try await sleep(milliseconds: 300)
        let after = Memory.snapshot()
        #expect(counter.count == 1)
        #expect(
            after.cacheMemory < before.cacheMemory / 2,
            "cacheMemory \(before.cacheMemory) -> \(after.cacheMemory)")
        #expect(after.activeMemory <= before.activeMemory)
        let again = await cbv2SchedCollect(try engine.submit(request(70, tokens: 10))).tokens
        #expect(again == expected)
        await engine.shutdown()
    }
}
