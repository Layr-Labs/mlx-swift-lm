import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("CBv2 allocator cache and graph memory proof", .serialized)
struct CBv2AllocatorGraphMemoryProofTests {
    private let mib: UInt64 = 1 << 20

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

    private func liveSample(_ label: String) -> CBv2AllocatorMemorySample {
        let snapshot = Memory.snapshot()
        return CBv2AllocatorMemorySample(
            label: label,
            activeBytes: UInt64(max(0, snapshot.activeMemory)),
            cacheBytes: UInt64(max(0, snapshot.cacheMemory)),
            peakActiveBytes: UInt64(max(0, Memory.peakMemory)),
            cacheLimitBytes: UInt64(max(0, Memory.cacheLimit)))
    }

    @Test func modelConservesActiveCacheAndPeak() throws {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 100)
        model.allocate(60, category: .weights)
        model.allocate(40, category: .scratch)
        #expect(model.activeBytes == 100 && model.cacheBytes == 0)
        #expect(model.peakActiveBytes == 100 && model.peakTotalBytes == 100)

        let scratchAdmitted = try model.release(40, category: .scratch)
        #expect(scratchAdmitted == 40)
        #expect(model.activeBytes == 60 && model.cacheBytes == 40)
        model.allocate(50, category: .graphRoot)
        #expect(model.activeBytes == 110 && model.graphRootBytes == 50)
        #expect(model.peakActiveBytes == 110 && model.peakTotalBytes == 150)
        #expect(model.categories.totalBytes == model.activeBytes)

        // Cache headroom is 60: the graph release fits, the weight release
        // fills only the remaining 10 and returns 50 immediately.
        let graphAdmitted = try model.release(50, category: .graphRoot)
        #expect(graphAdmitted == 50)
        #expect(model.cacheBytes == 90)
        let weightAdmitted = try model.release(60, category: .weights)
        #expect(weightAdmitted == 10)
        #expect(model.activeBytes == 0 && model.cacheBytes == 100)
        #expect(model.clearCache() == 100 && model.cacheBytes == 0)
        #expect(model.peakActiveBytes == 110 && model.peakTotalBytes == 150)

        model.allocate(80, category: .kv)
        let kvAdmitted = try model.release(80, category: .kv)
        #expect(kvAdmitted == 80)
        #expect(model.setCacheLimit(20) == 60 && model.cacheBytes == 20)
        #expect(model.setCacheLimit(200) == 0 && model.cacheBytes == 20)
        #expect(model.cacheLimitBytes == 200)
        let sample = model.snapshot(label: "final")
        #expect(CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(sample).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.activeConserved(sample).passed)
        #expect(model.peakActiveBytes == 110)
    }

    @Test func releaseUnderflowIsRejected() {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 8)
        model.allocate(10, category: .scratch)
        do {
            _ = try model.release(11, category: .scratch)
            Issue.record("expected release underflow")
        } catch let error as CBv2AllocatorGraphMemoryModel.ModelError {
            #expect(error == .underflow(category: .scratch, requested: 11, available: 10))
        } catch {
            Issue.record("unexpected error \(error)")
        }
        #expect(model.activeBytes == 10 && model.cacheBytes == 0)
    }

    @Test func standardReceiptPassesWithExactModelNumbers() throws {
        let receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        #expect(receipt.schema == CBv2AllocatorGraphMemoryReceipt.schema)
        #expect(receipt.provenance == CBv2AllocatorGraphMemoryProof.deterministicProvenance)
        #expect(receipt.passed, "\(receipt.failedChecks)")
        #expect(receipt.failedChecks.isEmpty)
        #expect(
            receipt.scenarios.map(\.name) == [
                "idle_cache_trim_reclaims_only_freed_buffers",
                "unevaluated_lazy_graph_growth_is_detected",
                "coresident_busy_engine_holds_back_idle_trim",
                "retained_kv_release_rearms_trim_window",
                "cache_limit_bounds_reusable_buffers",
            ])
        for scenario in receipt.scenarios {
            #expect(scenario.passed, "\(scenario.name)")
            #expect(scenario.provenance == CBv2AllocatorGraphMemoryProof.deterministicProvenance)
            #expect(!scenario.checks.isEmpty && !scenario.samples.isEmpty)
        }
        let byName = Dictionary(uniqueKeysWithValues: receipt.scenarios.map { ($0.name, $0) })

        let trim = try #require(byName["idle_cache_trim_reclaims_only_freed_buffers"])
        #expect(trim.measurements["parentIdleCacheBytes"] == 96 * mib)
        #expect(trim.measurements["trimmedIdleCacheBytes"] == 0)
        #expect(trim.measurements["reclaimedBytes"] == 96 * mib)
        #expect(trim.measurements["idleActiveBytes"] == 512 * mib)
        #expect(trim.measurements["peakActiveBytes"] == 584 * mib)

        let graph = try #require(byName["unevaluated_lazy_graph_growth_is_detected"])
        #expect(graph.measurements["boundedIdleActiveBytes"] == 288 * mib)
        #expect(graph.measurements["boundedPeakActiveBytes"] == 304 * mib)
        #expect(graph.measurements["lazyIdleGraphRootBytes"] == 128 * mib)
        #expect(graph.measurements["lazyActiveGrowthBytes"] == 128 * mib)
        #expect(graph.measurements["lazyIdleActiveBytes"] == 416 * mib)

        let coresident = try #require(byName["coresident_busy_engine_holds_back_idle_trim"])
        #expect(coresident.measurements["cacheWhileSiblingBusyBytes"] == 48 * mib)
        #expect(coresident.measurements["cacheBeforeTrimBytes"] == 56 * mib)
        #expect(coresident.measurements["reclaimedBytes"] == 56 * mib)
        #expect(coresident.measurements["secondTrimDroppedBytes"] == 0)
        #expect(coresident.measurements["idleActiveBytes"] == 512 * mib)

        let retained = try #require(byName["retained_kv_release_rearms_trim_window"])
        #expect(retained.measurements["firstTrimDroppedBytes"] == 0)
        #expect(retained.measurements["retainedReleaseBytes"] == 48 * mib)
        #expect(retained.measurements["resetWindowTrimDroppedBytes"] == 48 * mib)
        #expect(retained.measurements["cacheAfterSecondTrimBytes"] == 0)
        #expect(retained.measurements["idleActiveBytes"] == 512 * mib)

        let limit = try #require(byName["cache_limit_bounds_reusable_buffers"])
        #expect(limit.measurements["admittedBytes"] == 64 * mib)
        #expect(limit.measurements["immediateReturnedBytes"] == 32 * mib)
        #expect(limit.measurements["shrinkDroppedBytes"] == 48 * mib)
        #expect(limit.measurements["clearDroppedBytes"] == 16 * mib)
        #expect(limit.measurements["peakActiveBytes"] == 160 * mib)
        #expect(limit.measurements["finalActiveBytes"] == 128 * mib)
    }

    @Test func receiptJSONIsDeterministicAndRoundTrips() throws {
        let receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        let first = try receipt.jsonData()
        let second = try receipt.jsonData()
        #expect(first == second)
        let decoded = try CBv2AllocatorGraphMemoryReceipt.decode(first)
        #expect(decoded == receipt)
        let decodedString = try decoded.jsonString()
        let receiptString = try receipt.jsonString()
        #expect(decodedString == receiptString)
        let compactString = try receipt.jsonString(pretty: false)
        #expect(compactString.contains(CBv2AllocatorGraphMemoryReceipt.schema))

        var tampered = receipt
        tampered.schema = "darkbloom.cbv2.allocator-graph-memory-proof.v0"
        let data = try JSONEncoder().encode(tampered)
        do {
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(data)
            Issue.record("expected schema rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceipt.ReceiptError {
            #expect(
                error
                    == .unsupportedSchema("darkbloom.cbv2.allocator-graph-memory-proof.v0"))
        }
    }

    @Test func standardReceiptIsReproducible() throws {
        let first = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        let second = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        #expect(first == second)
        let firstData = try first.jsonData()
        let secondData = try second.jsonData()
        #expect(firstData == secondData)
    }

    @Test func verifierRejectsCorruptedSamples() {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 64)
        model.allocate(100, category: .weights)
        model.allocate(32, category: .graphRoot)
        let good = model.snapshot(label: "good")
        #expect(CBv2AllocatorGraphMemoryVerifier.activeConserved(good).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(good).passed == false)

        var badCategories = good
        badCategories.activeBytes = 1
        #expect(!CBv2AllocatorGraphMemoryVerifier.activeConserved(badCategories).passed)

        var overLimit = good
        overLimit.cacheBytes = 65
        #expect(!CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(overLimit).passed)

        var before = model.snapshot(label: "before")
        before.cacheBytes = 40
        var after = before
        after.activeBytes = before.activeBytes - 1
        #expect(
            !CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: before, after: after
            )
            .passed)
        after = before
        after.cacheBytes = 39
        #expect(
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: before, after: after, minimumReclaimedBytes: 1
            ).passed)
        #expect(
            !CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: before, after: after, minimumReclaimedBytes: 2
            ).passed)

        var noCategories = good
        noCategories.categories = nil
        #expect(!CBv2AllocatorGraphMemoryVerifier.activeConserved(noCategories).passed)
        #expect(!CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(noCategories).passed)

        var first = good
        first.activeBytes = 100
        var last = good
        last.activeBytes = 110
        #expect(
            !CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
                first: first, last: last, toleranceBytes: 9
            ).passed)
        #expect(
            CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
                first: first, last: last, toleranceBytes: 10
            ).passed)
    }

    @Test func receiptReportsFailedChecks() throws {
        var receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        receipt.scenarios[0].checks.append(
            .init(name: "injected.failure", passed: false, detail: "corrupted sample"))
        #expect(!receipt.passed)
        #expect(receipt.failedChecks.count == 1)
        #expect(receipt.failedChecks[0].contains("injected.failure"))
        #expect(!receipt.scenarios[0].passed)
    }

    /// GPU lane only; run alone with
    /// `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 swift test --filter CBv2AllocatorGraphMemoryProofTests`.
    /// Optional `DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH` writes the live JSON receipt.
    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1",
            "Set DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 and run this proof alone on a GPU lane"))
    func liveAllocatorAndGraphMemoryProof() async throws {
        let engine = try engine(seed: 0x4EAA)
        StreamOrDevice.default.stream.synchronize()
        Memory.clearCache()
        let previousPeak = Memory.peakMemory
        Memory.peakMemory = 0
        defer { Memory.peakMemory = previousPeak }
        let baseline = liveSample("baseline")
        let firstTokens = await cbv2SchedCollect(try engine.submit(request(90, tokens: 12))).tokens
        StreamOrDevice.default.stream.synchronize()
        let afterFirstRequest = liveSample("afterFirstRequest")

        var lastTokens = firstTokens
        var lastRequestSample = afterFirstRequest
        for id in UInt64(91) ..< 94 {
            lastTokens = await cbv2SchedCollect(try engine.submit(request(id, tokens: 12))).tokens
            StreamOrDevice.default.stream.synchronize()
            lastRequestSample = liveSample("afterRequest\(id)")
        }

        let seeded = 64 * 1024 * 1024
        do {
            let buffer = MLXArray.zeros([seeded], dtype: .uint8) + 1
            eval(buffer)
            StreamOrDevice.default.stream.synchronize()
        }
        let beforeClear = liveSample("beforeClear")
        Memory.clearCache()
        StreamOrDevice.default.stream.synchronize()
        let afterClear = liveSample("afterClear")
        let afterClearTokens = await cbv2SchedCollect(
            try engine.submit(request(94, tokens: 12))
        ).tokens
        StreamOrDevice.default.stream.synchronize()
        let finalSample = liveSample("afterClearRequest")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.check(
                "tokens.identicalAcrossRequests",
                lastTokens == firstTokens && afterClearTokens == firstTokens,
                "first \(firstTokens), last \(lastTokens), afterClear \(afterClearTokens)"),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(baseline),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(afterFirstRequest),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(lastRequestSample),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(beforeClear),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(afterClear),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(finalSample),
            CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
                first: afterFirstRequest, last: lastRequestSample, toleranceBytes: 8 * mib),
            CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
                first: afterFirstRequest, last: finalSample, toleranceBytes: 8 * mib),
            CBv2AllocatorGraphMemoryVerifier.check(
                "live.peakCoversActive",
                beforeClear.peakActiveBytes >= beforeClear.activeBytes,
                "peak \(beforeClear.peakActiveBytes) >= active \(beforeClear.activeBytes)"),
            CBv2AllocatorGraphMemoryVerifier.check(
                "live.tempBufferEnteredCache", beforeClear.cacheBytes >= seeded / 4,
                "cache \(beforeClear.cacheBytes) vs seeded \(seeded)"),
            CBv2AllocatorGraphMemoryVerifier.check(
                "clear.doesNotGrowActive",
                afterClear.activeBytes <= beforeClear.activeBytes
                    && finalSample.activeBytes <= beforeClear.activeBytes + 8 * mib,
                "active before \(beforeClear.activeBytes), after \(afterClear.activeBytes), final \(finalSample.activeBytes)"
            ),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: beforeClear, after: afterClear, minimumReclaimedBytes: seeded / 8),
        ]
        let scenario = CBv2AllocatorGraphMemoryScenario(
            name: "live_allocator_and_graph_memory",
            provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
            summary:
                "GPU-lane MLX snapshot proof: repeated greedy requests emit identical tokens with bounded active memory, a freed 64 MiB temporary enters the buffer cache, and clearCache reclaims it without growing active memory.",
            parameters: ["requests": 5, "tokensPerRequest": 12, "seededTempBytes": UInt64(seeded)],
            measurements: [
                "baselineActiveBytes": baseline.activeBytes,
                "afterFirstRequestActiveBytes": afterFirstRequest.activeBytes,
                "afterLastRequestActiveBytes": lastRequestSample.activeBytes,
                "beforeClearActiveBytes": beforeClear.activeBytes,
                "beforeClearCacheBytes": beforeClear.cacheBytes,
                "afterClearCacheBytes": afterClear.cacheBytes,
                "peakActiveBytes": beforeClear.peakActiveBytes,
            ],
            samples: [
                baseline, afterFirstRequest, lastRequestSample, beforeClear, afterClear,
                finalSample,
            ],
            checks: checks)
        let receipt = CBv2AllocatorGraphMemoryReceipt(
            provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance, scenarios: [scenario])
        if let path = ProcessInfo.processInfo.environment["DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH"],
            !path.isEmpty
        {
            let url = URL(fileURLWithPath: path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try receipt.jsonData().write(to: url, options: .atomic)
        }
        for check in checks {
            #expect(check.passed, "\(check.name): \(check.detail)")
        }
        #expect(receipt.passed, "\(receipt.failedChecks)")
        await engine.shutdown()
    }
}
