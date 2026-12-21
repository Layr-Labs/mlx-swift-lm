import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("CBv2 allocator cache and graph memory proof", .serialized, .tags(.integration))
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
            peakActiveBytes: UInt64(max(0, max(Memory.peakMemory, snapshot.activeMemory))),
            cacheLimitBytes: UInt64(max(0, Memory.cacheLimit)))
    }

    private func expectRejected(
        _ receipt: CBv2AllocatorGraphMemoryReceipt, _ label: String
    ) throws {
        do {
            let data = try receipt.jsonData()
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(data)
            Issue.record("expected receipt rejection: \(label)")
        } catch {
            #expect(true, "\(label): \(error)")
        }
    }

    private func liveFixtureSamples() -> [CBv2AllocatorMemorySample] {
        let limit = 1024 * mib
        let active = 100 * mib
        let peak = 180 * mib
        func sample(
            _ label: String, active: UInt64, cache: UInt64, peakActive: UInt64
        ) -> CBv2AllocatorMemorySample {
            .init(
                label: label, activeBytes: active, cacheBytes: cache, peakActiveBytes: peakActive,
                cacheLimitBytes: limit)
        }
        return [
            sample("baseline", active: active, cache: 0, peakActive: active),
            sample("afterFirstRequest", active: active, cache: 0, peakActive: 120 * mib),
            sample("afterRequest91", active: active, cache: 0, peakActive: 120 * mib),
            sample("afterRequest92", active: active, cache: 0, peakActive: 120 * mib),
            sample("afterRequest93", active: active, cache: 0, peakActive: 120 * mib),
            sample("beforeClear", active: active, cache: 64 * mib, peakActive: peak),
            sample("afterClear", active: active, cache: 8 * mib, peakActive: peak),
            sample("afterClearRequest", active: active, cache: 0, peakActive: peak),
            sample("beforeGraphProbe", active: active, cache: 0, peakActive: peak),
            sample("duringGraphProbe", active: 120 * mib, cache: 0, peakActive: peak),
            sample("afterGraphScope", active: 102 * mib, cache: 16 * mib, peakActive: peak),
            sample("afterGraphClear", active: 102 * mib, cache: 0, peakActive: peak),
        ]
    }

    @Test func modelConservesActiveCacheAndPeak() throws {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 100)
        try model.allocate(60, category: .weights)
        try model.allocate(40, category: .scratch)
        #expect(model.activeBytes == 100 && model.cacheBytes == 0)
        #expect(model.peakActiveBytes == 100 && model.peakTotalBytes == 100)

        let scratchAdmitted = try model.release(40, category: .scratch)
        #expect(scratchAdmitted == 40)
        #expect(model.activeBytes == 60 && model.cacheBytes == 40)
        try model.allocate(50, category: .graphRoot)
        #expect(model.activeBytes == 110 && model.graphRootBytes == 50)
        #expect(model.peakActiveBytes == 110 && model.peakTotalBytes == 150)
        #expect(try model.categories.checkedTotalBytes() == model.activeBytes)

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

        try model.allocate(80, category: .kv)
        let kvAdmitted = try model.release(80, category: .kv)
        #expect(kvAdmitted == 80)
        let shrinkDropped = try model.setCacheLimit(20)
        #expect(shrinkDropped == 60 && model.cacheBytes == 20)
        let growDropped = try model.setCacheLimit(200)
        #expect(growDropped == 0 && model.cacheBytes == 20)
        #expect(model.cacheLimitBytes == 200)
        let sample = model.snapshot(label: "final")
        #expect(CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(sample).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.activeConserved(sample).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.sampleBounds(sample).passed)
        #expect(model.peakActiveBytes == 110)
    }

    @Test func releaseUnderflowAndOverflowAreRejected() {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 8)
        do {
            try model.allocate(10, category: .scratch)
            _ = try model.release(11, category: .scratch)
            Issue.record("expected release underflow")
        } catch let error as CBv2AllocatorGraphMemoryError {
            #expect(error == .underflow(category: .scratch, requested: 11, available: 10))
        } catch {
            Issue.record("unexpected error \(error)")
        }
        #expect(model.activeBytes == 10 && model.cacheBytes == 0)

        var overflowModel = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
        do {
            try overflowModel.allocate(
                CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes + 1, category: .weights)
            Issue.record("expected implausible allocation rejection")
        } catch let error as CBv2AllocatorGraphMemoryError {
            guard case .implausibleBytes = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        } catch {
            Issue.record("unexpected error \(error)")
        }
        let categories = CBv2AllocatorMemoryCategories(
            weightsBytes: UInt64.max, kvBytes: 1, graphRootBytes: 0, scratchBytes: 0)
        var sample = CBv2AllocatorMemorySample(
            label: "overflow", activeBytes: 0, cacheBytes: 0, peakActiveBytes: 0,
            cacheLimitBytes: 0, categories: categories)
        #expect(!CBv2AllocatorGraphMemoryVerifier.activeConserved(sample).passed)
        #expect(!CBv2AllocatorGraphMemoryVerifier.sampleBounds(sample).passed)
        sample.activeBytes = 1
        sample.peakActiveBytes = 0
        #expect(!CBv2AllocatorGraphMemoryVerifier.sampleBounds(sample).passed)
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
                "shared_cache_clear_blocked_by_active_peer",
                "retained_kv_release_reclaimed_by_second_clear",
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

        let shared = try #require(byName["shared_cache_clear_blocked_by_active_peer"])
        #expect(shared.measurements["cacheWhilePeerActiveBytes"] == 48 * mib)
        #expect(shared.measurements["clearWhilePeerActiveDroppedBytes"] == 0)
        #expect(shared.measurements["cacheBeforeClearBytes"] == 64 * mib)
        #expect(shared.measurements["reclaimedBytes"] == 64 * mib)
        #expect(shared.measurements["secondClearDroppedBytes"] == 0)
        #expect(shared.measurements["idleActiveBytes"] == 512 * mib)

        let retained = try #require(byName["retained_kv_release_reclaimed_by_second_clear"])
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
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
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

    @Test func verifierRejectsCorruptedSamples() throws {
        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 64)
        try model.allocate(100, category: .weights)
        try model.allocate(32, category: .graphRoot)
        let good = model.snapshot(label: "good")
        #expect(CBv2AllocatorGraphMemoryVerifier.activeConserved(good).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.sampleBounds(good).passed)
        #expect(CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(good).passed == false)

        var badCategories = good
        badCategories.activeBytes = 1
        #expect(!CBv2AllocatorGraphMemoryVerifier.activeConserved(badCategories).passed)

        var overLimit = good
        overLimit.cacheBytes = 65
        #expect(!CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(overLimit).passed)

        var before = model.snapshot(label: "before")
        before.cacheBytes = 40
        before.categories = .init(weightsBytes: 0, kvBytes: 0, graphRootBytes: 0, scratchBytes: 0)
        before.activeBytes = 0
        var after = before
        after.activeBytes = 1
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

    @Test func receiptValidationRejectsTamperedAndForgedReceipts() throws {
        let receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
        var tamperedMeasurement = receipt
        tamperedMeasurement.scenarios[0].measurements["reclaimedBytes"] = 1
        try expectRejected(tamperedMeasurement, "tampered measurement")
        var tamperedSample = receipt
        tamperedSample.scenarios[0].samples[0].activeBytes = 0
        try expectRejected(tamperedSample, "tampered sample")
        var tamperedCheck = receipt
        tamperedCheck.scenarios[0].checks[0].detail = "injected"
        try expectRejected(tamperedCheck, "tampered check detail")
        var dropped = receipt
        dropped.scenarios = [dropped.scenarios[0]]
        try expectRejected(dropped, "dropped scenarios")
        var duplicated = receipt
        duplicated.scenarios += duplicated.scenarios
        try expectRejected(duplicated, "duplicate scenarios")
        var forgedGPU = receipt
        forgedGPU.provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
        for index in forgedGPU.scenarios.indices {
            forgedGPU.scenarios[index].provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
        }
        try expectRejected(forgedGPU, "forged gpu provenance")
        var forgedSingle = receipt
        forgedSingle.provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
        forgedSingle.scenarios = [forgedSingle.scenarios[0]]
        forgedSingle.scenarios[0].provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
        try expectRejected(forgedSingle, "forged single scenario gpu")
        let fabricated = CBv2AllocatorGraphMemoryReceipt(
            provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
            scenarios: [
                .init(
                    name: "forged", provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
                    summary: "made up", samples: [],
                    checks: [.init(name: "forged.check", passed: true, detail: "made up")])
            ])
        try expectRejected(fabricated, "fabricated minimal")
        var absurd = receipt
        absurd.scenarios[0].samples[0].activeBytes = UInt64.max
        absurd.scenarios[0].samples[0].cacheLimitBytes = UInt64.max
        try expectRejected(absurd, "absurd UInt64")
        var object = try #require(
            try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any])
        object["passed"] = false
        let passedFalse = try JSONSerialization.data(withJSONObject: object)
        do {
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(passedFalse)
            Issue.record("expected encoded passed=false rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
            #expect(error == .inconsistentPassed("receipt"))
        }
        var extraKey = try #require(
            try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any])
        extraKey["followed_by"] = "not canonical extra key"
        let extraKeyData = try JSONSerialization.data(withJSONObject: extraKey)
        do {
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(extraKeyData)
            Issue.record("expected extra-key rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
            guard case .validationFailed = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        }
        var omittedPassed = try #require(
            try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any])
        omittedPassed.removeValue(forKey: "passed")
        let omittedData = try JSONSerialization.data(withJSONObject: omittedPassed)
        do {
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(omittedData)
            Issue.record("expected omitted-passed rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
            guard case .validationFailed = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        }
        var omittedScenarioPassed = try #require(
            try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any])
        var scenarioObjects = try #require(omittedScenarioPassed["scenarios"] as? [[String: Any]])
        scenarioObjects[0].removeValue(forKey: "passed")
        omittedScenarioPassed["scenarios"] = scenarioObjects
        let omittedScenarioData = try JSONSerialization.data(withJSONObject: omittedScenarioPassed)
        do {
            _ = try CBv2AllocatorGraphMemoryReceipt.decode(omittedScenarioData)
            Issue.record("expected scenario omitted-passed rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
            guard case .validationFailed = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        }
    }

    @Test func liveReceiptContractRebuildsAndRejectsTampering() throws {
        let samples = liveFixtureSamples()
        let receipt = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
            samples: samples, tokenDigests: (first: 42, last: 42, afterClear: 42))
        #expect(receipt.passed)
        let data = try receipt.jsonData()
        let decoded = try CBv2AllocatorGraphMemoryReceipt.decode(data)
        #expect(decoded == receipt)
        let checkNames = Set(try #require(receipt.scenarios.first).checks.map(\.name))
        for label in ["afterRequest91", "afterRequest92", "afterRequest93", "beforeClear"] {
            #expect(checkNames.contains("\(label).activeWithinTolerance"), "\(label)")
            #expect(checkNames.contains("\(label).peakBounded"), "\(label)")
        }
        #expect(checkNames.contains("baseline.peakBounded"))
        #expect(checkNames.contains("cacheLimit.consistentAcrossSamples"))
        var sampleTamper = receipt
        sampleTamper.scenarios[0].samples[5].cacheBytes = 32 * mib
        try expectRejected(sampleTamper, "live sample rebuild mismatch")
        for index in [2, 3] {
            var activeTamper = receipt
            activeTamper.scenarios[0].samples[index].activeBytes = 1 << 40
            activeTamper.scenarios[0].samples[index].peakActiveBytes = 1 << 40
            try expectRejected(activeTamper, "live sample \(index) active 1 TiB")
            var peakTamper = receipt
            peakTamper.scenarios[0].samples[index].peakActiveBytes = 1 << 46
            try expectRejected(peakTamper, "live sample \(index) peak 64 TiB")
        }
        var baselinePeak = receipt
        baselinePeak.scenarios[0].samples[0].peakActiveBytes = 1 << 46
        try expectRejected(baselinePeak, "live baseline peak 64 TiB")
        var cacheLimitTamper = receipt
        cacheLimitTamper.scenarios[0].samples[2].cacheLimitBytes = 512 * mib
        try expectRejected(cacheLimitTamper, "live sample cache limit tamper")
        var cacheTamper = receipt
        cacheTamper.scenarios[0].samples[2].cacheBytes = 1
        try expectRejected(cacheTamper, "live sample cache tamper")
        var measurementTamper = receipt
        measurementTamper.scenarios[0].measurements["beforeClearCacheBytes"] = 64 * mib + 1
        try expectRejected(measurementTamper, "live measurement tamper")
        var digestTamper = receipt
        digestTamper.scenarios[0].measurements["tokenDigestLast"] = 43
        try expectRejected(digestTamper, "live digest mismatch")
        var wrongProvenance = receipt
        wrongProvenance.provenance = CBv2AllocatorGraphMemoryProof.deterministicProvenance
        try expectRejected(wrongProvenance, "live wrong provenance")
        var badCache = samples
        badCache[5].cacheBytes = badCache[5].cacheLimitBytes + 1
        do {
            _ = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
                samples: badCache, tokenDigests: (first: 1, last: 1, afterClear: 1))
            Issue.record("expected cache over limit rejection")
        } catch let error as CBv2AllocatorGraphMemoryReceiptError {
            guard case .validationFailed = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        }
        var absurdSample = samples
        absurdSample[0].activeBytes = UInt64.max
        do {
            _ = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
                samples: absurdSample, tokenDigests: (first: 1, last: 1, afterClear: 1))
            Issue.record("expected absurd sample rejection")
        } catch let error as CBv2AllocatorGraphMemoryError {
            guard case .implausibleBytes = error else {
                Issue.record("unexpected error \(error)")
                return
            }
        }
    }

    /// GPU lane only; run alone with the repo's xcodebuild test command and
    /// `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`.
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
        var samplesByLabel: [String: CBv2AllocatorMemorySample] = [
            "afterRequest91": afterFirstRequest, "afterRequest92": afterFirstRequest,
            "afterRequest93": afterFirstRequest,
        ]
        for id in UInt64(91) ..< 94 {
            lastTokens = await cbv2SchedCollect(try engine.submit(request(id, tokens: 12))).tokens
            StreamOrDevice.default.stream.synchronize()
            samplesByLabel["afterRequest\(id)"] = liveSample("afterRequest\(id)")
        }

        let seeded = Int(CBv2AllocatorGraphMemoryLiveProof.seededTempBytes)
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
        let afterClearRequest = liveSample("afterClearRequest")

        let beforeGraphProbe = liveSample("beforeGraphProbe")
        var duringGraphProbe = beforeGraphProbe
        let graphCount = Int(CBv2AllocatorGraphMemoryLiveProof.graphProbeBytes)
        do {
            let input = MLXArray.ones([graphCount], dtype: .uint8)
            eval(input)
            let lazy = input + 1
            withExtendedLifetime(lazy) {
                StreamOrDevice.default.stream.synchronize()
                duringGraphProbe = liveSample("duringGraphProbe")
            }
        }
        StreamOrDevice.default.stream.synchronize()
        let afterGraphScope = liveSample("afterGraphScope")
        Memory.clearCache()
        StreamOrDevice.default.stream.synchronize()
        let afterGraphClear = liveSample("afterGraphClear")

        let samples = [
            baseline, afterFirstRequest,
            samplesByLabel["afterRequest91"] ?? afterFirstRequest,
            samplesByLabel["afterRequest92"] ?? afterFirstRequest,
            samplesByLabel["afterRequest93"] ?? afterFirstRequest,
            beforeClear, afterClear, afterClearRequest, beforeGraphProbe, duringGraphProbe,
            afterGraphScope, afterGraphClear,
        ]
        let receipt = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
            samples: samples,
            tokenDigests: (
                first: CBv2AllocatorGraphMemoryLiveProof.tokenDigest(firstTokens),
                last: CBv2AllocatorGraphMemoryLiveProof.tokenDigest(lastTokens),
                afterClear: CBv2AllocatorGraphMemoryLiveProof.tokenDigest(afterClearTokens)
            ))
        try receipt.validate()
        if let path = ProcessInfo.processInfo.environment["DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH"],
            !path.isEmpty
        {
            let url = URL(fileURLWithPath: path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try receipt.jsonData().write(to: url, options: .atomic)
        }
        for check in try #require(receipt.scenarios.first).checks {
            #expect(check.passed, "\(check.name): \(check.detail)")
        }
        #expect(receipt.passed, "\(receipt.failedChecks)")
        await engine.shutdown()
    }
}
