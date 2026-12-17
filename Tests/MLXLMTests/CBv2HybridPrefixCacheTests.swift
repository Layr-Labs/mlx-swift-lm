import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class CBv2HybridPrefixCacheTests: XCTestCase {
    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private func cache(bytes: Int = 4096, checkpoints: Int = 2, entries: Int = 4)
        -> CBv2HybridPrefixCache
    {
        .init(
            config: .init(
                maximumBytes: bytes, maximumEntries: entries,
                maximumCheckpointsPerRequest: checkpoints,
                modelID: "model", promptContractID: "template", buildID: "test-build"))
    }

    private func stage(_ cache: CBv2HybridPrefixCache, id: UInt64, position: Int) {
        let roots = cache.capture(
            requestID: .init(id), position: position, chunkSize: 4, spec: spec,
            layers: [0: .init(conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))])
        if !roots.isEmpty { asyncEval(roots) }
    }

    private func publish(
        _ cache: CBv2HybridPrefixCache, id: UInt64, tokens: [Int], salt: String?,
        backingBytes: Int = 256, receipt: UInt64? = nil
    ) async {
        let row = MLXArray.zeros([1, 1, tokens.count, 2])
        // Production gets evaluated KV from a retired row. Detach test KV
        // here too so the queue only waits on an immutable scheduled array.
        asyncEval(row)
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: salt,
                receiptID: receipt.map(CBv2RequestID.init),
                kv: [(keys: row, values: row, offset: tokens.count)], backingBytes: backingBytes
            ) { continuation.resume() }
        }
    }

    func testExactCheckpointScopeAndActualAdoptionAccounting() async throws {
        let cache = cache()
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        await publish(cache, id: 1, tokens: Array(0 ..< 12), salt: "tenant-a")
        XCTAssertNil(
            cache.lookup(tokens: Array(0 ..< 12), cacheSalt: "tenant-b", maximumChunkSize: 4))
        XCTAssertNil(
            cache.lookup(tokens: [0, 1, 2, 99, 4], cacheSalt: "tenant-a", maximumChunkSize: 4))
        let hit = try XCTUnwrap(
            cache.lookup(
                tokens: [0, 1, 2, 3, 20, 21], cacheSalt: "tenant-a", maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 4)
        XCTAssertEqual(cache.stats.adoptions, 0)
        cache.endAdoption(pin: hit.pin, tokensSaved: 4)
        XCTAssertEqual(cache.stats.adoptions, 1)
        XCTAssertEqual(cache.stats.tokensSaved, 4)
        // A complete repeated eight-token prompt still needs a live logit
        // token, so its latest eligible checkpoint is four, not eight.
        let repeatHit = try XCTUnwrap(
            cache.lookup(
                tokens: Array(0 ..< 8), cacheSalt: "tenant-a", maximumChunkSize: 4))
        XCTAssertEqual(repeatHit.checkpoint.position, 4)
        cache.endAdoption(pin: repeatHit.pin)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testPinnedStorageAndPublishingShareHardByteBudget() async throws {
        let cache = cache(bytes: 600)
        stage(cache, id: 1, position: 4)
        await publish(cache, id: 1, tokens: Array(0 ..< 8), salt: nil, backingBytes: 512)
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        stage(cache, id: 2, position: 4)
        XCTAssertLessThanOrEqual(cache.stats.retainedBytes, 600)
        await publish(cache, id: 2, tokens: Array(10 ..< 18), salt: nil, backingBytes: 512)
        XCTAssertEqual(cache.stats.entries, 1, "an in-use donor cannot fund another publication")
        XCTAssertGreaterThan(cache.stats.capacityRefusals, 0)
        XCTAssertLessThanOrEqual(cache.stats.retainedBytes, 600)
        cache.close()
        XCTAssertEqual(cache.stats.entries, 1, "close preserves the adoption pin")
        cache.endAdoption(pin: hit.pin)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testOversizedPagedDonorNeverGathersWithoutReservation() async {
        let cache = cache(bytes: 128)
        stage(cache, id: 1, position: 4)
        let done = expectation(description: "refusal drains staged roots")
        cache.publish(
            requestID: .init(1), tokens: Array(0 ..< 12), cacheSalt: nil,
            backingBytes: 256, requiresGather: true,
            kv: {
                XCTFail("unreserved gather")
                return nil
            }, completion: { done.fulfill() })
        await fulfillment(of: [done], timeout: 5)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        XCTAssertEqual(cache.stats.capacityRefusals, 1)
        XCTAssertEqual(cache.stats.entries, 0)
    }

    func testOversizedDonorCompactsBothExactEndpointsWithoutChangingKVBits() async throws {
        let cache = cache(bytes: 192)
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        let values: [Float] = [0, -0.0, 1, -1, .infinity, -.infinity, 2.5, -2.5]
        let data = Array(repeating: values, count: 3).flatMap { $0 }
        let row = MLXArray(data).reshaped([1, 1, 12, 2])
        asyncEval(row)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(1), tokens: Array(0 ..< 12), cacheSalt: "tenant",
                kv: [(keys: row, values: row, offset: 12)], backingBytes: row.nbytes * 2
            ) { done.resume() }
        }
        XCTAssertEqual(
            cache.stats.retainedBytes, 192, "128 compact KV bytes plus two 32-byte checkpoints")
        XCTAssertEqual(cache.stats.checkpoints, 2)
        XCTAssertEqual(cache.stats.kvCompactions, 1)
        XCTAssertEqual(cache.stats.kvCompactionBytes, 128)
        XCTAssertEqual(cache.stats.capacityRefusals, 0)
        let latest = try XCTUnwrap(
            cache.lookup(
                tokens: Array(0 ..< 12), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(latest.checkpoint.position, 8)
        XCTAssertEqual(latest.kvBackingBytes, 128)
        let copied = try XCTUnwrap(latest.kvPrefix[0])
        XCTAssertEqual(copied.keys.dtype, .float32)
        XCTAssertEqual(
            copied.keys.asArray(Float.self).map(\.bitPattern), data.prefix(16).map(\.bitPattern))
        XCTAssertEqual(
            copied.values.asArray(Float.self).map(\.bitPattern), data.prefix(16).map(\.bitPattern))
        cache.endAdoption(pin: latest.pin, tokensSaved: 8)
        let branch = try XCTUnwrap(
            cache.lookup(
                tokens: [0, 1, 2, 3, 99], cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(branch.checkpoint.position, 4)
        cache.endAdoption(pin: branch.pin, tokensSaved: 4)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testCompactionKeepsEarlierCheckpointWhenLatestCannotFit() async throws {
        let cache = cache(bytes: 96)
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        await publish(cache, id: 1, tokens: Array(0 ..< 12), salt: nil)
        XCTAssertEqual(
            cache.stats.retainedBytes, 96, "64 compact KV bytes plus the first 32-byte checkpoint")
        XCTAssertEqual(cache.stats.checkpoints, 1)
        XCTAssertEqual(cache.stats.kvCompactions, 1)
        XCTAssertEqual(cache.stats.capacityRefusals, 0)
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 12), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 4)
        cache.endAdoption(pin: hit.pin)
        cache.close()
    }

    func testNoCompactionOrReceiptWhenFirstCheckpointCannotFitOrCacheClosed() async throws {
        let tooSmall = cache(bytes: 64)
        let unexpected = DispatchSemaphore(value: 0)
        tooSmall.setPublicationHandler { _, _ in unexpected.signal() }
        stage(tooSmall, id: 1, position: 4)
        await publish(tooSmall, id: 1, tokens: Array(0 ..< 12), salt: nil, receipt: 101)
        XCTAssertEqual(tooSmall.stats.retainedBytes, 0)
        XCTAssertEqual(tooSmall.stats.kvCompactions, 0)
        XCTAssertEqual(tooSmall.stats.kvCompactionBytes, 0)
        XCTAssertEqual(tooSmall.stats.capacityRefusals, 1)
        tooSmall.close()

        let closed = cache(bytes: 192)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        stage(closed, id: 1, position: 4)
        XCTAssertTrue(
            closed.dropStaged(requestID: .init(1)) {
                entered.signal()
                _ = release.wait(timeout: .now() + 10)
            })
        let blocked = await cbv2SchedWait { entered.wait(timeout: .now()) == .success }
        XCTAssertTrue(blocked)
        closed.setPublicationHandler { _, _ in unexpected.signal() }
        stage(closed, id: 2, position: 4)
        let row = MLXArray.zeros([1, 1, 12, 2])
        asyncEval(row)
        let done = expectation(description: "closed fallback drains without copying")
        closed.publish(
            requestID: .init(2), tokens: Array(0 ..< 12), cacheSalt: nil, receiptID: .init(102),
            kv: [(keys: row, values: row, offset: 12)], backingBytes: row.nbytes * 2
        ) { done.fulfill() }
        closed.close()
        release.signal()
        await fulfillment(of: [done], timeout: 5)
        XCTAssertEqual(closed.stats.retainedBytes, 0)
        XCTAssertEqual(closed.stats.kvCompactions, 0)
        XCTAssertEqual(closed.stats.kvCompactionBytes, 0)
        XCTAssertEqual(unexpected.wait(timeout: .now()), .timedOut)
    }

    func testRollingCheckpointsAdvanceAndCancellationNeverPublishes() async throws {
        let cache = cache()
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        stage(cache, id: 1, position: 12)
        await publish(cache, id: 1, tokens: Array(0 ..< 16), salt: nil)
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 16), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 12)
        XCTAssertEqual(cache.stats.checkpoints, 2)
        cache.endAdoption(pin: hit.pin)
        stage(cache, id: 2, position: 4)
        cache.dropStaged(requestID: .init(2))
        XCTAssertNil(cache.lookup(tokens: Array(20 ..< 28), cacheSalt: nil, maximumChunkSize: 4))
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }
    func testWarmContinuationRetainsOriginalBranchAfterDonorEviction() async throws {
        let cache = cache(entries: 1)
        stage(cache, id: 1, position: 4)
        await publish(cache, id: 1, tokens: Array(0 ..< 8), salt: "tenant")
        let before = cache.stats.retainedBytes
        let hit = try XCTUnwrap(
            cache.lookup(
                tokens: Array(0 ..< 16), cacheSalt: "tenant", maximumChunkSize: 4))
        cache.inheritCheckpoint(pin: hit.pin, checkpoint: hit.checkpoint, requestID: .init(2))
        XCTAssertEqual(cache.stats.retainedBytes, before, "shared immutable roots are charged once")
        cache.endAdoption(pin: hit.pin, tokensSaved: 4)
        stage(cache, id: 2, position: 8)
        stage(cache, id: 2, position: 12)
        await publish(cache, id: 2, tokens: Array(0 ..< 16), salt: "tenant")
        XCTAssertEqual(cache.stats.entries, 1)
        XCTAssertGreaterThan(cache.stats.evictions, 0)
        XCTAssertEqual(cache.stats.checkpoints, 2)
        let original = try XCTUnwrap(
            cache.lookup(
                tokens: Array(0 ..< 8), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(original.checkpoint.position, 4)
        let latest = try XCTUnwrap(
            cache.lookup(
                tokens: Array(0 ..< 16), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(latest.checkpoint.position, 12)
        cache.endAdoption(pin: original.pin)
        cache.endAdoption(pin: latest.pin)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testRefusedRollingCapturePreservesExistingLatestCheckpoint() async throws {
        let cache = cache()
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        let retained = cache.stats.retainedBytes
        XCTAssertEqual(cache.resizeReservation(to: retained), retained)
        stage(cache, id: 1, position: 12)
        XCTAssertEqual(cache.stats.retainedBytes, retained)
        XCTAssertGreaterThan(cache.stats.capacityRefusals, 0)
        _ = cache.resizeReservation(to: 4096)
        await publish(cache, id: 1, tokens: Array(0 ..< 16), salt: nil)
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 16), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 8)
        cache.endAdoption(pin: hit.pin)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testRepeatedLatestEndpointDoesNotDuplicateBackingOrRegressAfterEviction() async throws {
        let cache = cache(entries: 1)
        let prompt = Array(0 ..< 12)
        stage(cache, id: 1, position: 4)
        stage(cache, id: 1, position: 8)
        await publish(cache, id: 1, tokens: prompt, salt: nil)
        let initialBytes = cache.stats.retainedBytes
        for id in UInt64(2) ... 6 {
            let hit = try XCTUnwrap(
                cache.lookup(tokens: prompt, cacheSalt: nil, maximumChunkSize: 4))
            XCTAssertEqual(hit.checkpoint.position, 8)
            cache.inheritCheckpoint(pin: hit.pin, checkpoint: hit.checkpoint, requestID: .init(id))
            cache.endAdoption(pin: hit.pin, tokensSaved: 8)
            await publish(cache, id: id, tokens: prompt, salt: nil)
            XCTAssertEqual(cache.stats.entries, 1)
            XCTAssertEqual(cache.stats.checkpoints, 2)
            XCTAssertEqual(cache.stats.retainedBytes, initialBytes)
            XCTAssertEqual(cache.stats.evictions, 0, "identical repeats keep one useful KV backing")
        }
        let hit = try XCTUnwrap(cache.lookup(tokens: prompt, cacheSalt: nil, maximumChunkSize: 4))
        cache.inheritCheckpoint(pin: hit.pin, checkpoint: hit.checkpoint, requestID: .init(7))
        cache.endAdoption(pin: hit.pin)
        // Another tenant evicts the donor before the warm request completes.
        stage(cache, id: 8, position: 4)
        await publish(cache, id: 8, tokens: Array(20 ..< 28), salt: "other")
        XCTAssertNil(cache.candidate(tokens: prompt, cacheSalt: nil, maximumChunkSize: 4))
        await publish(cache, id: 7, tokens: prompt, salt: nil)
        let latest = try XCTUnwrap(
            cache.lookup(tokens: prompt, cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(latest.checkpoint.position, 8)
        cache.endAdoption(pin: latest.pin)
        let earlier = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(earlier.checkpoint.position, 4)
        cache.endAdoption(pin: earlier.pin)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testLastPinReleaseHonorsShrinkWithoutClosingCache() async throws {
        let cache = cache()
        stage(cache, id: 1, position: 4)
        await publish(cache, id: 1, tokens: Array(0 ..< 8), salt: nil)
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        let pinnedBytes = cache.stats.retainedBytes
        XCTAssertEqual(cache.resizeReservation(to: 0), pinnedBytes)
        cache.endAdoption(pin: hit.pin)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        XCTAssertEqual(cache.stats.entries, 0)
        XCTAssertNil(cache.candidate(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        _ = cache.resizeReservation(to: 4096)
        stage(cache, id: 2, position: 4)
        await publish(cache, id: 2, tokens: Array(0 ..< 8), salt: nil)
        XCTAssertNotNil(
            cache.candidate(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        cache.close()
    }

    func testResizeAndCloseKeepPinnedAndQueuedPublicationChargedUntilRelease() async throws {
        let cache = cache()
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let unexpectedPublication = DispatchSemaphore(value: 0)
        cache.setPublicationHandler { receipt, _ in
            if receipt == .init(101) {
                entered.signal()
                _ = release.wait(timeout: .now() + 10)
            } else {
                unexpectedPublication.signal()
            }
        }
        stage(cache, id: 1, position: 4)
        let firstRow = MLXArray.zeros([1, 1, 8, 2])
        asyncEval(firstRow)
        let first = expectation(description: "pinned publication completes")
        cache.publish(
            requestID: .init(1), tokens: Array(0 ..< 8), cacheSalt: nil, receiptID: .init(101),
            kv: [(keys: firstRow, values: firstRow, offset: 8)], backingBytes: 256
        ) { first.fulfill() }
        let blocked = await cbv2SchedWait { entered.wait(timeout: .now()) == .success }
        XCTAssertTrue(blocked)
        let pin = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        let pinnedBytes = cache.stats.residentBytes
        stage(cache, id: 2, position: 4)
        let row = MLXArray.zeros([1, 1, 8, 2])
        asyncEval(row)
        let second = expectation(description: "closed queued publication completes")
        cache.publish(
            requestID: .init(2), tokens: Array(10 ..< 18), cacheSalt: nil, receiptID: .init(102),
            kv: [(keys: row, values: row, offset: 8)], backingBytes: 256
        ) { second.fulfill() }
        let retained = cache.stats.retainedBytes
        XCTAssertGreaterThan(retained, pinnedBytes)
        XCTAssertEqual(cache.resizeReservation(to: 0), retained)
        cache.close()
        XCTAssertEqual(
            cache.stats.retainedBytes, retained, "live queue and adoption retain their reservation")
        XCTAssertNil(cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        release.signal()
        await fulfillment(of: [first, second], timeout: 5)
        XCTAssertEqual(unexpectedPublication.wait(timeout: .now()), .timedOut)
        XCTAssertEqual(cache.stats.retainedBytes, pinnedBytes)
        XCTAssertEqual(cache.resizeReservation(to: 0), pinnedBytes)
        cache.endAdoption(pin: pin.pin)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        XCTAssertEqual(cache.resizeReservation(to: 0), 0)
    }

    func testLeafFirstTracksLateAncestorOfPinnedChild() async throws {
        let cache = cache(bytes: 8192, entries: 3)
        cache.leafFirst = true
        let tokens = Array(0 ..< 10)
        stage(cache, id: 1, position: 8)
        await publish(cache, id: 1, tokens: tokens, salt: nil)
        let child = try XCTUnwrap(cache.lookup(tokens: tokens, cacheSalt: nil, maximumChunkSize: 4))
        stage(cache, id: 2, position: 4)
        await publish(cache, id: 2, tokens: tokens, salt: nil)
        for id: UInt64 in [3, 4] {
            stage(cache, id: id, position: 4)
            await publish(cache, id: id, tokens: tokens, salt: String(id))
        }
        XCTAssertNil(cache.candidate(tokens: tokens, cacheSalt: "3", maximumChunkSize: 4))
        XCTAssertEqual(
            cache.candidate(tokens: Array(tokens.prefix(6)), cacheSalt: nil, maximumChunkSize: 4)?
                .matchedTokens, 4)
        cache.endAdoption(pin: child.pin)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testLeafFirstEvictionPreservesSharedRootAheadOfNewerLongerSuffix() async throws {
        // Capacity for 2 entries: publish shared root [0..<4], then a newer longer
        // descendant [0..<8] extending it, then an unrelated entry [100..<104].
        // Leaf-first eviction must evict the newer leaf [0..<8] and preserve the
        // shared root [0..<4] despite root having an older `lastUse`.
        let cache = cache(bytes: 8192, checkpoints: 2, entries: 2)
        cache.leafFirst = true
        stage(cache, id: 1, position: 4)
        await publish(cache, id: 1, tokens: Array(0 ..< 6), salt: "tenant")

        stage(cache, id: 2, position: 8)
        await publish(cache, id: 2, tokens: Array(0 ..< 10), salt: "tenant")
        XCTAssertEqual(cache.stats.entries, 2)

        stage(cache, id: 3, position: 4)
        await publish(cache, id: 3, tokens: Array(100 ..< 106), salt: "tenant")
        XCTAssertEqual(cache.stats.entries, 2)
        XCTAssertEqual(cache.stats.evictions, 1)

        // Shared root survived; longer leaf suffix was evicted.
        let rootCandidate = try XCTUnwrap(
            cache.candidate(tokens: Array(0 ..< 10), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(rootCandidate.matchedTokens, 4)
        XCTAssertNotNil(
            cache.candidate(tokens: Array(100 ..< 106), cacheSalt: "tenant", maximumChunkSize: 4))

        // Once the root has no resident descendants left, it participates in ordinary
        // LRU eviction and does not pin capacity forever.
        stage(cache, id: 4, position: 4)
        await publish(cache, id: 4, tokens: Array(200 ..< 206), salt: "tenant")
        XCTAssertNil(
            cache.candidate(tokens: Array(0 ..< 6), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertNotNil(
            cache.candidate(tokens: Array(100 ..< 106), cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertNotNil(
            cache.candidate(tokens: Array(200 ..< 206), cacheSalt: "tenant", maximumChunkSize: 4))
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testDelayedL1OnlyPublicationFencesAdmissionAndIDReuse() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: CompleteCheckpointFixtureModel(), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
                modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build"))
        let entered = DispatchSemaphore(value: 0)
        let resume = DispatchSemaphore(value: 0)
        defer { resume.signal() }
        engine.setResidentPrefixPublicationHandler { _, _ in
            entered.signal()
            _ = resume.wait(timeout: .now() + 10)
        }
        var request = CBv2Request(
            id: .init(500), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 2,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1500))
        request.terminalPrecedesCheckpointPublication = true
        let submitted = try engine.submitWithRetirement(request)
        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 3)
        XCTAssertEqual(result.finishReason, .length)
        let blocked = await cbv2SchedWait { entered.wait(timeout: .now()) == .success }
        XCTAssertTrue(blocked)
        let admission = engine.admissionForTesting
        XCTAssertGreaterThan(admission.bytesReserved, 0)
        XCTAssertThrowsError(try admission.reserveTransient(bytes: admission.bytesCapacity))
        XCTAssertThrowsError(try engine.submit(request))
        resume.signal()
        await submitted.retirement.wait()
        XCTAssertEqual(admission.bytesReserved, 0)
        XCTAssertEqual(backend.bytesReserved, 0)
        let reused = await cbv2SchedCollect(
            try engine.submit(.init(id: request.id, promptTokens: [2, 3], maxTokens: 1)))
        XCTAssertEqual(reused.finishReason, .length)
        await engine.shutdown()
    }

    func testEnginePrefersL1HybridRAMOverEqualL2SSDAndFallsBackWhenL2IsDeeper() async throws {
        final class DualTierModel: CompleteCheckpointFixtureModel {
            override var cbv2Capabilities: CBv2ModelCapabilities {
                var result = super.cbv2Capabilities
                result.dualTierCheckpoints = true
                return result
            }
        }
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let store = CompleteCheckpointFixtureStore()
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let hybridConfig = CBv2HybridPrefixCacheConfig(
            maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
            modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build")
        let engine = EngineV2(
            model: DualTierModel(), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: hybridConfig, completePrefixCache: store)
        XCTAssertNotNil(engine.hybridPrefixCache)
        XCTAssertNotNil(engine.completePrefixCache)

        final class ReceiptTracker: @unchecked Sendable {
            private let lock = NSLock()
            var resident: [(CBv2RequestID, [Int])] = []
            var complete: [(CBv2RequestID, [Int])] = []
            func recordResident(_ id: CBv2RequestID, _ positions: [Int]) {
                lock.lock()
                resident.append((id, positions))
                lock.unlock()
            }
            func recordComplete(_ id: CBv2RequestID, _ positions: [Int]) {
                lock.lock()
                complete.append((id, positions))
                lock.unlock()
            }
            func published(_ id: CBv2RequestID, resident prompt: Int, complete terminal: Int)
                -> Bool
            {
                lock.lock()
                defer { lock.unlock() }
                return resident.contains { $0.0 == id && $0.1.contains(prompt) }
                    && complete.contains { $0.0 == id && $0.1.contains(terminal) }
            }
        }
        let receipts = ReceiptTracker()
        engine.setResidentPrefixPublicationHandler { receipts.recordResident($0, $1) }
        engine.setCompletePrefixPublicationHandler { receipts.recordComplete($0, $1) }

        // 1. Cold donor populates BOTH L1 RAM and L2 SSD.
        let prompt = Array(repeating: 1, count: 3 * chunk + 1)
        let cold = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(501), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1501))))
        XCTAssertEqual(cold.finishReason, .length)
        store.finishPublicationCallbacks(engine: engine)
        let publishedBoth = await cbv2SchedWait {
            !receipts.resident.isEmpty && !receipts.complete.isEmpty
        }
        XCTAssertTrue(publishedBoth, "cold donor must publish to both L1 RAM and L2 SSD")
        XCTAssertEqual(store.saved.map(\.manifest.position), [3 * chunk, chunk])
        XCTAssertEqual(
            engine.residentPrefixCandidate(
                for: CBv2Request(
                    id: .init(502), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant")
            )?.matchedTokens, 3 * chunk)

        // 2. Warm turn with equal-depth L2 also staged: L1 RAM MUST win, closing unused L2 stage.
        let equalRequest = CBv2Request(
            id: .init(502), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheReceiptID: .init(1502))
        XCTAssertTrue(try store.stage(engine: engine, request: equalRequest))
        let releasesBefore = store.releaseCount
        let ramHit = await cbv2SchedCollect(try engine.submit(equalRequest))
        XCTAssertEqual(ramHit.tokens, cold.tokens)
        XCTAssertEqual(ramHit.usage?.prefixCacheOutcome, .hit)
        XCTAssertEqual(ramHit.usage?.prefixCacheTier, .resident)
        XCTAssertEqual(ramHit.usage?.prefixCachePrefillTokensSaved, 3 * chunk)
        XCTAssertGreaterThan(
            store.releaseCount, releasesBefore,
            "unused L2 staged checkpoint must be closed when L1 wins")

        // 3. When L1 has a shorter match (`chunk`) and L2 has a strictly deeper match
        //    (`3 * chunk`), L2 MUST win and release the unused L1 pin cleanly.
        _ = engine.hybridPrefixCache?.resizeReservation(to: 0)
        _ = engine.hybridPrefixCache?.resizeReservation(to: 8 << 20)
        let shortPrompt = Array(prompt.prefix(chunk + 1))
        let shortCold = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(503), promptTokens: shortPrompt, maxTokens: 2, cacheSalt: "tenant")))
        XCTAssertEqual(shortCold.finishReason, .length)
        let l1ShortReady = await cbv2SchedWait {
            engine.residentPrefixCandidate(
                for: CBv2Request(
                    id: .init(504), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant")
            )?.matchedTokens == chunk
        }
        XCTAssertTrue(l1ShortReady, "L1 must hold the shorter prefix entry")

        let ssdRequest = CBv2Request(
            id: .init(504), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheReceiptID: .init(1504))
        XCTAssertTrue(try store.stage(engine: engine, request: ssdRequest))
        let ssdHit = await cbv2SchedCollect(try engine.submit(ssdRequest))
        XCTAssertEqual(ssdHit.tokens, cold.tokens)
        XCTAssertEqual(ssdHit.usage?.prefixCacheOutcome, .hit)
        XCTAssertEqual(ssdHit.usage?.prefixCacheTier, .snapshot)
        XCTAssertEqual(ssdHit.usage?.prefixCachePrefillTokensSaved, 3 * chunk)
        store.finishPublicationCallbacks(engine: engine)
        // Verify no L1 pin leaked when L2 won the tie-break.
        XCTAssertEqual(engine.hybridPrefixCache?.resizeReservation(to: 0), 0)
        _ = engine.hybridPrefixCache?.resizeReservation(to: 8 << 20)
        engine.loopForTesting.onEngineQueueSync {
            engine.completeCheckpointCapture?.terminalGeneratedEnabledOverride = true
        }
        // The final sample has no KV. L1 keeps the prompt while L2 exports through 512.
        let generated = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(505), promptTokens: Array(repeating: 1, count: 255), maxTokens: 258,
                    cacheSalt: "generated", prefixCacheReceiptID: .init(1505))))
        XCTAssertEqual(generated.finishReason, .length)
        store.finishPublicationCallbacks(engine: engine)
        let both = await cbv2SchedWait {
            receipts.published(.init(1505), resident: 255 / chunk * chunk, complete: 512)
        }
        XCTAssertTrue(both, "terminal export must not displace the resident prompt receipt")
        XCTAssertEqual(backend.bytesReserved, 0)
        await engine.shutdown()
    }
}
