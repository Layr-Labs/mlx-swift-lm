import Foundation
import XCTest

@testable import MLXLMCommon

private final class CBv2HybridRadixTestFailureBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []

    func append(_ message: String) {
        lock.lock()
        storage.append(message)
        lock.unlock()
    }

    var values: [String] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

final class CBv2HybridRadixSynthesisTests: XCTestCase {
    private let scopeA = CBv2HybridRadixScope(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: "tenant-a")
    private let scopeB = CBv2HybridRadixScope(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: "tenant-b")

    private func makeSynthesis(
        hybrid: Int = 1 << 20, paged: Int = 1 << 20, durable: Int = 1 << 20,
        alternatives: Int = 3
    ) throws -> CBv2HybridRadixSynthesis {
        try XCTUnwrap(
            CBv2HybridRadixSynthesis(
                config: .init(
                    isEnabled: true, residentHybridByteBudget: hybrid,
                    residentPagedByteBudget: paged, durableCheckpointByteBudget: durable,
                    maximumAlternatives: alternatives)))
    }

    private func pub(
        _ tier: CBv2HybridRadixTier, tokens: [Int], positions: [Int], bytes: Int,
        maxChunk: Int? = nil, media: String? = nil, targetOnly: Bool = false,
        blockSize: Int? = nil, storage: String? = nil, scope: CBv2HybridRadixScope? = nil
    ) -> CBv2HybridRadixPublication {
        .init(
            scope: scope ?? scopeA, tier: tier, tokens: tokens, positions: positions,
            byteCount: bytes, maximumChunkSize: maxChunk, mediaIdentity: media,
            mediaTargetOnly: targetOnly, blockSize: blockSize, storageIdentity: storage)
    }

    func testGateDefaultsOffAndFactoryRollback() throws {
        XCTAssertNil(CBv2HybridRadixSynthesis(config: .init()))
        XCTAssertNil(
            CBv2HybridRadixSynthesis(config: .init(isEnabled: true, residentHybridByteBudget: -1)))
        XCTAssertNil(
            CBv2HybridRadixSynthesis(config: .init(isEnabled: true, maximumAlternatives: -1)))
        XCTAssertNil(
            CBv2HybridRadixSynthesis.make(
                config: .init(isEnabled: true, residentHybridByteBudget: 1), environment: [:]))
        XCTAssertNil(
            CBv2HybridRadixSynthesis.make(
                config: .init(), environment: [CBv2HybridRadixSynthesisGate.environmentKey: "1"]))
        XCTAssertNotNil(
            CBv2HybridRadixSynthesis.make(
                config: .init(isEnabled: true, residentHybridByteBudget: 1),
                environment: [CBv2HybridRadixSynthesisGate.environmentKey: "1"]))
        XCTAssertNil(
            CBv2HybridRadixSynthesis.make(
                config: .init(isEnabled: true, residentHybridByteBudget: 1),
                environment: [CBv2HybridRadixSynthesisGate.environmentKey: "0"]))
        for value in ["1", "true", "TRUE", " yes ", "On"] {
            XCTAssertTrue(CBv2HybridRadixSynthesisGate.parse(value), value)
        }
        for value in ["", " ", "0", "false", "no", "off", "2", "enabled"] {
            XCTAssertFalse(CBv2HybridRadixSynthesisGate.parse(value), value)
        }
    }

    func testPublicationDedupPartialCoverageAndStorageConflict() throws {
        let synthesis = try makeSynthesis()
        let tokens = Array(0 ..< 64)
        let first = synthesis.publish(
            pub(
                .residentHybrid, tokens: tokens, positions: [16, 32, 48], bytes: 1000, maxChunk: 16,
                storage: "s1"))
        guard case .inserted(let firstInsertion) = first else {
            return XCTFail("expected insertion, got \(first)")
        }
        XCTAssertEqual(firstInsertion.backingID, 1)
        XCTAssertEqual(firstInsertion.endpointPositions, [16, 32, 48])
        XCTAssertEqual(firstInsertion.coveredPositions, [])

        let replay = synthesis.publish(
            pub(
                .residentHybrid, tokens: tokens + [999], positions: [16, 32, 48], bytes: 1000,
                maxChunk: 16, storage: "s1"))
        guard case .duplicate(let duplicate) = replay else {
            return XCTFail("expected duplicate, got \(replay)")
        }
        XCTAssertEqual(duplicate.existingBackingID, 1)
        XCTAssertEqual(duplicate.coveredPositions, [16, 32, 48])
        XCTAssertEqual(synthesis.stats.residentHybridBackings, 1)
        XCTAssertEqual(synthesis.stats.residentHybridBytes, 1000)
        XCTAssertEqual(synthesis.stats.duplicatePublications, 1)

        let conflict = synthesis.publish(
            pub(
                .residentHybrid, tokens: [7] + tokens.dropFirst(), positions: [16, 32], bytes: 1000,
                maxChunk: 16, storage: "s1"))
        XCTAssertEqual(conflict, .refused(.conflictingStorageIdentity))
        XCTAssertEqual(synthesis.stats.conflicts, 1)
        XCTAssertEqual(synthesis.stats.residentHybridBytes, 1000)

        let partial = synthesis.publish(
            pub(
                .residentHybrid, tokens: tokens, positions: [16, 32, 48, 64], bytes: 1200,
                maxChunk: 16))
        guard case .inserted(let partialInsertion) = partial else {
            return XCTFail("expected partial insertion, got \(partial)")
        }
        XCTAssertEqual(partialInsertion.endpointPositions, [64])
        XCTAssertEqual(partialInsertion.coveredPositions, [16, 32, 48])
        XCTAssertEqual(synthesis.stats.partialPublications, 1)
        XCTAssertEqual(synthesis.stats.backings, 2)
        XCTAssertEqual(synthesis.stats.endpoints, 4)

        let differentConstraint = synthesis.publish(
            pub(.residentHybrid, tokens: tokens, positions: [16, 32, 48], bytes: 500, maxChunk: 32))
        guard case .inserted = differentConstraint else {
            return XCTFail("different constraints must not deduplicate")
        }
        let differentTier = synthesis.publish(
            pub(
                .durableCheckpoint, tokens: tokens, positions: [16, 32, 48], bytes: 500,
                maxChunk: 16))
        guard case .inserted = differentTier else {
            return XCTFail("different tier must not deduplicate")
        }
        synthesis.close()
        XCTAssertEqual(synthesis.stats.retainedBytes, 0)
        XCTAssertEqual(synthesis.stats.backings, 0)
        XCTAssertEqual(synthesis.stats.endpoints, 0)
    }

    func testTierPrecedenceFallbackAndConstraintIsolation() throws {
        let synthesis = try makeSynthesis()
        let tokens = Array(0 ..< 64)
        let hybrid = synthesis.publish(
            pub(.residentHybrid, tokens: tokens, positions: [16, 32], bytes: 300, blockSize: nil))
        let paged = synthesis.publish(
            pub(.residentPaged, tokens: tokens, positions: [16, 32], bytes: 200, blockSize: 16))
        let durable = synthesis.publish(
            pub(.durableCheckpoint, tokens: tokens, positions: [16, 32], bytes: 250))
        guard case .inserted(let hybridIn) = hybrid, case .inserted(let pagedIn) = paged,
            case .inserted(let durableIn) = durable
        else { return XCTFail("tier setup failed") }
        let queryTokens = tokens + [999]
        let plan = try XCTUnwrap(
            synthesis.lookup(tokens: queryTokens, scope: scopeA, query: .init(blockSize: 16)))
        XCTAssertEqual(plan.matchedTokens, 32)
        XCTAssertEqual(plan.primary.backingID, hybridIn.backingID)
        XCTAssertEqual(plan.primary.tier, .residentHybrid)
        XCTAssertEqual(
            plan.alternatives.map(\.backingID), [pagedIn.backingID, durableIn.backingID])
        XCTAssertEqual(plan.alternatives.map(\.tier), [.residentPaged, .durableCheckpoint])
        synthesis.endAdoption(pin: plan.pin, tokensSaved: 32)

        let pagedOnlyQuery = CBv2HybridRadixQuery(
            blockSize: 16, allowedTiers: [.residentPaged, .durableCheckpoint])
        let pagedPlan = try XCTUnwrap(
            synthesis.lookup(tokens: queryTokens, scope: scopeA, query: pagedOnlyQuery))
        XCTAssertEqual(pagedPlan.primary.tier, .residentPaged)
        XCTAssertEqual(pagedPlan.alternatives.map(\.tier), [.durableCheckpoint])
        synthesis.endAdoption(pin: pagedPlan.pin)

        let durableOnly = CBv2HybridRadixQuery(allowedTiers: [.durableCheckpoint])
        let durablePlan = try XCTUnwrap(
            synthesis.lookup(tokens: queryTokens, scope: scopeA, query: durableOnly))
        XCTAssertEqual(durablePlan.primary.tier, .durableCheckpoint)
        synthesis.endAdoption(pin: durablePlan.pin)

        // Keeping the final token for logits caps a same-length query at 63.
        let sameLength = try XCTUnwrap(
            synthesis.lookup(tokens: tokens, scope: scopeA, query: .init(blockSize: 16)))
        XCTAssertEqual(sameLength.matchedTokens, 32)
        synthesis.endAdoption(pin: sameLength.pin)

        let constrained = synthesis.publish(
            pub(
                .residentHybrid, tokens: tokens, positions: [64], bytes: 400, maxChunk: 8,
                media: "image-0"))
        guard case .inserted = constrained else { return XCTFail("media publish failed") }
        let mediaQuery = CBv2HybridRadixQuery(
            maximumChunkSize: 16, mediaIdentity: "image-0", blockSize: 16)
        let mediaPlan = try XCTUnwrap(
            synthesis.lookup(tokens: queryTokens, scope: scopeA, query: mediaQuery))
        XCTAssertEqual(mediaPlan.matchedTokens, 64)
        XCTAssertEqual(mediaPlan.alternatives, [])
        synthesis.endAdoption(pin: mediaPlan.pin)
        XCTAssertNil(
            synthesis.lookup(
                tokens: queryTokens, scope: scopeA,
                query: .init(maximumChunkSize: 4, mediaIdentity: "image-0")))
        XCTAssertNil(
            synthesis.lookup(
                tokens: queryTokens, scope: scopeA,
                query: .init(maximumChunkSize: 16, mediaIdentity: "image-1")))
        XCTAssertNil(
            synthesis.lookup(
                tokens: queryTokens, scope: scopeA,
                query: .init(maximumChunkSize: 16, mediaIdentity: "image-0", mediaTargetOnly: true))
        )
        XCTAssertNil(
            synthesis.lookup(tokens: queryTokens, scope: scopeB, query: .init(blockSize: 16)))
        XCTAssertNil(
            synthesis.lookup(
                tokens: [500] + tokens.dropFirst() + [999], scope: scopeA,
                query: .init(blockSize: 16)))
        synthesis.close()
    }

    func testPinsAndCloseAccounting() throws {
        let synthesis = try makeSynthesis(hybrid: 100)
        let tokens = Array(0 ..< 32)
        let published = synthesis.publish(
            pub(.residentHybrid, tokens: tokens, positions: [32], bytes: 100))
        guard case .inserted = published else { return XCTFail("publish failed") }
        let plan = try XCTUnwrap(
            synthesis.lookup(tokens: tokens + [9], scope: scopeA, query: .init()))
        XCTAssertEqual(plan.matchedTokens, 32)
        XCTAssertNil(
            synthesis.lookup(tokens: tokens + [9], scope: scopeA, query: .init(maximumChunkSize: 0))
        )
        let other = synthesis.publish(
            pub(.residentHybrid, tokens: [500] + Array(0 ..< 15), positions: [16], bytes: 50))
        XCTAssertEqual(other, .refused(.capacityExhausted))
        XCTAssertEqual(synthesis.stats.capacityRefusals, 1)
        XCTAssertEqual(synthesis.stats.hits, 1)
        XCTAssertEqual(synthesis.stats.misses, 0)
        synthesis.endAdoption(pin: plan.pin, tokensSaved: 999)
        XCTAssertEqual(synthesis.stats.adoptions, 1)
        XCTAssertEqual(synthesis.stats.tokensSaved, 32)
        synthesis.endAdoption(pin: 9999, tokensSaved: 100)
        XCTAssertEqual(synthesis.stats.adoptions, 1)

        let pinned = try XCTUnwrap(
            synthesis.lookup(tokens: tokens + [9], scope: scopeA, query: .init()))
        synthesis.close()
        XCTAssertTrue(synthesis.isClosed)
        XCTAssertEqual(synthesis.stats.retainedBytes, 100)
        XCTAssertEqual(synthesis.stats.backings, 1)
        XCTAssertNil(synthesis.lookup(tokens: tokens + [9], scope: scopeA, query: .init()))
        XCTAssertEqual(
            synthesis.publish(pub(.residentHybrid, tokens: [1, 2], positions: [1], bytes: 1)),
            .refused(.closed))
        synthesis.endAdoption(pin: pinned.pin, tokensSaved: 10)
        XCTAssertEqual(synthesis.stats.retainedBytes, 0)
        XCTAssertEqual(synthesis.stats.backings, 0)
        XCTAssertEqual(synthesis.stats.evictions, 0)
    }

    func testHybridLeafFirstLRUAndAtomicCapacityRefusal() throws {
        let synthesis = try makeSynthesis(hybrid: 450)
        let ancestorTokens = Array(0 ..< 32)
        let leafTokens = Array(0 ..< 48)
        guard
            case .inserted(let ancestor) = synthesis.publish(
                pub(.residentHybrid, tokens: ancestorTokens, positions: [32], bytes: 200)),
            case .inserted(let leaf) = synthesis.publish(
                pub(.residentHybrid, tokens: leafTokens, positions: [48], bytes: 200))
        else { return XCTFail("setup failed") }
        let touched = try XCTUnwrap(
            synthesis.lookup(tokens: ancestorTokens + [99], scope: scopeA, query: .init()))
        XCTAssertEqual(touched.matchedTokens, 32)
        synthesis.endAdoption(pin: touched.pin)

        let third = synthesis.publish(
            pub(.residentHybrid, tokens: [700] + Array(0 ..< 15), positions: [16], bytes: 250))
        guard case .inserted(let thirdInsertion) = third else {
            return XCTFail("expected insert with eviction, got \(third)")
        }
        XCTAssertEqual(thirdInsertion.evictedBackingIDs, [leaf.backingID])
        XCTAssertNotEqual(ancestor.backingID, leaf.backingID)
        XCTAssertEqual(synthesis.stats.evictions, 1)
        XCTAssertEqual(synthesis.stats.evictedBytes, 200)
        let ancestorHit = try XCTUnwrap(
            synthesis.lookup(tokens: ancestorTokens + [77], scope: scopeA, query: .init()))
        XCTAssertEqual(ancestorHit.primary.backingID, ancestor.backingID)
        synthesis.endAdoption(pin: ancestorHit.pin)

        let tooLarge = synthesis.publish(
            pub(.residentHybrid, tokens: [900] + Array(0 ..< 15), positions: [16], bytes: 451))
        XCTAssertEqual(tooLarge, .refused(.capacityExhausted))
        let before = synthesis.stats
        let pinnedA = try XCTUnwrap(
            synthesis.lookup(tokens: ancestorTokens + [77], scope: scopeA, query: .init()))
        let pinnedC = try XCTUnwrap(
            synthesis.lookup(tokens: [700] + Array(0 ..< 15) + [1], scope: scopeA, query: .init()))
        let refused = synthesis.publish(
            pub(.residentHybrid, tokens: [901] + Array(0 ..< 15), positions: [16], bytes: 250))
        XCTAssertEqual(refused, .refused(.capacityExhausted))
        XCTAssertEqual(synthesis.stats.residentHybridBytes, before.residentHybridBytes)
        XCTAssertEqual(synthesis.stats.residentHybridBackings, before.residentHybridBackings)
        XCTAssertEqual(synthesis.stats.evictions, before.evictions)
        XCTAssertEqual(synthesis.stats.capacityRefusals, before.capacityRefusals + 1)
        synthesis.endAdoption(pin: pinnedA.pin)
        synthesis.endAdoption(pin: pinnedC.pin)

        XCTAssertEqual(
            synthesis.publish(pub(.residentHybrid, tokens: [1, 2], positions: [1], bytes: 250))
                != .refused(.capacityExhausted), true)
        synthesis.close()
        XCTAssertEqual(synthesis.stats.retainedBytes, 0)
    }

    func testPagedPrefixClosureAndLeafOnlyEviction() throws {
        let synthesis = try makeSynthesis(hybrid: 0, paged: 250, durable: 0)
        let blockTokens = Array(0 ..< 32)
        guard
            case .inserted(let base) = synthesis.publish(
                pub(
                    .residentPaged, tokens: blockTokens, positions: [16, 32], bytes: 100,
                    blockSize: 16))
        else { return XCTFail("base chain failed") }
        let gap = synthesis.publish(
            pub(
                .residentPaged, tokens: Array(0 ..< 48), positions: [32, 48], bytes: 100,
                blockSize: 16))
        XCTAssertEqual(gap, .refused(.invalidPublication))
        let missingBlock = synthesis.publish(
            pub(.residentPaged, tokens: Array(0 ..< 32), positions: [16, 32], bytes: 100))
        XCTAssertEqual(missingBlock, .refused(.invalidPublication))

        guard
            case .inserted(let extensionInsertion) = synthesis.publish(
                pub(
                    .residentPaged, tokens: Array(0 ..< 48), positions: [16, 32, 48], bytes: 150,
                    blockSize: 16))
        else { return XCTFail("extension failed") }
        XCTAssertEqual(extensionInsertion.endpointPositions, [48])
        XCTAssertEqual(extensionInsertion.coveredPositions, [16, 32])
        let plan = try XCTUnwrap(
            synthesis.lookup(tokens: Array(0 ..< 49), scope: scopeA, query: .init(blockSize: 16)))
        XCTAssertEqual(plan.matchedTokens, 48)
        XCTAssertEqual(plan.primary.backingID, extensionInsertion.backingID)
        synthesis.endAdoption(pin: plan.pin)
        XCTAssertNil(synthesis.lookup(tokens: Array(0 ..< 49), scope: scopeA, query: .init()))
        XCTAssertNil(
            synthesis.lookup(tokens: Array(0 ..< 49), scope: scopeA, query: .init(blockSize: 32)))

        let third = synthesis.publish(
            pub(
                .residentPaged, tokens: [600] + Array(0 ..< 15), positions: [16], bytes: 120,
                blockSize: 16))
        guard case .inserted(let thirdInsertion) = third else {
            return XCTFail("third paged chain failed")
        }
        XCTAssertEqual(thirdInsertion.evictedBackingIDs, [extensionInsertion.backingID])
        XCTAssertEqual(synthesis.stats.residentPagedBackings, 2)
        XCTAssertEqual(synthesis.stats.residentPagedBytes, 220)
        let baseHit = try XCTUnwrap(
            synthesis.lookup(tokens: Array(0 ..< 33), scope: scopeA, query: .init(blockSize: 16)))
        XCTAssertEqual(baseHit.primary.backingID, base.backingID)
        synthesis.endAdoption(pin: baseHit.pin)
        synthesis.close()
        XCTAssertEqual(synthesis.stats.retainedBytes, 0)
    }

    func testDisabledTierInvalidPublicationsAndEvictUnpinnedLeaves() throws {
        let validation = try makeSynthesis()
        let baseline = validation.stats
        let invalid: [CBv2HybridRadixPublication] = [
            pub(.residentHybrid, tokens: [], positions: [16], bytes: 1),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [], bytes: 1),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 0),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16, 16], bytes: 1),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [32, 16], bytes: 1),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [33], bytes: 1),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1, blockSize: 16),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1, maxChunk: 0),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1, media: ""),
            pub(
                .residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1,
                targetOnly: true),
            pub(.residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1, storage: ""),
            pub(.residentPaged, tokens: Array(0 ..< 32), positions: [16, 32], bytes: 1),
            pub(.residentPaged, tokens: Array(0 ..< 32), positions: [32], bytes: 1, blockSize: 16),
            pub(
                .residentHybrid, tokens: Array(0 ..< 32), positions: [16], bytes: 1,
                scope: .init(
                    modelID: "", promptContractID: "c", buildID: "b", layoutDigest: "l",
                    cacheSalt: "s")),
        ]
        for (index, publication) in invalid.enumerated() {
            let outcome = validation.publish(publication)
            XCTAssertTrue(
                outcome == .refused(.invalidPublication) || outcome == .refused(.invalidScope),
                "invalid case \(index): \(outcome)")
        }
        XCTAssertEqual(validation.stats, baseline)
        XCTAssertNil(validation.lookup(tokens: [1], scope: scopeA, query: .init()))
        XCTAssertNil(
            validation.lookup(tokens: [1, 2], scope: scopeA, query: .init(maximumChunkSize: 0)))
        XCTAssertNil(validation.lookup(tokens: [1, 2], scope: scopeA, query: .init(blockSize: 0)))
        let disabled = try XCTUnwrap(
            CBv2HybridRadixSynthesis(
                config: .init(
                    isEnabled: true, residentHybridByteBudget: 0, residentPagedByteBudget: 0,
                    durableCheckpointByteBudget: 0)))
        XCTAssertEqual(
            disabled.publish(pub(.residentHybrid, tokens: [1, 2], positions: [1], bytes: 1)),
            .refused(.disabledTier))

        let manual = try makeSynthesis()
        guard
            case .inserted(let one) = manual.publish(
                pub(.residentHybrid, tokens: Array(0 ..< 16), positions: [16], bytes: 10)),
            case .inserted = manual.publish(
                pub(.residentHybrid, tokens: Array(100 ..< 132), positions: [32], bytes: 20)),
            case .inserted = manual.publish(
                pub(.residentHybrid, tokens: Array(200 ..< 232), positions: [32], bytes: 30))
        else { return XCTFail("manual setup failed") }
        let pin = try XCTUnwrap(
            manual.lookup(tokens: Array(100 ..< 133), scope: scopeA, query: .init()))
        XCTAssertEqual(pin.primary.backingID != one.backingID, true)
        let removed = manual.evictUnpinnedLeaves(tier: .residentHybrid)
        XCTAssertEqual(removed, 2)
        XCTAssertEqual(manual.stats.residentHybridBackings, 1)
        XCTAssertEqual(manual.stats.residentHybridBytes, 20)
        let stillPinned = try XCTUnwrap(
            manual.lookup(tokens: Array(100 ..< 133), scope: scopeA, query: .init()))
        XCTAssertEqual(stillPinned.primary.backingID, pin.primary.backingID)
        manual.endAdoption(pin: pin.pin)
        manual.endAdoption(pin: stillPinned.pin)
        manual.close()
        XCTAssertEqual(manual.stats.retainedBytes, 0)
    }

    func testConcurrentPublishAndLookupKeepAccountingExact() throws {
        let synthesis = try makeSynthesis(hybrid: 1 << 20, paged: 1 << 20, durable: 1 << 20)
        let failures = CBv2HybridRadixTestFailureBox()
        let workers = 16
        let perWorker = 20
        let sharedScope = scopeA
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
            for item in 0 ..< perWorker {
                let base = worker * 10_000 + item * 100
                let tokens = Array(base ..< (base + 32))
                let publication = CBv2HybridRadixPublication(
                    scope: sharedScope, tier: .residentHybrid, tokens: tokens,
                    positions: [16, 32], byteCount: 10, storageIdentity: "c-\(worker)-\(item)")
                let outcome = synthesis.publish(publication)
                if case .inserted = outcome {
                } else {
                    failures.append("publish \(worker)-\(item): \(outcome)")
                }
                if let plan = synthesis.lookup(
                    tokens: tokens + [999_999], scope: sharedScope, query: .init())
                {
                    if plan.matchedTokens != 32 {
                        failures.append("match \(plan.matchedTokens) at \(worker)-\(item)")
                    }
                    synthesis.endAdoption(pin: plan.pin, tokensSaved: plan.matchedTokens)
                } else {
                    failures.append("lookup missed at \(worker)-\(item)")
                }
            }
        }
        XCTAssertEqual(failures.values, [])
        let stats = synthesis.stats
        XCTAssertEqual(stats.backings, workers * perWorker)
        XCTAssertEqual(stats.residentHybridBytes, workers * perWorker * 10)
        XCTAssertEqual(stats.endpoints, workers * perWorker * 2)
        XCTAssertEqual(stats.hits, workers * perWorker)
        XCTAssertEqual(stats.misses, 0)
        XCTAssertEqual(stats.tokensSaved, workers * perWorker * 32)
        synthesis.close()
        XCTAssertEqual(synthesis.stats.retainedBytes, 0)
        XCTAssertEqual(synthesis.stats.backings, 0)
    }

    func testScopeIdentityIsByteExactAndSaltRequired() throws {
        let emptySalt = CBv2HybridRadixScope(
            modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
            layoutDigest: "layout-fp16", cacheSalt: "")
        XCTAssertFalse(emptySalt.isValid)
        let synthesis = try makeSynthesis()
        XCTAssertEqual(
            synthesis.publish(
                pub(.residentHybrid, tokens: [1, 2], positions: [1], bytes: 1, scope: emptySalt)),
            .refused(.invalidScope))

        let composed = CBv2HybridRadixScope(
            modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
            layoutDigest: "layout-fp16", cacheSalt: "\u{00E9}")
        let decomposed = CBv2HybridRadixScope(
            modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
            layoutDigest: "layout-fp16", cacheSalt: "e\u{0301}")
        XCTAssertEqual(composed.cacheSalt, decomposed.cacheSalt)
        XCTAssertNotEqual(composed, decomposed)
        XCTAssertNotEqual(composed.hashValue, decomposed.hashValue)
        let tokens = Array(0 ..< 16)
        guard
            case .inserted = synthesis.publish(
                pub(.residentHybrid, tokens: tokens, positions: [16], bytes: 10, scope: composed))
        else { return XCTFail("composed scope publish failed") }
        XCTAssertNil(synthesis.lookup(tokens: tokens + [9], scope: decomposed, query: .init()))
        let hit = try XCTUnwrap(
            synthesis.lookup(tokens: tokens + [9], scope: composed, query: .init()))
        XCTAssertEqual(hit.matchedTokens, 16)
        synthesis.endAdoption(pin: hit.pin, tokensSaved: 16)

        let mediaComposed = "\u{00E9}"
        let mediaDecomposed = "e\u{0301}"
        guard
            case .inserted = synthesis.publish(
                pub(
                    .residentHybrid, tokens: tokens, positions: [16], bytes: 20,
                    media: mediaComposed, scope: decomposed))
        else { return XCTFail("decomposed media publish failed") }
        XCTAssertNil(
            synthesis.lookup(
                tokens: tokens + [9], scope: decomposed,
                query: .init(mediaIdentity: mediaDecomposed)))
        let mediaHit = try XCTUnwrap(
            synthesis.lookup(
                tokens: tokens + [9], scope: decomposed,
                query: .init(mediaIdentity: mediaComposed)))
        XCTAssertEqual(mediaHit.matchedTokens, 16)
        synthesis.endAdoption(pin: mediaHit.pin, tokensSaved: 16)

        guard
            case .inserted = synthesis.publish(
                pub(
                    .residentHybrid, tokens: [50] + Array(0 ..< 15), positions: [16], bytes: 30,
                    storage: "\u{00E9}")),
            case .inserted = synthesis.publish(
                pub(
                    .residentHybrid, tokens: [60] + Array(0 ..< 15), positions: [16], bytes: 30,
                    storage: "e\u{0301}"))
        else { return XCTFail("byte-exact storage identities should stay distinct") }
        XCTAssertEqual(synthesis.stats.conflicts, 0)
        synthesis.close()
    }
}
