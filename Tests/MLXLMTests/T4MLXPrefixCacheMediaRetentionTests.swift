import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// Media-prefix identity semantics: repeated identical media reuse the same
/// bound scope, while a changed digest, tenant, or target-only class never
/// resolves another request's checkpoint.
final class T4MLXPrefixCacheMediaIdentityTests: XCTestCase {
    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private func makeCache() -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: 1 << 20, maximumEntries: 8,
                maximumCheckpointsPerRequest: 2, modelID: "model",
                promptContractID: "template", buildID: "t4-build"))
    }

    private func stage(
        _ cache: CBv2HybridPrefixCache, id: UInt64, media: CBv2HybridPrefixIdentity?,
        targetOnly: Bool
    ) {
        let roots = cache.capture(
            requestID: .init(id), position: 4, chunkSize: 4, spec: spec,
            layers: [
                0: .init(conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))
            ],
            mediaIdentity: media, mediaTargetOnly: targetOnly,
            mediaSideStateRequired: false)
        XCTAssertFalse(roots.isEmpty)
        asyncEval(roots)
    }

    private func publish(
        _ cache: CBv2HybridPrefixCache, id: UInt64, tokens: [Int], salt: String?
    ) async {
        let row = MLXArray.zeros([1, 1, tokens.count, 2])
        asyncEval(row)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: salt,
                kv: [(keys: row, values: row, offset: tokens.count)], backingBytes: 256
            ) { done.resume() }
        }
    }

    func testMediaBindingIsStableForRepeatsAndDistinctAcrossDigestTenantAndText() throws {
        let mediaA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x61, count: 32))
        let mediaB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x62, count: 32))
        var salts = Set<String>()
        for identity in [mediaA, mediaB] {
            for tenant: String? in [nil, "", "tenant-a", "tenant-b"] {
                let first = CBv2Request(
                    id: .init(1), promptTokens: [1, 2], maxTokens: 1, cacheSalt: tenant,
                    hybridPrefixIdentity: identity)
                let repeatRequest = CBv2Request(
                    id: .init(2), promptTokens: [9, 8, 7], maxTokens: 1, cacheSalt: tenant,
                    hybridPrefixIdentity: identity)
                XCTAssertEqual(first.checkpointCacheSalt, repeatRequest.checkpointCacheSalt)
                let textOnly = CBv2Request(
                    id: .init(3), promptTokens: [1, 2], maxTokens: 1, cacheSalt: tenant)
                XCTAssertEqual(textOnly.checkpointCacheSalt, tenant)
                let bound = try XCTUnwrap(first.checkpointCacheSalt)
                XCTAssertNotEqual(bound, tenant)
                XCTAssertTrue(bound.hasPrefix("media-v1:"))
                XCTAssertTrue(salts.insert(bound).inserted)
            }
        }
        XCTAssertEqual(salts.count, 8, "2 digests x 4 tenant scopes never collide")
    }

    func testRepeatedMediaPrefixHitsAndChangedDigestNeverCandidates() async throws {
        let cache = makeCache()
        let tokens = Array(0 ..< 12)
        let mediaA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x71, count: 32))
        let mediaB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x72, count: 32))
        let requestA = CBv2Request(
            id: .init(10), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            hybridPrefixIdentity: mediaA)
        let requestB = CBv2Request(
            id: .init(11), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            hybridPrefixIdentity: mediaB)
        stage(cache, id: requestA.id.raw, media: mediaA, targetOnly: true)
        await publish(
            cache, id: requestA.id.raw, tokens: tokens, salt: requestA.checkpointCacheSalt)

        let repeatRequest = CBv2Request(
            id: .init(12), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            hybridPrefixIdentity: mediaA)
        let matching = cache.candidate(
            tokens: tokens, cacheSalt: repeatRequest.checkpointCacheSalt,
            maximumChunkSize: 4, mediaIdentity: mediaA, mediaTargetOnly: true)
        XCTAssertEqual(matching?.matchedTokens, 4)
        let hit = try XCTUnwrap(
            cache.lookup(
                tokens: tokens, cacheSalt: repeatRequest.checkpointCacheSalt,
                maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.mediaIdentity, mediaA)
        XCTAssertTrue(hit.checkpoint.mediaTargetOnly)
        cache.endAdoption(pin: hit.pin)

        // Changed digest, nil identity, wrong target-only class, and another
        // tenant scope must not select the checkpoint.
        XCTAssertNil(
            cache.candidate(
                tokens: tokens, cacheSalt: requestA.checkpointCacheSalt,
                maximumChunkSize: 4, mediaIdentity: mediaB, mediaTargetOnly: true))
        XCTAssertNil(
            cache.candidate(
                tokens: tokens, cacheSalt: requestA.checkpointCacheSalt,
                maximumChunkSize: 4, mediaIdentity: nil, mediaTargetOnly: true))
        XCTAssertNil(
            cache.candidate(
                tokens: tokens, cacheSalt: requestA.checkpointCacheSalt,
                maximumChunkSize: 4, mediaIdentity: mediaA, mediaTargetOnly: false))
        XCTAssertNil(
            cache.candidate(
                tokens: tokens, cacheSalt: requestB.checkpointCacheSalt,
                maximumChunkSize: 4, mediaIdentity: mediaB, mediaTargetOnly: true))
        XCTAssertNil(
            cache.lookup(
                tokens: tokens, cacheSalt: requestB.checkpointCacheSalt,
                maximumChunkSize: 4))
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testOutOfBandRequestGatesRequirePrefixCacheAndBoundMedia() throws {
        let media = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x81, count: 32))
        let spans = [CBv2ImageSpan(tokenOffset: 1, length: 2)]
        func request(
            bound: Bool, cached: Bool, mediaInput: Bool
        ) -> CBv2Request {
            CBv2Request(
                id: .init(1), promptTokens: [1, 18, 18, 2], maxTokens: 1,
                prefixCacheEnabled: cached,
                multimodal: mediaInput
                    ? CBv2MultimodalInput(spans: spans, attention: .causal) { [] }
                    : nil,
                hybridPrefixIdentity: bound ? media : nil)
        }
        let kinds = [t4mlxFullLayer()]
        XCTAssertFalse(
            request(bound: true, cached: false, mediaInput: true)
                .permitsHybridCheckpoint(layerKinds: kinds, causalMedia: true))
        XCTAssertFalse(
            request(bound: true, cached: false, mediaInput: true)
                .permitsDurableHybridCheckpoint(layerKinds: kinds))
        XCTAssertFalse(
            request(bound: false, cached: true, mediaInput: true)
                .permitsHybridCheckpoint(layerKinds: kinds, causalMedia: true))
        XCTAssertTrue(
            request(bound: true, cached: true, mediaInput: true)
                .permitsHybridCheckpoint(layerKinds: kinds, causalMedia: true))
        // Media is resident-only for causal models unless QSA side state is
        // present; the durable store refuses the same bound causal request.
        XCTAssertFalse(
            request(bound: true, cached: true, mediaInput: true)
                .permitsDurableHybridCheckpoint(layerKinds: kinds))
    }
}

/// Recency, pin retention and eviction behavior exercised in the SDK. Wall
/// clock TTL belongs to the provider's SSD/RAM tiers; the SDK owns monotonic
/// recency and byte-budget eviction.
final class T4MLXPrefixCacheRetentionTests: XCTestCase {
    private let kinds = [t4mlxFullLayer()]

    private func donate(_ cache: PrefixCacheV2, tokens: [Int]) {
        cache.donate(
            tokens: tokens, state: [T4MLXPositionKV(offset: tokens.count)],
            layerKinds: kinds)
    }

    func testRepeatedPrefixDonationRefreshesRetentionRecency() {
        let cache = t4mlxMakeCache(blockSize: 4, maxBytes: 2 * t4mlxMockBytes(offset: 5))
        let tA = Array(10 ..< 15)
        let tB = Array(20 ..< 25)
        let tC = Array(30 ..< 35)
        donate(cache, tokens: tA)
        donate(cache, tokens: tB)

        // Re-donating the same committed prefix refreshes it (dedup path) so
        // the untouched entry is the LRU victim under budget pressure.
        donate(cache, tokens: tA)
        donate(cache, tokens: tC)
        XCTAssertEqual(cache.bytesInUse, 2 * t4mlxMockBytes(offset: 5))
        XCTAssertNil(cache.lookup(tokens: tB, layerKinds: kinds))
        guard let a = cache.lookup(tokens: tA, layerKinds: kinds) else {
            return XCTFail("refreshed entry must survive")
        }
        cache.endAdoption(tokens: tA, matched: a.matched)
        guard let c = cache.lookup(tokens: tC, layerKinds: kinds) else {
            return XCTFail("newest entry must survive")
        }
        cache.endAdoption(tokens: tC, matched: c.matched)
    }

    func testPinnedEntrySurvivesBudgetPressureUntilAdoptionReleases() {
        let oneEntry = t4mlxMockBytes(offset: 5)
        let cache = t4mlxMakeCache(blockSize: 4, maxBytes: 2 * oneEntry)
        let tA = Array(10 ..< 15)
        let tB = Array(20 ..< 25)
        donate(cache, tokens: tA)
        guard let pinned = cache.lookup(tokens: tA, layerKinds: kinds) else {
            return XCTFail("expected initial hit")
        }
        XCTAssertEqual(pinned.matched, 4)
        donate(cache, tokens: tB)

        // Pin entry A (older than B now) and demand only one entry's budget:
        // the unpinned newer B is evicted, never the in-flight A.
        cache.evict(toFit: oneEntry)
        XCTAssertEqual(cache.bytesInUse, oneEntry)
        guard let stillPinned = cache.lookup(tokens: tA, layerKinds: kinds) else {
            return XCTFail("pinned entry must survive budget eviction")
        }
        XCTAssertEqual(stillPinned.matched, 4)
        XCTAssertNil(cache.lookup(tokens: tB, layerKinds: kinds))
        cache.endAdoption(tokens: tA, matched: pinned.matched)
        cache.endAdoption(tokens: tA, matched: stillPinned.matched)

        // Releasing the last pin leaves no hidden pin: a full evict drains it.
        cache.evict(toFit: 0)
        XCTAssertEqual(cache.bytesInUse, 0)
        XCTAssertEqual(cache.stats().entryCount, 0)
    }
}
