import CryptoKit
import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// Media-aware block keys, pre-image prefix sharing, ZDR gating and sub-block
/// prompt-end capture. Every new data path is opt-in; the default-off checks
/// live beside the enabled behavior.
final class T4MLXPrefixCacheGatedFeatureTests: XCTestCase {
    private let blockSize = 4

    // MARK: Media-aware block chain

    func testMediaChainKeepsPreMediaBlocksIdenticalAndBindsMediaAfter() throws {
        let hasher = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "agentic/v1", scopeID: "tenant")
        let tokens = Array(0 ..< 15)
        let mediaA = try XCTUnwrap(
            CBv2PrefixMediaKey(
                identityDigest: Data(SHA256.hash(data: Data("image-a".utf8))),
                firstMediaToken: 6))
        let mediaB = try XCTUnwrap(
            CBv2PrefixMediaKey(
                identityDigest: Data(SHA256.hash(data: Data("image-b".utf8))),
                firstMediaToken: 6))

        let plain = hasher.chainHashes(tokens: tokens)
        let chainedA = hasher.mediaChainHashes(tokens: tokens, mediaKey: mediaA)
        let chainedB = hasher.mediaChainHashes(tokens: tokens, mediaKey: mediaB)
        XCTAssertEqual(chainedA.count, 3)
        XCTAssertEqual(
            Array(chainedA.prefix(1)), Array(plain.prefix(1)),
            "block 0 ends before the media token and must hash as v1 byte for byte")
        XCTAssertNotEqual(chainedA[1], plain[1])
        XCTAssertNotEqual(chainedA[1], chainedB[1])
        XCTAssertNotEqual(
            chainedA[2], chainedB[2],
            "parent chaining binds every later block to the media identity")

        // Exact v2 byte layout for the first media-overlapping block.
        let block = Array(tokens[blockSize ..< 2 * blockSize])
        var input = Data(CBv2BlockHasher.mediaDomain)
        for field in [Data("agentic/v1".utf8), Data("tenant".utf8)] {
            var length = UInt32(field.count).bigEndian
            withUnsafeBytes(of: &length) { input.append(contentsOf: $0) }
            input.append(field)
        }
        input.append(chainedA[0])
        var index = UInt32(1).bigEndian
        withUnsafeBytes(of: &index) { input.append(contentsOf: $0) }
        var extra = mediaA.identityDigest
        var first = UInt32(mediaA.firstMediaToken).bigEndian
        withUnsafeBytes(of: &first) { extra.append(contentsOf: $0) }
        var extraLength = UInt32(extra.count).bigEndian
        withUnsafeBytes(of: &extraLength) { input.append(contentsOf: $0) }
        input.append(extra)
        for token in block {
            var value = UInt32(token).bigEndian
            withUnsafeBytes(of: &value) { input.append(contentsOf: $0) }
        }
        XCTAssertEqual(chainedA[1], Data(SHA256.hash(data: input)))

        // Another tenant or contract changes every block; invalid keys reject.
        let otherScope = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "agentic/v1", scopeID: "other")
        for index in chainedA.indices {
            XCTAssertNotEqual(
                otherScope.mediaChainHashes(tokens: tokens, mediaKey: mediaA)[index],
                chainedA[index])
        }
        XCTAssertNil(CBv2PrefixMediaKey(identityDigest: Data(count: 31), firstMediaToken: 0))
        XCTAssertNil(CBv2PrefixMediaKey(identityDigest: Data(count: 32), firstMediaToken: -1))
    }

    func testMediaBlockKeysFlagParsesConservatively() {
        XCTAssertFalse(CBv2BlockHasher.mediaBlockKeysEnabled(environment: [:]))
        XCTAssertFalse(
            CBv2BlockHasher.mediaBlockKeysEnabled(
                environment: [CBv2BlockHasher.mediaBlockKeysEnvironmentKey: "0"]))
        XCTAssertTrue(
            CBv2BlockHasher.mediaBlockKeysEnabled(
                environment: [CBv2BlockHasher.mediaBlockKeysEnvironmentKey: "1"]))
        XCTAssertTrue(
            CBv2BlockHasher.mediaBlockKeysEnabled(
                environment: [CBv2BlockHasher.mediaBlockKeysEnvironmentKey: " true "]))
    }

    // MARK: Paged resident media boundary

    private func makePagedBackend() throws -> PagedKVBackend {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        return try PagedKVBackend(
            layerKinds: [kind],
            config: PagedKVPoolConfig(
                pageSize: 8, capacityBytes: 512 << 10, maxPrefillChunk: 8,
                nominalMaxSequenceLength: 128, maxBufferLength: Int.max),
            residentPrefixCache: CBv2PagedPrefixCacheConfig(
                blockSize: 16, promptContractID: "t4-media-paged", scopeID: "tenant"))
    }

    private func makePagedState(
        backend: PagedKVBackend, tokenCount: Int, maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        let kind = try XCTUnwrap(backend.layerKinds.first)
        try backend.pool.reserve(
            backend.pageNeeds(layerKinds: backend.layerKinds, maxLength: maxLength))
        let row = PagedSequenceKV(
            pool: backend.pool, kind: kind, groupKey: backend.pool.groupKey(forLayer: 0),
            maxLength: maxLength,
            reservedPages: PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: backend.pool.config))
        for _ in 0 ..< tokenCount { _ = row.prepareDecodeWrite() }
        return [row]
    }

    func testPagedMediaChainSharesOnlyPreMediaBlocksAcrossIdentities() throws {
        let backend = try makePagedBackend()
        let tokens = Array(0 ..< 79)
        let mediaA = try XCTUnwrap(
            CBv2PrefixMediaKey(
                identityDigest: Data(SHA256.hash(data: Data("paged-image-a".utf8))),
                firstMediaToken: 40))
        let mediaB = try XCTUnwrap(
            CBv2PrefixMediaKey(
                identityDigest: Data(SHA256.hash(data: Data("paged-image-b".utf8))),
                firstMediaToken: 40))
        let state = try makePagedState(backend: backend, tokenCount: 79, maxLength: 128)
        defer { backend.release(state) }

        let textProbe = try XCTUnwrap(
            backend.preparePrefixProbe(tokens: tokens, cacheSalt: "tenant", mediaKey: nil))
        let probeA = try XCTUnwrap(
            backend.preparePrefixProbe(tokens: tokens, cacheSalt: "tenant", mediaKey: mediaA))
        let probeB = try XCTUnwrap(
            backend.preparePrefixProbe(tokens: tokens, cacheSalt: "tenant", mediaKey: mediaB))
        XCTAssertEqual(
            Array(probeA.chainHashes.prefix(2)), Array(textProbe.chainHashes.prefix(2)),
            "blocks ending at or before token 40 keep v1 hashes")
        XCTAssertNotEqual(probeA.chainHashes[2], textProbe.chainHashes[2])
        XCTAssertNotEqual(probeA.chainHashes[2], probeB.chainHashes[2])

        XCTAssertEqual(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probeA.chainHashes, blockIndices: 0 ..< 4), 4)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: textProbe)?.matchedTokens, 32,
            "a text request sees only blocks strictly before the media span")
        XCTAssertEqual(backend.longestResidentPrefix(for: probeA)?.matchedTokens, 64)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probeB)?.matchedTokens, 32,
            "another image sees only the pre-media blocks, never media-bearing blocks")
    }

    // MARK: Hybrid bank pre-image sharing

    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private func makeBank() -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: 1 << 20, maximumEntries: 4, maximumCheckpointsPerRequest: 2,
                modelID: "m", promptContractID: "t", buildID: "b"))
    }

    private func stageMedia(
        _ bank: CBv2HybridPrefixCache, id: UInt64, position: Int,
        identity: CBv2HybridPrefixIdentity, firstMedia: Int
    ) {
        let roots = bank.capture(
            requestID: .init(id), position: position, chunkSize: 4, spec: spec,
            layers: [
                0: .init(conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))
            ],
            mediaIdentity: identity, mediaTargetOnly: true, mediaSideStateRequired: false,
            mediaFirstTokenOffset: firstMedia)
        XCTAssertFalse(roots.isEmpty)
        asyncEval(roots)
    }

    private func publishMedia(
        _ bank: CBv2HybridPrefixCache, id: UInt64, tokens: [Int], salt: String,
        shared: CBv2HybridSharedMediaPrefix?
    ) async {
        let row = MLXArray.zeros([1, 1, tokens.count, 2])
        asyncEval(row)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            bank.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: salt,
                kv: [(keys: row, values: row, offset: tokens.count)], backingBytes: 256,
                sharedMediaPrefix: shared
            ) { done.resume() }
        }
    }

    func testSharedMediaPrefixReusesPreImageTextAcrossImagesAndStaysScoped() async throws {
        let bank = makeBank()
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x41, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x42, count: 32))
        let tokens = Array(0 ..< 14)
        let saltA = identityA.binding(cacheSalt: "tenant")
        let saltB = identityB.binding(cacheSalt: "tenant")
        let shared = CBv2HybridSharedMediaPrefix(cacheSalt: "tenant", through: 8)

        stageMedia(bank, id: 1, position: 8, identity: identityA, firstMedia: 8)
        await publishMedia(bank, id: 1, tokens: tokens, salt: saltA, shared: shared)

        // Flag off: the other image sees nothing in its bound scope.
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                mediaFirstTokenOffset: 8))

        // Flag on: its pre-image checkpoint 8 is visible in the tenant scope.
        let hit = try XCTUnwrap(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: shared, mediaFirstTokenOffset: 8))
        XCTAssertEqual(hit.checkpoint.position, 8)
        XCTAssertEqual(hit.checkpoint.mediaIdentity, identityA)
        XCTAssertEqual(hit.kvPrefix[0]?.offset, 8)
        bank.endAdoption(pin: hit.pin)

        // Other tenant, request media earlier than the checkpoint, or text
        // requests never see the shared checkpoint.
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "other-tenant", through: 8),
                mediaFirstTokenOffset: 8))
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: shared, mediaFirstTokenOffset: 4))
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: "tenant", maximumChunkSize: 4,
                mediaIdentity: nil, mediaTargetOnly: false, matchMedia: true,
                sharedMediaPrefix: shared, mediaFirstTokenOffset: nil))

        // Dropping the entry clears both the bound and shared indexes.
        bank.close()
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: shared, mediaFirstTokenOffset: 8))
        XCTAssertEqual(bank.stats.retainedBytes, 0)
    }

    // MARK: ZDR and sub-block prompt end

    func testMemoryOnlyDisablesSharedCachesEvenWithPrefixCacheEnabled() throws {
        let media = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x51, count: 32))
        let memoryOnly = CBv2Request(
            id: .init(1), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true, hybridPrefixIdentity: media)
        XCTAssertFalse(memoryOnly.allowsSharedPrefixCache)
        XCTAssertFalse(
            memoryOnly.permitsHybridCheckpoint(
                layerKinds: [
                    CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
                ],
                causalMedia: true))
        let ordinary = CBv2Request(
            id: .init(2), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant")
        XCTAssertTrue(ordinary.allowsSharedPrefixCache)
        XCTAssertFalse(CBv2Request.requireTenantSaltEnabled(environment: [:]))
        XCTAssertTrue(
            CBv2Request.requireTenantSaltEnabled(
                environment: [CBv2Request.requireTenantSaltEnvironmentKey: "1"]))
    }

    func testSubBlockPromptEndCaptureIsGatedAndReusable() async throws {
        XCTAssertFalse(CBv2HybridPrefixCache.promptEndSubBlockEnabled(environment: [:]))
        XCTAssertTrue(
            CBv2HybridPrefixCache.promptEndSubBlockEnabled(
                environment: [CBv2HybridPrefixCache.promptEndSubBlockEnvironmentKey: "1"]))
        let bank = makeBank()
        let layers: [Int: CBv2RecurrentLayerState] = [
            0: .init(conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))
        ]
        let refused = bank.capture(
            requestID: .init(1), position: 5, chunkSize: 4, spec: spec, layers: layers)
        XCTAssertTrue(refused.isEmpty, "default off keeps the boundary rule")
        let roots = bank.capture(
            requestID: .init(2), position: 5, chunkSize: 4, spec: spec, layers: layers,
            allowsSubBlockBoundary: true)
        XCTAssertFalse(roots.isEmpty)
        asyncEval(roots)
        let tokens = Array(0 ..< 9)
        let row = MLXArray.zeros([1, 1, tokens.count, 2])
        asyncEval(row)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            bank.publish(
                requestID: .init(2), tokens: tokens, cacheSalt: "tenant",
                kv: [(keys: row, values: row, offset: tokens.count)], backingBytes: 256
            ) { done.resume() }
        }
        let hit = try XCTUnwrap(
            bank.lookup(
                tokens: Array(0 ..< 5) + [99, 98], cacheSalt: "tenant", maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 5)
        bank.endAdoption(pin: hit.pin)
        bank.close()
        XCTAssertEqual(bank.stats.retainedBytes, 0)
    }
}
