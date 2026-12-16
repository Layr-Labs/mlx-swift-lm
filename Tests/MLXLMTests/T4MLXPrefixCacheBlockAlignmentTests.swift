import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// Block-boundary hash alignment, sub-block continuity and token parity for
/// incrementally growing agentic prompts.
final class T4MLXPrefixCacheBlockAlignmentTests: XCTestCase {
    private let blockSize = 4
    private let kinds = [t4mlxFullLayer()]

    func testGrowingPromptPreservesCommittedBlockHashesAndBoundaries() {
        let hasher = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "agentic-system/v1", scopeID: "tenant")
        let system = [11, 12, 13]
        let turn1 = system + [14, 15, 16]
        let turn2 = turn1 + [17, 18, 19, 20]
        let turn3 = turn2 + [21, 22, 23, 24, 25]

        for tokenCount in 0 ... (3 * blockSize) {
            let prefix = Array(turn3.prefix(tokenCount))
            XCTAssertEqual(hasher.fullBlockCount(tokenCount: tokenCount), tokenCount / blockSize)
            XCTAssertEqual(
                hasher.maxLookupBlocks(tokenCount: tokenCount),
                max(0, tokenCount - 1) / blockSize)
            XCTAssertEqual(hasher.chainHashes(tokens: prefix).count, tokenCount / blockSize)
        }

        // Nothing below one whole block is ever indexed.
        XCTAssertEqual(hasher.chainHashes(tokens: system), [])

        let h1 = hasher.chainHashes(tokens: turn1)
        let h2 = hasher.chainHashes(tokens: turn2)
        let h3 = hasher.chainHashes(tokens: turn3)
        XCTAssertEqual(h1.count, 1)
        XCTAssertEqual(h2.count, 2)
        XCTAssertEqual(h3.count, 3)
        // Appending a turn must not invalidate any committed block boundary.
        XCTAssertEqual(Array(h2.prefix(1)), h1)
        XCTAssertEqual(Array(h3.prefix(2)), h2)
        XCTAssertEqual(Array(h3.prefix(1)), h1)
        XCTAssertEqual(
            h1[0],
            hasher.blockHash(
                parent: nil, blockTokens: Array(turn1.prefix(blockSize)), blockIndex: 0))
        XCTAssertEqual(
            h2[1],
            hasher.blockHash(
                parent: h1[0], blockTokens: Array(turn2[blockSize ..< (2 * blockSize)]),
                blockIndex: 1))

        // A mid-block edit in an uncommitted tail block changes only hashes at
        // and after that block; the prefix through the preceding block stays.
        var editedTail = turn3
        editedTail[2 * blockSize] = 999
        let editedHashes = hasher.chainHashes(tokens: editedTail)
        XCTAssertEqual(Array(editedHashes.prefix(2)), Array(h3.prefix(2)))
        XCTAssertNotEqual(editedHashes[2], h3[2])

        // A numeric-contract or scope change invalidates every block boundary.
        let otherContract = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "agentic-system/v0", scopeID: "tenant")
        let otherTenant = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "agentic-system/v1", scopeID: "other")
        for index in h3.indices {
            XCTAssertNotEqual(otherContract.chainHashes(tokens: turn3)[index], h3[index])
            XCTAssertNotEqual(otherTenant.chainHashes(tokens: turn3)[index], h3[index])
        }
    }

    func testSubBlockTailIsNotIndexedAndBecomesCacheableWhenCompleted() {
        let cache = t4mlxMakeCache(blockSize: blockSize)
        let system = [1, 2, 3]
        cache.donate(
            tokens: system, state: [T4MLXPositionKV(tokens: system)], layerKinds: kinds)
        XCTAssertEqual(cache.stats().entryCount, 0)
        XCTAssertNil(cache.lookup(tokens: system, layerKinds: kinds))

        let turn1 = system + [4, 5, 6]  // one whole block + two-token tail
        cache.donate(
            tokens: turn1, state: [T4MLXPositionKV(tokens: turn1)], layerKinds: kinds)
        XCTAssertEqual(cache.stats().entryCount, 1)
        guard let hit1 = cache.lookup(tokens: turn1, layerKinds: kinds) else {
            return XCTFail("expected whole-block hit")
        }
        XCTAssertEqual(hit1.matched, blockSize)
        t4mlxAssertPositionKV(hit1.prefix[0], tokens: turn1, matched: hit1.matched)
        cache.endAdoption(tokens: turn1, matched: hit1.matched)

        // Growing past the deposited tail still hits the committed block; the
        // unindexed tail positions are recomputed by the caller, never dropped
        // from the match entirely.
        let turn2 = turn1 + [7, 8]
        guard let preDonate = cache.lookup(tokens: turn2, layerKinds: kinds) else {
            return XCTFail("expected committed block to remain reusable while tail grows")
        }
        XCTAssertEqual(preDonate.matched, blockSize)
        t4mlxAssertPositionKV(preDonate.prefix[0], tokens: turn2, matched: preDonate.matched)
        cache.endAdoption(tokens: turn2, matched: preDonate.matched)

        // Completing the second block makes it cacheable. Donation replaces the
        // shadowed shorter entry, and a prompt one token beyond the boundary
        // matches both blocks (the last token is always recomputed).
        cache.donate(
            tokens: turn2, state: [T4MLXPositionKV(tokens: turn2)], layerKinds: kinds)
        XCTAssertEqual(cache.stats().entryCount, 1)
        XCTAssertEqual(cache.bytesInUse, T4MLXPositionKV(tokens: turn2).byteCount)
        let turn3 = turn2 + [9]
        guard let hit3 = cache.lookup(tokens: turn3, layerKinds: kinds) else {
            return XCTFail("expected two-block hit after tail completed")
        }
        XCTAssertEqual(hit3.matched, 2 * blockSize)
        t4mlxAssertPositionKV(hit3.prefix[0], tokens: turn3, matched: hit3.matched)
        cache.endAdoption(tokens: turn3, matched: hit3.matched)

        // An exact block multiple still reserves the final block for logits.
        guard let exact = cache.lookup(tokens: turn2, layerKinds: kinds) else {
            return XCTFail("expected capped hit")
        }
        XCTAssertEqual(exact.matched, blockSize)
        t4mlxAssertPositionKV(exact.prefix[0], tokens: turn2, matched: exact.matched)
        cache.endAdoption(tokens: turn2, matched: exact.matched)
    }

    func testTokenParityAndRequestScopeIdentity() {
        let cache = t4mlxMakeCache(
            blockSize: blockSize, promptContractID: "system/v1", scopeID: "tenantA")
        let tokens = Array(40 ..< 53)  // three blocks + one token
        let mixedKinds = [t4mlxFullLayer(), t4mlxWindowedLayer(4), t4mlxSharedLayer(source: 0)]
        let state: [CBv2SequenceKV?] = [
            T4MLXPositionKV(tokens: tokens), T4MLXPositionKV(tokens: tokens), nil,
        ]
        cache.donate(tokens: tokens, state: state, layerKinds: mixedKinds)

        guard let hit = cache.lookup(tokens: tokens, layerKinds: mixedKinds) else {
            return XCTFail("expected full-layer hit")
        }
        XCTAssertEqual(hit.matched, 3 * blockSize)
        t4mlxAssertPositionKV(hit.prefix[0], tokens: tokens, matched: hit.matched)
        XCTAssertNil(hit.prefix[1], "windowed layers never enter full-history reuse")
        XCTAssertNil(hit.prefix[2], "KV-sharing layers own no storage")
        cache.endAdoption(tokens: tokens, matched: hit.matched)

        // A caller describing a different windowed layout never receives the
        // stored snapshot initialized into a windowed slot.
        if let callerWindowed = cache.lookup(
            tokens: tokens,
            layerKinds: [t4mlxWindowedLayer(4), t4mlxFullLayer(), t4mlxSharedLayer(source: 0)])
        {
            XCTAssertNil(callerWindowed.prefix[0])
            cache.endAdoption(tokens: tokens, matched: callerWindowed.matched)
        }

        // Same token prefix under other scopes never resolves.
        XCTAssertNotNil(
            cache.lookup(tokens: tokens, layerKinds: mixedKinds, cacheSalt: "tenantA")?.matched)
        cache.endAdoption(tokens: tokens, matched: 3 * blockSize, cacheSalt: "tenantA")
        XCTAssertNil(cache.lookup(tokens: tokens, layerKinds: mixedKinds, cacheSalt: "tenantB"))
        XCTAssertNil(cache.lookup(tokens: tokens, layerKinds: mixedKinds, cacheSalt: ""))

        // A request salt replaces the cache-level scope: donating under tenantB
        // is invisible to the cache-level tenantA scope and to nil.
        let isolated = t4mlxMakeCache(
            blockSize: blockSize, promptContractID: "system/v1", scopeID: "tenantA")
        isolated.donate(
            tokens: tokens, state: state, layerKinds: mixedKinds, cacheSalt: "tenantB")
        XCTAssertNil(isolated.lookup(tokens: tokens, layerKinds: mixedKinds))
        XCTAssertNil(isolated.lookup(tokens: tokens, layerKinds: mixedKinds, cacheSalt: "tenantA"))
        XCTAssertNil(isolated.lookup(tokens: tokens, layerKinds: mixedKinds, cacheSalt: "tenantC"))
        guard
            let tenantB = isolated.lookup(
                tokens: tokens, layerKinds: mixedKinds, cacheSalt: "tenantB")
        else {
            return XCTFail("donor scope must resolve")
        }
        XCTAssertEqual(tenantB.matched, 3 * blockSize)
        t4mlxAssertPositionKV(tenantB.prefix[0], tokens: tokens, matched: tenantB.matched)
        isolated.endAdoption(tokens: tokens, matched: tenantB.matched, cacheSalt: "tenantB")

        // Different prompt contracts hash every identical token stream apart.
        let otherContract = CBv2BlockHasher(
            blockSize: blockSize, promptContractID: "system/v2", scopeID: "tenantA")
        XCTAssertNotEqual(
            otherContract.chainHashes(tokens: tokens),
            cache.hasher.chainHashes(tokens: tokens))

        // Partial sub-block prompts use whole blocks only.
        let short = Array(tokens.prefix(7))
        cache.donate(
            tokens: short, state: [T4MLXPositionKV(tokens: short), nil, nil],
            layerKinds: [t4mlxFullLayer(), t4mlxWindowedLayer(4), t4mlxSharedLayer(source: 0)])
        XCTAssertEqual(
            cache.lookup(
                tokens: short,
                layerKinds: [t4mlxFullLayer(), t4mlxWindowedLayer(4), t4mlxSharedLayer(source: 0)])?
                .matched, blockSize)
    }

    func testPreSnapshotDonationUsesWholeBlocksAndSlicesTokenParity() {
        let cache = t4mlxMakeCache(blockSize: blockSize)
        let tokens = Array(100 ..< 110)  // 2 whole blocks + 2-token tail
        let snapshot = T4MLXPositionKV(tokens: tokens)
        cache.donate(
            tokens: tokens,
            snapshots: [snapshot.snapshot()],
            layerKinds: kinds)
        XCTAssertEqual(cache.bytesInUse, snapshot.byteCount)

        guard let hit = cache.lookup(tokens: tokens, layerKinds: kinds) else {
            return XCTFail("expected pre-snapshot hit")
        }
        XCTAssertEqual(hit.matched, 2 * blockSize)
        t4mlxAssertPositionKV(hit.prefix[0], tokens: tokens, matched: hit.matched)
        cache.endAdoption(tokens: tokens, matched: hit.matched)

        // Shorter prefix entirely inside the stored whole blocks still resolves
        // as a slice of the longer entry (sub-block continuity upward).
        let shorter = Array(tokens.prefix(6))
        guard let slice = cache.lookup(tokens: shorter, layerKinds: kinds) else {
            return XCTFail("expected shorter boundary hit from longer entry")
        }
        XCTAssertEqual(slice.matched, blockSize)
        t4mlxAssertPositionKV(slice.prefix[0], tokens: tokens, matched: slice.matched)
        cache.endAdoption(tokens: shorter, matched: slice.matched)
    }
}

/// Resident paged block index must publish only finalized whole blocks and
/// serve incrementally growing prompts with the same last-token cap.
final class T4MLXPrefixCachePagedContinuityTests: XCTestCase {
    private static let blockSize = 32
    private static let pageSize = 16

    private func makeBackend() throws -> PagedKVBackend {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        return try PagedKVBackend(
            layerKinds: [kind],
            config: PagedKVPoolConfig(
                pageSize: Self.pageSize,
                capacityBytes: 512 << 10,
                maxPrefillChunk: Self.pageSize,
                nominalMaxSequenceLength: 128,
                maxBufferLength: Int.max),
            residentPrefixCache: CBv2PagedPrefixCacheConfig(
                blockSize: Self.blockSize,
                promptContractID: "t4-paged-continuity",
                scopeID: "tenant"))
    }

    private func makeState(
        backend: PagedKVBackend, tokenCount: Int, maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        let kind = try XCTUnwrap(backend.layerKinds.first)
        let needs = backend.pageNeeds(layerKinds: backend.layerKinds, maxLength: maxLength)
        try backend.pool.reserve(needs)
        let row = PagedSequenceKV(
            pool: backend.pool,
            kind: kind,
            groupKey: backend.pool.groupKey(forLayer: 0),
            maxLength: maxLength,
            reservedPages: PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: backend.pool.config))
        for _ in 0 ..< tokenCount { _ = row.prepareDecodeWrite() }
        return [row]
    }

    func testIncrementalPagedPublicationNeverIndexesSubBlockTail() throws {
        let backend = try makeBackend()
        let state = try makeState(backend: backend, tokenCount: 96, maxLength: 128)
        defer { backend.release(state) }
        let tokens = Array(0 ..< 97)
        let probe97 = try XCTUnwrap(backend.preparePrefixProbe(tokens: tokens, cacheSalt: nil))
        XCTAssertEqual(probe97.chainHashes.count, 3)
        XCTAssertEqual(probe97.maxLookupBlocks, 3)

        // Only the first finalized block is indexed; the partial tail and the
        // rest of the prompt must not create keys.
        XCTAssertEqual(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probe97.chainHashes, blockIndices: 0 ..< 1), 1)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe97)?.matchedTokens, Self.blockSize)
        let probe64 = try XCTUnwrap(
            backend.preparePrefixProbe(tokens: Array(tokens.prefix(64)), cacheSalt: nil))
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe64)?.matchedTokens, Self.blockSize,
            "exact block multiple reserves the final block for logits: (64-1)/32 = 1 block")

        // Publishing a later block keeps every earlier boundary and deepens the
        // match without rehashing the prefix.
        XCTAssertEqual(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probe97.chainHashes, blockIndices: 1 ..< 2), 1)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe97)?.matchedTokens, 2 * Self.blockSize)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe64)?.matchedTokens, Self.blockSize)

        XCTAssertEqual(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probe97.chainHashes, blockIndices: 2 ..< 3), 1)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe97)?.matchedTokens, 3 * Self.blockSize)
        let probe96 = try XCTUnwrap(
            backend.preparePrefixProbe(tokens: Array(tokens.prefix(96)), cacheSalt: nil))
        XCTAssertEqual(probe96.maxLookupBlocks, 2)
        XCTAssertEqual(
            backend.longestResidentPrefix(for: probe96)?.matchedTokens, 2 * Self.blockSize,
            "a 96-token exact multiple must not adopt all 96 cached positions")

        // Other scopes and other contracts cannot resolve this chain.
        XCTAssertNil(
            backend.preparePrefixProbe(tokens: tokens, cacheSalt: "other").flatMap {
                backend.longestResidentPrefix(for: $0)
            })
    }
}
