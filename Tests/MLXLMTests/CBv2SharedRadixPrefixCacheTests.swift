// CBv2SharedRadixPrefixCacheTests.swift
//
// Metadata-level coverage for the opt-in shared COW radix prefix cache:
// canonical identity, owned page references, reservation transfer/conservation,
// leaf-first LRU eviction, refcount/pin protection, adoption with shared
// reservation credit, zero-copy live fork and checkpoint-page publication.
// No KV values are read or written; every assertion is over host-side page
// ids, generations, refcounts, reservations and index metadata. Fixed slabs are
// marked wired in these tests so no Metal dispatch is required; slab-commitment
// behavior is covered by the existing paged backend suites.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("CBv2 shared radix prefix cache", .serialized)
struct CBv2SharedRadixPrefixCacheTests {
    private static let pageSize = 16
    private static let blockSize = 32
    private static let requestSalt = CBv2PagedSharedRadixConfig.requestSalt(
        tenantID: "tenant-a", ownerSalt: "owner-a", modelEpoch: 1)

    private var pageBytes: Int { 2 * Self.pageSize * 1 * 64 * DType.float16.size }
    private var blockBytes: Int { pageBytes * (Self.blockSize / Self.pageSize) }

    private func fullKind() -> CBv2LayerKind {
        CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
    }

    private func makeBackend(
        layerKinds: [CBv2LayerKind]? = nil,
        maximumBytes: Int? = nil,
        capacityBytes: Int = 512 << 10,
        contract: String = "shared-radix-tests",
        scope: String = "model-a|build-1",
        dtype: DType = .float16,
        tenant: String = "tenant-a", owner: String = "owner-a", epoch: UInt64 = 1,
        environment: [String: String] = [:]
    ) throws -> PagedKVBackend {
        let kinds = layerKinds ?? [fullKind()]
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                pageSize: Self.pageSize,
                capacityBytes: capacityBytes,
                dtype: dtype,
                maxPrefillChunk: Self.pageSize,
                nominalMaxSequenceLength: 256,
                maxBufferLength: Int.max),
            sharedRadixPrefixCache: CBv2PagedSharedRadixConfig(
                blockSize: Self.blockSize,
                promptContractID: contract,
                scopeID: scope,
                maximumBytes: maximumBytes ?? (16 * blockBytes),
                tenantID: tenant, ownerSalt: owner, modelEpoch: epoch), environment: environment)
        // These tests exercise allocator/index metadata without Metal.
        backend.markSlabsWired()
        return backend
    }

    private func makeState(
        backend: PagedKVBackend, tokenCount: Int, maxLength: Int
    ) throws -> (state: [CBv2SequenceKV?], row: PagedSequenceKV) {
        let kind = try #require(backend.layerKinds.first)
        let needs = backend.pageNeeds(layerKinds: backend.layerKinds, maxLength: maxLength)
        try backend.pool.reserve(needs)
        let row = PagedSequenceKV(
            pool: backend.pool, kind: kind,
            groupKey: backend.pool.groupKey(forLayer: 0),
            maxLength: maxLength,
            reservedPages: PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: backend.pool.config))
        for _ in 0 ..< tokenCount { _ = row.prepareDecodeWrite() }
        return ([row], row)
    }

    private func probe(
        _ backend: PagedKVBackend, tokens: [Int], salt: String? = Self.requestSalt
    ) throws -> CBv2PagedPrefixProbe {
        try #require(backend.preparePrefixProbe(tokens: tokens, cacheSalt: salt))
    }

    @discardableResult
    private func publish(
        _ backend: PagedKVBackend, state: [CBv2SequenceKV?], tokens: [Int],
        salt: String? = Self.requestSalt, expectBlocks: Int? = nil
    ) throws -> Int {
        let probe = try probe(backend, tokens: tokens, salt: salt)
        let published = backend.publishResidentPrefixBlocks(
            state: state, chainHashes: probe.chainHashes,
            blockIndices: 0 ..< probe.chainHashes.count)
        if let expectBlocks {
            #expect(published == expectBlocks)
        }
        return published
    }

    private func plan(
        _ backend: PagedKVBackend, match: CBv2PagedPrefixMatch, maxLength: Int
    ) throws -> CBv2PrefixReusePlan {
        let capability = CBv2PrefixReuseCapability.derive(
            layerKinds: backend.layerKinds, backend: .pagedFP16)
        #expect(capability.isSupported)
        return try #require(
            capability.plan(
                matchedBoundary: match.matchedTokens,
                maximumSequenceLength: maxLength,
                nominalFullKVBytesPerToken: 256))
    }

    private func adopt(
        _ backend: PagedKVBackend, match: CBv2PagedPrefixMatch, maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        let plan = try plan(backend, match: match, maxLength: maxLength)
        return try backend.makeSequenceState(
            sharing: match, plan: plan, layerKinds: backend.layerKinds, maxLength: maxLength)
    }

    @Test func configValidationRejectsUnsafeLayoutsAndMutualExclusion() throws {
        let kind = fullKind()
        func makeConfig() -> CBv2PagedPrefixCacheConfig {
            CBv2PagedPrefixCacheConfig(
                blockSize: Self.blockSize, promptContractID: "p", scopeID: "s")
        }
        // Both resident caches at once are refused.
        #expect(throws: CBv2KVError.self) {
            _ = try PagedKVBackend(
                layerKinds: [kind],
                config: PagedKVPoolConfig(
                    pageSize: Self.pageSize, capacityBytes: 1 << 20,
                    maxPrefillChunk: Self.pageSize, nominalMaxSequenceLength: 128,
                    maxBufferLength: Int.max),
                residentPrefixCache: makeConfig(),
                sharedRadixPrefixCache: CBv2PagedSharedRadixConfig(
                    blockSize: Self.blockSize, promptContractID: "p", scopeID: "s",
                    maximumBytes: 1 << 20, tenantID: "a", ownerSalt: "user", modelEpoch: 1))
        }
        func badConfig(
            blockSize: Int = Self.blockSize, contract: String = "p", scope: String = "s",
            maximumBytes: Int = 1 << 20
        ) -> CBv2PagedSharedRadixConfig {
            CBv2PagedSharedRadixConfig(
                blockSize: blockSize, promptContractID: contract, scopeID: scope,
                maximumBytes: maximumBytes, tenantID: "a", ownerSalt: "user", modelEpoch: 1)
        }
        for config in [
            badConfig(blockSize: 24),
            badConfig(blockSize: 0),
            badConfig(contract: "  "),
            badConfig(scope: ""),
            badConfig(maximumBytes: 0),
        ] {
            #expect(throws: CBv2KVError.self) {
                _ = try PagedKVBackend(
                    layerKinds: [kind],
                    config: PagedKVPoolConfig(
                        pageSize: Self.pageSize, capacityBytes: 1 << 20,
                        maxPrefillChunk: Self.pageSize, nominalMaxSequenceLength: 128,
                        maxBufferLength: Int.max),
                    sharedRadixPrefixCache: config)
            }
        }
        // A windowed-only layout has no cacheable full layer.
        let windowed = CBv2LayerKind(
            attention: .slidingWindow(128), headDim: 64, kvHeads: 1, queryHeads: 2)
        #expect(throws: CBv2KVError.self) {
            _ = try PagedKVBackend(
                layerKinds: [windowed],
                config: PagedKVPoolConfig(
                    pageSize: Self.pageSize, capacityBytes: 1 << 20,
                    maxPrefillChunk: Self.pageSize, nominalMaxSequenceLength: 128,
                    maxBufferLength: Int.max),
                sharedRadixPrefixCache: badConfig())
        }
        // A bidirectional chunk's K/V depends on its partition; refuse it.
        let bidirectional = CBv2LayerKind(
            attention: .full, isBidirectional: true, headDim: 64, kvHeads: 1, queryHeads: 2)
        #expect(throws: CBv2KVError.self) {
            _ = try PagedKVBackend(
                layerKinds: [bidirectional],
                config: PagedKVPoolConfig(
                    pageSize: Self.pageSize, capacityBytes: 1 << 20,
                    maxPrefillChunk: Self.pageSize, nominalMaxSequenceLength: 128,
                    maxBufferLength: Int.max),
                sharedRadixPrefixCache: badConfig())
        }
        // Auxiliary QSA/extra-storage state is not represented in cached pages.
        let extraStorage = CBv2LayerKind(
            attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2,
            extraStorageBytesPerToken: 16)
        #expect(throws: CBv2KVError.self) {
            _ = try PagedKVBackend(
                layerKinds: [extraStorage],
                config: PagedKVPoolConfig(
                    pageSize: Self.pageSize, capacityBytes: 1 << 20,
                    maxPrefillChunk: Self.pageSize, nominalMaxSequenceLength: 128,
                    maxBufferLength: Int.max),
                sharedRadixPrefixCache: badConfig())
        }
        // A block size too large for one prefill chunk plus a partial page is
        // refused by the pool's chunk-coverage guard now armed by the cache.
        #expect(throws: CBv2KVError.self) {
            _ = try PagedKVBackend(
                layerKinds: [kind],
                config: PagedKVPoolConfig(
                    pageSize: Self.pageSize, capacityBytes: 1 << 20,
                    maxPrefillChunk: 8, nominalMaxSequenceLength: 128,
                    maxBufferLength: Int.max),
                sharedRadixPrefixCache: badConfig(blockSize: 64))
        }
    }

    @Test func canonicalIdentityBindsGeometryContractScopeAndOwnerSalt() throws {
        let tokens = Array(0 ..< 65)
        let base = try makeBackend()
        let baseProbe = try probe(base, tokens: tokens)
        let legacy = CBv2BlockHasher(
            blockSize: Self.blockSize, promptContractID: "shared-radix-tests",
            scopeID: "model-a|build-1")
        #expect(legacy.geometryDigest == nil)
        #expect(baseProbe.hasher.geometryDigest != nil)
        #expect(baseProbe.chainHashes != legacy.chainHashes(tokens: tokens))
        // Owner salt isolates chains while the model/build scope stays bound.
        let saltA = try probe(base, tokens: tokens, salt: Self.requestSalt)
        let saltB = try probe(try makeBackend(owner: "owner-b"), tokens: tokens,
            salt: CBv2PagedSharedRadixConfig.requestSalt(
                tenantID: "tenant-a", ownerSalt: "owner-b", modelEpoch: 1))
        #expect(saltA.chainHashes == baseProbe.chainHashes)
        #expect(saltA.chainHashes != saltB.chainHashes)
        #expect(saltA.hasher.scopeID != saltB.hasher.scopeID)
        #expect(saltB.hasher.geometryDigest == baseProbe.hasher.geometryDigest)
        // Different prompt contract / model build / geometry never share keys.
        let contractProbe = try probe(try makeBackend(contract: "other-contract"), tokens: tokens)
        let scopeProbe = try probe(try makeBackend(scope: "model-b|build-2"), tokens: tokens)
        let bf16Probe = try probe(try makeBackend(dtype: .bfloat16), tokens: tokens)
        #expect(contractProbe.chainHashes != baseProbe.chainHashes)
        #expect(scopeProbe.chainHashes != baseProbe.chainHashes)
        #expect(bf16Probe.chainHashes != baseProbe.chainHashes)
        // Changed token content changes the chain; same token prefix matches.
        var changed = tokens
        changed[17] = 999_999
        let changedProbe = try probe(base, tokens: changed)
        #expect(changedProbe.chainHashes != baseProbe.chainHashes)
        // Same configuration is deterministic.
        let againProbe = try probe(base, tokens: tokens)
        #expect(againProbe.chainHashes == baseProbe.chainHashes)
    }

    @Test func ownedPinsReservationTransferAndAdoptionCredit() throws {
        let tokens = Array(0 ..< 65)  // two reusable blocks plus the live token
        let backend = try makeBackend()
        let groupKey = backend.pool.groupKey(forLayer: 0)
        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        let donorHandles = try #require(donor.row.prefixPageHandles(tokens: 0 ..< 64))
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        #expect(try publish(backend, state: donor.state, tokens: tokens, expectBlocks: 2) == 2)
        let stats = try #require(backend.residentPrefixCacheStats)
        #expect(stats.blockCount == 2)
        #expect(stats.bytesIndexed == 2 * blockBytes)
        #expect(stats.ownedCacheBytes == stats.bytesIndexed)
        // Cache owns one page reference per node page; the donor still owns its
        // row reference and its reservation was transferred to the nodes.
        for handle in donorHandles {
            #expect(backend.pool.refCount(for: handle) == 2)
        }
        #expect(donor.row.sharedPageCredit == 4)
        #expect(donor.row.sharedPrefixProtectedThrough == 64)
        backend.release(donor.state)
        for handle in donorHandles {
            #expect(backend.pool.refCount(for: handle) == 1)
        }
        // Cache reservations remain charged while the nodes are cached.
        #expect(backend.pool.bytesReserved == 4 * pageBytes)

        let match = try #require(
            backend.longestResidentPrefix(for: try probe(backend, tokens: tokens)))
        #expect(match.matchedTokens == 64)
        #expect(match.chainHashes.count == 2)
        // Same-owner salt isolation: another owner sees a miss.
        #expect(backend.preparePrefixProbe(tokens: tokens, cacheSalt: "other") == nil)

        // Adopter reserves only its private suffix pages and credits the
        // shared prefix; its table is the canonical node pages zero-copy.
        let maxLength = 128  // 8 pages total, 4 shared -> 4 private
        let adopter = try adopt(backend, match: match, maxLength: maxLength)
        let row = try #require(adopter[0] as? PagedSequenceKV)
        #expect(row.sharedPageCredit == 4)
        #expect(row.frozenHighWater == 64)
        #expect(row.sharedPrefixProtectedThrough == 64)
        let adoptedHandles = try #require(row.prefixPageHandles(tokens: 0 ..< 64))
        #expect(adoptedHandles.map(\.page) == donorHandles.map(\.page))
        for handle in donorHandles {
            #expect(backend.pool.refCount(for: handle) == 2)
        }
        // Cache nodes (4 pages) + adopter private suffix (4 pages).
        #expect(backend.pool.bytesReserved == 8 * pageBytes)
        backend.release(adopter)
        for handle in donorHandles {
            #expect(backend.pool.refCount(for: handle) == 1)
        }
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)

        // Closing the cache drains every unpinned leaf and its reservation.
        backend.sharedRadixIndex?.close()
        #expect(backend.residentPrefixCacheStats?.blockCount == 0)
        #expect(backend.pool.bytesReserved == 0)
        let group = backend.pool.group(groupKey)
        #expect(group.freeList.count == group.usablePageCount)
        #expect(!group.freeList.contains(0))
        for handle in donorHandles {
            #expect(backend.pool.refCount(for: handle) == 0)
        }
    }

    private func pinAndRefuseThenRelease() throws {
        let backend = try makeBackend(maximumBytes: blockBytes)
        let oldTokens = Array(50 ..< 83)
        let old = try makeState(backend: backend, tokenCount: 32, maxLength: 32)
        #expect(try publish(backend, state: old.state, tokens: oldTokens, expectBlocks: 1) == 1)
        backend.release(old.state)
        #expect(backend.residentPrefixCacheStats?.blockCount == 1)
        let match = try #require(
            backend.longestResidentPrefix(for: try probe(backend, tokens: oldTokens)))
        let pinned = try adopt(backend, match: match, maxLength: 32)
        #expect(backend.residentPrefixCacheStats?.blockCount == 1)
        #expect((pinned[0] as? PagedSequenceKV)?.frozenHighWater == 32)

        let thirdTokens = Array(2000 ..< 2033)
        let third = try makeState(backend: backend, tokenCount: 32, maxLength: 32)
        let thirdProbe = try probe(backend, tokens: thirdTokens)
        let refused = backend.publishResidentPrefixBlocks(
            state: third.state, chainHashes: thirdProbe.chainHashes,
            blockIndices: 0 ..< thirdProbe.chainHashes.count)
        #expect(refused == 0)
        #expect(backend.residentPrefixCacheStats?.blockCount == 1)
        #expect((backend.residentPrefixCacheStats?.pinnedEvictionSkips ?? 0) > 0)
        // Once the adopter releases, its node is unpinned and the publish can
        // evict the old leaf and cache the third prompt.
        backend.release(pinned)
        #expect(
            backend.publishResidentPrefixBlocks(
                state: third.state, chainHashes: thirdProbe.chainHashes,
                blockIndices: 0 ..< thirdProbe.chainHashes.count) == 1)
        #expect(
            backend.longestResidentPrefix(for: try probe(backend, tokens: thirdTokens))?
                .matchedTokens == 32)
        backend.release(third.state)
        backend.sharedRadixIndex?.close()
        #expect(backend.pool.bytesReserved == 0)
    }

    @Test func leafFirstLRUEvictionRespectsBudgetAndUnpinnedLeaves() throws {
        let backend = try makeBackend(maximumBytes: 2 * blockBytes)
        let tokens = Array(0 ..< 65)  // two nodes
        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        #expect(try publish(backend, state: donor.state, tokens: tokens, expectBlocks: 2) == 2)
        backend.release(donor.state)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)

        // A different one-block prompt needs budget; the LRU unpinned leaf
        // (depth 1 of the old chain) is evicted, preserving the ancestor.
        let otherTokens = Array(1000 ..< 1033)
        let other = try makeState(backend: backend, tokenCount: 32, maxLength: 32)
        #expect(try publish(backend, state: other.state, tokens: otherTokens, expectBlocks: 1) == 1)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)
        #expect(backend.residentPrefixCacheStats?.evictions == 1)
        let oldProbe = try probe(backend, tokens: tokens)
        #expect(backend.longestResidentPrefix(for: oldProbe)?.matchedTokens == 32)
        #expect(
            backend.longestResidentPrefix(for: try probe(backend, tokens: otherTokens))?
                .matchedTokens == 32)
        backend.release(other.state)
        backend.sharedRadixIndex?.close()
        #expect(backend.pool.bytesReserved == 0)

        try pinAndRefuseThenRelease()
    }

    @Test func liveForkIsZeroCopyAndReservesOnlyThePrivateSuffix() throws {
        let backend = try makeBackend()
        let tokens = Array(0 ..< 65)
        let source = try makeState(backend: backend, tokenCount: 64, maxLength: 96)
        let sourceHandles = try #require(source.row.prefixPageHandles(tokens: 0 ..< 64))
        let groupKey = backend.pool.groupKey(forLayer: 0)
        let freeBefore = backend.pool.group(groupKey).freeList.count
        let forked = try backend.forkSharedRadixPrefix(
            from: source.state, tokens: tokens, through: 64, maxLength: 96,
            cacheSalt: Self.requestSalt)
        let forkedRow = try #require(forked[0] as? PagedSequenceKV)
        #expect(forkedRow.table.prefix(4) == source.row.table.prefix(4))
        #expect(forkedRow.sharedPageCredit == 4)
        #expect(forkedRow.frozenHighWater == 64)
        #expect(forkedRow.sharedPrefixProtectedThrough == 64)
        #expect(source.row.sharedPrefixProtectedThrough == 64)
        // Cache nodes own 4 pages, source retains its remaining 2 reservation
        // pages, fork reserves its 6 - 4 = 2 private pages.
        #expect(backend.pool.bytesReserved == 8 * pageBytes)
        #expect(backend.pool.group(groupKey).freeList.count == freeBefore)
        for handle in sourceHandles {
            #expect(backend.pool.refCount(for: handle) == 3)  // cache + source + fork
        }
        // Both rows continue at token 64 into distinct private pages; the
        // shared prefix pages are untouched.
        let sourcePage = source.row.prepareDecodeWrite().page
        let forkPage = forkedRow.prepareDecodeWrite().page
        #expect(sourcePage != forkPage)
        #expect(!sourceHandles.map(\.page).contains(sourcePage))
        #expect(!sourceHandles.map(\.page).contains(forkPage))
        #expect(source.row.table.prefix(4) == forkedRow.table.prefix(4))
        backend.release(source.state)
        backend.release(forked)
        // Cache nodes remain, owning the shared prefix.
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        backend.sharedRadixIndex?.close()
        #expect(backend.pool.bytesReserved == 0)
        let group = backend.pool.group(groupKey)
        #expect(group.freeList.count == group.usablePageCount)
    }

    @Test func forkFallbackWithoutCacheBudgetStaysZeroCopyAndConservative() throws {
        let backend = try makeBackend(maximumBytes: 1)  // refuses every node
        let tokens = Array(0 ..< 65)
        let source = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        let forked = try backend.forkSharedRadixPrefix(
            from: source.state, tokens: tokens, through: 64, maxLength: 64,
            cacheSalt: Self.requestSalt)
        let forkedRow = try #require(forked[0] as? PagedSequenceKV)
        #expect(backend.residentPrefixCacheStats?.blockCount == 0)
        #expect(forkedRow.sharedPageCredit == 0)
        #expect(forkedRow.frozenHighWater == 64)
        #expect(forkedRow.sharedPrefixProtectedThrough == 64)
        #expect(source.row.sharedPrefixProtectedThrough == 64)
        #expect(forkedRow.table == source.row.table)
        // Both rows conservatively reserve their full rows.
        #expect(backend.pool.bytesReserved == 8 * pageBytes)
        backend.release(source.state)
        backend.release(forked)
        #expect(backend.pool.bytesReserved == 0)
        let group = backend.pool.group(backend.pool.groupKey(forLayer: 0))
        #expect(group.freeList.count == group.usablePageCount)
    }

    @Test func forkRejectsSlidingLayoutsUnalignedPrefixesAndShortMaxLength() throws {
        let windowed = CBv2LayerKind(
            attention: .slidingWindow(128), headDim: 64, kvHeads: 1, queryHeads: 2)
        let windowedBackend = try makeBackend(layerKinds: [fullKind(), windowed])
        let tokens = Array(0 ..< 65)
        let noRows: [CBv2SequenceKV?] = [nil, nil]
        // A layout containing sliding-window attention is never zero-copy
        // forked, even before the source rows are inspected.
        #expect(throws: CBv2KVError.self) {
            _ = try windowedBackend.forkSharedRadixPrefix(
                from: noRows, tokens: tokens, through: 64, maxLength: 64,
                cacheSalt: Self.requestSalt)
        }
        let backend = try makeBackend()
        let source = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        // Unaligned prefix refused without mutation.
        #expect(throws: CBv2KVError.self) {
            _ = try backend.forkSharedRadixPrefix(
                from: source.state, tokens: tokens, through: 48, maxLength: 64,
                cacheSalt: Self.requestSalt)
        }
        // Prefix longer than the destination row bound refused.
        #expect(throws: CBv2KVError.self) {
            _ = try backend.forkSharedRadixPrefix(
                from: source.state, tokens: tokens, through: 64, maxLength: 32,
                cacheSalt: Self.requestSalt)
        }
        #expect(backend.residentPrefixCacheStats?.blockCount == 0)
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        backend.release(source.state)
    }

    @Test func checkpointPrefixPublicationRestoresIntoSharedNodes() throws {
        // Simulate a restored complete-checkpoint row: pages exist exclusively
        // in the row, not yet in the index. Explicit publication transfers them
        // into shared nodes; a later adopter shares those canonical pages.
        let backend = try makeBackend()
        let tokens = Array(0 ..< 65)
        let imported = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        let handles = try #require(imported.row.prefixPageHandles(tokens: 0 ..< 64))
        let published = backend.publishSharedRadixPrefix(
            state: imported.state, tokens: tokens, through: 64, cacheSalt: Self.requestSalt)
        #expect(published == 2)
        #expect(imported.row.sharedPageCredit == 4)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)
        backend.release(imported.state)
        let match = try #require(
            backend.longestResidentPrefix(for: try probe(backend, tokens: tokens)))
        #expect(match.matchedTokens == 64)
        let adopter = try adopt(backend, match: match, maxLength: 64)
        let row = try #require(adopter[0] as? PagedSequenceKV)
        #expect(row.table == handles.map(\.page))
        #expect(row.sharedPageCredit == 4)
        #expect(row.frozenHighWater == 64)
        #expect(row.sharedPrefixProtectedThrough == 64)
        // The complete prefix fits entirely in shared nodes: no private reserve.
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        backend.release(adopter)
        backend.sharedRadixIndex?.close()
        #expect(backend.pool.bytesReserved == 0)
    }

    @Test func multiLayerSharingAndBorrowedLayerGeometry() throws {
        // Two storage-owning full layers plus one KV-borrowing layer. Each
        // owning layer keeps its own pages/reservation; borrowed layers never
        // hold pages in a bundle.
        let shared = fullKind()
        let borrowed = CBv2LayerKind(
            attention: .full, sharesKVWithLayer: 0, headDim: 64, kvHeads: 1, queryHeads: 2)
        let backend = try makeBackend(layerKinds: [shared, shared, borrowed])
        let tokens = Array(0 ..< 65)
        let needs = backend.pageNeeds(layerKinds: backend.layerKinds, maxLength: 64)
        try backend.pool.reserve(needs)
        var state: [CBv2SequenceKV?] = []
        var rows: [PagedSequenceKV] = []
        for (index, kind) in backend.layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                state.append(nil)
                continue
            }
            let row = PagedSequenceKV(
                pool: backend.pool, kind: kind,
                groupKey: backend.pool.groupKey(forLayer: index),
                maxLength: 64,
                reservedPages: PagedKVPool.pageDemand(
                    kind: kind, maxLength: 64, config: backend.pool.config))
            for _ in 0 ..< 64 { _ = row.prepareDecodeWrite() }
            rows.append(row)
            state.append(row)
        }
        let probe = try probe(backend, tokens: tokens)
        let published = backend.publishResidentPrefixBlocks(
            state: state, chainHashes: probe.chainHashes,
            blockIndices: 0 ..< probe.chainHashes.count)
        #expect(published == 2)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)
        #expect(backend.residentPrefixCacheStats?.bytesIndexed == 2 * 2 * blockBytes)
        #expect(rows[0].sharedPageCredit == 4)
        #expect(rows[1].sharedPageCredit == 4)
        let match = try #require(backend.longestResidentPrefix(for: probe))
        let plan = try plan(backend, match: match, maxLength: 64)
        let adopter = try backend.makeSequenceState(
            sharing: match, plan: plan, layerKinds: backend.layerKinds, maxLength: 64)
        #expect(adopter.count == 3)
        #expect(adopter[2] == nil)
        let adopter0 = try #require(adopter[0] as? PagedSequenceKV)
        let adopter1 = try #require(adopter[1] as? PagedSequenceKV)
        #expect(adopter0.table == rows[0].table)
        #expect(adopter1.table == rows[1].table)
        #expect(adopter0.sharedPageCredit == 4 && adopter1.sharedPageCredit == 4)
        #expect(adopter0.frozenHighWater == 64 && adopter1.frozenHighWater == 64)
        #expect(adopter0.sharedPrefixProtectedThrough == 64)
        #expect(adopter1.sharedPrefixProtectedThrough == 64)
        backend.release(adopter)
        backend.release(state)
        backend.sharedRadixIndex?.close()
        #expect(backend.pool.bytesReserved == 0)
    }

    @Test func pageIdentityConflictQuarantinesPagesWithoutPermanentPinning() throws {
        let backend = try makeBackend()
        let tokensA = Array(0 ..< 65)
        let tokensB = Array(500 ..< 565)
        // Two blocks are published (credit 4) while the row keeps a private
        // suffix reservation, so a conflicting third-block proposal is not
        // rejected by reservation accounting before reaching page identity.
        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 128)
        #expect(try publish(backend, state: donor.state, tokens: tokensA, expectBlocks: 2) == 2)
        let statsBefore = try #require(backend.residentPrefixCacheStats)
        #expect(statsBefore.blockCount == 2)

        // The same physical pages proposed under a different key must not form
        // a second node/alias; involved pages are quarantined without unpinning
        // the existing live nodes.
        let otherProbe = try probe(backend, tokens: tokensB, salt: Self.requestSalt)
        let publishedOther = backend.publishResidentPrefixBlocks(
            state: donor.state, chainHashes: otherProbe.chainHashes,
            blockIndices: 0 ..< 1)
        #expect(publishedOther == 0)
        let statsAfter = try #require(backend.residentPrefixCacheStats)
        #expect(statsAfter.blockCount == 2)
        #expect(statsAfter.refusedBlocks > statsBefore.refusedBlocks)
        #expect(statsAfter.quarantinedPages == 2)
        #expect(backend.sharedRadixIndex?.quarantinedPageCount == 2)
        #expect(
            backend.longestResidentPrefix(for: try probe(backend, tokens: tokensA))?
                .matchedTokens == 64)

        // Existing nodes remain evictable once the donor releases: no
        // permanently unevictable node and no reservation leak.
        backend.release(donor.state)
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        let evicted = backend.evictUnpinnedSharedRadixLeaves()
        #expect(evicted.nodes == 2)
        #expect(backend.pool.bytesReserved == 0)
        #expect(backend.residentPrefixCacheStats?.blockCount == 0)
        let group = backend.pool.group(backend.pool.groupKey(forLayer: 0))
        #expect(group.freeList.count == group.usablePageCount)

        // Reusing the freed physical pages advances their generations and can
        // be cached again (old quarantined handles are stale).
        let fresh = try makeState(backend: backend, tokenCount: 32, maxLength: 32)
        let freshProbe = try probe(backend, tokens: Array(900 ..< 933), salt: Self.requestSalt)
        #expect(
            backend.publishResidentPrefixBlocks(
                state: fresh.state, chainHashes: freshProbe.chainHashes,
                blockIndices: 0 ..< freshProbe.chainHashes.count) == 1)
        backend.release(fresh.state)
        backend.closeSharedRadixPrefixCache()
        #expect(backend.pool.bytesReserved == 0)
    }

    @Test func ownerSaltIsEnforcedByDefaultAtBackendBoundary() throws {
        let tokens = Array(0 ..< 65)
        let backend = try makeBackend()
        #expect(backend.preparePrefixProbe(tokens: tokens, cacheSalt: nil) == nil)
        #expect(backend.preparePrefixProbe(tokens: tokens, cacheSalt: "   ") == nil)
        let accepted = try #require(
            backend.preparePrefixProbe(tokens: tokens, cacheSalt: Self.requestSalt))
        #expect(accepted.hasher.promptContractID == "shared-radix-tests")

        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        #expect(
            backend.publishSharedRadixPrefix(
                state: donor.state, tokens: tokens, through: 64, cacheSalt: nil) == 0)
        #expect(
            backend.publishSharedRadixPrefix(
                state: donor.state, tokens: tokens, through: 64, cacheSalt: "  ") == 0)
        #expect(throws: CBv2KVError.self) {
            _ = try backend.forkSharedRadixPrefix(
                from: donor.state, tokens: tokens, through: 64, maxLength: 64,
                cacheSalt: nil)
        }
        #expect(
            backend.publishSharedRadixPrefix(
                state: donor.state, tokens: tokens, through: 64, cacheSalt: Self.requestSalt) == 2)
        backend.release(donor.state)
        #expect(
            backend.longestResidentPrefix(
                for: try probe(backend, tokens: tokens, salt: Self.requestSalt))?
                .matchedTokens == 64)
        #expect(backend.preparePrefixProbe(tokens: tokens, cacheSalt: "owner-b") == nil)
        backend.closeSharedRadixPrefixCache()
    }

    @Test func tenantEpochAndRollbackIsolation() throws {
        let tokens = Array(0 ..< 65)
        let backend = try makeBackend()
        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        defer { backend.release(donor.state) }
        #expect(backend.publishSharedRadixPrefix(
            state: donor.state, tokens: tokens, through: 64, cacheSalt: "owner-b") == 0)
        #expect(try publish(backend, state: donor.state, tokens: tokens) == 2)
        let local = try probe(backend, tokens: tokens)
        for foreign in [try makeBackend(tenant: "tenant-b"), try makeBackend(epoch: 2)] {
            let foreignSalt = try #require(foreign.sharedRadixIndex?.config.requestSalt)
            #expect(foreign.preparePrefixProbe(tokens: tokens, cacheSalt: Self.requestSalt) == nil)
            #expect(backend.preparePrefixProbe(tokens: tokens, cacheSalt: foreignSalt) == nil)
            let other = try probe(foreign, tokens: tokens, salt: foreignSalt)
            #expect(local.chainHashes != other.chainHashes)
            #expect(backend.longestResidentPrefix(for: other) == nil)
            #expect(foreign.publishSharedRadixPrefix(
                state: donor.state, tokens: tokens, through: 64, cacheSalt: foreignSalt) == 0)
        }
        #expect(throws: CBv2KVError.self) { _ = try makeBackend(tenant: " ") }
        #expect(throws: CBv2KVError.self) { _ = try makeBackend(owner: "") }
        for value in ["0", "malformed"] {
            let cold = try makeBackend(environment: [CBv2PagedSharedRadixConfig.environmentKey: value])
            #expect(cold.sharedRadixIndex == nil)
            #expect(cold.preparePrefixProbe(tokens: tokens, cacheSalt: Self.requestSalt) == nil)
        }
        let match = try #require(backend.longestResidentPrefix(for: local))
        backend.closeSharedRadixPrefixCache()
        #expect(backend.longestResidentPrefix(for: local) == nil)
        #expect(throws: CBv2KVError.self) { _ = try adopt(backend, match: match, maxLength: 128) }
    }

    @Test func publicLifecycleHooksDrainPinnedNodesWhenRowsRelease() throws {
        let backend = try makeBackend()
        let tokens = Array(0 ..< 65)
        let donor = try makeState(backend: backend, tokenCount: 64, maxLength: 64)
        #expect(try publish(backend, state: donor.state, tokens: tokens, expectBlocks: 2) == 2)
        backend.release(donor.state)
        let match = try #require(
            backend.longestResidentPrefix(for: try probe(backend, tokens: tokens)))
        let adopter = try adopt(backend, match: match, maxLength: 64)
        #expect(backend.pool.bytesReserved == 4 * pageBytes)

        // Closing while an adopter still pins the chain evicts nothing pinned;
        // releasing the row after close auto-drains the remaining nodes.
        let closed = backend.closeSharedRadixPrefixCache()
        #expect(closed.nodes == 0)
        #expect(backend.residentPrefixCacheStats?.blockCount == 2)
        #expect(backend.pool.bytesReserved == 4 * pageBytes)
        backend.release(adopter)
        #expect(backend.residentPrefixCacheStats?.blockCount == 0)
        #expect(backend.pool.bytesReserved == 0)
        #expect(backend.evictUnpinnedSharedRadixLeaves().nodes == 0)
        #expect(backend.evictSharedRadixPrefixCache(bytesNeeded: 1) == 0)
    }
}
