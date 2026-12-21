// PagedSharedRadixCache.swift
//
// Resident prefix cache with explicit copy-on-write ownership over the paged
// KV pool. Unlike the parent PagedPrefixBlockIndex (a non-owning hash -> page
// map whose cached pages have refCount zero and are stolen by ordinary
// allocation), each canonical chunk node here owns one page reference and its
// transfer of reservation charge until it is evicted. Nodes are immutable and
// shared zero-copy by every adopting row; eviction is leaf-first LRU and never
// removes a node any live row still references.
//
// Identity is canonical per configured chunk: the hasher folds a geometry
// digest (page/chunk size, every layer's attention/storage key), the prompt
// contract, the model/scope identity and the authenticated owner salt into the
// chained block hash, so nodes from another layout, model or tenant never
// match. Publication transfers reservation credit from the publishing row to
// the node; adoption reserves only the adopter's private suffix and credits the
// shared prefix. Reservation conservation is therefore:
//
//     pool.pagesReserved = sum(rows' (reservedPages - sharedPageCredit))
//                          + sum(cached nodes' reserved pages)
//
// A node is evictable only when it is a leaf and every one of its pages has
// exactly the cache pin (pool refCount == 1); a live row or branch raises the
// count and protects the node until release.

import CryptoKit
import Foundation

public struct CBv2PagedSharedRadixConfig: Sendable, Equatable {
    /// Tokens per canonical cache chunk. Must be a positive multiple of the
    /// pool's page size; one chunk is one immutable radix node.
    public var blockSize: Int
    /// Immutable prompt-contract identity (template/tokenizer/config digest).
    public var promptContractID: String
    /// Model/build scope. Within-provider same-owner policy: this identifies
    /// the loaded model instance's artifact/build; per-request `cacheSalt`
    /// further separates authenticated owners.
    public var scopeID: String
    /// Cache-owned node byte budget (`ownedCacheBytes`); positive. Nodes are
    /// evicted leaf-first LRU to honor it. Pool reservation remains the hard
    /// capacity bound.
    public var maximumBytes: Int
    /// Optional node-count cap (`0` = unbounded; the byte budget and pool
    /// reservation still bound growth).
    public var maximumNodes: Int
    public static let environmentKey = "DARKBLOOM_CBV2_SHARED_RADIX"
    /// Construct a fresh backend per authenticated tenant, user and loaded model epoch.
    public let tenantID: String
    public let ownerSalt: String
    public let modelEpoch: UInt64

    /// Derive the request salt from authenticated request metadata and the current load epoch.
    /// A bare user ID must never select the cache, even for two tenants with the same user ID.
    public static func requestSalt(tenantID: String, ownerSalt: String, modelEpoch: UInt64) -> String {
        let fields = ["cbv2-radix-v1", tenantID, ownerSalt, String(modelEpoch)]
        let bytes = fields.map { "\($0.utf8.count):\($0)" }.joined().utf8
        return Data(SHA256.hash(data: Data(bytes))).base64EncodedString()
    }

    var requestSalt: String {
        Self.requestSalt(tenantID: tenantID, ownerSalt: ownerSalt, modelEpoch: modelEpoch)
    }

    public init(
        blockSize: Int = CBv2PagedDefaults.pageSize,
        promptContractID: String,
        scopeID: String,
        maximumBytes: Int,
        maximumNodes: Int = 0,
        tenantID: String, ownerSalt: String, modelEpoch: UInt64
    ) {
        self.blockSize = blockSize
        self.promptContractID = promptContractID
        self.scopeID = scopeID
        self.maximumBytes = maximumBytes
        self.maximumNodes = maximumNodes
        self.tenantID = tenantID
        self.ownerSalt = ownerSalt
        self.modelEpoch = modelEpoch
    }
}

final class PagedSharedRadixCache: @unchecked Sendable {
    let config: CBv2PagedSharedRadixConfig
    let pool: PagedKVPool
    let layerKinds: [CBv2LayerKind]
    let geometryDigest: Data
    private let tree: CBv2SharedKVRadixTree<PagedKVPageHandle, PagedKVGroupKey>
    private let lock = NSLock()
    private var closed = false

    init(
        pool: PagedKVPool, layerKinds: [CBv2LayerKind],
        config: CBv2PagedSharedRadixConfig
    ) throws {
        guard config.blockSize > 0, UInt64(config.blockSize) <= UInt64(UInt32.max),
            config.blockSize % pool.config.pageSize == 0
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix block size \(config.blockSize) must fit UInt32 and be "
                    + "a positive multiple of page size \(pool.config.pageSize)")
        }
        guard config.maximumBytes > 0, config.maximumNodes >= 0 else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix requires positive maximumBytes and nonnegative maximumNodes")
        }
        let contract = config.promptContractID.trimmingCharacters(in: .whitespacesAndNewlines)
        let scope = config.scopeID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !contract.isEmpty, !scope.isEmpty,
            !config.tenantID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            !config.ownerSalt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix requires nonempty contract, scope, tenant and owner "
                    + "(within-provider same-owner identity)")
        }
        if let declared = pool.config.prefixSharingBlockSize,
            declared != config.blockSize
        {
            throw CBv2KVError.backendIneligible(
                reason: "pool prefixSharingBlockSize \(declared) does not match shared radix "
                    + "block size \(config.blockSize)")
        }
        guard layerKinds.contains(where: Self.isCacheable) else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix requires a storage-owning full-attention layer")
        }
        guard layerKinds.allSatisfy({ !$0.isBidirectional }) else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix requires causal layers; a bidirectional chunk "
                    + "changes prefix K/V with the chunk partition")
        }
        guard pool.config.quantization == nil,
            !pool.groupKeys.contains(where: { $0.quantization != nil })
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix requires unquantized native paged KV storage")
        }
        guard
            layerKinds.allSatisfy({
                $0.extraStorageBytesPerToken == 0 && $0.qwen4IndexerCompressRatio == nil
            })
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix does not cache auxiliary QSA/extra-storage state")
        }
        guard layerKinds.count == pool.layerDTypes.count else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix layout does not match paged pool layer count")
        }
        self.config = config
        self.pool = pool
        self.layerKinds = layerKinds
        self.geometryDigest = Self.makeGeometryDigest(
            layerKinds: layerKinds, pool: pool, blockSize: config.blockSize)
        let owner = CBv2SharedKVRadixPageOwner<PagedKVPageHandle, PagedKVGroupKey>(
            retain: { pages in pool.retainPages(pages) },
            release: { pages in
                var byGroup: [PagedKVGroupKey: [Int32]] = [:]
                for handle in pages {
                    byGroup[handle.group, default: []].append(handle.page)
                }
                for key in byGroup.keys.sorted(by: { $0.description < $1.description }) {
                    pool.freePages(group: key, pages: byGroup[key]!)
                }
            },
            isBranchRetained: { pages in
                for handle in pages {
                    guard let count = pool.refCount(for: handle), count == 1 else { return true }
                }
                return false
            },
            unreserve: { counts in pool.unreserve(counts) })
        self.tree = CBv2SharedKVRadixTree<PagedKVPageHandle, PagedKVGroupKey>(
            blockSize: config.blockSize, maximumBytes: config.maximumBytes,
            maximumNodes: config.maximumNodes, owner: owner)
    }

    static func isCacheable(_ kind: CBv2LayerKind) -> Bool {
        guard kind.sharesKVWithLayer == nil else { return false }
        if case .full = kind.attention { return true }
        return false
    }

    private static func makeGeometryDigest(
        layerKinds: [CBv2LayerKind], pool: PagedKVPool, blockSize: Int
    ) -> Data {
        let layers = layerKinds.enumerated().map { index, kind -> CBv2SharedKVRadixGeometry.Layer in
            let attention: CBv2SharedKVRadixGeometry.Attention
            switch kind.attention {
            case .full:
                attention = .full
            case .slidingWindow(let window):
                attention = .slidingWindow(window)
            }
            let key = pool.groupKey(forLayer: index)
            let storage = "\(key.description)|native=\(String(describing: pool.layerDTypes[index]))"
            return CBv2SharedKVRadixGeometry.Layer(
                attention: attention, kvHeads: kind.kvHeads, queryHeads: kind.queryHeads,
                headDim: kind.headDim, valueHeadDim: kind.valueHeadDim,
                sharesKVWithLayer: kind.sharesKVWithLayer, storageKey: storage,
                cacheable: isCacheable(kind), hasSinks: kind.hasSinks,
                isBidirectional: kind.isBidirectional, modelLayerIndex: kind.modelLayerIndex,
                extraStorageBytesPerToken: kind.extraStorageBytesPerToken,
                qwen4IndexerCompressRatio: kind.qwen4IndexerCompressRatio)
        }
        return CBv2SharedKVRadixGeometry(
            pageSize: pool.config.pageSize, blockSize: blockSize, layers: layers
        ).canonicalDigest
    }

    // MARK: - Identity and probes

    func acceptsOwnerSalt(_ cacheSalt: String?) -> Bool {
        guard !isClosed, let cacheSalt else { return false }
        return cacheSalt == config.requestSalt
    }

    var hasher: CBv2BlockHasher {
        let scope = [config.scopeID, config.requestSalt]
            .map { "\($0.utf8.count):\($0)" }.joined()
        return CBv2BlockHasher(
            blockSize: config.blockSize, promptContractID: config.promptContractID,
            scopeID: scope, geometryDigest: geometryDigest)
    }

    private func probeMatchesIdentity(_ probe: CBv2PagedPrefixProbe) -> Bool {
        !isClosed && probe.mediaKey == nil && probe.hasher == hasher
            && probe.hasher.scopeID.utf8.elementsEqual(hasher.scopeID.utf8)
    }

    func prepareProbe(tokens: [Int], cacheSalt: String?) -> CBv2PagedPrefixProbe? {
        guard acceptsOwnerSalt(cacheSalt) else { return nil }
        let requestHasher = hasher
        let hashes = requestHasher.chainHashes(tokens: tokens)
        return CBv2PagedPrefixProbe(
            hasher: requestHasher,
            chainHashes: hashes,
            maxLookupBlocks: requestHasher.maxLookupBlocks(tokenCount: tokens.count))
    }

    func longestResidentPrefix(for probe: CBv2PagedPrefixProbe) -> CBv2PagedPrefixMatch? {
        residentPrefix(for: probe, touch: true, recordingStats: true)
    }

    func peekResidentPrefix(for probe: CBv2PagedPrefixProbe) -> CBv2PagedPrefixMatch? {
        residentPrefix(for: probe, touch: false, recordingStats: false)
    }

    private func residentPrefix(
        for probe: CBv2PagedPrefixProbe, touch: Bool, recordingStats: Bool
    ) -> CBv2PagedPrefixMatch? {
        guard probeMatchesIdentity(probe), probe.maxLookupBlocks > 0 else { return nil }
        let limit = min(probe.maxLookupBlocks, probe.chainHashes.count)
        guard
            let match = tree.lookup(
                chainHashes: probe.chainHashes, maxBlocks: limit, touch: touch,
                recordStats: recordingStats)
        else { return nil }
        return CBv2PagedPrefixMatch(
            chainHashes: Array(probe.chainHashes.prefix(match.matchedBlocks)),
            matchedTokens: match.matchedTokens, blockSize: config.blockSize)
    }

    /// Resolve one canonical node chain into ordered per-layer page handles.
    /// Engine queue only: the pool's transactional retain follows immediately.
    func resolve(constrainedBy match: CBv2PagedPrefixMatch) -> [[PagedKVPageHandle]?]? {
        guard !isClosed, match.blockSize == config.blockSize, !match.chainHashes.isEmpty,
            match.matchedTokens == match.chainHashes.count * config.blockSize
        else { return nil }
        let blockCount = match.chainHashes.count
        guard
            let treeMatch = tree.lookup(
                chainHashes: match.chainHashes, maxBlocks: blockCount, touch: true,
                recordStats: false),
            treeMatch.matchedBlocks == blockCount,
            treeMatch.matchedTokens == match.matchedTokens,
            let layerPages = tree.layerPages(for: treeMatch),
            layerPages.count == layerKinds.count
        else { return nil }
        let pagesPerLayer = match.matchedTokens / pool.config.pageSize
        guard pagesPerLayer * pool.config.pageSize == match.matchedTokens else { return nil }
        for (index, kind) in layerKinds.enumerated() {
            if Self.isCacheable(kind) {
                guard let pages = layerPages[index], pages.count == pagesPerLayer,
                    pages.allSatisfy({
                        $0.group == pool.groupKey(forLayer: index) && pool.isValid($0)
                    })
                else { return nil }
            } else if layerPages[index] != nil {
                return nil
            }
        }
        return layerPages
    }

    // MARK: - Publication

    /// Publish finalized chunks from `state`. Mirrors the parent index's
    /// contiguous-result contract: every returned block index below the result
    /// is cached (existing canonical node or newly inserted). Any invalid
    /// candidate rejects the call before mutation; budget or page-retention
    /// refusal stops at the first unpublished block.
    @discardableResult
    func publish(
        state: [CBv2SequenceKV?], chainHashes: [Data], blockIndices: Range<Int>
    ) -> Int {
        lock.lock()
        let isClosed = closed
        lock.unlock()
        guard !isClosed, state.count == layerKinds.count,
            blockIndices.lowerBound >= 0, blockIndices.upperBound <= chainHashes.count,
            blockIndices.lowerBound < blockIndices.upperBound
        else { return 0 }
        let pageSize = pool.config.pageSize
        let pagesPerBlock = config.blockSize / pageSize
        guard pagesPerBlock > 0 else { return 0 }

        struct Candidate {
            let blockIndex: Int
            let layerPages: [[PagedKVPageHandle]?]
            let reservedPages: [PagedKVGroupKey: Int]
            let rows: [PagedSequenceKV]
            let bytes: Int
        }
        enum Action {
            case existing
            case insert(Candidate)
        }
        var actions: [Action] = []
        actions.reserveCapacity(blockIndices.count)
        var pendingCredits: [ObjectIdentifier: Int] = [:]
        for blockIndex in blockIndices {
            let hash = chainHashes[blockIndex]
            if let depth = tree.depth(forKey: hash) {
                guard depth == blockIndex else { return 0 }
                actions.append(.existing)
                continue
            }
            let start = blockIndex * config.blockSize
            let range = start ..< (start + config.blockSize)
            var layerPages = [[PagedKVPageHandle]?](
                repeating: nil, count: layerKinds.count)
            var reservedPages: [PagedKVGroupKey: Int] = [:]
            var rows: [PagedSequenceKV] = []
            var distinctPages: Set<PagedKVPageHandle> = []
            var bytes = 0
            var sawCacheableLayer = false
            for (layerIndex, kind) in layerKinds.enumerated() where Self.isCacheable(kind) {
                guard let row = state[layerIndex] as? PagedSequenceKV,
                    row.pool === pool, !row.isReleased, row.windowSize == nil,
                    row.groupKey == pool.groupKey(forLayer: layerIndex),
                    row.absoluteOffset >= range.upperBound
                        || row.frozenHighWater >= range.upperBound,
                    let handles = row.prefixPageHandles(tokens: range),
                    handles.count == pagesPerBlock
                else { return 0 }
                let rowID = ObjectIdentifier(row)
                let credit = row.sharedPageCredit + (pendingCredits[rowID] ?? 0)
                guard credit + pagesPerBlock <= row.reservedPages else { return 0 }
                pendingCredits[rowID] = credit + pagesPerBlock
                for handle in handles {
                    guard handle.group == row.groupKey, pool.isValid(handle),
                        distinctPages.insert(handle).inserted
                    else { return 0 }
                }
                layerPages[layerIndex] = handles
                reservedPages[row.groupKey, default: 0] += handles.count
                rows.append(row)
                let pageBytes = pool.group(row.groupKey).pageBytes
                let (layerBytes, layerOverflow) = pageBytes.multipliedReportingOverflow(
                    by: handles.count)
                let (sum, sumOverflow) = bytes.addingReportingOverflow(layerBytes)
                guard !layerOverflow, !sumOverflow else { return 0 }
                bytes = sum
                sawCacheableLayer = true
            }
            guard sawCacheableLayer, bytes > 0 else { return 0 }
            actions.append(
                .insert(
                    Candidate(
                        blockIndex: blockIndex, layerPages: layerPages,
                        reservedPages: reservedPages, rows: rows, bytes: bytes)))
        }

        tree.pruneQuarantined { [pool = self.pool] handle in pool.isValid(handle) }
        var published = 0
        for action in actions {
            switch action {
            case .existing:
                published += 1
            case .insert(let candidate):
                let result = tree.insert(
                    chainHashes: chainHashes, blockIndex: candidate.blockIndex,
                    bundle: .init(
                        layerPages: candidate.layerPages,
                        reservedPages: candidate.reservedPages,
                        bytes: candidate.bytes))
                switch result {
                case .inserted:
                    // The cache node now owns the transferred reservation;
                    // the publishing row will unreserve this share less and
                    // must not roll a write back into its cached prefix.
                    let blockEnd = (candidate.blockIndex + 1) * config.blockSize
                    for row in candidate.rows {
                        row.grantSharedPageCredit(pagesPerBlock)
                        row.protectSharedPrefix(through: blockEnd)
                    }
                    published += 1
                case .duplicate:
                    published += 1
                default:
                    return published
                }
            }
        }
        return published
    }

    // MARK: - Capacity pressure and statistics

    /// Evict unpinned leaves to relieve pool reservation pressure. Engine queue
    /// only (owner callbacks mutate pool refcounts/reservations).
    @discardableResult
    func evict(bytesNeeded: Int) -> Int {
        tree.evict(bytes: max(0, bytesNeeded)).bytes
    }

    @discardableResult
    func evictUnpinnedLeaves() -> (bytes: Int, nodes: Int) {
        tree.evictUnpinnedLeaves()
    }

    var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return closed
    }

    var quarantinedPageCount: Int { tree.quarantinedPageCount }

    @discardableResult
    func close() -> (bytes: Int, nodes: Int) {
        lock.lock()
        closed = true
        lock.unlock()
        return tree.close()
    }

    var stats: CBv2PagedPrefixCacheStats {
        let treeStats = tree.stats
        return CBv2PagedPrefixCacheStats(
            hits: treeStats.hits,
            misses: treeStats.misses,
            tokensSaved: treeStats.tokensSaved,
            blockCount: treeStats.nodeCount,
            bytesIndexed: treeStats.bytesIndexed,
            invalidations: treeStats.evictions,
            ownedCacheBytes: treeStats.bytesIndexed,
            evictions: treeStats.evictions,
            evictedBytes: treeStats.evictedBytes,
            deduplicatedBlocks: treeStats.duplicates,
            refusedBlocks: treeStats.refusedBudget + treeStats.refusedMissingParent
                + treeStats.refusedIdentity + treeStats.refusedPageRetention,
            pinnedEvictionSkips: treeStats.pinnedEvictionSkips,
            quarantinedPages: tree.quarantinedPageCount)
    }
}
