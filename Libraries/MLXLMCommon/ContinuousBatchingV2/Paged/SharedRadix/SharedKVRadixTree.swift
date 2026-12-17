// SharedKVRadixTree.swift
//
// Prefix-closed radix tree of immutable shared KV chunks with explicit cache
// ownership. One node is one canonical chunk (a fixed number of tokens) across
// the storage-owning full-attention layers; its key is the caller's canonical
// chained block hash at that endpoint. Identity is verified by the hasher, not
// approximated by tokens here, so keys from another geometry, model, contract
// or tenant scope simply never resolve.
//
// Ownership contract:
//   * The cache holds exactly one page reference per node (acquired through
//     `retain` at insert, returned through `release` at eviction), plus the
//     reservation count passed with the bundle (returned through `unreserve`).
//   * A physical page handle belongs to at most one node/key. A candidate
//     reusing a page already owned by a different key is refused and every
//     involved page is quarantined until allocator reuse advances its
//     generation (`pruneQuarantined` drops invalid handles). Existing nodes are
//     kept intact rather than unpinning a live row's reservation.
//   * Branch/adopter references live outside the tree (in the pool refcounts).
//     `isBranchRetained` reports any extra reference; a node with extra
//     references is never evicted, and neither is a node with children.
//   * Eviction is leaf-first by least-recently-used clock. Ancestors touched by
//     a lookup or insert are refreshed, and an insert protects the ancestor
//     chain it needs.
//
// The tree is metadata plus policy only; it performs no KV reads or writes.
// It is thread-safe: submit-thread lookups and engine-queue mutations share
// one lock, while page-owner callbacks run on the mutating caller (engine
// queue in serving).

import Foundation

public enum CBv2SharedKVRadixError: Error, Equatable {
    case invalidGeometry(String)
}

public enum CBv2SharedKVRadixInsertResult: Equatable, Sendable {
    case inserted(nodeID: UInt64)
    case duplicate(nodeID: UInt64)
    case refusedBudget
    case refusedMissingParent
    case refusedIdentityConflict
    case refusedPageRetention
    case refusedInvalidBundle
    case closed
}

public struct CBv2SharedKVRadixStats: Equatable, Sendable {
    public var nodeCount = 0
    public var bytesIndexed = 0
    public var reservedPages = 0
    public var hits = 0
    public var misses = 0
    public var tokensSaved = 0
    public var evictions = 0
    public var evictedBytes = 0
    public var duplicates = 0
    public var refusedBudget = 0
    public var refusedMissingParent = 0
    public var refusedIdentity = 0
    public var refusedPageRetention = 0
    public var pinnedEvictionSkips = 0
    public var evictedNodesWhileProtected = 0
}

/// Page ownership callbacks for one tree instance. `retain` acquires one
/// cache-owned reference per page (all-or-nothing); `release` returns it;
/// `isBranchRetained` reports any additional reference (branch, adopter or
/// other owner); `unreserve` returns the node's reservation on eviction.
public struct CBv2SharedKVRadixPageOwner<PageHandle: Hashable, GroupKey: Hashable> {
    public var retain: ([PageHandle]) -> Bool
    public var release: ([PageHandle]) -> Void
    public var isBranchRetained: ([PageHandle]) -> Bool
    public var unreserve: ([GroupKey: Int]) -> Void

    public init(
        retain: @escaping ([PageHandle]) -> Bool,
        release: @escaping ([PageHandle]) -> Void,
        isBranchRetained: @escaping ([PageHandle]) -> Bool,
        unreserve: @escaping ([GroupKey: Int]) -> Void
    ) {
        self.retain = retain
        self.release = release
        self.isBranchRetained = isBranchRetained
        self.unreserve = unreserve
    }
}

public final class CBv2SharedKVRadixTree<PageHandle: Hashable, GroupKey: Hashable>:
    @unchecked Sendable
{
    public struct Bundle {
        /// Per-layer pages for this chunk. `nil` for a layer that stores no KV
        /// in this chunk (KV-shared layers); non-nil layers hold the chunk's
        /// pages in token order.
        public let layerPages: [[PageHandle]?]
        /// Every page in `layerPages`, flattened. Kept for refcount/owner calls.
        public let allPages: [PageHandle]
        /// Reservation pages charged for this node, aggregated per storage group.
        public let reservedPages: [GroupKey: Int]
        public let bytes: Int

        public init(
            layerPages: [[PageHandle]?], reservedPages: [GroupKey: Int], bytes: Int
        ) {
            var pages: [PageHandle] = []
            for case let layer? in layerPages { pages.append(contentsOf: layer) }
            self.layerPages = layerPages
            self.allPages = pages
            self.reservedPages = reservedPages
            self.bytes = bytes
        }
    }

    public struct Match: Equatable, Sendable {
        public let nodeIDs: [UInt64]
        public let matchedBlocks: Int
        public let blockSize: Int

        public var matchedTokens: Int { matchedBlocks * blockSize }
    }

    private final class Node {
        let id: UInt64
        let key: Data
        let depth: Int
        let parentID: UInt64?
        var children: Set<UInt64> = []
        let layerPages: [[PageHandle]?]
        let allPages: [PageHandle]
        let reservedPages: [GroupKey: Int]
        let bytes: Int
        var lastUse: UInt64

        init(
            id: UInt64, key: Data, depth: Int, parentID: UInt64?, bundle: Bundle,
            lastUse: UInt64
        ) {
            self.id = id
            self.key = key
            self.depth = depth
            self.parentID = parentID
            self.layerPages = bundle.layerPages
            self.allPages = bundle.allPages
            self.reservedPages = bundle.reservedPages
            self.bytes = bundle.bytes
            self.lastUse = lastUse
        }
    }

    public let blockSize: Int
    public let maximumBytes: Int
    public let maximumNodes: Int
    private let owner: CBv2SharedKVRadixPageOwner<PageHandle, GroupKey>
    private let lock = NSLock()
    private var nodes: [UInt64: Node] = [:]
    private var nodesByKey: [Data: UInt64] = [:]
    private var nodeIDByPage: [PageHandle: UInt64] = [:]
    private var quarantinedPages: Set<PageHandle> = []
    private var nextID: UInt64 = 1
    private var clock: UInt64 = 0
    private var indexedBytes = 0
    private var reservedPageTotal = 0
    private var closed = false
    private var counters = CBv2SharedKVRadixStats()

    /// `maximumBytes <= 0` disables caching (every insert is refused);
    /// `maximumNodes <= 0` leaves the node count unbounded.
    public init(
        blockSize: Int, maximumBytes: Int, maximumNodes: Int = 0,
        owner: CBv2SharedKVRadixPageOwner<PageHandle, GroupKey>
    ) {
        precondition(blockSize > 0, "shared radix block size must be positive")
        self.blockSize = blockSize
        self.maximumBytes = max(0, maximumBytes)
        self.maximumNodes = max(0, maximumNodes)
        self.owner = owner
    }

    public var stats: CBv2SharedKVRadixStats {
        lock.lock()
        defer { lock.unlock() }
        var result = counters
        result.nodeCount = nodes.count
        result.bytesIndexed = indexedBytes
        result.reservedPages = reservedPageTotal
        return result
    }

    public var nodeCount: Int { lock.withLock { nodes.count } }
    public var bytesIndexed: Int { lock.withLock { indexedBytes } }

    /// Exact-token chain lookup. Walks from block 0 and stops at the first
    /// missing or structurally mismatched link, so a match is always a
    /// prefix-closed chain of canonical endpoints. Touches the matched path
    /// when `touch` is true. The caller enforces the leave-one-token rule
    /// through `maxBlocks` (the probe's `maxLookupBlocks`).
    public func lookup(
        chainHashes: [Data], maxBlocks: Int? = nil, touch: Bool = true, recordStats: Bool = true
    ) -> Match? {
        lock.lock()
        defer { lock.unlock() }
        guard !closed, !chainHashes.isEmpty else {
            if recordStats { counters.misses += 1 }
            return nil
        }
        let limit = min(chainHashes.count, max(0, maxBlocks ?? chainHashes.count))
        var matched: [Node] = []
        matched.reserveCapacity(limit)
        var expectedParent: UInt64?
        for depth in 0 ..< limit {
            guard let id = nodesByKey[chainHashes[depth]],
                let node = nodes[id], node.depth == depth, node.parentID == expectedParent
            else { break }
            matched.append(node)
            expectedParent = node.id
        }
        guard !matched.isEmpty else {
            if recordStats { counters.misses += 1 }
            return nil
        }
        if touch {
            clock &+= 1
            for node in matched { node.lastUse = clock }
        }
        if recordStats {
            counters.hits += 1
            counters.tokensSaved += matched.count * blockSize
        }
        return Match(
            nodeIDs: matched.map(\.id), matchedBlocks: matched.count, blockSize: blockSize)
    }

    /// Insert one canonical chunk. The caller transfers nothing implicitly:
    /// `bundle` describes the row's pages, and the tree acquires the cache
    /// reference through `owner.retain`. A cache-owned reservation must be
    /// claimed by the caller before this call; on any refusal the caller must
    /// roll its claim back, because this method does not unreserve a bundle it
    /// never installed. Nodes evicted to make room are already unreserved.
    public func insert(
        chainHashes: [Data], blockIndex: Int, bundle: Bundle
    ) -> CBv2SharedKVRadixInsertResult {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return .closed }
        guard blockIndex >= 0, blockIndex < chainHashes.count else {
            return .refusedInvalidBundle
        }
        guard bundle.bytes >= 0,
            bundle.reservedPages.values.allSatisfy({ $0 >= 0 }),
            Set(bundle.allPages).count == bundle.allPages.count
        else { return .refusedInvalidBundle }
        let key = chainHashes[blockIndex]
        var parent: Node?
        var ancestors: [Node] = []
        if blockIndex == 0 {
            guard chainHashes.count >= 1 else { return .refusedInvalidBundle }
        } else {
            for depth in 0 ..< blockIndex {
                guard let id = nodesByKey[chainHashes[depth]], let node = nodes[id],
                    node.depth == depth
                else { return .refusedMissingParent }
                if let expected = ancestors.last, node.parentID != expected.id {
                    return .refusedIdentityConflict
                }
                ancestors.append(node)
            }
            parent = ancestors.last
            if let parent, parent.depth != blockIndex - 1 {
                return .refusedMissingParent
            }
        }
        if bundle.allPages.contains(where: { quarantinedPages.contains($0) }) {
            counters.refusedIdentity += 1
            return .refusedIdentityConflict
        }
        var overlappingNodes: [Node] = []
        var overlappingIDs: Set<UInt64> = []
        for page in bundle.allPages {
            if let id = nodeIDByPage[page], let node = nodes[id],
                overlappingIDs.insert(id).inserted
            {
                overlappingNodes.append(node)
            }
        }
        if overlappingNodes.contains(where: { $0.key != key }) {
            var involved = Set(bundle.allPages)
            for node in overlappingNodes { involved.formUnion(node.allPages) }
            quarantinedPages.formUnion(involved)
            counters.refusedIdentity += 1
            return .refusedIdentityConflict
        }
        if let existingID = nodesByKey[key] {
            guard let existing = nodes[existingID], existing.depth == blockIndex,
                existing.parentID == parent?.id
            else { return .refusedIdentityConflict }
            if let parent, !parent.children.contains(existing.id) {
                return .refusedIdentityConflict
            }
            counters.duplicates += 1
            clock &+= 1
            for node in ancestors { node.lastUse = clock }
            existing.lastUse = clock
            return .duplicate(nodeID: existing.id)
        }
        let protected = Set(ancestors.map(\.id))
        let needNodes = maximumNodes > 0 ? max(0, nodes.count + 1 - maximumNodes) : 0
        let needBytes = max(0, indexedBytes + bundle.bytes - maximumBytes)
        if needNodes > 0 || needBytes > 0 {
            let freed = evictLocked(
                bytesNeeded: needBytes, nodesNeeded: needNodes, protecting: protected)
            let (nextBytes, overflow) = indexedBytes.addingReportingOverflow(bundle.bytes)
            if freed.nodes < needNodes || overflow || nextBytes > maximumBytes {
                counters.refusedBudget += 1
                return .refusedBudget
            }
        }
        guard
            bundle.allPages.allSatisfy({
                nodeIDByPage[$0] == nil && !quarantinedPages.contains($0)
            })
        else {
            counters.refusedIdentity += 1
            return .refusedIdentityConflict
        }
        guard owner.retain(bundle.allPages) else {
            counters.refusedPageRetention += 1
            return .refusedPageRetention
        }
        clock &+= 1
        let id = nextID
        nextID &+= 1
        let node = Node(
            id: id, key: key, depth: blockIndex, parentID: parent?.id, bundle: bundle,
            lastUse: clock)
        nodes[id] = node
        nodesByKey[key] = id
        for page in bundle.allPages { nodeIDByPage[page] = id }
        parent?.children.insert(id)
        for node in ancestors { node.lastUse = clock }
        indexedBytes += bundle.bytes
        reservedPageTotal += bundle.reservedPages.values.reduce(0, +)
        return .inserted(nodeID: id)
    }

    /// Concatenated per-layer pages for a matched path, in token order. Returns
    /// nil if the match is no longer valid or node layer shapes disagree.
    public func layerPages(for match: Match) -> [[PageHandle]?]? {
        lock.lock()
        defer { lock.unlock() }
        guard !match.nodeIDs.isEmpty else { return nil }
        var merged: [[PageHandle]?] = []
        var layerCount: Int?
        for (index, id) in match.nodeIDs.enumerated() {
            guard let node = nodes[id], node.depth == index else { return nil }
            if index > 0 {
                let previousID = match.nodeIDs[index - 1]
                guard let previous = nodes[previousID], node.parentID == previous.id
                else { return nil }
            }
            if let layerCount, node.layerPages.count != layerCount { return nil }
            if layerCount == nil {
                layerCount = node.layerPages.count
                merged = node.layerPages.map { $0 == nil ? nil : [] }
            }
            for layer in node.layerPages.indices {
                switch (merged[layer], node.layerPages[layer]) {
                case (nil, nil):
                    continue
                case (var existing?, let pages?):
                    existing.append(contentsOf: pages)
                    merged[layer] = existing
                default:
                    return nil
                }
            }
        }
        return merged
    }

    /// Total reserved pages per group for a matched path (for diagnostics).
    public func reservedPages(for match: Match) -> [GroupKey: Int]? {
        lock.lock()
        defer { lock.unlock() }
        var result: [GroupKey: Int] = [:]
        for (index, id) in match.nodeIDs.enumerated() {
            guard let node = nodes[id], node.depth == index else { return nil }
            for (group, pages) in node.reservedPages {
                result[group, default: 0] += pages
            }
        }
        return result
    }

    /// Evict an explicit node if it is an unpinned leaf. Returns bytes freed.
    @discardableResult
    public func evict(nodeID: UInt64) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let node = nodes[nodeID] else { return 0 }
        guard node.children.isEmpty else { return 0 }
        guard !owner.isBranchRetained(node.allPages) else {
            counters.pinnedEvictionSkips += 1
            return 0
        }
        return removeLocked(node)
    }

    /// Evict unpinned leaves in LRU order until at least `bytes` and `nodes`
    /// are freed. Returns what was actually freed.
    @discardableResult
    public func evict(bytes: Int, nodes: Int = 0) -> (bytes: Int, nodes: Int) {
        lock.lock()
        defer { lock.unlock() }
        return evictLocked(bytesNeeded: max(0, bytes), nodesNeeded: max(0, nodes), protecting: [])
    }

    /// Evict every unpinned leaf (in LRU leaf order). Pinned nodes stay.
    @discardableResult
    public func evictUnpinnedLeaves() -> (bytes: Int, nodes: Int) {
        lock.lock()
        defer { lock.unlock() }
        let target = indexedBytes
        return evictLocked(bytesNeeded: target, nodesNeeded: 0, protecting: [])
    }

    /// Close the cache: refuse new inserts and evict every unpinned leaf.
    /// Pinned nodes and their ancestors remain until their branches release.
    @discardableResult
    public func close() -> (bytes: Int, nodes: Int) {
        lock.lock()
        defer { lock.unlock() }
        closed = true
        let target = indexedBytes
        return evictLocked(bytesNeeded: target, nodesNeeded: 0, protecting: [])
    }

    /// All node keys in depth order (tests/diagnostics only).
    public func nodeKeys() -> [(depth: Int, key: Data, bytes: Int)] {
        lock.lock()
        defer { lock.unlock() }
        return nodes.values
            .map { (depth: $0.depth, key: $0.key, bytes: $0.bytes) }
            .sorted {
                if $0.depth != $1.depth { return $0.depth < $1.depth }
                return $0.key.lexicographicallyPrecedes($1.key)
            }
    }

    public func depth(forKey key: Data) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        guard let id = nodesByKey[key], let node = nodes[id] else { return nil }
        return node.depth
    }

    public func isNodePresent(depth: Int, key: Data) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let id = nodesByKey[key], let node = nodes[id] else { return false }
        return node.depth == depth
    }

    /// Number of physical pages currently quarantined after a content-identity
    /// conflict. They become cacheable again only under a new page generation.
    public var quarantinedPageCount: Int { lock.withLock { quarantinedPages.count } }

    public func isQuarantined(_ page: PageHandle) -> Bool {
        lock.withLock { quarantinedPages.contains(page) }
    }

    /// Drop quarantine entries whose handles are no longer current (the pool
    /// generation advanced). Callers supply `keep` returning true for a live
    /// handle.
    public func pruneQuarantined(where keep: (PageHandle) -> Bool) {
        lock.lock()
        defer { lock.unlock() }
        quarantinedPages = quarantinedPages.filter(keep)
    }

    // MARK: - Locked helpers

    private func evictLocked(
        bytesNeeded: Int, nodesNeeded: Int, protecting: Set<UInt64>
    ) -> (bytes: Int, nodes: Int) {
        var freedBytes = 0
        var freedNodes = 0
        while freedBytes < bytesNeeded || freedNodes < nodesNeeded {
            var candidate: Node?
            for node in nodes.values where !protecting.contains(node.id) && node.children.isEmpty {
                if owner.isBranchRetained(node.allPages) {
                    counters.pinnedEvictionSkips += 1
                    continue
                }
                if let current = candidate {
                    if node.lastUse < current.lastUse
                        || (node.lastUse == current.lastUse && node.id < current.id)
                    {
                        candidate = node
                    }
                } else {
                    candidate = node
                }
            }
            guard let victim = candidate else { break }
            let bytes = removeLocked(victim)
            freedBytes += bytes
            freedNodes += 1
        }
        return (freedBytes, freedNodes)
    }

    private func removeLocked(_ node: Node) -> Int {
        nodes.removeValue(forKey: node.id)
        nodesByKey.removeValue(forKey: node.key)
        for page in node.allPages where nodeIDByPage[page] == node.id {
            nodeIDByPage.removeValue(forKey: page)
        }
        if let parentID = node.parentID {
            nodes[parentID]?.children.remove(node.id)
        }
        indexedBytes -= node.bytes
        reservedPageTotal -= node.reservedPages.values.reduce(0, +)
        owner.release(node.allPages)
        owner.unreserve(node.reservedPages)
        counters.evictions += 1
        counters.evictedBytes += node.bytes
        return node.bytes
    }
}
