// PagedPrefixCacheContract.swift
//
// Internal engine/backend seam for copy-free prefix sharing. The existing
// public CBv2PrefixCache snapshot contract remains unchanged so contiguous
// and durable SSD implementations stay source- and behavior-compatible.

import Foundation

public struct CBv2PagedPrefixCacheConfig: Sendable, Equatable {
    /// Tokens per indexed block. The default is one physical page, matching
    /// vLLM's page/block identity; larger page-aligned blocks trade lookup
    /// granularity for less hashing and metadata.
    public var blockSize: Int
    public var promptContractID: String
    public var scopeID: String

    public init(
        blockSize: Int = CBv2PagedDefaults.pageSize,
        promptContractID: String = "",
        scopeID: String = ""
    ) {
        self.blockSize = blockSize
        self.promptContractID = promptContractID
        self.scopeID = scopeID
    }
}

public struct CBv2PagedPrefixCacheStats: Sendable, Equatable {
    public var hits: Int
    public var misses: Int
    public var tokensSaved: Int
    public var blockCount: Int
    public var bytesIndexed: Int
    public var invalidations: Int
    /// Cache-owned bytes pinned by live shared-radix nodes. Zero for the
    /// parent non-owning index, whose cached pages have no owner.
    public var ownedCacheBytes: Int = 0
    /// Shared-radix eviction and refusal counters (zero on the parent index).
    public var evictions: Int = 0
    public var evictedBytes: Int = 0
    public var deduplicatedBlocks: Int = 0
    public var refusedBlocks: Int = 0
    public var pinnedEvictionSkips: Int = 0
    /// Physical page handles quarantined after a content-identity conflict
    /// (zero on the parent index).
    public var quarantinedPages: Int = 0
}

struct CBv2PagedPrefixProbe: Sendable {
    let hasher: CBv2BlockHasher
    let chainHashes: [Data]
    let maxLookupBlocks: Int
    var mediaKey: CBv2PrefixMediaKey? = nil

    var blockSize: Int { hasher.blockSize }
}

struct CBv2PagedPrefixCursor {
    let hasher: CBv2BlockHasher
    var chainHashes: [Data]
    var publishedBlockCount: Int
    var mediaKey: CBv2PrefixMediaKey? = nil
}

struct CBv2PagedPrefixMatch: Sendable {
    let chainHashes: [Data]
    let matchedTokens: Int
    let blockSize: Int
}

struct CBv2PagedSharedPrefix: Sendable {
    let matchedTokens: Int
    let layerPages: [[PagedKVPageHandle]?]
}

protocol CBv2PagedPrefixSharingBackend: CBv2KVBackend {
    func preparePrefixProbe(tokens: [Int], cacheSalt: String?) -> CBv2PagedPrefixProbe?
    func preparePrefixProbe(
        tokens: [Int], cacheSalt: String?, mediaKey: CBv2PrefixMediaKey?
    ) -> CBv2PagedPrefixProbe?
    func peekResidentPrefix(for probe: CBv2PagedPrefixProbe) -> CBv2PagedPrefixMatch?
    func longestResidentPrefix(for probe: CBv2PagedPrefixProbe) -> CBv2PagedPrefixMatch?
    func makeSequenceState(
        sharing match: CBv2PagedPrefixMatch,
        plan: CBv2PrefixReusePlan,
        layerKinds: [CBv2LayerKind],
        maxLength: Int
    ) throws -> [CBv2SequenceKV?]
    @discardableResult
    func publishResidentPrefixBlocks(
        state: [CBv2SequenceKV?],
        chainHashes: [Data],
        blockIndices: Range<Int>
    ) -> Int
    var residentPrefixCacheStats: CBv2PagedPrefixCacheStats? { get }
}
