// BlockHasher.swift
//
// SHA-256 chain hashing at fixed token-block granularity for the v2 prefix
// cache (workstream D).
//
// The chain scheme has one architecture-independent, versioned binary
// representation:
//
//     h_i = SHA256(domain
//                 ‖ len(contract) ‖ contract
//                 ‖ len(scope) ‖ scope
//                 ‖ parent32
//                 ‖ u32be(blockIndex)
//                 ‖ u32be(token0) ‖ ...)
//
// Because each hash folds in its parent, h_i fingerprints the ENTIRE prefix
// up to and including block i. The versioned SSD layout deliberately does not
// read hashes produced by the retired textual tuple format.

import Foundation

#if canImport(CryptoKit)
    import CryptoKit
#else
    import Crypto
#endif

/// Stateless block chain hasher. Configure once per (model, tenant scope)
/// and reuse; all methods are pure.
public struct CBv2BlockHasher: Sendable, Equatable {
    public static let version = "darkbloom-block-chain-v1"
    public static let domain = Data("darkbloom.prefix-block-chain.v1".utf8)
    /// Domain used only when a KV-geometry digest is bound. It is disjoint
    /// from `domain`, so a nil-geometry hasher stays byte-identical to the
    /// historical chain and a geometry-bound hash can never collide by input
    /// structure with it.
    public static let sharedKVDomain = Data("darkbloom.shared-kv-block-chain.v1".utf8)

    /// Media-aware blocks carry this version/domain; blocks strictly before
    /// the first media token keep the v1 hash byte for byte.
    public static let mediaVersion = "darkbloom-block-chain-v2-media"
    public static let mediaDomain = Data("darkbloom.prefix-block-chain.v2.media".utf8)
    public static let mediaBlockKeysEnvironmentKey = "DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS"

    /// Opt-in: false restores the token-only v1 policy where media requests
    /// never look up or publish shared prefix blocks.
    public static func mediaBlockKeysEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        let raw = environment[mediaBlockKeysEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }

    public static var mediaBlockKeysDefaultEnabled: Bool {
        CBv2PrefixFeatureFlags.isEnabled(.mediaBlockKeys)
    }

    /// Tokens per block. 256 matches the legacy checkpoint tier and the
    /// coarsest common divisor of the fleet's checkpoint ladders.
    public static let defaultBlockSize = 256

    public let blockSize: Int
    /// Prompt-contract identity derived from immutable tokenizer/template/config
    /// artifacts and semantic versions.
    public let promptContractID: String
    /// Authenticated cache-scope identity.
    public let scopeID: String
    /// Optional canonical KV-geometry digest (`CBv2SharedKVRadixGeometry`).
    /// nil preserves the parent hash byte for byte; non-nil enters the
    /// shared-KV domain and prefixes the digest so pages from another layout
    /// or quantization never share a node key.
    public let geometryDigest: Data?

    public init(
        blockSize: Int = CBv2BlockHasher.defaultBlockSize,
        promptContractID: String = "",
        scopeID: String = "",
        geometryDigest: Data? = nil
    ) {
        precondition(
            blockSize > 0 && UInt64(blockSize) <= UInt64(UInt32.max),
            "blockSize must fit UInt32")
        if let geometryDigest {
            precondition(!geometryDigest.isEmpty, "geometry digest must not be empty")
            precondition(geometryDigest.count <= Int(UInt32.max))
        }
        self.blockSize = blockSize
        self.promptContractID = promptContractID
        self.scopeID = scopeID
        self.geometryDigest = geometryDigest
    }

    // MARK: - Single block

    /// Hash one block. `parent == nil` emits the all-zero 32-byte root.
    public func blockHash(
        parent: Data?,
        blockTokens: some Collection<Int>,
        blockIndex: Int
    ) -> Data {
        blockHash(
            parent: parent, blockTokens: blockTokens, blockIndex: blockIndex,
            extraKey: nil, domain: Self.domain)
    }

    /// One block of a media-aware chain. A block ending at or before
    /// `mediaKey.firstMediaToken` hashes exactly as v1; a block overlapping
    /// or following the first media token folds the 36-byte extra key
    /// (identity digest 32 bytes, then u32be first media token).
    public func mediaBlockHash(
        parent: Data?,
        blockTokens: some Collection<Int>,
        blockIndex: Int,
        mediaKey: CBv2PrefixMediaKey
    ) -> Data {
        let end = (blockIndex + 1) * blockSize
        if end <= mediaKey.firstMediaToken {
            return blockHash(
                parent: parent, blockTokens: blockTokens, blockIndex: blockIndex)
        }
        return blockHash(
            parent: parent, blockTokens: blockTokens, blockIndex: blockIndex,
            extraKey: mediaKey.extraKeyBytes, domain: Self.mediaDomain)
    }

    private func blockHash(
        parent: Data?,
        blockTokens: some Collection<Int>,
        blockIndex: Int,
        extraKey: Data?,
        domain: Data
    ) -> Data {
        precondition(blockIndex >= 0 && blockIndex <= Int(UInt32.max))
        precondition(blockTokens.count == blockSize, "blockTokens must contain one full block")
        let contractID = Data(promptContractID.utf8)
        let scope = Data(scopeID.utf8)
        precondition(contractID.count <= Int(UInt32.max))
        precondition(scope.count <= Int(UInt32.max))
        let extraBytes = extraKey?.count ?? 0
        var input = Data()
        let geometry = geometryDigest
        let domainData = geometry == nil ? domain : Self.sharedKVDomain + domain
        input.reserveCapacity(
            domainData.count
                + MemoryLayout<UInt32>.size + contractID.count
                + MemoryLayout<UInt32>.size + scope.count
                + (geometry.map { MemoryLayout<UInt32>.size + $0.count } ?? 0)
                + SHA256.Digest.byteCount
                + MemoryLayout<UInt32>.size
                + (extraKey == nil ? 0 : MemoryLayout<UInt32>.size + extraBytes)
                + blockTokens.count * MemoryLayout<UInt32>.size)
        input.append(domainData)
        appendLengthPrefixed(contractID, to: &input)
        appendLengthPrefixed(scope, to: &input)
        if let geometry {
            appendLengthPrefixed(geometry, to: &input)
        }
        if let parent {
            precondition(parent.count == 32)
            input.append(parent)
        } else {
            input.append(Data(repeating: 0, count: 32))
        }
        appendUInt32(UInt32(blockIndex), to: &input)
        if let extraKey {
            appendLengthPrefixed(extraKey, to: &input)
        }
        for token in blockTokens {
            precondition(token >= 0 && UInt64(token) <= UInt64(UInt32.max))
            appendUInt32(UInt32(token), to: &input)
        }
        return Data(SHA256.hash(data: input))
    }

    // MARK: - Chains

    /// Number of whole blocks covered by `tokenCount` tokens.
    public func fullBlockCount(tokenCount: Int) -> Int {
        max(0, tokenCount) / blockSize
    }

    /// Largest number of whole blocks a LOOKUP over `tokenCount` tokens may
    /// match: at least one token must remain uncached so the engine always
    /// recomputes the final position for logits (vLLM last-token rule,
    /// report 08 §2). Equivalent to reserving the last block when the count
    /// is an exact block multiple.
    public func maxLookupBlocks(tokenCount: Int) -> Int {
        max(0, tokenCount - 1) / blockSize
    }

    /// Chain hashes `[h_1, …, h_k]` for the first `k` whole blocks of
    /// `tokens`, where `k = min(fullBlockCount, maxBlocks ?? ∞)`.
    /// `h_j` (index `j-1`) fingerprints the entire prefix `tokens[0 ..< j·bs]`.
    public func chainHashes(tokens: [Int], maxBlocks: Int? = nil) -> [Data] {
        var count = fullBlockCount(tokenCount: tokens.count)
        if let maxBlocks { count = min(count, max(0, maxBlocks)) }
        guard count > 0 else { return [] }

        var hashes: [Data] = []
        hashes.reserveCapacity(count)
        var parent: Data? = nil
        for i in 0 ..< count {
            let start = i * blockSize
            let hash = blockHash(
                parent: parent,
                blockTokens: tokens[start ..< start + blockSize],
                blockIndex: i)
            hashes.append(hash)
            parent = hash
        }
        return hashes
    }

    /// Media-aware chain hashes. Blocks before the first media token equal
    /// `chainHashes` byte for byte, so a shared text prefix stays reusable
    /// across different media; blocks overlapping or after it bind the media
    /// identity and every later block inherits it through `parent`.
    public func mediaChainHashes(
        tokens: [Int], mediaKey: CBv2PrefixMediaKey, maxBlocks: Int? = nil
    ) -> [Data] {
        var count = fullBlockCount(tokenCount: tokens.count)
        if let maxBlocks { count = min(count, max(0, maxBlocks)) }
        guard count > 0 else { return [] }

        var hashes: [Data] = []
        hashes.reserveCapacity(count)
        var parent: Data? = nil
        for i in 0 ..< count {
            let start = i * blockSize
            let hash = mediaBlockHash(
                parent: parent,
                blockTokens: tokens[start ..< start + blockSize],
                blockIndex: i, mediaKey: mediaKey)
            hashes.append(hash)
            parent = hash
        }
        return hashes
    }

    private func appendLengthPrefixed(_ value: Data, to output: inout Data) {
        precondition(value.count <= Int(UInt32.max))
        appendUInt32(UInt32(value.count), to: &output)
        output.append(value)
    }

    private func appendUInt32(_ value: UInt32, to output: inout Data) {
        var bigEndian = value.bigEndian
        withUnsafeBytes(of: &bigEndian) { output.append(contentsOf: $0) }
    }
}

/// Media identity folded into a media-aware block chain: the provider's
/// 32-byte identity digest (evaluated embeddings, spans, attention and
/// positions) and the first prompt token covered by a media span. The first
/// media token is encoded as a big-endian u32 in the extra key, so tokens
/// above `UInt32.max` are rejected at construction instead of clamped.
public struct CBv2PrefixMediaKey: Sendable, Equatable, Hashable {
    public let identityDigest: Data
    public let firstMediaToken: Int

    public init?(identityDigest: Data, firstMediaToken: Int) {
        guard identityDigest.count == 32, firstMediaToken >= 0,
            firstMediaToken <= Int(UInt32.max)
        else { return nil }
        self.identityDigest = identityDigest
        self.firstMediaToken = firstMediaToken
    }

    var extraKeyBytes: Data {
        var data = identityDigest
        var little = UInt32(firstMediaToken).bigEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        return data
    }
}
