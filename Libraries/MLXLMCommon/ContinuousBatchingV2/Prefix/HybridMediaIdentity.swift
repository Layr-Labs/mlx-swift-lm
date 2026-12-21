import Foundation

#if canImport(CryptoKit)
    import CryptoKit
#else
    import Crypto
#endif

/// Provider-computed identity of evaluated media embeddings, ordered spans,
/// attention and complete request positions. No pixels or tensor bytes are
/// retained here. A digest is necessary, but not alone sufficient, for reuse.
public struct CBv2HybridPrefixIdentity: Codable, Sendable, Equatable, Hashable {
    public let digest: Data

    public init(digest: Data) throws {
        guard digest.count == 32 else { throw CBv2CompleteCheckpointError.invalidManifest }
        self.digest = digest
    }

    private enum CodingKeys: String, CodingKey { case digest }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(digest: container.decode(Data.self, forKey: .digest))
    }

    /// A media namespace cannot collide with the nil/empty original tenant
    /// scopes. Call once on the original authenticated scope, never on an
    /// already-bound scope. Text requests keep their old scope byte-for-byte.
    func binding(cacheSalt: String?) -> String {
        var hash = SHA256()
        hash.update(data: Data("darkbloom.hybrid-media-scope.v1".utf8))
        hash.update(data: Data([cacheSalt == nil ? 0 : 1]))
        let bytes = Data((cacheSalt ?? "").utf8)
        var count = UInt64(bytes.count).bigEndian
        withUnsafeBytes(of: &count) { hash.update(data: Data($0)) }
        hash.update(data: bytes)
        hash.update(data: digest)
        return "media-v1:" + hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

extension CBv2RecurrentCheckpoint {
    /// Exact media binding, or under the opt-in sharing flag a pre-media
    /// checkpoint captured before the donor's and request's first media token.
    func isMediaCompatible(with request: CBv2Request) -> Bool {
        if mediaIdentity == request.hybridPrefixIdentity,
            mediaTargetOnly == request.usesTargetOnlyMediaCheckpoint
        {
            return true
        }
        guard CBv2Request.sharedMediaPrefixDefaultEnabled,
            request.usesTargetOnlyMediaCheckpoint, mediaTargetOnly,
            mediaIdentity != nil, let donorFirst = mediaFirstTokenOffset,
            position <= donorFirst, let requestFirst = request.hybridMediaFirstTokenOffset,
            position <= requestFirst
        else { return false }
        return true
    }
}

extension CBv2HybridSharedMediaPrefix {
    /// Shared pre-image reuse trusts the original tenant scope carried by the
    /// request. When the tenant-salt gate is on, a nil or whitespace-only salt
    /// refuses both shared-index publication and shared lookup; with the gate
    /// off the legacy nil/empty scope stays byte-identical.
    var hasTenantScope: Bool {
        !(CBv2Request.requireTenantSaltDefaultEnabled
            && (cacheSalt ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }
}

extension CBv2Request {
    /// The bridge must use this same resolved scope for staging and receipts.
    /// cacheSalt remains the original authenticated tenant scope.
    public var checkpointCacheSalt: String? {
        hybridPrefixIdentity?.binding(cacheSalt: cacheSalt) ?? cacheSalt
    }

    /// Cross-identity shared pre-image reuse restores state strictly before
    /// any media span, so it admits only the same qualified causal media shape
    /// as the media block-key path: bound identity, causal spans and no
    /// out-of-band request/media positions or deepstack inputs.
    var qualifiesForSharedMediaPrefixReuse: Bool {
        guard let media = multimodal, !media.spans.isEmpty, media.attention == .causal,
            hybridPrefixIdentity != nil, positionState == nil,
            media.positionState == nil, media.deepstackEmbeddings == nil,
            let first = hybridMediaFirstTokenOffset, first > 0
        else { return false }
        return true
    }

    var hasOutOfBandCheckpointInput: Bool { multimodal != nil || positionState != nil }
    var hasBoundCheckpointInput: Bool {
        !hasOutOfBandCheckpointInput || hybridPrefixIdentity != nil
    }
    /// Persistent-history MTP deliberately does not speculate on media spans.
    /// Such a request must donate/restore target state without fabricated heads.
    var usesTargetOnlyMediaCheckpoint: Bool { multimodal?.spans.isEmpty == false }

    /// `causalMedia`: the model's `supportsCausalMediaCheckpointReuse`. Then a
    /// bound causal media request without explicit positions or deepstack
    /// inputs qualifies: its identity commits every evaluated embedding.
    func permitsHybridCheckpoint(layerKinds: [CBv2LayerKind], causalMedia: Bool = false) -> Bool {
        guard allowsSharedPrefixCache, hasBoundCheckpointInput else { return false }
        guard hasOutOfBandCheckpointInput else { return true }
        if causalMedia, positionState == nil, let media = multimodal, media.attention == .causal,
            media.positionState == nil, media.deepstackEmbeddings == nil
        {
            return true
        }
        // This restoration is qualified for native Qwen4's three-plane QSA
        // state, not blanket cache admission for other media architectures.
        return layerKinds.contains { $0.qwen4IndexerCompressRatio != nil }
            && (positionState ?? multimodal?.positionState)?.axisCount == 3
    }

    /// The durable store's gate, shared by capture and load: causal media
    /// without QSA side state stays resident-only, so the store never holds
    /// a media checkpoint its load path would refuse.
    func permitsDurableHybridCheckpoint(layerKinds: [CBv2LayerKind]) -> Bool {
        permitsHybridCheckpoint(layerKinds: layerKinds)
    }
}
