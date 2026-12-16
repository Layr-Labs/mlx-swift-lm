import Foundation

/// One storage tier in the synthesized prefix index.
///
/// `residentHybrid` is the exact recurrent-checkpoint L1 bank (sparse,
/// token-aligned endpoints with one KV backing per donor). `residentPaged`
/// is the shared paged KV block chain (prefix-closed fixed-size blocks).
/// `durableCheckpoint` is the SSD/L2 checkpoint store (exact token endpoints).
/// Tiers keep separate byte budgets and never deduplicate across tiers,
/// because only the caller knows whether a durable copy is still required.
public enum CBv2HybridRadixTier: String, CaseIterable, Hashable, Sendable, Codable {
    case residentHybrid = "resident_hybrid"
    case residentPaged = "resident_paged"
    case durableCheckpoint = "durable_checkpoint"

    /// Tie-break order at one matched depth: resident L1 first, then paged
    /// sharing, then durable L2.
    public var priority: Int {
        switch self {
        case .residentHybrid: 0
        case .residentPaged: 1
        case .durableCheckpoint: 2
        }
    }

    /// Whether this tier's token identity is a prefix-closed block chain.
    public var isPrefixClosed: Bool { self == .residentPaged }
}

/// Complete cache identity for one synthesized index.
///
/// `layoutDigest` must encode every numeric switch that changes stored state
/// (dtype, KV quantization, geometry/chunk grid, attention layout). Callers
/// fold the authenticated owner salt into `cacheSalt`; it composes with, and
/// never replaces, the model/build scope. Every identity string is compared by
/// exact UTF-8 bytes (Swift's canonical equivalence is disabled), and an empty
/// `cacheSalt` is invalid so an omitted owner scope cannot widen sharing.
public struct CBv2HybridRadixScope: Hashable, Sendable, Codable {
    public let modelID: String
    public let promptContractID: String
    public let buildID: String
    public let layoutDigest: String
    public let cacheSalt: String

    public init(
        modelID: String, promptContractID: String, buildID: String,
        layoutDigest: String, cacheSalt: String
    ) {
        self.modelID = modelID
        self.promptContractID = promptContractID
        self.buildID = buildID
        self.layoutDigest = layoutDigest
        self.cacheSalt = cacheSalt
    }

    public var isValid: Bool {
        !modelID.isEmpty && !promptContractID.isEmpty && !buildID.isEmpty
            && !layoutDigest.isEmpty && !cacheSalt.isEmpty
    }

    public static func == (lhs: CBv2HybridRadixScope, rhs: CBv2HybridRadixScope) -> Bool {
        CBv2HybridRadixExactText.equal(lhs.modelID, rhs.modelID)
            && CBv2HybridRadixExactText.equal(lhs.promptContractID, rhs.promptContractID)
            && CBv2HybridRadixExactText.equal(lhs.buildID, rhs.buildID)
            && CBv2HybridRadixExactText.equal(lhs.layoutDigest, rhs.layoutDigest)
            && CBv2HybridRadixExactText.equal(lhs.cacheSalt, rhs.cacheSalt)
    }

    public func hash(into hasher: inout Hasher) {
        CBv2HybridRadixExactText.hash(modelID, into: &hasher)
        CBv2HybridRadixExactText.hash(promptContractID, into: &hasher)
        CBv2HybridRadixExactText.hash(buildID, into: &hasher)
        CBv2HybridRadixExactText.hash(layoutDigest, into: &hasher)
        CBv2HybridRadixExactText.hash(cacheSalt, into: &hasher)
    }
}

/// Byte-exact string identity used for cache scopes, media and storage names.
/// Swift `String` equality treats canonically equivalent Unicode forms as
/// equal; cache identity must not.
enum CBv2HybridRadixExactText {
    static func equal(_ lhs: String, _ rhs: String) -> Bool {
        lhs.utf8.count == rhs.utf8.count && lhs.utf8.elementsEqual(rhs.utf8)
    }

    static func equal(_ lhs: String?, _ rhs: String?) -> Bool {
        switch (lhs, rhs) {
        case (nil, nil): return true
        case (let lhs?, let rhs?): return equal(lhs, rhs)
        default: return false
        }
    }

    static func hash(_ value: String, into hasher: inout Hasher) {
        hasher.combine(value.utf8.count)
        for byte in value.utf8 { hasher.combine(byte) }
    }

    static func hash(_ value: String?, into hasher: inout Hasher) {
        guard let value else {
            hasher.combine(false)
            return
        }
        hasher.combine(true)
        hash(value, into: &hasher)
    }
}

/// Per-lookup eligibility and reuse limits.
public struct CBv2HybridRadixQuery: Hashable, Sendable {
    public var maximumChunkSize: Int
    public var mediaIdentity: String?
    public var mediaTargetOnly: Bool
    /// Exact block size expected for `residentPaged` endpoints. Nil keeps the
    /// paged tier ineligible while leaving the other tiers available.
    public var blockSize: Int?
    public var allowedTiers: Set<CBv2HybridRadixTier>

    public init(
        maximumChunkSize: Int = .max,
        mediaIdentity: String? = nil,
        mediaTargetOnly: Bool = false,
        blockSize: Int? = nil,
        allowedTiers: Set<CBv2HybridRadixTier> = Set(CBv2HybridRadixTier.allCases)
    ) {
        self.maximumChunkSize = maximumChunkSize
        self.mediaIdentity = mediaIdentity
        self.mediaTargetOnly = mediaTargetOnly
        self.blockSize = blockSize
        self.allowedTiers = allowedTiers
    }

    public var isValid: Bool {
        guard maximumChunkSize > 0 else { return false }
        if let blockSize { guard blockSize > 0 else { return false } }
        if mediaTargetOnly {
            guard let mediaIdentity, !mediaIdentity.isEmpty else { return false }
        }
        if let mediaIdentity { guard !mediaIdentity.isEmpty else { return false } }
        return true
    }
}

/// A candidate publication into one tier.
///
/// `tokens` may extend past the deepest reusable endpoint; the backing is
/// indexed for `tokens[..<positions.last!]` only, matching the donor rules of
/// the resident hybrid bank. Recurrent and durable positions are explicit
/// (splitting an edge never invents a checkpoint). Paged positions must be
/// every fixed-size block boundary through the deepest one.
public struct CBv2HybridRadixPublication: Hashable, Sendable {
    public let scope: CBv2HybridRadixScope
    public let tier: CBv2HybridRadixTier
    public let tokens: [Int]
    public let positions: [Int]
    public let byteCount: Int
    public let maximumChunkSize: Int?
    public let mediaIdentity: String?
    public let mediaTargetOnly: Bool
    public let blockSize: Int?
    /// Optional immutable physical-storage identity. When present, one live
    /// backing may own that identity under exactly one logical description;
    /// reuse under conflicting tokens, constraints or scope is refused.
    public let storageIdentity: String?

    public init(
        scope: CBv2HybridRadixScope,
        tier: CBv2HybridRadixTier,
        tokens: [Int],
        positions: [Int],
        byteCount: Int,
        maximumChunkSize: Int? = nil,
        mediaIdentity: String? = nil,
        mediaTargetOnly: Bool = false,
        blockSize: Int? = nil,
        storageIdentity: String? = nil
    ) {
        self.scope = scope
        self.tier = tier
        self.tokens = tokens
        self.positions = positions
        self.byteCount = byteCount
        self.maximumChunkSize = maximumChunkSize
        self.mediaIdentity = mediaIdentity
        self.mediaTargetOnly = mediaTargetOnly
        self.blockSize = blockSize
        self.storageIdentity = storageIdentity
    }
}

/// One resolved reusable endpoint. `byteCount` is the full backing's charge,
/// not the slice up to `position`.
public struct CBv2HybridRadixEndpointRef: Hashable, Sendable, Codable {
    public let backingID: UInt64
    public let tier: CBv2HybridRadixTier
    public let position: Int
    public let byteCount: Int

    public init(backingID: UInt64, tier: CBv2HybridRadixTier, position: Int, byteCount: Int) {
        self.backingID = backingID
        self.tier = tier
        self.position = position
        self.byteCount = byteCount
    }
}

/// Deterministic longest-prefix result: the primary endpoint is the deepest
/// eligible match, with the ordered fallback chain after it.
public struct CBv2HybridRadixMatch: Equatable, Sendable {
    public let scope: CBv2HybridRadixScope
    public let matchedTokens: Int
    public let primary: CBv2HybridRadixEndpointRef
    public let alternatives: [CBv2HybridRadixEndpointRef]

    public init(
        scope: CBv2HybridRadixScope, matchedTokens: Int,
        primary: CBv2HybridRadixEndpointRef,
        alternatives: [CBv2HybridRadixEndpointRef]
    ) {
        self.scope = scope
        self.matchedTokens = matchedTokens
        self.primary = primary
        self.alternatives = alternatives
    }
}

/// A lookup result that pins its primary backing until `endAdoption`.
public struct CBv2HybridRadixPlan: Equatable, Sendable {
    public let match: CBv2HybridRadixMatch
    public let pin: UInt64

    public init(match: CBv2HybridRadixMatch, pin: UInt64) {
        self.match = match
        self.pin = pin
    }

    public var matchedTokens: Int { match.matchedTokens }
    public var primary: CBv2HybridRadixEndpointRef { match.primary }
    public var alternatives: [CBv2HybridRadixEndpointRef] { match.alternatives }
}

public struct CBv2HybridRadixInsertion: Equatable, Sendable {
    public let backingID: UInt64
    public let endpointPositions: [Int]
    public let coveredPositions: [Int]
    public let evictedBackingIDs: [UInt64]
    public let byteCount: Int

    public init(
        backingID: UInt64, endpointPositions: [Int], coveredPositions: [Int],
        evictedBackingIDs: [UInt64], byteCount: Int
    ) {
        self.backingID = backingID
        self.endpointPositions = endpointPositions
        self.coveredPositions = coveredPositions
        self.evictedBackingIDs = evictedBackingIDs
        self.byteCount = byteCount
    }
}

public struct CBv2HybridRadixDuplication: Equatable, Sendable {
    public let existingBackingID: UInt64
    public let coveredPositions: [Int]
    public let byteCount: Int

    public init(existingBackingID: UInt64, coveredPositions: [Int], byteCount: Int) {
        self.existingBackingID = existingBackingID
        self.coveredPositions = coveredPositions
        self.byteCount = byteCount
    }
}

public enum CBv2HybridRadixRefusal: String, Equatable, Sendable, Codable {
    case closed
    case invalidScope = "invalid_scope"
    case invalidPublication = "invalid_publication"
    case disabledTier = "disabled_tier"
    case conflictingStorageIdentity = "conflicting_storage_identity"
    case capacityExhausted = "capacity_exhausted"
}

public enum CBv2HybridRadixPublicationResult: Equatable, Sendable {
    case inserted(CBv2HybridRadixInsertion)
    case duplicate(CBv2HybridRadixDuplication)
    case refused(CBv2HybridRadixRefusal)
}

public struct CBv2HybridRadixSynthesisConfig: Sendable, Equatable {
    /// Explicit config opt-in. The factory additionally requires the
    /// environment gate; either being off restores the parent path.
    public var isEnabled: Bool
    public var residentHybridByteBudget: Int
    public var residentPagedByteBudget: Int
    public var durableCheckpointByteBudget: Int
    public var maximumAlternatives: Int

    public init(
        isEnabled: Bool = false,
        residentHybridByteBudget: Int = 0,
        residentPagedByteBudget: Int = 0,
        durableCheckpointByteBudget: Int = 0,
        maximumAlternatives: Int = 3
    ) {
        self.isEnabled = isEnabled
        self.residentHybridByteBudget = residentHybridByteBudget
        self.residentPagedByteBudget = residentPagedByteBudget
        self.durableCheckpointByteBudget = durableCheckpointByteBudget
        self.maximumAlternatives = maximumAlternatives
    }

    public func byteBudget(for tier: CBv2HybridRadixTier) -> Int {
        switch tier {
        case .residentHybrid: residentHybridByteBudget
        case .residentPaged: residentPagedByteBudget
        case .durableCheckpoint: durableCheckpointByteBudget
        }
    }

    public var isValid: Bool {
        isEnabled && residentHybridByteBudget >= 0 && residentPagedByteBudget >= 0
            && durableCheckpointByteBudget >= 0 && maximumAlternatives >= 0
    }
}

/// Default-off environment gate. Only `1`, `true`, `yes` and `on` (trimmed,
/// case-insensitive) enable synthesis; unset, empty or any other value leaves
/// the parent path unchanged. Read per construction, never cached globally.
public enum CBv2HybridRadixSynthesisGate {
    public static let environmentKey = "DARKBLOOM_CBV2_HYBRID_RADIX_SYNTHESIS"

    public static func isEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        parse(environment[environmentKey])
    }

    static func parse(_ raw: String?) -> Bool {
        guard let raw else { return false }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on": return true
        default: return false
        }
    }
}

public struct CBv2HybridRadixStats: Sendable, Equatable, Codable {
    public var residentHybridBytes: Int = 0
    public var residentPagedBytes: Int = 0
    public var durableCheckpointBytes: Int = 0
    public var residentHybridBackings: Int = 0
    public var residentPagedBackings: Int = 0
    public var durableCheckpointBackings: Int = 0
    public var residentHybridEndpoints: Int = 0
    public var residentPagedEndpoints: Int = 0
    public var durableCheckpointEndpoints: Int = 0
    public var hits: Int = 0
    public var misses: Int = 0
    public var residentHybridHits: Int = 0
    public var residentPagedHits: Int = 0
    public var durableCheckpointHits: Int = 0
    public var matchedTokensOffered: Int = 0
    public var adoptions: Int = 0
    public var tokensSaved: Int = 0
    public var duplicatePublications: Int = 0
    public var partialPublications: Int = 0
    public var deduplicatedEndpoints: Int = 0
    public var capacityRefusals: Int = 0
    public var conflicts: Int = 0
    public var evictions: Int = 0
    public var evictedBytes: Int = 0

    public init() {}

    public var retainedBytes: Int {
        let (resident, residentOverflow) = residentHybridBytes.addingReportingOverflow(
            residentPagedBytes)
        guard !residentOverflow else { return Int.max }
        let (total, overflow) = resident.addingReportingOverflow(durableCheckpointBytes)
        return overflow ? Int.max : total
    }

    public var endpoints: Int {
        residentHybridEndpoints + residentPagedEndpoints + durableCheckpointEndpoints
    }

    public var backings: Int {
        residentHybridBackings + residentPagedBackings + durableCheckpointBackings
    }

    public func byteCount(for tier: CBv2HybridRadixTier) -> Int {
        switch tier {
        case .residentHybrid: residentHybridBytes
        case .residentPaged: residentPagedBytes
        case .durableCheckpoint: durableCheckpointBytes
        }
    }

    public func backingCount(for tier: CBv2HybridRadixTier) -> Int {
        switch tier {
        case .residentHybrid: residentHybridBackings
        case .residentPaged: residentPagedBackings
        case .durableCheckpoint: durableCheckpointBackings
        }
    }

    public func endpointCount(for tier: CBv2HybridRadixTier) -> Int {
        switch tier {
        case .residentHybrid: residentHybridEndpoints
        case .residentPaged: residentPagedEndpoints
        case .durableCheckpoint: durableCheckpointEndpoints
        }
    }

    public func hitCount(for tier: CBv2HybridRadixTier) -> Int {
        switch tier {
        case .residentHybrid: residentHybridHits
        case .residentPaged: residentPagedHits
        case .durableCheckpoint: durableCheckpointHits
        }
    }
}
