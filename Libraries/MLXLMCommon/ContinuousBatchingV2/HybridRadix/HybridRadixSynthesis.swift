import Foundation

/// Architecture synthesis for hybrid prefix reuse.
///
/// One compressed exact-token radix index per `CBv2HybridRadixScope` holds the
/// explicit endpoints of every configured tier (`residentHybrid`,
/// `residentPaged`, `durableCheckpoint`). Lookup returns one deterministic
/// longest-prefix plan with a resident-first tie rule and a bounded fallback
/// chain, pins the chosen backing, and accounts per-tier bytes and hits.
/// Publication validates tier geometry, deduplicates endpoints already covered
/// by a matching backing in the same tier and constraints, rejects conflicting
/// live storage identities, and admits a backing only when its tier budget can
/// be satisfied atomically by leaf-first LRU eviction.
///
/// The coordinator owns metadata and byte accounting only. It never copies or
/// evaluates arrays, never selects a model path, and is constructed only when
/// both the explicit config and the environment gate are on. With the switch
/// off no instance exists and the parent hybrid/paged/durable paths are
/// byte-for-byte unchanged.
public final class CBv2HybridRadixSynthesis: @unchecked Sendable {
    private struct EndpointKey: Hashable {
        let backingID: UInt64
        let position: Int
    }

    private struct Constraints: Hashable {
        let maximumChunkSize: Int?
        let mediaIdentity: String?
        let mediaTargetOnly: Bool
        let blockSize: Int?

        static func == (lhs: Constraints, rhs: Constraints) -> Bool {
            lhs.maximumChunkSize == rhs.maximumChunkSize
                && CBv2HybridRadixExactText.equal(lhs.mediaIdentity, rhs.mediaIdentity)
                && lhs.mediaTargetOnly == rhs.mediaTargetOnly
                && lhs.blockSize == rhs.blockSize
        }

        func hash(into hasher: inout Hasher) {
            hasher.combine(maximumChunkSize)
            CBv2HybridRadixExactText.hash(mediaIdentity, into: &hasher)
            hasher.combine(mediaTargetOnly)
            hasher.combine(blockSize)
        }
    }

    private struct ExactStorageKey: Hashable {
        let bytes: [UInt8]

        init(_ value: String) { bytes = Array(value.utf8) }
    }

    private struct CanonicalPublication {
        let tokens: [Int]
        let positions: [Int]
        let byteCount: Int
        let constraints: Constraints
        let storageIdentity: String?
    }

    private final class Backing {
        let id: UInt64
        let scope: CBv2HybridRadixScope
        let tier: CBv2HybridRadixTier
        let constraints: Constraints
        let tokens: [Int]
        /// Every endpoint the caller requested, after validation.
        let requestedPositions: [Int]
        /// Only the endpoints this backing actually indexes; partial
        /// publications leave already-covered endpoints to their owners.
        let indexedPositions: [Int]
        let byteCount: Int
        let storageIdentity: String?
        var pins: Int = 0
        var lastUse: UInt64

        init(
            id: UInt64, scope: CBv2HybridRadixScope, tier: CBv2HybridRadixTier,
            constraints: Constraints, tokens: [Int], requestedPositions: [Int],
            indexedPositions: [Int], byteCount: Int, storageIdentity: String?,
            lastUse: UInt64
        ) {
            self.id = id
            self.scope = scope
            self.tier = tier
            self.constraints = constraints
            self.tokens = tokens
            self.requestedPositions = requestedPositions
            self.indexedPositions = indexedPositions
            self.byteCount = byteCount
            self.storageIdentity = storageIdentity
            self.lastUse = lastUse
        }
    }

    private struct PinRecord {
        let backingID: UInt64
        let matchedTokens: Int
        let tier: CBv2HybridRadixTier
    }

    private struct Candidate {
        let backing: Backing
        let position: Int

        var ref: CBv2HybridRadixEndpointRef {
            CBv2HybridRadixEndpointRef(
                backingID: backing.id, tier: backing.tier, position: position,
                byteCount: backing.byteCount)
        }
    }

    public let config: CBv2HybridRadixSynthesisConfig

    private let lock = NSLock()
    private var indexes: [CBv2HybridRadixScope: CBv2TokenRadixIndex<EndpointKey>] = [:]
    private var backings: [UInt64: Backing] = [:]
    private var storageIdentityToBacking: [ExactStorageKey: UInt64] = [:]
    private var pins: [UInt64: PinRecord] = [:]
    private var nextBackingID: UInt64 = 0
    private var nextPin: UInt64 = 0
    private var clock: UInt64 = 0
    private var closed = false
    private var counters = CBv2HybridRadixStats()

    /// Fails closed when the config is off, has negative budgets, or has a
    /// negative fallback limit.
    public init?(config: CBv2HybridRadixSynthesisConfig) {
        guard config.isValid else { return nil }
        self.config = config
    }

    /// Production construction path. Returns nil unless both the explicit
    /// config and `DARKBLOOM_CBV2_HYBRID_RADIX_SYNTHESIS` are on, so unsetting
    /// the environment variable restores the parent path exactly.
    public static func make(
        config: CBv2HybridRadixSynthesisConfig,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> CBv2HybridRadixSynthesis? {
        guard CBv2HybridRadixSynthesisGate.isEnabled(environment: environment) else {
            return nil
        }
        return CBv2HybridRadixSynthesis(config: config)
    }

    public var stats: CBv2HybridRadixStats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    public var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return closed
    }

    // MARK: - Publication

    @discardableResult
    public func publish(
        _ publication: CBv2HybridRadixPublication
    ) -> CBv2HybridRadixPublicationResult {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return .refused(.closed) }
        guard publication.scope.isValid else { return .refused(.invalidScope) }
        guard let canonical = Self.canonical(publication) else {
            return .refused(.invalidPublication)
        }
        let tier = publication.tier
        let budget = config.byteBudget(for: tier)
        guard budget > 0 else { return .refused(.disabledTier) }

        if let storageIdentity = canonical.storageIdentity,
            let existingID = storageIdentityToBacking[ExactStorageKey(storageIdentity)],
            let existing = backings[existingID]
        {
            if existing.scope == publication.scope, existing.tier == tier,
                existing.constraints == canonical.constraints,
                existing.tokens == canonical.tokens,
                existing.requestedPositions == canonical.positions,
                existing.byteCount == publication.byteCount
            {
                touchLocked(existing)
                counters.duplicatePublications += 1
                counters.deduplicatedEndpoints += canonical.positions.count
                return .duplicate(
                    CBv2HybridRadixDuplication(
                        existingBackingID: existing.id,
                        coveredPositions: canonical.positions,
                        byteCount: canonical.byteCount))
            }
            counters.conflicts += 1
            return .refused(.conflictingStorageIdentity)
        }

        var coveredPositions: [Int] = []
        var uncoveredPositions: [Int] = []
        var coveringIDs: Set<UInt64> = []
        let candidates = backings.values.filter {
            $0.scope == publication.scope && $0.tier == tier
                && $0.constraints == canonical.constraints
        }
        for position in canonical.positions {
            var coveringID: UInt64?
            for existing in candidates
            where existing.indexedPositions.contains(position)
                && existing.tokens.count >= position
                && canonical.tokens[0 ..< position].elementsEqual(existing.tokens[0 ..< position])
            {
                if coveringID == nil || existing.id < coveringID! {
                    coveringID = existing.id
                }
            }
            if let coveringID {
                coveredPositions.append(position)
                coveringIDs.insert(coveringID)
            } else {
                uncoveredPositions.append(position)
            }
        }

        if uncoveredPositions.isEmpty {
            for id in coveringIDs.sorted() {
                if let backing = backings[id] { touchLocked(backing) }
            }
            guard let existingID = coveringIDs.min() else {
                return .refused(.invalidPublication)
            }
            counters.duplicatePublications += 1
            counters.deduplicatedEndpoints += coveredPositions.count
            return .duplicate(
                CBv2HybridRadixDuplication(
                    existingBackingID: existingID,
                    coveredPositions: coveredPositions,
                    byteCount: publication.byteCount))
        }

        let victims: [Backing]
        if canonical.byteCount > budget {
            counters.capacityRefusals += 1
            return .refused(.capacityExhausted)
        }
        let usedBytes = counters.byteCount(for: tier)
        let room = budget - canonical.byteCount
        let deficit = usedBytes > room ? usedBytes - room : 0
        if deficit > 0 {
            var remaining = Array(backings.values.filter { $0.tier == tier })
            var planned: [Backing] = []
            var freed = 0
            while freed < deficit {
                guard
                    let victim = nextEvictionVictimLocked(
                        from: &remaining, tier: tier, protecting: coveringIDs)
                else {
                    counters.capacityRefusals += 1
                    return .refused(.capacityExhausted)
                }
                remaining.removeAll { $0.id == victim.id }
                planned.append(victim)
                freed += victim.byteCount
            }
            victims = planned
        } else {
            victims = []
        }

        guard nextBackingID < UInt64.max else {
            counters.capacityRefusals += 1
            return .refused(.capacityExhausted)
        }
        nextBackingID += 1
        var evictedIDs: [UInt64] = []
        for victim in victims {
            evictedIDs.append(victim.id)
            removeBackingLocked(victim, countEviction: true)
        }

        clock &+= 1
        let backing = Backing(
            id: nextBackingID, scope: publication.scope, tier: tier,
            constraints: canonical.constraints, tokens: canonical.tokens,
            requestedPositions: canonical.positions,
            indexedPositions: uncoveredPositions, byteCount: canonical.byteCount,
            storageIdentity: canonical.storageIdentity, lastUse: clock)
        backings[backing.id] = backing
        if let storageIdentity = canonical.storageIdentity {
            storageIdentityToBacking[ExactStorageKey(storageIdentity)] = backing.id
        }
        var index = indexes[publication.scope] ?? CBv2TokenRadixIndex<EndpointKey>()
        for position in uncoveredPositions {
            index.insert(
                tokens: canonical.tokens.prefix(position),
                value: EndpointKey(backingID: backing.id, position: position))
        }
        indexes[publication.scope] = index
        addStatsLocked(for: backing)
        for id in coveringIDs.sorted() {
            if let covering = backings[id] { touchLocked(covering) }
        }
        if !coveredPositions.isEmpty {
            counters.partialPublications += 1
            counters.deduplicatedEndpoints += coveredPositions.count
        }
        return .inserted(
            CBv2HybridRadixInsertion(
                backingID: backing.id, endpointPositions: uncoveredPositions,
                coveredPositions: coveredPositions, evictedBackingIDs: evictedIDs,
                byteCount: backing.byteCount))
    }

    // MARK: - Lookup

    /// Advisory lookup for tier selection: no pin, no recency update and no
    /// hit/miss counters.
    public func peek(
        tokens: [Int], scope: CBv2HybridRadixScope,
        query: CBv2HybridRadixQuery = CBv2HybridRadixQuery()
    ) -> CBv2HybridRadixMatch? {
        lock.lock()
        defer { lock.unlock() }
        guard tokens.count > 1, !closed, scope.isValid, query.isValid,
            let index = indexes[scope]
        else { return nil }
        return matchLocked(
            tokens: tokens, scope: scope, query: query,
            matches: index.matches(tokens: tokens.dropLast()))
    }

    /// Longest-prefix lookup. On a hit the primary backing is pinned until
    /// `endAdoption(pin:tokensSaved:)`; the last prompt token is always left
    /// for logits (`tokens.count - 1` ceiling).
    public func lookup(
        tokens: [Int], scope: CBv2HybridRadixScope,
        query: CBv2HybridRadixQuery = CBv2HybridRadixQuery()
    ) -> CBv2HybridRadixPlan? {
        lock.lock()
        defer { lock.unlock() }
        guard tokens.count > 1, !closed, scope.isValid, query.isValid else { return nil }
        guard let index = indexes[scope] else {
            counters.misses += 1
            return nil
        }
        let matches = index.matches(tokens: tokens.dropLast())
        guard let match = matchLocked(tokens: tokens, scope: scope, query: query, matches: matches),
            let backing = backings[match.primary.backingID],
            let primaryPosition = backing.indexedPositions.first(where: {
                $0 == match.primary.position
            })
        else {
            counters.misses += 1
            return nil
        }
        guard nextPin < UInt64.max else { return nil }
        nextPin += 1
        pins[nextPin] = PinRecord(
            backingID: backing.id, matchedTokens: primaryPosition, tier: backing.tier)
        backing.pins += 1
        touchLocked(backing)
        counters.hits += 1
        counters.matchedTokensOffered += primaryPosition
        incrementHitLocked(for: backing.tier)
        return CBv2HybridRadixPlan(match: match, pin: nextPin)
    }

    /// Releases the pin. `tokensSaved` is clamped to the matched prefix and
    /// counted as an adoption only when positive, matching the resident bank's
    /// rule that offered hits are not savings until actually adopted.
    public func endAdoption(pin: UInt64, tokensSaved: Int = 0) {
        lock.lock()
        defer { lock.unlock() }
        guard let record = pins.removeValue(forKey: pin),
            let backing = backings[record.backingID]
        else { return }
        if backing.pins > 0 { backing.pins -= 1 }
        if tokensSaved > 0 {
            counters.adoptions += 1
            counters.tokensSaved += min(tokensSaved, record.matchedTokens)
        }
        if closed && backing.pins == 0 {
            removeBackingLocked(backing, countEviction: false)
        }
    }

    // MARK: - Lifecycle and eviction

    /// Evicts unpinned leaf backings (deepest before ancestors within one
    /// scope/tier/constraints family). When `tier` is nil all tiers are
    /// drained in declaration order. Returns the number removed.
    @discardableResult
    public func evictUnpinnedLeaves(tier: CBv2HybridRadixTier? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        var removed = 0
        let tiers = tier.map { [$0] } ?? CBv2HybridRadixTier.allCases
        while true {
            var progress = false
            for candidateTier in tiers {
                let remaining = Array(backings.values.filter { $0.tier == candidateTier })
                guard let victim = leafVictimLocked(from: remaining) else { continue }
                removeBackingLocked(victim, countEviction: true)
                removed += 1
                progress = true
                break
            }
            if !progress { return removed }
        }
    }

    /// Drops every unpinned backing. Pinned backings remain charged until
    /// their `endAdoption` releases them; no new publication is accepted.
    public func close() {
        lock.lock()
        defer { lock.unlock() }
        closed = true
        let victims = backings.values.filter { $0.pins == 0 }.sorted { $0.id < $1.id }
        for backing in victims {
            removeBackingLocked(backing, countEviction: false)
        }
    }

    // MARK: - Private

    private static func canonical(
        _ publication: CBv2HybridRadixPublication
    ) -> CanonicalPublication? {
        guard !publication.tokens.isEmpty, !publication.positions.isEmpty,
            publication.byteCount > 0
        else { return nil }
        if let maximumChunkSize = publication.maximumChunkSize,
            maximumChunkSize <= 0
        {
            return nil
        }
        if publication.mediaTargetOnly {
            guard let mediaIdentity = publication.mediaIdentity, !mediaIdentity.isEmpty else {
                return nil
            }
        }
        if let mediaIdentity = publication.mediaIdentity, mediaIdentity.isEmpty {
            return nil
        }
        if let storageIdentity = publication.storageIdentity, storageIdentity.isEmpty {
            return nil
        }
        var previous = 0
        for position in publication.positions {
            guard position > previous, position <= publication.tokens.count else {
                return nil
            }
            previous = position
        }
        let deepest = publication.positions.last!
        if publication.tier == .residentPaged {
            guard let blockSize = publication.blockSize, blockSize > 0,
                deepest % blockSize == 0
            else { return nil }
            let expected = Array(stride(from: blockSize, through: deepest, by: blockSize))
            guard publication.positions == expected else { return nil }
        } else {
            guard publication.blockSize == nil else { return nil }
        }
        return CanonicalPublication(
            tokens: Array(publication.tokens.prefix(deepest)),
            positions: publication.positions,
            byteCount: publication.byteCount,
            constraints: Constraints(
                maximumChunkSize: publication.maximumChunkSize,
                mediaIdentity: publication.mediaIdentity,
                mediaTargetOnly: publication.mediaTargetOnly,
                blockSize: publication.blockSize),
            storageIdentity: publication.storageIdentity)
    }

    private func eligibleLocked(
        _ backing: Backing, position: Int, query: CBv2HybridRadixQuery
    ) -> Bool {
        guard query.allowedTiers.contains(backing.tier),
            config.byteBudget(for: backing.tier) > 0
        else { return false }
        if let maximumChunkSize = backing.constraints.maximumChunkSize,
            maximumChunkSize > query.maximumChunkSize
        {
            return false
        }
        guard
            CBv2HybridRadixExactText.equal(backing.constraints.mediaIdentity, query.mediaIdentity),
            backing.constraints.mediaTargetOnly == query.mediaTargetOnly
        else { return false }
        if backing.tier == .residentPaged {
            guard let blockSize = backing.constraints.blockSize, blockSize > 0,
                query.blockSize == blockSize, position % blockSize == 0
            else { return false }
        }
        return true
    }

    private func matchLocked(
        tokens: [Int], scope: CBv2HybridRadixScope, query: CBv2HybridRadixQuery,
        matches: [(position: Int, values: Set<EndpointKey>)]
    ) -> CBv2HybridRadixMatch? {
        var candidates: [Candidate] = []
        for match in matches {
            guard match.position > 0, match.position < tokens.count else { continue }
            for key in match.values {
                guard key.position == match.position,
                    let backing = backings[key.backingID],
                    eligibleLocked(backing, position: match.position, query: query)
                else { continue }
                candidates.append(Candidate(backing: backing, position: match.position))
            }
        }
        guard !candidates.isEmpty else { return nil }
        candidates.sort { lhs, rhs in
            if lhs.position != rhs.position { return lhs.position > rhs.position }
            if lhs.backing.tier != rhs.backing.tier {
                return lhs.backing.tier.priority < rhs.backing.tier.priority
            }
            if lhs.backing.byteCount != rhs.backing.byteCount {
                return lhs.backing.byteCount < rhs.backing.byteCount
            }
            return lhs.backing.id < rhs.backing.id
        }
        var seen: Set<UInt64> = []
        var unique: [Candidate] = []
        unique.reserveCapacity(candidates.count)
        for candidate in candidates where seen.insert(candidate.backing.id).inserted {
            unique.append(candidate)
        }
        let primary = unique[0]
        let alternatives = unique.dropFirst().prefix(config.maximumAlternatives).map(\.ref)
        return CBv2HybridRadixMatch(
            scope: scope, matchedTokens: primary.position, primary: primary.ref,
            alternatives: Array(alternatives))
    }

    /// Simulation-only victim selection. Paged chains may evict only leaves
    /// (evicting an ancestor would break the chain); the other tiers prefer
    /// leaves and fall back to an unpinned ancestor. Within eligible leaves,
    /// least-recently-used wins, then lowest backing id.
    private func nextEvictionVictimLocked(
        from remaining: inout [Backing], tier: CBv2HybridRadixTier,
        protecting: Set<UInt64>
    ) -> Backing? {
        let unpinned = remaining.filter { $0.pins == 0 && !protecting.contains($0.id) }
        guard !unpinned.isEmpty else { return nil }
        func isLeaf(_ backing: Backing) -> Bool {
            !remaining.contains { other in
                other.id != backing.id && other.scope == backing.scope
                    && other.tier == backing.tier
                    && other.constraints == backing.constraints
                    && other.tokens.count > backing.tokens.count
                    && other.tokens.starts(with: backing.tokens)
            }
        }
        let leaves = unpinned.filter(isLeaf)
        if tier.isPrefixClosed {
            guard let victim = leaves.min(by: evictionOrder) else { return nil }
            return victim
        }
        let pool = leaves.isEmpty ? unpinned : leaves
        return pool.min(by: evictionOrder)
    }

    private func leafVictimLocked(from remaining: [Backing]) -> Backing? {
        let unpinned = remaining.filter { $0.pins == 0 }
        let leaves = unpinned.filter { backing in
            !remaining.contains { other in
                other.id != backing.id && other.scope == backing.scope
                    && other.tier == backing.tier
                    && other.constraints == backing.constraints
                    && other.tokens.count > backing.tokens.count
                    && other.tokens.starts(with: backing.tokens)
            }
        }
        return leaves.min(by: evictionOrder)
    }

    private func evictionOrder(_ lhs: Backing, _ rhs: Backing) -> Bool {
        if lhs.lastUse != rhs.lastUse { return lhs.lastUse < rhs.lastUse }
        return lhs.id < rhs.id
    }

    private func touchLocked(_ backing: Backing) {
        clock &+= 1
        backing.lastUse = clock
    }

    private func removeBackingLocked(_ backing: Backing, countEviction: Bool) {
        guard backings.removeValue(forKey: backing.id) != nil else { return }
        precondition(backing.pins == 0, "pinned backing must not be removed")
        if var index = indexes[backing.scope] {
            for position in backing.indexedPositions {
                index.remove(
                    tokens: backing.tokens.prefix(position),
                    value: EndpointKey(backingID: backing.id, position: position))
            }
            if index.isEmpty {
                indexes.removeValue(forKey: backing.scope)
            } else {
                indexes[backing.scope] = index
            }
        }
        if let storageIdentity = backing.storageIdentity,
            storageIdentityToBacking[ExactStorageKey(storageIdentity)] == backing.id
        {
            storageIdentityToBacking.removeValue(forKey: ExactStorageKey(storageIdentity))
        }
        subtractStatsLocked(for: backing)
        if countEviction {
            counters.evictions += 1
            counters.evictedBytes += backing.byteCount
        }
    }

    private func addStatsLocked(for backing: Backing) {
        let endpoints = backing.indexedPositions.count
        switch backing.tier {
        case .residentHybrid:
            counters.residentHybridBytes += backing.byteCount
            counters.residentHybridBackings += 1
            counters.residentHybridEndpoints += endpoints
        case .residentPaged:
            counters.residentPagedBytes += backing.byteCount
            counters.residentPagedBackings += 1
            counters.residentPagedEndpoints += endpoints
        case .durableCheckpoint:
            counters.durableCheckpointBytes += backing.byteCount
            counters.durableCheckpointBackings += 1
            counters.durableCheckpointEndpoints += endpoints
        }
    }

    private func subtractStatsLocked(for backing: Backing) {
        let endpoints = backing.indexedPositions.count
        switch backing.tier {
        case .residentHybrid:
            counters.residentHybridBytes -= backing.byteCount
            counters.residentHybridBackings -= 1
            counters.residentHybridEndpoints -= endpoints
        case .residentPaged:
            counters.residentPagedBytes -= backing.byteCount
            counters.residentPagedBackings -= 1
            counters.residentPagedEndpoints -= endpoints
        case .durableCheckpoint:
            counters.durableCheckpointBytes -= backing.byteCount
            counters.durableCheckpointBackings -= 1
            counters.durableCheckpointEndpoints -= endpoints
        }
    }

    private func incrementHitLocked(for tier: CBv2HybridRadixTier) {
        switch tier {
        case .residentHybrid: counters.residentHybridHits += 1
        case .residentPaged: counters.residentPagedHits += 1
        case .durableCheckpoint: counters.durableCheckpointHits += 1
        }
    }
}
