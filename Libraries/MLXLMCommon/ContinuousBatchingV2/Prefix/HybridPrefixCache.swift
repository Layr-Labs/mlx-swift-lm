import Foundation
import MLX

/// Never infer the loaded family from provider cache IDs or imported manifests.
package protocol CBv2CheckpointStorageModel: AnyObject {
    var checkpointStorageModelType: String? { get }
}

struct CBv2CheckpointStoragePolicy {
    let auxiliaryPages: Bool
    let leafFirst: Bool
    let manifestBounds: Bool

    init(
        modelType: String?, gpu: @autoclosure () -> String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) {
        let qualified =
            modelType.map {
                Qwen4ExpInexactOptIn.qualified(modelType: $0, gpu: gpu())
            } ?? false
        func enabled(_ key: String) -> Bool {
            switch environment[key] {
            case "0": return false
            case "1": return true
            default: return qualified
            }
        }
        auxiliaryPages = enabled("DARKBLOOM_CBV2_AUX_VM_PAGES")
        leafFirst = enabled("DARKBLOOM_CBV2_LEAF_FIRST")
        manifestBounds = enabled("DARKBLOOM_CBV2_MANIFEST_BOUNDS")
    }
}

/// A bounded L1 for exact recurrent checkpoints plus their full-attention KV.
/// Staged, publishing and pinned entries share one hard budget. No disk state
/// or cross-model cache object is accepted; each instance belongs to one engine.
public final class CBv2HybridPrefixCache: @unchecked Sendable {
    private struct Scope: Hashable { let salt: String? }
    private struct Endpoint: Hashable {
        let entry: UInt64
        let checkpoint: Int
    }
    private final class Entry {
        let id: UInt64
        let scope: Scope
        let tokens: [Int]
        let checkpoints: [CBv2RecurrentCheckpoint]
        let kv: [(keys: MLXArray, values: MLXArray, offset: Int)?]
        let kvBytes: Int
        var lastUse: UInt64
        var pins = 0
        var descendants = 0
        var extraScopes: [Scope] = []

        init(
            id: UInt64, scope: Scope, tokens: [Int],
            checkpoints: [CBv2RecurrentCheckpoint],
            kv: [(keys: MLXArray, values: MLXArray, offset: Int)?], kvBytes: Int,
            lastUse: UInt64
        ) {
            self.id = id
            self.scope = scope
            self.tokens = tokens
            self.checkpoints = checkpoints
            self.kv = kv
            self.kvBytes = kvBytes
            self.lastUse = lastUse
        }
    }

    /// Opt-in: the resident bank also captures a recurrent checkpoint at the
    /// unaligned prompt end, so the next growing turn reuses the full prompt.
    public static let promptEndSubBlockEnvironmentKey =
        "DARKBLOOM_PREFIX_RECURRENT_PROMPT_END"
    public static func promptEndSubBlockEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        let raw = environment[promptEndSubBlockEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }
    public static var promptEndSubBlockDefaultEnabled: Bool {
        CBv2PrefixFeatureFlags.isEnabled(.recurrentPromptEnd)
    }

    public let config: CBv2HybridPrefixCacheConfig
    // Configured before engine publication; standalone banks have no model identity.
    var leafFirst = CBv2CheckpointStoragePolicy(modelType: nil).leafFirst
    private let lock = NSLock()
    private let publicationQueue = DispatchQueue(label: "com.eigen.cbv2.hybrid-prefix")
    private var indexes: [Scope: CBv2TokenRadixIndex<Endpoint>] = [:]
    private var staged: [CBv2RequestID: [CBv2RecurrentCheckpoint]] = [:]
    private var inheritedFrom: [CBv2RequestID: UInt64] = [:]
    private var entries: [UInt64: Entry] = [:]
    private var pins: [UInt64: UInt64] = [:]
    private var nextID: UInt64 = 0
    private var clock: UInt64 = 0
    private var closed = false
    private var counters = CBv2HybridPrefixCacheStats()
    private var checkpointOwnership = CBv2HybridCheckpointOwnership()

    private var retainedBytesLocked: Int {
        counters.retainedBytes + checkpointOwnership.retainedBytes
    }
    private var byteLimit: Int
    private var publicationHandler: (@Sendable (CBv2RequestID, [Int]) -> Void)?

    public init(config: CBv2HybridPrefixCacheConfig) {
        self.config = config
        self.byteLimit = max(0, config.maximumBytes)
        closed = !config.isValid
    }

    public var stats: CBv2HybridPrefixCacheStats {
        lock.lock()
        defer { lock.unlock() }
        var result = counters
        result.stagedBytes += checkpointOwnership.stagedBytes
        result.publishingBytes += checkpointOwnership.publishingBytes
        result.residentBytes += checkpointOwnership.residentBytes
        return result
    }

    public func setPublicationHandler(_ handler: (@Sendable (CBv2RequestID, [Int]) -> Void)?) {
        lock.lock()
        publicationHandler = handler
        lock.unlock()
    }

    /// Outstanding GPU work and adoption pins remain charged after a shrink.
    /// The returned reservation keeps live-KV admission below the combined cap.
    func resizeReservation(to bytes: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        byteLimit = min(max(0, bytes), max(0, config.maximumBytes))
        while retainedBytesLocked > byteLimit, let victim = evictionCandidateLocked() {
            removeLocked(victim)
        }
        return max(byteLimit, retainedBytesLocked)
    }

    /// Engine queue only. Reserve before building compact conv copies. Once
    /// returned, the engine must asyncEval these roots before drop or publish.
    func capture(
        requestID: CBv2RequestID, position: Int, chunkSize: Int,
        spec: CBv2RecurrentStateSpec, layers: [Int: CBv2RecurrentLayerState],
        assistant: (any CBv2MTPPrefixCheckpoint)? = nil,
        qwen4: [Int: CBv2Qwen4IndexerSnapshot] = [:],
        mediaIdentity: CBv2HybridPrefixIdentity? = nil, mediaTargetOnly: Bool = false,
        mediaSideStateRequired: Bool = true, mediaFirstTokenOffset: Int? = nil,
        allowsSubBlockBoundary: Bool = false
    ) -> [MLXArray] {
        // `canonical`: the engine's canonical partition already proved this
        // position a cold-run chunk end (a grid multiple or a message boundary).
        guard position > 0, chunkSize > 1,
            allowsSubBlockBoundary
                || CBv2RecurrentCheckpointGeometry.isRecurrentBoundary(
                    position, chunkSize: chunkSize)
        else { return [] }
        guard assistant == nil || assistant?.targetInputCount == position else { return [] }
        // Bound, target-only media; QSA side state unless the model's only
        // out-of-band input is causal media (`supportsCausalMediaCheckpointReuse`).
        guard
            !mediaTargetOnly
                || (mediaIdentity != nil && assistant == nil
                    && (!qwen4.isEmpty || !mediaSideStateRequired))
        else { return [] }
        var bytes = assistant?.materializedBytes ?? 0
        for snapshot in qwen4.values {
            guard snapshot.tokenCount == position else { return [] }
            for array in snapshot.arrays {
                let (next, overflow) = bytes.addingReportingOverflow(array.nbytes)
                guard !overflow else { return [] }
                bytes = next
            }
        }
        for layer in spec.layers {
            // Convolution-only layers carry no SSM tensor (`admitsSSM`).
            guard let state = layers[layer.modelLayerIndex],
                let conv = state.conv, conv.shape == layer.convShape,
                layer.admitsSSM(state.ssm)
            else { return [] }
            let (pair, pairOverflow) = conv.nbytes.addingReportingOverflow(
                state.ssm?.nbytes ?? 0)
            let (sum, sumOverflow) = bytes.addingReportingOverflow(pair)
            guard !pairOverflow, !sumOverflow else { return [] }
            bytes = sum
        }
        guard bytes > 0 else { return [] }
        lock.lock()
        defer { lock.unlock() }
        guard !closed,
            !(staged[requestID]?.contains { $0.position == position } ?? false)
        else { return [] }
        // Refusal must leave the previously useful endpoints intact. A new
        // copy and any retiring GPU copy must fit together before rolling.
        guard reserveLocked(bytes) else { return [] }
        if var checkpoints = staged[requestID],
            checkpoints.count >= config.maximumCheckpointsPerRequest
        {
            // Keep the first useful branch point and roll the newest endpoint
            // forward. The replaced copy stays charged until its GPU work ends.
            let replaced = checkpoints.removeLast()
            staged[requestID] = checkpoints
            checkpointOwnership.transfer(replaced, from: .staged, to: .publishing)
            let handoff = CBv2HybridHandoff(value: replaced)
            publicationQueue.async { [self] in
                handoff.consume { checkpoint in
                    eval(checkpoint.evaluationRoots)
                    lock.lock()
                    checkpointOwnership.release(checkpoint, from: .publishing)
                    lock.unlock()
                }
            }
        }
        var captured: [Int: CBv2RecurrentLayerState] = [:]
        for layer in spec.layers {
            let state = layers[layer.modelLayerIndex]!
            // Select copies bytes without arithmetic: preserve signed zeros
            // and denormals, while dropping the full convolution input view.
            let conv = MLX.where(MLXArray(true), state.conv!, state.conv!)
            captured[layer.modelLayerIndex] = .init(conv: conv, ssm: state.ssm)
        }
        let checkpoint = CBv2RecurrentCheckpoint(
            position: position, chunkSize: chunkSize, layers: captured, byteCount: bytes,
            assistant: assistant, qwen4: CBv2HybridQwen4State.compact(qwen4),
            mediaIdentity: mediaIdentity, mediaTargetOnly: mediaTargetOnly,
            mediaFirstTokenOffset: mediaFirstTokenOffset)
        staged[requestID, default: []].append(checkpoint)
        checkpointOwnership.retain(checkpoint, as: .staged)
        return checkpoint.evaluationRoots
    }

    /// Pins only a fully published endpoint. The radix path is exact tokens;
    /// a branch split without a checkpoint supplies no state. Always leaves a
    /// live prompt token for logits and preserves the donor's chunk geometry.
    func lookup(
        tokens: [Int], cacheSalt: String?, maximumChunkSize: Int,
        mediaIdentity: CBv2HybridPrefixIdentity? = nil, mediaTargetOnly: Bool = false,
        matchMedia: Bool = false, sharedMediaPrefix: CBv2HybridSharedMediaPrefix? = nil,
        mediaFirstTokenOffset: Int? = nil
    ) -> CBv2HybridPrefixHit? {
        guard tokens.count > 1 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return nil }
        let scope = Scope(salt: cacheSalt)
        // Shared lookup is only valid through a tenant-scoped shared prefix;
        // the flag-off legacy nil/empty scope remains allowed.
        let sharedMedia: CBv2HybridSharedMediaPrefix? =
            if let sharedMediaPrefix, sharedMediaPrefix.through > 0,
                sharedMediaPrefix.hasTenantScope,
                sharedMediaPrefix.mediaIdentity == nil
                    || sharedMediaPrefix.mediaIdentity == mediaIdentity
            {
                sharedMediaPrefix
            } else {
                nil
            }
        let query = tokens.dropLast()
        var candidates: [(position: Int, endpoint: Endpoint, shared: Bool)] = []
        for match in indexes[scope]?.matches(tokens: query) ?? [] {
            for endpoint in match.values {
                candidates.append((match.position, endpoint, false))
            }
        }
        if let shared = sharedMedia {
            let sharedScope = Scope(salt: shared.cacheSalt)
            if sharedScope != scope, let matches = indexes[sharedScope]?.matches(tokens: query) {
                for match in matches {
                    guard match.position <= shared.through else { continue }
                    for endpoint in match.values {
                        candidates.append((match.position, endpoint, true))
                    }
                }
            }
        }
        candidates.sort { $0.position > $1.position }
        for candidate in candidates {
            let endpoint = candidate.endpoint
            guard let entry = entries[endpoint.entry],
                endpoint.checkpoint < entry.checkpoints.count
            else { continue }
            // Media endpoints are opt-in: without the media-matching branch an
            // entry reachable through another scope's shared index (or a
            // mismatched media identity) must never match by token prefix alone.
            if !matchMedia, entry.scope != scope { continue }
            let checkpoint = entry.checkpoints[endpoint.checkpoint]
            guard checkpoint.chunkSize <= maximumChunkSize else { continue }
            if matchMedia {
                if candidate.shared {
                    guard let shared = sharedMedia,
                        checkpoint.mediaIdentity != nil, checkpoint.mediaTargetOnly,
                        checkpoint.mediaTargetOnly == mediaTargetOnly,
                        let first = checkpoint.mediaFirstTokenOffset,
                        checkpoint.position <= first,
                        checkpoint.position <= shared.through,
                        let requestFirst = mediaFirstTokenOffset,
                        checkpoint.position <= requestFirst
                    else { continue }
                    guard let media = checkpoint.mediaIdentity,
                        entry.scope
                            == Scope(salt: media.binding(cacheSalt: shared.cacheSalt)),
                        let requester = mediaIdentity,
                        scope
                            == Scope(salt: requester.binding(cacheSalt: shared.cacheSalt))
                    else { continue }
                } else if checkpoint.mediaIdentity != mediaIdentity
                    || checkpoint.mediaTargetOnly != mediaTargetOnly
                {
                    guard let shared = sharedMedia,
                        mediaTargetOnly, checkpoint.mediaTargetOnly,
                        checkpoint.mediaIdentity != nil,
                        let first = checkpoint.mediaFirstTokenOffset,
                        checkpoint.position <= first,
                        checkpoint.position <= shared.through,
                        let requestFirst = mediaFirstTokenOffset,
                        checkpoint.position <= requestFirst
                    else { continue }
                    guard let media = checkpoint.mediaIdentity,
                        entry.scope
                            == Scope(salt: media.binding(cacheSalt: shared.cacheSalt)),
                        let requester = mediaIdentity,
                        scope
                            == Scope(salt: requester.binding(cacheSalt: shared.cacheSalt))
                    else { continue }
                }
            }
            let prefix = entry.kv.map {
                row -> (keys: MLXArray, values: MLXArray, offset: Int)? in
                guard let row else { return nil }
                return (
                    row.keys[.ellipsis, 0 ..< checkpoint.position, 0...],
                    row.values[.ellipsis, 0 ..< checkpoint.position, 0...],
                    checkpoint.position
                )
            }
            nextID += 1
            clock += 1
            entry.lastUse = clock
            entry.pins += 1
            pins[nextID] = entry.id
            counters.lookupMatches += 1
            return CBv2HybridPrefixHit(
                pin: nextID, checkpoint: checkpoint,
                kvPrefix: prefix, kvBackingBytes: entry.kvBytes)
        }
        counters.misses += 1
        return nil
    }

    func candidate(
        for request: CBv2Request, maximumChunkSize: Int, dualTier: Bool
    ) -> CBv2ResidentPrefixCandidate? {
        candidate(
            tokens: request.promptTokens, cacheSalt: request.checkpointCacheSalt,
            maximumChunkSize: maximumChunkSize,
            expectedMedia: dualTier
                ? (request.hybridPrefixIdentity, request.usesTargetOnlyMediaCheckpoint) : nil)
    }

    func candidate(
        tokens: [Int], cacheSalt: String?, maximumChunkSize: Int,
        expectedMedia: (identity: CBv2HybridPrefixIdentity?, targetOnly: Bool)? = nil
    )
        -> CBv2ResidentPrefixCandidate?
    {
        guard tokens.count > 1 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return nil }
        for match in (indexes[Scope(salt: cacheSalt)]?.matches(tokens: tokens.dropLast()) ?? [])
            .reversed()
        {
            if match.values.contains(where: { endpoint in
                guard let entry = entries[endpoint.entry] else { return false }
                let checkpoint = entry.checkpoints[endpoint.checkpoint]
                guard checkpoint.chunkSize <= maximumChunkSize else { return false }
                // The legacy probe already scopes media by the identity-bound salt.
                guard let expectedMedia else { return true }
                return checkpoint.mediaIdentity == expectedMedia.identity
                    && checkpoint.mediaTargetOnly == expectedMedia.targetOnly
            }) {
                return .init(matchedTokens: match.position, prefillTokensSaved: match.position)
            }
        }
        return nil
    }

    /// Retain the first branch point and the actual adopted endpoint. A short
    /// repeat must not replace its newest reusable boundary with an older one.
    func inheritCheckpoint(
        pin: UInt64, checkpoint adopted: CBv2RecurrentCheckpoint, requestID: CBv2RequestID
    ) {
        lock.lock()
        defer { lock.unlock() }
        guard !closed, staged[requestID] == nil,
            let entryID = pins[pin], let entry = entries[entryID],
            entry.checkpoints.contains(where: { $0.storageID == adopted.storageID }),
            let first = entry.checkpoints.first
        else { return }
        let checkpoints =
            config.maximumCheckpointsPerRequest > 1 && first.position < adopted.position
            ? [first, adopted] : [adopted]
        staged[requestID] = checkpoints
        inheritedFrom[requestID] = entryID
        for checkpoint in checkpoints { checkpointOwnership.retain(checkpoint, as: .staged) }
    }

    func endAdoption(pin: UInt64, tokensSaved: Int = 0) {
        lock.lock()
        defer { lock.unlock() }
        guard let entryID = pins.removeValue(forKey: pin), let entry = entries[entryID] else {
            return
        }
        entry.pins -= 1
        if tokensSaved > 0 {
            counters.adoptions += 1
            counters.tokensSaved += tokensSaved
        }
        if closed && entry.pins == 0 { removeLocked(entry) }
        while retainedBytesLocked > byteLimit, let victim = evictionCandidateLocked() {
            removeLocked(victim)
        }
    }

    func hasStagedCheckpoints(requestID: CBv2RequestID) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return staged[requestID]?.isEmpty == false
    }

    /// The deepest boundary a live request has staged, if any.
    func highestStagedPosition(requestID: CBv2RequestID) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        return staged[requestID]?.map(\.position).max()
    }

    /// Benchmark seam: the arrays of the published checkpoint at exactly
    /// `tokens.count` whose entry starts with `tokens`, named per tensor:
    /// full-attention rows `[0, p)` and recurrent conv/SSM state. Slices are
    /// lazy; the engine evaluates them on its queue.
    func checkpointArrays(cacheSalt: String?, tokens: [Int]) -> [(String, MLXArray)]? {
        lock.lock()
        defer { lock.unlock() }
        let position = tokens.count
        let scope = Scope(salt: cacheSalt)
        let candidates = entries.values
            .filter { $0.scope == scope && $0.tokens.count >= position }
            .sorted { $0.lastUse > $1.lastUse }
        for entry in candidates {
            guard let checkpoint = entry.checkpoints.first(where: { $0.position == position }),
                entry.tokens.prefix(position).elementsEqual(tokens)
            else { continue }
            var arrays: [(String, MLXArray)] = []
            for (layer, row) in entry.kv.enumerated() {
                guard let row else { continue }
                arrays.append(("kv.\(layer).keys", row.keys[.ellipsis, 0 ..< position, 0...]))
                arrays.append(("kv.\(layer).values", row.values[.ellipsis, 0 ..< position, 0...]))
            }
            for layer in checkpoint.layers.keys.sorted() {
                let state = checkpoint.layers[layer]!
                if let conv = state.conv { arrays.append(("rec.\(layer).conv", conv)) }
                if let ssm = state.ssm { arrays.append(("rec.\(layer).ssm", ssm)) }
            }
            return arrays
        }
        return nil
    }

    /// `publish` with rows that already exist, such as views of contiguous
    /// storage.
    func publish(
        requestID: CBv2RequestID, tokens: [Int], cacheSalt: String?,
        receiptID: CBv2RequestID? = nil,
        kv: [(keys: MLXArray, values: MLXArray, offset: Int)?],
        backingBytes: Int,
        sharedMediaPrefix: CBv2HybridSharedMediaPrefix? = nil,
        completion: @escaping @Sendable () -> Void
    ) {
        publish(
            requestID: requestID, tokens: tokens, cacheSalt: cacheSalt, receiptID: receiptID,
            backingBytes: backingBytes, kv: { kv },
            sharedMediaPrefix: sharedMediaPrefix, completion: completion)
    }

    /// Called after engine asyncEval detached every captured root. KV belongs
    /// to a retired request, so the publication queue is its sole evaluator.
    /// Completion runs after insertion or refusal; the engine must keep source
    /// KV reserved until then, including while an oversized donor is compacted.
    ///
    /// The bank decides before any KV copy exists: a refreshed or ineligible
    /// donor never calls `kv`. Otherwise `kv` runs once, on the caller's
    /// thread outside the lock, after `backingBytes` is reserved or left to
    /// compaction; nil refuses the publication and returns its reservation.
    func publish(
        requestID: CBv2RequestID, tokens: [Int], cacheSalt: String?,
        receiptID: CBv2RequestID? = nil, backingBytes: Int,
        requiresGather: Bool = false,
        kv: () -> [(keys: MLXArray, values: MLXArray, offset: Int)?]?,
        sharedMediaPrefix: CBv2HybridSharedMediaPrefix? = nil,
        completion: @escaping @Sendable () -> Void
    ) {
        lock.lock()
        var checkpoints = staged.removeValue(forKey: requestID) ?? []
        let highest = checkpoints.last?.position ?? 0
        if let positions = refreshInheritedLocked(
            requestID: requestID, tokens: tokens, cacheSalt: cacheSalt, checkpoints: checkpoints)
        {
            // Drop local aliases before external callbacks can evict the entry.
            checkpoints.removeAll(keepingCapacity: false)
            let handler = publicationHandler
            lock.unlock()
            if let receiptID { handler?(receiptID, positions) }
            completion()
            return
        }
        let sharedMedia = Self.validatedSharedMediaPrefix(
            sharedMediaPrefix, cacheSalt: cacheSalt)
        if let shared = sharedMedia, let adopter = shared.mediaIdentity {
            for index in checkpoints.indices {
                let checkpoint = checkpoints[index]
                guard let donor = checkpoint.mediaIdentity, donor != adopter,
                    checkpoint.mediaTargetOnly, checkpoint.assistant == nil,
                    let donorFirst = checkpoint.mediaFirstTokenOffset,
                    checkpoint.position <= donorFirst,
                    checkpoint.position <= shared.through
                else { continue }
                var restamped = checkpoint
                restamped.mediaIdentity = adopter
                restamped.mediaFirstTokenOffset = min(donorFirst, shared.through)
                checkpoints[index] = restamped
            }
        }
        if config.deduplicateCoveredPublications, !closed, highest > 0,
            highest <= tokens.count, backingBytes > 0,
            let existing = coveredEntryLocked(
                tokens: tokens, cacheSalt: cacheSalt, checkpoints: checkpoints, highest: highest,
                sharedMedia: sharedMedia)
        {
            let positions = checkpoints.map(\.position)
            clock += 1
            existing.lastUse = clock
            for checkpoint in checkpoints {
                checkpointOwnership.transfer(checkpoint, from: .staged, to: .publishing)
            }
            counters.deduplicatedPublications += 1
            counters.deduplicatedBackingBytes += backingBytes
            let handler = publicationHandler
            let dropped = checkpoints
            checkpoints.removeAll(keepingCapacity: false)
            lock.unlock()
            let handoff = CBv2HybridHandoff(value: dropped)
            publicationQueue.async { [self] in
                handoff.consume { dropped in
                    eval(dropped.flatMap(\.evaluationRoots))
                    lock.lock()
                    for checkpoint in dropped {
                        checkpointOwnership.release(checkpoint, from: .publishing)
                    }
                    lock.unlock()
                }
                if let receiptID { handler?(receiptID, positions) }
                completion()
            }
            return
        }
        for checkpoint in checkpoints {
            checkpointOwnership.transfer(checkpoint, from: .staged, to: .publishing)
        }
        let eligible = !closed && highest > 0 && highest <= tokens.count && backingBytes > 0
        let accepted = eligible && reserveLocked(backingBytes, recordRefusal: requiresGather)
        // Only already-owned snapshots can be compacted without a full KV reservation.
        let mayCompact = eligible && !accepted && !requiresGather
        if accepted { counters.publishingBytes += backingBytes }
        let publication = CBv2HybridPrefixPublication(
            checkpoints: checkpoints, kv: [],
            kvBytes: accepted ? backingBytes : 0, mayCompact: mayCompact)
        checkpoints.removeAll(keepingCapacity: false)
        lock.unlock()

        if accepted || mayCompact {
            if let rows = kv() {
                publication.kv = rows
            } else {
                lock.lock()
                counters.publishingBytes -= publication.kvBytes
                counters.capacityRefusals += 1
                publication.kvBytes = 0
                publication.mayCompact = false
                lock.unlock()
            }
        }
        let handoff = CBv2HybridHandoff(value: publication)
        publicationQueue.async { [self] in
            let (publishedPositions, handler) = handoff.consume { publication in
                // Captured roots were already detached on the engine thread;
                // this waits for their events without racing a live forward graph.
                eval(publication.checkpoints.flatMap(\.evaluationRoots))
                if publication.mayCompact {
                    lock.lock()
                    prepareCompactionLocked(publication)
                    lock.unlock()
                }
                if publication.kvBytes > 0 {
                    eval(publication.kv.flatMap { $0.map { [$0.keys, $0.values] } ?? [] })
                }
                lock.lock()
                var publishedPositions: [Int] = []
                let fitsCurrentBudget = retainedBytesLocked <= byteLimit
                counters.publishingBytes -= publication.kvBytes
                for checkpoint in publication.checkpoints {
                    checkpointOwnership.release(checkpoint, from: .publishing)
                }
                if publication.kvBytes > 0 && !closed && fitsCurrentBudget {
                    while entries.count >= config.maximumEntries,
                        let victim = evictionCandidateLocked()
                    {
                        removeLocked(victim)
                    }
                    if entries.count < config.maximumEntries {
                        nextID += 1
                        clock += 1
                        let entry = Entry(
                            id: nextID, scope: Scope(salt: cacheSalt),
                            tokens: Array(tokens.prefix(publication.checkpoints.last!.position)),
                            checkpoints: publication.checkpoints,
                            kv: publication.kv, kvBytes: publication.kvBytes, lastUse: clock)
                        if leafFirst { recordDescendantsLocked(entry) }
                        entries[entry.id] = entry
                        counters.residentBytes += entry.kvBytes
                        for checkpoint in entry.checkpoints {
                            checkpointOwnership.retain(checkpoint, as: .resident)
                        }
                        counters.entries += 1
                        counters.checkpoints += entry.checkpoints.count
                        var index = indexes[entry.scope] ?? CBv2TokenRadixIndex<Endpoint>()
                        for (offset, checkpoint) in entry.checkpoints.enumerated() {
                            index.insert(
                                tokens: entry.tokens.prefix(checkpoint.position),
                                value: Endpoint(entry: entry.id, checkpoint: offset))
                        }
                        indexes[entry.scope] = index
                        if let shared = sharedMedia, shared.through > 0,
                            shared.hasTenantScope
                        {
                            let sharedScope = Scope(salt: shared.cacheSalt)
                            if sharedScope != entry.scope {
                                var sharedIndex =
                                    indexes[sharedScope] ?? CBv2TokenRadixIndex<Endpoint>()
                                var inserted = false
                                for (offset, checkpoint) in entry.checkpoints.enumerated() {
                                    guard let media = checkpoint.mediaIdentity else { continue }
                                    // The entry must belong to this media
                                    // identity's binding under the shared
                                    // original tenant scope; a mismatched
                                    // scope never enters the shared index.
                                    let boundScope = Scope(
                                        salt: media.binding(cacheSalt: shared.cacheSalt))
                                    guard checkpoint.mediaTargetOnly,
                                        entry.scope == boundScope,
                                        let first = checkpoint.mediaFirstTokenOffset,
                                        checkpoint.position <= first,
                                        checkpoint.position <= shared.through
                                    else { continue }
                                    sharedIndex.insert(
                                        tokens: entry.tokens.prefix(checkpoint.position),
                                        value: Endpoint(entry: entry.id, checkpoint: offset))
                                    inserted = true
                                }
                                if inserted {
                                    indexes[sharedScope] = sharedIndex
                                    entry.extraScopes.append(sharedScope)
                                }
                            }
                        }
                        publishedPositions = entry.checkpoints.map(\.position)
                    } else {
                        counters.capacityRefusals += 1
                    }
                }
                let handler = publicationHandler
                // Release uncharged aliases before another thread can reserve
                // their capacity. A successful entry owns its copies now.
                publication.checkpoints.removeAll(keepingCapacity: false)
                publication.kv.removeAll(keepingCapacity: false)
                lock.unlock()
                return (publishedPositions, handler)
            }
            // The queue handoff releases its roots before invoking external
            // callbacks; an eviction during a delayed callback cannot retain
            // uncharged checkpoint or KV arrays in this closure.
            if !publishedPositions.isEmpty, let receiptID {
                handler?(receiptID, publishedPositions)
            }
            completion()
        }
    }

    /// Roots have finished evaluating before this fallback runs. Retire only
    /// actual later checkpoints until a compact destination fits; never slice
    /// recurrent state or uncharge a pending GPU copy to make room.
    private func prepareCompactionLocked(_ publication: CBv2HybridPrefixPublication) {
        guard !closed else { return }
        while let position = publication.checkpoints.last?.position {
            if let bytes = publication.compactedBytes(through: position),
                reserveLocked(bytes, recordRefusal: false)
            {
                counters.publishingBytes += bytes
                publication.kvBytes = bytes
                publication.compactKV(through: position)
                counters.kvCompactions += 1
                counters.kvCompactionBytes += bytes
                return
            }
            releaseLastPublishingCheckpointLocked(publication)
        }
        counters.capacityRefusals += 1
    }

    private func releaseLastPublishingCheckpointLocked(_ publication: CBv2HybridPrefixPublication) {
        // The helper's local alias dies before another reservation can count
        // the removed checkpoint as available capacity.
        let checkpoint = publication.checkpoints.removeLast()
        checkpointOwnership.release(checkpoint, from: .publishing)
    }

    /// A resident entry in the same scope whose tokens and checkpoint geometry
    /// cover the donor's published prefix and every staged endpoint. Only
    /// called behind `deduplicateCoveredPublications`.
    private func coveredEntryLocked(
        tokens: [Int], cacheSalt: String?, checkpoints: [CBv2RecurrentCheckpoint], highest: Int,
        sharedMedia: CBv2HybridSharedMediaPrefix?
    ) -> Entry? {
        let scope = Scope(salt: cacheSalt)
        let requiredSharedScope: Scope?
        if let shared = sharedMedia, shared.through > 0, shared.hasTenantScope {
            let candidate = Scope(salt: shared.cacheSalt)
            requiredSharedScope = candidate == scope ? nil : candidate
        } else {
            requiredSharedScope = nil
        }
        var best: Entry?
        for entry in entries.values where entry.scope == scope {
            if let requiredSharedScope, !entry.extraScopes.contains(requiredSharedScope) {
                continue
            }
            guard entry.tokens.count >= highest,
                tokens.starts(with: entry.tokens.prefix(highest)),
                checkpoints.allSatisfy({ checkpoint in
                    entry.checkpoints.contains { resident in
                        resident.position == checkpoint.position
                            && resident.chunkSize == checkpoint.chunkSize
                            && resident.mediaIdentity == checkpoint.mediaIdentity
                            && resident.mediaTargetOnly == checkpoint.mediaTargetOnly
                    }
                })
            else { continue }
            if best == nil || entry.id < best!.id { best = entry }
        }
        return best
    }

    /// No new checkpoint: refresh an existing donor instead of duplicating its
    /// full KV on every repeat. Array aliases stay inside this locked helper.
    private func refreshInheritedLocked(
        requestID: CBv2RequestID, tokens: [Int], cacheSalt: String?,
        checkpoints: [CBv2RecurrentCheckpoint]
    ) -> [Int]? {
        let source = inheritedFrom.removeValue(forKey: requestID)
        guard !closed, let highest = checkpoints.last?.position,
            let source, let entry = entries[source],
            entry.scope == Scope(salt: cacheSalt),
            tokens.starts(with: entry.tokens.prefix(highest)),
            checkpoints.allSatisfy({ checkpoint in
                entry.checkpoints.contains { $0.storageID == checkpoint.storageID }
            })
        else { return nil }
        clock += 1
        entry.lastUse = clock
        for checkpoint in checkpoints { checkpointOwnership.release(checkpoint, from: .staged) }
        return checkpoints.map(\.position)
    }

    /// Cancellation/preemption never publishes. Keep the charge until already
    /// submitted copies finish; dropping host references alone does not retire
    /// their GPU buffers.
    @discardableResult
    func dropStaged(
        requestID: CBv2RequestID, completion: (@Sendable () -> Void)? = nil
    ) -> Bool {
        lock.lock()
        inheritedFrom.removeValue(forKey: requestID)
        let checkpoints = staged.removeValue(forKey: requestID) ?? []
        for checkpoint in checkpoints {
            checkpointOwnership.transfer(checkpoint, from: .staged, to: .publishing)
        }
        lock.unlock()
        guard !checkpoints.isEmpty else { return false }
        let handoff = CBv2HybridHandoff(value: checkpoints)
        publicationQueue.async { [self] in
            handoff.consume { checkpoints in
                eval(checkpoints.flatMap(\.evaluationRoots))
                lock.lock()
                for checkpoint in checkpoints {
                    checkpointOwnership.release(checkpoint, from: .publishing)
                }
                lock.unlock()
            }
            completion?()
        }
        return true
    }

    public func close() {
        lock.lock()
        closed = true
        let stagedIDs = Array(staged.keys)
        for entry in Array(entries.values) where entry.pins == 0 { removeLocked(entry) }
        lock.unlock()
        for id in stagedIDs { dropStaged(requestID: id) }
    }

    /// Shared publication requires a tenant-scoped prefix and, when the
    /// caller supplies the adopter's identity, that the publication scope is
    /// that identity's binding under the shared tenant salt.
    private static func validatedSharedMediaPrefix(
        _ shared: CBv2HybridSharedMediaPrefix?, cacheSalt: String?
    ) -> CBv2HybridSharedMediaPrefix? {
        guard let shared, shared.through > 0, shared.hasTenantScope else { return nil }
        if let adopter = shared.mediaIdentity,
            cacheSalt != adopter.binding(cacheSalt: shared.cacheSalt)
        {
            return nil
        }
        return shared
    }

    private func reserveLocked(_ bytes: Int, recordRefusal: Bool = true) -> Bool {
        guard bytes > 0, bytes <= byteLimit else {
            if recordRefusal { counters.capacityRefusals += 1 }
            return false
        }
        while retainedBytesLocked > byteLimit - bytes {
            guard let victim = evictionCandidateLocked() else {
                if recordRefusal { counters.capacityRefusals += 1 }
                return false
            }
            removeLocked(victim)
        }
        return true
    }

    /// Compare each pair once on insertion, including pinned descendants and
    /// ancestors published after their children. O(entries × prefix length).
    private func recordDescendantsLocked(_ entry: Entry) {
        for other in entries.values where other.scope == entry.scope {
            let a = entry.tokens.count
            let b = other.tokens.count
            guard a != b else { continue }
            let (short, long) = a < b ? (entry, other) : (other, entry)
            if long.tokens.starts(with: short.tokens) { short.descendants += 1 }
        }
    }

    /// One linear scan per victim, without token comparisons or scratch arrays.
    private func evictionCandidateLocked() -> Entry? {
        var best: Entry?
        var bestIsLeaf = false
        for entry in entries.values where entry.pins == 0 {
            let isLeaf = entry.descendants == 0
            if best == nil || (isLeaf != bestIsLeaf ? isLeaf : entry.lastUse < best!.lastUse) {
                best = entry
                bestIsLeaf = isLeaf
            }
        }
        return best
    }

    private func removeLocked(_ entry: Entry) {
        guard entries.removeValue(forKey: entry.id) != nil else { return }
        if var index = indexes[entry.scope] {
            if leafFirst {
                // Only an entry's final endpoint defines an ancestor, not its shorter checkpoints.
                for match in index.matches(tokens: entry.tokens[...])
                where match.position < entry.tokens.count {
                    for endpoint in match.values {
                        if let ancestor = entries[endpoint.entry],
                            ancestor.scope == entry.scope,
                            ancestor.tokens.count == match.position
                        {
                            ancestor.descendants -= 1
                        }
                    }
                }
            }
            for (offset, checkpoint) in entry.checkpoints.enumerated() {
                index.remove(
                    tokens: entry.tokens.prefix(checkpoint.position),
                    value: Endpoint(entry: entry.id, checkpoint: offset))
            }
            indexes[entry.scope] = index.isEmpty ? nil : index
        }
        for scope in entry.extraScopes {
            guard var index = indexes[scope] else { continue }
            for (offset, checkpoint) in entry.checkpoints.enumerated() {
                index.remove(
                    tokens: entry.tokens.prefix(checkpoint.position),
                    value: Endpoint(entry: entry.id, checkpoint: offset))
            }
            indexes[scope] = index.isEmpty ? nil : index
        }
        counters.residentBytes -= entry.kvBytes
        for checkpoint in entry.checkpoints {
            checkpointOwnership.release(checkpoint, from: .resident)
        }
        counters.entries -= 1
        counters.checkpoints -= entry.checkpoints.count
        counters.evictions += 1
    }
}

private final class CBv2HybridHandoff<Value>: @unchecked Sendable {
    private var value: Value?
    init(value: Value) { self.value = value }

    /// Single publication-queue consumer; discard references before returning
    /// to callbacks that may outlive the owning bank entry.
    func consume<Result>(_ body: (Value) -> Result) -> Result {
        defer { value = nil }
        return body(value!)
    }
}
