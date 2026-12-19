import Darwin
import Foundation

// Offline CPU harness for the hybrid prefix/radix synthesis core.
// It compiles the actual production sources (TokenRadixIndex,
// HybridRadixSynthesisContract, HybridRadixSynthesis) with swiftc and
// exercises deterministic correctness, a brute-force oracle, eviction and
// workload measurements. It is metadata-only: no model, Metal, GPU or M5
// evidence is produced here. Labeled UNRUN for hardware qualification.

struct SeededGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    mutating func int(_ upper: Int) -> Int {
        guard upper > 0 else { return 0 }
        return Int(next() % UInt64(upper))
    }
}

final class Checker {
    private(set) var checks = 0
    private(set) var failures: [String] = []

    func expect(_ condition: @autoclosure () -> Bool, _ message: String) {
        checks += 1
        if !condition() { failures.append(message) }
    }

    func equal<T: Equatable>(_ actual: T, _ expected: T, _ message: String) {
        expect(actual == expected, "\(message): got \(actual), expected \(expected)")
    }
}

func scope(_ salt: String = "tenant-a") -> CBv2HybridRadixScope {
    .init(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: salt)
}

func enabledConfig(
    hybrid: Int = 1 << 20, paged: Int = 1 << 20, durable: Int = 1 << 20, alternatives: Int = 3
) -> CBv2HybridRadixSynthesisConfig {
    .init(
        isEnabled: true, residentHybridByteBudget: hybrid, residentPagedByteBudget: paged,
        durableCheckpointByteBudget: durable, maximumAlternatives: alternatives)
}

func publication(
    scope: CBv2HybridRadixScope, tier: CBv2HybridRadixTier, tokens: [Int], positions: [Int],
    bytes: Int, maxChunk: Int? = nil, media: String? = nil, targetOnly: Bool = false,
    blockSize: Int? = nil, storage: String? = nil
) -> CBv2HybridRadixPublication {
    .init(
        scope: scope, tier: tier, tokens: tokens, positions: positions, byteCount: bytes,
        maximumChunkSize: maxChunk, mediaIdentity: media, mediaTargetOnly: targetOnly,
        blockSize: blockSize, storageIdentity: storage)
}

struct InsertionRecord {
    let id: UInt64
    let scope: CBv2HybridRadixScope
    let tier: CBv2HybridRadixTier
    let tokens: [Int]
    let indexedPositions: [Int]
    let maxChunk: Int?
    let media: String?
    let targetOnly: Bool
    let blockSize: Int?
    let bytes: Int
}

/// Independent brute-force reference for plan selection and accepted-backing
/// accounting. It scans all backings; the implementation uses a compressed
/// radix index.
final class MirrorOracle {
    var entries: [UInt64: InsertionRecord] = [:]

    func apply(
        _ result: CBv2HybridRadixPublicationResult, publication: CBv2HybridRadixPublication
    ) {
        switch result {
        case .inserted(let insertion):
            for id in insertion.evictedBackingIDs {
                entries.removeValue(forKey: id)
            }
            let deepest = publication.positions.last ?? 0
            entries[insertion.backingID] = InsertionRecord(
                id: insertion.backingID, scope: publication.scope, tier: publication.tier,
                tokens: Array(publication.tokens.prefix(deepest)),
                indexedPositions: insertion.endpointPositions,
                maxChunk: publication.maximumChunkSize, media: publication.mediaIdentity,
                targetOnly: publication.mediaTargetOnly, blockSize: publication.blockSize,
                bytes: publication.byteCount)
        case .duplicate, .refused:
            break
        }
    }

    func expected(
        tokens: [Int], scope: CBv2HybridRadixScope, query: CBv2HybridRadixQuery,
        alternatives maximumAlternatives: Int
    ) -> CBv2HybridRadixMatch? {
        guard tokens.count > 1, scope.isValid, query.isValid else { return nil }
        struct Candidate {
            let entry: InsertionRecord
            let position: Int
        }
        var candidates: [Candidate] = []
        let ceiling = tokens.count - 1
        for entry in entries.values where entry.scope == scope {
            guard query.allowedTiers.contains(entry.tier) else { continue }
            guard entry.tier != .residentPaged || (entry.blockSize ?? 0) > 0 else { continue }
            for position in entry.indexedPositions where position <= ceiling {
                guard position > 0, position <= entry.tokens.count else { continue }
                guard tokens[0 ..< position].elementsEqual(entry.tokens[0 ..< position]) else {
                    continue
                }
                if let maxChunk = entry.maxChunk, maxChunk > query.maximumChunkSize { continue }
                guard entry.media == query.mediaIdentity,
                    entry.targetOnly == query.mediaTargetOnly
                else { continue }
                if entry.tier == .residentPaged {
                    guard let blockSize = entry.blockSize, blockSize > 0,
                        query.blockSize == blockSize, position % blockSize == 0
                    else { continue }
                }
                candidates.append(Candidate(entry: entry, position: position))
            }
        }
        guard !candidates.isEmpty else { return nil }
        candidates.sort { lhs, rhs in
            if lhs.position != rhs.position { return lhs.position > rhs.position }
            if lhs.entry.tier != rhs.entry.tier {
                return lhs.entry.tier.priority < rhs.entry.tier.priority
            }
            if lhs.entry.bytes != rhs.entry.bytes { return lhs.entry.bytes < rhs.entry.bytes }
            return lhs.entry.id < rhs.entry.id
        }
        var seen: Set<UInt64> = []
        var unique: [Candidate] = []
        for candidate in candidates where seen.insert(candidate.entry.id).inserted {
            unique.append(candidate)
        }
        let primary = unique[0]
        let refs = unique.dropFirst().prefix(maximumAlternatives).map {
            CBv2HybridRadixEndpointRef(
                backingID: $0.entry.id, tier: $0.entry.tier, position: $0.position,
                byteCount: $0.entry.bytes)
        }
        return CBv2HybridRadixMatch(
            scope: scope, matchedTokens: primary.position,
            primary: CBv2HybridRadixEndpointRef(
                backingID: primary.entry.id, tier: primary.entry.tier,
                position: primary.position, byteCount: primary.entry.bytes),
            alternatives: Array(refs))
    }

    func bytes(for tier: CBv2HybridRadixTier) -> Int {
        entries.values.filter { $0.tier == tier }.reduce(0) { $0 + $1.bytes }
    }

    func backingCount(for tier: CBv2HybridRadixTier) -> Int {
        entries.values.filter { $0.tier == tier }.count
    }

    func endpointCount(for tier: CBv2HybridRadixTier) -> Int {
        entries.values.filter { $0.tier == tier }.reduce(0) { $0 + $1.indexedPositions.count }
    }
}

func checkAccounting(
    _ checker: Checker, _ synthesis: CBv2HybridRadixSynthesis, _ oracle: MirrorOracle,
    _ label: String, budgets: (Int, Int, Int)
) {
    let stats = synthesis.stats
    checker.expect(
        stats.residentHybridBytes <= budgets.0 && stats.residentPagedBytes <= budgets.1
            && stats.durableCheckpointBytes <= budgets.2,
        "\(label): tier bytes exceed budget: \(stats)")
    checker.expect(stats.retainedBytes >= 0, "\(label): negative retained bytes")
    for tier in CBv2HybridRadixTier.allCases {
        checker.equal(
            stats.byteCount(for: tier), oracle.bytes(for: tier), "\(label): \(tier) bytes")
        checker.equal(
            stats.backingCount(for: tier), oracle.backingCount(for: tier),
            "\(label): \(tier) backing count")
        checker.equal(
            stats.endpointCount(for: tier), oracle.endpointCount(for: tier),
            "\(label): \(tier) endpoint count")
    }
    checker.equal(stats.backings, oracle.entries.count, "\(label): total backing count")
    checker.equal(
        stats.endpoints, oracle.entries.values.reduce(0) { $0 + $1.indexedPositions.count },
        "\(label): total endpoint count")
}

func exerciseDeterministicContracts(_ checker: Checker) {
    let s = scope()
    guard let synthesis = CBv2HybridRadixSynthesis(config: enabledConfig()) else {
        checker.expect(false, "enabled config must construct synthesis")
        return
    }
    let tokens = Array(0 ..< 64)
    let first = synthesis.publish(
        publication(
            scope: s, tier: .residentHybrid, tokens: tokens, positions: [16, 32, 48],
            bytes: 1000, maxChunk: 16, storage: "storage-1"))
    guard case .inserted(let inserted) = first else {
        checker.expect(false, "first publish should insert")
        return
    }
    checker.equal(inserted.backingID, 1, "first backing id")
    checker.equal(inserted.endpointPositions, [16, 32, 48], "first endpoint positions")
    let duplicate = synthesis.publish(
        publication(
            scope: s, tier: .residentHybrid, tokens: tokens + [999], positions: [16, 32, 48],
            bytes: 1000, maxChunk: 16, storage: "storage-1"))
    guard case .duplicate(let dup) = duplicate else {
        checker.expect(false, "identical storage replay should deduplicate")
        return
    }
    checker.equal(dup.existingBackingID, 1, "duplicate backing id")
    checker.equal(dup.coveredPositions, [16, 32, 48], "duplicate covered positions")
    let conflict = synthesis.publish(
        publication(
            scope: s, tier: .residentHybrid, tokens: [7] + tokens.dropFirst(), positions: [16, 32],
            bytes: 1000, maxChunk: 16, storage: "storage-1"))
    checker.expect(
        conflict == .refused(.conflictingStorageIdentity),
        "conflicting live storage identity must refuse")

    let partial = synthesis.publish(
        publication(
            scope: s, tier: .residentHybrid, tokens: tokens, positions: [16, 32, 48, 64],
            bytes: 1200, maxChunk: 16))
    guard case .inserted(let partialInsertion) = partial else {
        checker.expect(false, "extension should partially publish")
        return
    }
    checker.equal(partialInsertion.endpointPositions, [64], "partial new endpoints")
    checker.equal(partialInsertion.coveredPositions, [16, 32, 48], "partial covered endpoints")

    let durable = synthesis.publish(
        publication(
            scope: s, tier: .durableCheckpoint, tokens: tokens, positions: [16, 32, 48],
            bytes: 500, maxChunk: 16, storage: "durable-1"))
    checker.expect(
        { if case .inserted = durable { return true } else { return false } }(),
        "durable publish inserts separate tier")

    guard let plan = synthesis.lookup(tokens: tokens + [999], scope: s, query: .init()) else {
        checker.expect(false, "lookup should hit deep endpoint")
        return
    }
    checker.equal(plan.matchedTokens, 64, "deepest endpoint matched")
    checker.equal(plan.primary.backingID, 2, "deeper backing 2 at position 64")
    checker.equal(plan.primary.position, 64, "position 64")
    checker.equal(plan.primary.tier, .residentHybrid, "primary tier")
    checker.equal(plan.alternatives.first?.backingID, 1, "hybrid preferred at equal depth")
    checker.equal(
        plan.alternatives.dropFirst().first?.backingID, 3, "durable follows at equal depth")
    checker.equal(
        plan.alternatives.dropFirst().first?.tier, .durableCheckpoint, "durable tier label")
    let peek = synthesis.peek(tokens: tokens + [999], scope: s, query: .init())
    checker.equal(peek, plan.match, "peek matches lookup without pinning")
    let statsBeforeRelease = synthesis.stats
    checker.equal(statsBeforeRelease.hits, 1, "one lookup hit")
    checker.equal(statsBeforeRelease.misses, 0, "no misses")
    synthesis.endAdoption(pin: plan.pin, tokensSaved: 64)
    let statsAfterRelease = synthesis.stats
    checker.equal(statsAfterRelease.adoptions, 1, "adoption counted")
    checker.equal(statsAfterRelease.tokensSaved, 64, "matched tokens adopted")
    let lookupExact = synthesis.lookup(tokens: tokens, scope: s, query: .init())
    checker.equal(lookupExact?.matchedTokens, 48, "same prompt reuses 48 and leaves one token")
    checker.equal(lookupExact?.primary.backingID, 1, "shallower backing at leave-one-token")
    if let lookupExact { synthesis.endAdoption(pin: lookupExact.pin, tokensSaved: 48) }

    // Scope and constraint isolation.
    checker.expect(
        synthesis.lookup(tokens: tokens + [999], scope: scope("tenant-b"), query: .init()) == nil,
        "scope salt isolates")
    checker.expect(
        synthesis.lookup(tokens: Array(0 ..< 16).map { $0 + 5000 }, scope: s, query: .init())
            == nil,
        "token prefix mismatch misses")
    checker.expect(
        synthesis.lookup(
            tokens: tokens + [999], scope: s, query: .init(maximumChunkSize: 8)) == nil,
        "chunk cap excludes checkpoint")
    checker.expect(
        synthesis.lookup(
            tokens: tokens + [999], scope: s, query: .init(mediaIdentity: "image-0")) == nil,
        "media identity isolates")
    synthesis.close()
    let closedStats = synthesis.stats
    checker.equal(closedStats.retainedBytes, 0, "close releases unpinned bytes")
    checker.equal(closedStats.backings, 0, "close releases unpinned backings")
    checker.expect(closedStats.evictions == 0, "close removals are not capacity evictions")

    // Exact UTF-8 scope identity and fail-closed owner salt.
    let emptySalt = CBv2HybridRadixScope(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: "")
    checker.expect(!emptySalt.isValid, "empty cache salt must be invalid")
    let composed = CBv2HybridRadixScope(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: "\u{00E9}")
    let decomposed = CBv2HybridRadixScope(
        modelID: "qwen4", promptContractID: "template-v1", buildID: "build-1",
        layoutDigest: "layout-fp16", cacheSalt: "e\u{0301}")
    checker.expect(composed != decomposed, "canonically equivalent salts must differ")
    guard let exactScope = CBv2HybridRadixSynthesis(config: enabledConfig()) else {
        checker.expect(false, "exact scope synthesis")
        return
    }
    checker.expect(
        exactScope.publish(
            publication(
                scope: emptySalt, tier: .residentHybrid, tokens: [1, 2], positions: [1], bytes: 1))
            == .refused(.invalidScope),
        "publication with empty salt refused")
    let exactTokens = Array(0 ..< 16)
    let exactInserted = exactScope.publish(
        publication(
            scope: composed, tier: .residentHybrid, tokens: exactTokens, positions: [16],
            bytes: 10, storage: "\u{00E9}"))
    checker.expect(
        { if case .inserted = exactInserted { return true } else { return false } }(),
        "composed scope insert")
    checker.expect(
        exactScope.lookup(tokens: exactTokens + [9], scope: decomposed, query: .init()) == nil,
        "decomposed scope cannot read composed entry")
    if let exactHit = exactScope.lookup(tokens: exactTokens + [9], scope: composed, query: .init())
    {
        exactScope.endAdoption(pin: exactHit.pin, tokensSaved: exactHit.matchedTokens)
    } else {
        checker.expect(false, "composed scope hit")
    }
    let exactSecond = exactScope.publish(
        publication(
            scope: decomposed, tier: .residentHybrid, tokens: [50] + Array(0 ..< 15),
            positions: [16], bytes: 10, storage: "e\u{0301}"))
    checker.expect(
        { if case .inserted = exactSecond { return true } else { return false } }(),
        "byte-exact storage identity stays distinct")
    checker.equal(exactScope.stats.conflicts, 0, "no conflict for distinct storage bytes")
    exactScope.close()

    // Gate and scope isolation.
    checker.expect(
        CBv2HybridRadixSynthesisGate.parse(" 1 ") && CBv2HybridRadixSynthesisGate.parse("TRUE")
            && CBv2HybridRadixSynthesisGate.parse("yes")
            && CBv2HybridRadixSynthesisGate.parse("on"),
        "truthy gate values")
    for falseValue in ["", "0", "false", "off", "no", "2", "enabled", "  "] {
        checker.expect(
            !CBv2HybridRadixSynthesisGate.parse(falseValue), "falsy gate value \(falseValue)")
    }
    checker.expect(
        CBv2HybridRadixSynthesis.make(
            config: enabledConfig(), environment: [:]) == nil,
        "environment gate off returns nil even with enabled config")
    checker.expect(
        CBv2HybridRadixSynthesis.make(
            config: .init(), environment: [CBv2HybridRadixSynthesisGate.environmentKey: "1"])
            == nil,
        "config off returns nil even with environment gate on")
    checker.expect(
        CBv2HybridRadixSynthesis.make(
            config: enabledConfig(),
            environment: [CBv2HybridRadixSynthesisGate.environmentKey: "1"]) != nil,
        "both gates on construct synthesis")
}

func exerciseEvictionSemantics(_ checker: Checker) {
    let s = scope()
    guard
        let synthesis = CBv2HybridRadixSynthesis(
            config: enabledConfig(hybrid: 450, paged: 300, durable: 300, alternatives: 2))
    else {
        checker.expect(false, "eviction synthesis construction")
        return
    }
    let ancestorTokens = Array(0 ..< 32)
    let leafTokens = Array(0 ..< 48)
    let pubA = publication(
        scope: s, tier: .residentHybrid, tokens: ancestorTokens, positions: [32], bytes: 200)
    let pubB = publication(
        scope: s, tier: .residentHybrid, tokens: leafTokens, positions: [48], bytes: 200)
    let resA = synthesis.publish(pubA)
    let resB = synthesis.publish(pubB)
    guard case .inserted(let insA) = resA, case .inserted(let insB) = resB else {
        checker.expect(false, "eviction initial inserts")
        return
    }
    let hitA = synthesis.lookup(tokens: ancestorTokens + [99], scope: s, query: .init())
    checker.equal(hitA?.matchedTokens, 32, "ancestor hit")
    if let hitA { synthesis.endAdoption(pin: hitA.pin, tokensSaved: 32) }
    checker.expect(insA.backingID != insB.backingID, "distinct backing ids")
    let pubC = publication(
        scope: s, tier: .residentHybrid, tokens: [500] + Array(0 ..< 15), positions: [16],
        bytes: 250)
    let resC = synthesis.publish(pubC)
    guard case .inserted(let insC) = resC else {
        checker.expect(false, "eviction third insert")
        return
    }
    checker.equal(insC.evictedBackingIDs, [insB.backingID], "leaf B evicted first")
    checker.equal(synthesis.stats.evictions, 1, "one eviction counted")
    let ancestorHit = synthesis.lookup(tokens: ancestorTokens + [77], scope: s, query: .init())
    checker.expect(ancestorHit != nil, "ancestor survived leaf eviction")
    if let ancestorHit { synthesis.endAdoption(pin: ancestorHit.pin) }

    let pinned = synthesis.lookup(tokens: [500] + Array(0 ..< 15) + [99], scope: s, query: .init())
    let otherPinned = synthesis.lookup(tokens: ancestorTokens + [77], scope: s, query: .init())
    guard let pinned, let otherPinned else {
        checker.expect(false, "pin both backings")
        return
    }
    let beforeRefusal = synthesis.stats
    let refused = synthesis.publish(
        publication(
            scope: s, tier: .residentHybrid, tokens: [900] + Array(0 ..< 15), positions: [16],
            bytes: 250))
    checker.expect(refused == .refused(.capacityExhausted), "pinned capacity refusal")
    let afterRefusal = synthesis.stats
    checker.equal(
        afterRefusal.residentHybridBytes, beforeRefusal.residentHybridBytes,
        "refusal bytes unchanged")
    checker.equal(
        afterRefusal.residentHybridBackings, beforeRefusal.residentHybridBackings,
        "refusal backing count unchanged")
    checker.equal(afterRefusal.evictions, beforeRefusal.evictions, "refusal no evictions")
    checker.equal(
        afterRefusal.capacityRefusals, beforeRefusal.capacityRefusals + 1, "refusal counted")
    synthesis.endAdoption(pin: pinned.pin)
    synthesis.endAdoption(pin: otherPinned.pin)

    // Paged closure: fixed block chain, leaf-only eviction.
    let pagedScope = scope("paged")
    guard
        let paged = CBv2HybridRadixSynthesis(
            config: enabledConfig(hybrid: 0, paged: 250, durable: 0))
    else {
        checker.expect(false, "paged synthesis construction")
        return
    }
    let pagedBase = paged.publish(
        publication(
            scope: pagedScope, tier: .residentPaged, tokens: Array(0 ..< 32),
            positions: [16, 32], bytes: 100, blockSize: 16))
    checker.expect(
        { if case .inserted = pagedBase { return true } else { return false } }(),
        "valid paged chain accepted")
    let invalidGap = paged.publish(
        publication(
            scope: pagedScope, tier: .residentPaged, tokens: Array(0 ..< 48),
            positions: [32, 48], bytes: 100, blockSize: 16))
    checker.expect(
        invalidGap == .refused(.invalidPublication), "non-canonical paged positions refused")
    let pagedChain = paged.publish(
        publication(
            scope: pagedScope, tier: .residentPaged, tokens: Array(0 ..< 48),
            positions: [16, 32, 48], bytes: 150, blockSize: 16))
    guard case .inserted(let pagedInsertion) = pagedChain else {
        checker.expect(false, "paged extension should insert partial chain")
        return
    }
    checker.equal(pagedInsertion.endpointPositions, [48], "paged partial new endpoint")
    checker.equal(pagedInsertion.coveredPositions, [16, 32], "paged partial covered endpoints")
    let pagedPlan = paged.lookup(
        tokens: Array(0 ..< 49), scope: pagedScope, query: .init(blockSize: 16))
    checker.equal(pagedPlan?.matchedTokens, 48, "paged deepest endpoint")
    if let pagedPlan { paged.endAdoption(pin: pagedPlan.pin) }
    let pagedMissingBlockSize = paged.lookup(
        tokens: Array(0 ..< 49), scope: pagedScope, query: .init())
    checker.expect(pagedMissingBlockSize == nil, "paged ineligible without query block size")
    let pagedThird = paged.publish(
        publication(
            scope: pagedScope, tier: .residentPaged, tokens: [600] + Array(0 ..< 15),
            positions: [16], bytes: 120, blockSize: 16))
    guard case .inserted(let thirdInsertion) = pagedThird else {
        checker.expect(false, "paged third insert")
        return
    }
    checker.equal(
        thirdInsertion.evictedBackingIDs, [pagedInsertion.backingID],
        "paged leaf evicted, ancestor chain protected")
    checker.equal(paged.stats.residentPagedBackings, 2, "two paged backings remain")
    paged.close()
    checker.equal(paged.stats.retainedBytes, 0, "paged close bytes zero")

    // Pin stays charged across close until release.
    guard let pinnedClose = CBv2HybridRadixSynthesis(config: enabledConfig()) else {
        checker.expect(false, "pinned close synthesis construction")
        return
    }
    let pubPinned = publication(
        scope: s, tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [32], bytes: 100)
    guard case .inserted = pinnedClose.publish(pubPinned) else {
        checker.expect(false, "pinned close insert")
        return
    }
    let closePin = pinnedClose.lookup(tokens: Array(0 ..< 33), scope: s, query: .init())
    guard let closePin else {
        checker.expect(false, "pinned close lookup")
        return
    }
    pinnedClose.close()
    checker.equal(pinnedClose.stats.retainedBytes, 100, "pinned backing kept after close")
    checker.expect(pinnedClose.isClosed, "closed flag")
    checker.expect(
        pinnedClose.publish(pubPinned) == .refused(.closed), "publish refused after close")
    pinnedClose.endAdoption(pin: closePin.pin)
    checker.equal(pinnedClose.stats.retainedBytes, 0, "pinned backing released on endAdoption")

    // Invalid publication shapes fail closed without mutation.
    guard let validation = CBv2HybridRadixSynthesis(config: enabledConfig()) else {
        checker.expect(false, "validation synthesis construction")
        return
    }
    let baseline = validation.stats
    let invalidCases: [CBv2HybridRadixPublication] = [
        publication(scope: scope(), tier: .residentHybrid, tokens: [], positions: [16], bytes: 1),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [], bytes: 1),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [32],
            bytes: 0),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [16, 16],
            bytes: 1),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [32, 16],
            bytes: 1),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [33],
            bytes: 1),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [16],
            bytes: 1, blockSize: 16),
        publication(
            scope: scope(), tier: .residentPaged, tokens: Array(0 ..< 32), positions: [16, 32],
            bytes: 1),
        publication(
            scope: scope(), tier: .residentPaged, tokens: Array(0 ..< 32), positions: [32],
            bytes: 1, blockSize: 16),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [16],
            bytes: 1, maxChunk: 0),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [16],
            bytes: 1, targetOnly: true),
        publication(
            scope: scope(), tier: .residentHybrid, tokens: Array(0 ..< 32), positions: [16],
            bytes: 1, storage: ""),
        publication(
            scope: .init(
                modelID: "", promptContractID: "c", buildID: "b", layoutDigest: "l", cacheSalt: "s"),
            tier: .residentHybrid, tokens: [1], positions: [1], bytes: 1),
    ]
    for (index, invalid) in invalidCases.enumerated() {
        let outcome = validation.publish(invalid)
        checker.expect(
            outcome == .refused(.invalidPublication) || outcome == .refused(.invalidScope),
            "invalid publication \(index) refused, got \(outcome)")
    }
    checker.equal(
        validation.stats.retainedBytes, baseline.retainedBytes, "invalid publications do not mutate"
    )
    checker.equal(validation.stats.backings, 0, "invalid publications no backings")
    checker.expect(
        validation.lookup(tokens: [1], scope: scope(), query: .init()) == nil,
        "single-token lookup refused")
    checker.expect(
        validation.lookup(tokens: [1, 2], scope: scope(), query: .init(maximumChunkSize: 0)) == nil,
        "zero chunk query refused")
    guard
        let disabled = CBv2HybridRadixSynthesis(
            config: enabledConfig(hybrid: 0, paged: 0, durable: 0))
    else {
        checker.expect(false, "disabled tiers config should construct")
        return
    }
    checker.expect(
        disabled.publish(
            publication(
                scope: scope(), tier: .residentHybrid, tokens: [1, 2], positions: [1], bytes: 1))
            == .refused(.disabledTier),
        "zero-budget tier refuses publication")
    checker.expect(
        CBv2HybridRadixSynthesis(config: .init(isEnabled: false)) == nil,
        "disabled config returns nil")
    checker.expect(
        CBv2HybridRadixSynthesis(config: .init(isEnabled: true, residentHybridByteBudget: -1))
            == nil,
        "negative budget returns nil")
}

struct LatencyReceipt: Codable {
    let operations: Int
    let meanNanoseconds: Double
    let p50Nanoseconds: Int
    let p95Nanoseconds: Int
    let p99Nanoseconds: Int
    let operationsPerSecond: Double
}

struct WorkloadReceipt: Codable {
    let requests: Int
    let promptTokens: Int
    let hits: Int
    let misses: Int
    let hitRate: Double
    let matchedTokensOffered: Int
    let tokensSaved: Int
    let tokenSaveFraction: Double
    let residentHybridHits: Int
    let residentPagedHits: Int
    let durableCheckpointHits: Int
    let publicationAttempts: Int
    let duplicatePublications: Int
    let partialPublications: Int
    let deduplicatedEndpoints: Int
    let capacityRefusals: Int
    let evictions: Int
    let evictedBytes: Int
    let peakRetainedBytes: Int
    let finalStats: CBv2HybridRadixStats
}

struct HarnessReceipt: Codable {
    let schema: String
    let generatedAt: String
    let status: String
    let checks: Int
    let failures: [String]
    let syntheticOfflineMetadataOnly: Bool
    let hardwareEvidence: String
    let gateOffParentPath: String
    let workload: WorkloadReceipt
    let workloadDeterministic: Bool
    let randomizedOperations: Int
    let randomizedLookups: Int
    let latency: LatencyReceipt
}

final class PromptPlan {
    let scope: CBv2HybridRadixScope
    let tokens: [Int]
    let media: String?

    init(scope: CBv2HybridRadixScope, tokens: [Int], media: String? = nil) {
        self.scope = scope
        self.tokens = tokens
        self.media = media
    }
}

func buildPrompts() -> [PromptPlan] {
    var unique: Int = 1
    func nextTokens(_ count: Int) -> [Int] {
        defer { unique += 1 }
        var generator = SeededGenerator(seed: UInt64(unique) &* 0x9E37_79B9 &+ 17)
        return (0 ..< count).map { _ in 1 + Int(generator.next() % 900_000) }
    }
    var plans: [PromptPlan] = []
    for tenant in 0 ..< 3 {
        let tenantScope = scope("tenant-\(tenant)")
        for _ in 0 ..< 2 {
            let system = nextTokens(384)
            plans.append(PromptPlan(scope: tenantScope, tokens: system))
            for _ in 0 ..< 6 {
                let branch = system + nextTokens(256)
                plans.append(PromptPlan(scope: tenantScope, tokens: branch))
                for _ in 0 ..< 3 {
                    plans.append(
                        PromptPlan(scope: tenantScope, tokens: branch + nextTokens(128)))
                }
            }
        }
        for _ in 0 ..< 4 {
            plans.append(PromptPlan(scope: tenantScope, tokens: nextTokens(512)))
        }
    }
    return plans
}

func runWorkload(
    _ checker: Checker, seed: UInt64, budgets: (Int, Int, Int)
) -> WorkloadReceipt {
    let config = enabledConfig(
        hybrid: budgets.0, paged: budgets.1, durable: budgets.2, alternatives: 3)
    guard let synthesis = CBv2HybridRadixSynthesis(config: config) else {
        checker.expect(false, "workload synthesis construction")
        return WorkloadReceipt(
            requests: 0, promptTokens: 0, hits: 0, misses: 0, hitRate: 0,
            matchedTokensOffered: 0, tokensSaved: 0, tokenSaveFraction: 0,
            residentHybridHits: 0, residentPagedHits: 0, durableCheckpointHits: 0,
            publicationAttempts: 0, duplicatePublications: 0, partialPublications: 0,
            deduplicatedEndpoints: 0, capacityRefusals: 0, evictions: 0, evictedBytes: 0,
            peakRetainedBytes: 0, finalStats: .init())
    }
    let oracle = MirrorOracle()
    let prompts = buildPrompts()
    var generator = SeededGenerator(seed: seed)
    var requests = 0
    var promptTokens = 0
    var publicationAttempts = 0
    var peakRetained = 0
    var adoptedTotal = 0

    func publishForDonor(_ plan: PromptPlan, requestID: Int) {
        let deepest = plan.tokens.count
        let checkpointPositions = Array(stride(from: 256, through: deepest, by: 256))
        if !checkpointPositions.isEmpty {
            let pub = publication(
                scope: plan.scope, tier: .residentHybrid, tokens: plan.tokens,
                positions: checkpointPositions, bytes: 128 * deepest,
                media: plan.media, storage: "hybrid-\(requestID)")
            let result = synthesis.publish(pub)
            oracle.apply(result, publication: pub)
            publicationAttempts += 1
        }
        let blockSize = 16
        let pagedPositions = Array(stride(from: blockSize, through: deepest, by: blockSize))
        if !pagedPositions.isEmpty {
            let pub = publication(
                scope: plan.scope, tier: .residentPaged, tokens: plan.tokens,
                positions: pagedPositions, bytes: 48 * deepest, media: plan.media,
                blockSize: blockSize, storage: "paged-\(requestID)")
            let result = synthesis.publish(pub)
            oracle.apply(result, publication: pub)
            publicationAttempts += 1
        }
        if !checkpointPositions.isEmpty {
            let pub = publication(
                scope: plan.scope, tier: .durableCheckpoint, tokens: plan.tokens,
                positions: checkpointPositions, bytes: 64 * deepest, media: plan.media,
                storage: "durable-\(requestID)")
            let result = synthesis.publish(pub)
            oracle.apply(result, publication: pub)
            publicationAttempts += 1
        }
        peakRetained = max(peakRetained, synthesis.stats.retainedBytes)
    }

    let totalRequests = 720
    for request in 0 ..< totalRequests {
        let base = prompts[generator.int(prompts.count)]
        let kind = generator.int(100)
        var queryTokens = base.tokens
        var queryScope = base.scope
        var query = CBv2HybridRadixQuery(blockSize: 16)
        if kind >= 25 && kind < 55 {
            queryTokens = Array(base.tokens.prefix(256)) + Array(base.tokens.prefix(128))
            queryScope = scope("tenant-\(generator.int(3))")
        } else if kind >= 55 && kind < 70 {
            var extra = SeededGenerator(seed: seed &+ UInt64(request) &* 977)
            queryTokens = base.tokens + (0 ..< 96).map { _ in Int(extra.next() % 900_000) }
        } else if kind >= 70 && kind < 82 {
            queryScope = scope("tenant-\(generator.int(3))")
        } else if kind >= 82 && kind < 92 {
            query = .init(maximumChunkSize: 128, mediaIdentity: "image-0", blockSize: 16)
        } else {
            query = .init(
                maximumChunkSize: generator.int(2) == 0 ? 256 : 512, blockSize: 16)
        }
        requests += 1
        promptTokens += queryTokens.count
        let before = synthesis.stats
        if let plan = synthesis.lookup(tokens: queryTokens, scope: queryScope, query: query) {
            let expected = oracle.expected(
                tokens: queryTokens, scope: queryScope, query: query,
                alternatives: config.maximumAlternatives)
            checker.expect(
                plan.match == expected, "workload oracle match plan at request \(request)")
            checker.expect(plan.matchedTokens < queryTokens.count, "leave-one-token invariant")
            if let record = oracle.entries[plan.primary.backingID] {
                checker.expect(
                    queryTokens[0 ..< plan.matchedTokens].elementsEqual(
                        record.tokens[0 ..< plan.matchedTokens]),
                    "hit prefix equals backing tokens")
            } else {
                checker.expect(false, "hit backing missing from oracle")
            }
            adoptedTotal += plan.matchedTokens
            synthesis.endAdoption(pin: plan.pin, tokensSaved: plan.matchedTokens)
        }
        let after = synthesis.stats
        if after.hits == before.hits {
            checker.equal(after.misses - before.misses, 1, "miss counted at request \(request)")
        } else {
            checker.equal(after.hits - before.hits, 1, "hit delta at request \(request)")
            checker.equal(after.misses - before.misses, 0, "no miss on hit at request \(request)")
        }
        if request < prompts.count || generator.int(3) == 0 {
            publishForDonor(base, requestID: request)
        }
    }
    checkAccounting(checker, synthesis, oracle, "workload", budgets: budgets)
    let stats = synthesis.stats
    checker.equal(stats.hits + stats.misses, requests, "workload hit+miss requests")
    checker.equal(stats.adoptions, stats.hits, "each hit adopted")
    checker.equal(stats.tokensSaved, adoptedTotal, "tokens saved accounting")
    peakRetained = max(peakRetained, stats.retainedBytes)
    synthesis.close()
    let closed = synthesis.stats
    checker.equal(closed.retainedBytes, 0, "workload close releases bytes")
    checker.equal(closed.backings, 0, "workload close releases backings")
    checker.equal(closed.endpoints, 0, "workload close releases endpoints")
    return WorkloadReceipt(
        requests: requests, promptTokens: promptTokens, hits: stats.hits, misses: stats.misses,
        hitRate: Double(stats.hits) / Double(max(1, requests)),
        matchedTokensOffered: stats.matchedTokensOffered, tokensSaved: stats.tokensSaved,
        tokenSaveFraction: Double(stats.tokensSaved) / Double(max(1, promptTokens)),
        residentHybridHits: stats.residentHybridHits,
        residentPagedHits: stats.residentPagedHits,
        durableCheckpointHits: stats.durableCheckpointHits,
        publicationAttempts: publicationAttempts,
        duplicatePublications: stats.duplicatePublications,
        partialPublications: stats.partialPublications,
        deduplicatedEndpoints: stats.deduplicatedEndpoints,
        capacityRefusals: stats.capacityRefusals, evictions: stats.evictions,
        evictedBytes: stats.evictedBytes, peakRetainedBytes: peakRetained, finalStats: stats)
}

func randomPublication(
    _ generator: inout SeededGenerator, roots: [[Int]], requestID: Int
) -> CBv2HybridRadixPublication {
    let tier = CBv2HybridRadixTier.allCases[generator.int(3)]
    let root = roots[generator.int(roots.count)]
    let extra = generator.int(96)
    let tokens = root + (0 ..< extra).map { _ in 10_000 + Int(generator.next() % 500) }
    let length = tokens.count
    let positions: [Int]
    let blockSize: Int?
    if tier == .residentPaged {
        let block = [4, 8, 16][generator.int(3)]
        let deepest = max(block, (length / block) * block)
        positions = Array(stride(from: block, through: deepest, by: block))
        blockSize = block
    } else {
        var chosen: [Int] = []
        var position = 16
        while position <= length {
            chosen.append(position)
            position += 16 + generator.int(32)
        }
        if chosen.isEmpty { chosen = [length] }
        positions = chosen
        blockSize = nil
    }
    let media: String? = generator.int(5) == 0 ? "image-0" : nil
    let targetOnly = media != nil && generator.int(6) == 0
    let maxChunk: Int? = generator.int(4) == 0 ? [64, 128, 256][generator.int(3)] : nil
    let salt = "tenant-\(generator.int(2))"
    let bytes = 64 + generator.int(700)
    return publication(
        scope: scope(salt), tier: tier, tokens: tokens, positions: positions, bytes: bytes,
        maxChunk: maxChunk, media: media, targetOnly: targetOnly,
        blockSize: blockSize, storage: "rnd-\(requestID)")
}

func exerciseRandomized(
    _ checker: Checker, seed: UInt64, operations: Int
) -> (Int, Int) {
    let budgets = (8192, 8192, 8192)
    let config = enabledConfig(
        hybrid: budgets.0, paged: budgets.1, durable: budgets.2, alternatives: 2)
    guard let synthesis = CBv2HybridRadixSynthesis(config: config) else {
        checker.expect(false, "randomized synthesis construction")
        return (operations, 0)
    }
    let oracle = MirrorOracle()
    var generator = SeededGenerator(seed: seed)
    var roots: [[Int]] = []
    for root in 0 ..< 5 {
        var rootGenerator = SeededGenerator(seed: seed &+ UInt64(root + 1) &* 131)
        roots.append((0 ..< 96).map { _ in 1 + Int(rootGenerator.next() % 60) })
    }
    var lookups = 0
    for index in 0 ..< operations {
        if generator.int(100) < 55 {
            let pub = randomPublication(&generator, roots: roots, requestID: index)
            let result = synthesis.publish(pub)
            oracle.apply(result, publication: pub)
        } else {
            let root = roots[generator.int(roots.count)]
            let extra = generator.int(80)
            let queryTokens = root + (0 ..< extra).map { _ in 10_000 + Int(generator.next() % 500) }
            let queryTier = CBv2HybridRadixTier.allCases[generator.int(3)]
            var allowed = Set(CBv2HybridRadixTier.allCases)
            if generator.int(3) == 0 { allowed = [queryTier] }
            let block: Int? = generator.int(2) == 0 ? [4, 8, 16][generator.int(3)] : nil
            let media: String? = generator.int(5) == 0 ? "image-0" : nil
            let targetOnly = media != nil && generator.int(6) == 0
            let maxChunk = [64, 128, 256, Int.max][generator.int(4)]
            let query = CBv2HybridRadixQuery(
                maximumChunkSize: maxChunk, mediaIdentity: media, mediaTargetOnly: targetOnly,
                blockSize: block, allowedTiers: allowed)
            let scopeValue = scope("tenant-\(generator.int(2))")
            let expected = oracle.expected(
                tokens: queryTokens, scope: scopeValue, query: query,
                alternatives: config.maximumAlternatives)
            let plan = synthesis.lookup(tokens: queryTokens, scope: scopeValue, query: query)
            lookups += 1
            if let plan {
                checker.expect(
                    plan.match == expected,
                    "random oracle mismatch at op \(index)")
                checker.expect(plan.matchedTokens < queryTokens.count, "random leave-one-token")
                synthesis.endAdoption(
                    pin: plan.pin,
                    tokensSaved: generator.int(2) == 0 ? 0 : plan.matchedTokens)
            } else {
                checker.expect(
                    expected == nil, "random lookup missed expected match at op \(index)")
            }
        }
        checkAccounting(checker, synthesis, oracle, "random \(index)", budgets: budgets)
    }
    let stats = synthesis.stats
    checker.equal(stats.hits + stats.misses, lookups, "random lookups counted")
    synthesis.close()
    let closed = synthesis.stats
    checker.equal(closed.retainedBytes, 0, "random close releases bytes")
    checker.equal(closed.backings, 0, "random close releases backings")
    return (operations, lookups)
}

func measureLatency(_ checker: Checker) -> LatencyReceipt {
    guard
        let synthesis = CBv2HybridRadixSynthesis(
            config: enabledConfig(
                hybrid: 64 << 20, paged: 64 << 20, durable: 64 << 20, alternatives: 3))
    else {
        checker.expect(false, "latency synthesis construction")
        return LatencyReceipt(
            operations: 0, meanNanoseconds: 0, p50Nanoseconds: 0, p95Nanoseconds: 0,
            p99Nanoseconds: 0, operationsPerSecond: 0)
    }
    var generator = SeededGenerator(seed: 0xC0FFEE)
    var roots: [[Int]] = []
    for index in 0 ..< 12 {
        roots.append((0 ..< 384).map { _ in 100 + index * 500 + Int(generator.next() % 400) })
    }
    for (index, root) in roots.enumerated() {
        let tokens = Array(root.prefix(384))
        let scoped = scope("tenant-\(index % 3)")
        let hybrid = publication(
            scope: scoped, tier: .residentHybrid, tokens: tokens,
            positions: [128, 256, 384], bytes: 60_000, storage: "lat-hybrid-\(index)")
        let paged = publication(
            scope: scoped, tier: .residentPaged, tokens: tokens,
            positions: Array(stride(from: 16, through: 384, by: 16)), bytes: 30_000,
            blockSize: 16, storage: "lat-paged-\(index)")
        let durable = publication(
            scope: scoped, tier: .durableCheckpoint, tokens: tokens,
            positions: [128, 256, 384], bytes: 40_000, storage: "lat-durable-\(index)")
        for pub in [hybrid, paged, durable] {
            if case .refused = synthesis.publish(pub) {
                checker.expect(false, "latency setup publish refused")
            }
        }
    }
    var queryTokensList: [[Int]] = []
    for index in 0 ..< 512 {
        let root = roots[index % roots.count]
        let extra = index % 64
        queryTokensList.append(root + (0 ..< extra).map { _ in 900_000 + index })
    }
    var scopes: [CBv2HybridRadixScope] = []
    for index in 0 ..< 512 { scopes.append(scope("tenant-\(index % 3)")) }
    var queries: [CBv2HybridRadixQuery] = []
    for index in 0 ..< 512 {
        queries.append(
            CBv2HybridRadixQuery(
                maximumChunkSize: index % 2 == 0 ? 256 : 512, blockSize: 16))
    }
    for index in 0 ..< 2_000 {
        let slot = index % 512
        if let plan = synthesis.lookup(
            tokens: queryTokensList[slot], scope: scopes[slot], query: queries[slot])
        {
            synthesis.endAdoption(pin: plan.pin, tokensSaved: plan.matchedTokens)
        }
    }
    let before = synthesis.stats
    checker.equal(before.hits, 2_000, "latency warmup all hits")
    let operations = 60_000
    var samples: [Int] = []
    samples.reserveCapacity(operations)
    let start = DispatchTime.now().uptimeNanoseconds
    for index in 0 ..< operations {
        let slot = index % 512
        let t0 = DispatchTime.now().uptimeNanoseconds
        if let plan = synthesis.lookup(
            tokens: queryTokensList[slot], scope: scopes[slot], query: queries[slot])
        {
            synthesis.endAdoption(pin: plan.pin, tokensSaved: plan.matchedTokens)
        }
        let t1 = DispatchTime.now().uptimeNanoseconds
        samples.append(Int(t1 &- t0))
    }
    let elapsed = DispatchTime.now().uptimeNanoseconds &- start
    let after = synthesis.stats
    checker.equal(after.hits - before.hits, operations, "latency lookups hit")
    synthesis.close()
    samples.sort()
    func percentile(_ fraction: Double) -> Int {
        guard !samples.isEmpty else { return 0 }
        let index = min(samples.count - 1, Int(Double(samples.count - 1) * fraction))
        return samples[index]
    }
    let mean = Double(samples.reduce(0) { $0 + Int64($1) }) / Double(max(1, samples.count))
    return LatencyReceipt(
        operations: operations, meanNanoseconds: mean, p50Nanoseconds: percentile(0.50),
        p95Nanoseconds: percentile(0.95), p99Nanoseconds: percentile(0.99),
        operationsPerSecond: Double(operations) / (Double(elapsed) / 1_000_000_000.0))
}

@main
struct HybridRadixSynthesisHarness {
    static func main() {
        let checker = Checker()
        exerciseDeterministicContracts(checker)
        exerciseEvictionSemantics(checker)
        let randomized = exerciseRandomized(checker, seed: 0x5EED_2026, operations: 1_200)
        let budgets = (2 << 20, 2 << 20, 4 << 20)
        let first = runWorkload(checker, seed: 0xABCD_2026, budgets: budgets)
        let second = runWorkload(checker, seed: 0xABCD_2026, budgets: budgets)
        let deterministic = first.finalStats == second.finalStats
        checker.expect(deterministic, "repeated workload stats deterministic")
        checker.expect(first.finalStats.hits > 0, "workload produced hits")
        checker.expect(first.finalStats.duplicatePublications > 0, "workload exercised dedup")
        let latency = measureLatency(checker)
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        let receipt = HarnessReceipt(
            schema: "darkbloom.cbv2.hybrid-radix-synthesis-harness.v1",
            generatedAt: formatter.string(from: Date()),
            status: checker.failures.isEmpty ? "PASS" : "FAIL",
            checks: checker.checks,
            failures: Array(checker.failures.prefix(20)),
            syntheticOfflineMetadataOnly: true,
            hardwareEvidence: "UNRUN",
            gateOffParentPath:
                "unwired new module; factory and init return nil when off; no parent source changed",
            workload: first,
            workloadDeterministic: deterministic,
            randomizedOperations: randomized.0,
            randomizedLookups: randomized.1,
            latency: latency)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = (try? encoder.encode(receipt)) ?? Data("{}".utf8)
        if let outputIndex = CommandLine.arguments.firstIndex(of: "--output"),
            outputIndex + 1 < CommandLine.arguments.count
        {
            let url = URL(fileURLWithPath: CommandLine.arguments[outputIndex + 1])
            try? data.write(to: url)
        }
        if let text = String(data: data, encoding: .utf8) {
            print(text)
        }
        if !checker.failures.isEmpty {
            for failure in checker.failures.prefix(20) {
                FileHandle.standardError.write(Data("FAIL: \(failure)\n".utf8))
            }
            exit(1)
        }
    }
}
