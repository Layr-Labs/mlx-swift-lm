// PagedKVBackend+SharedRadix.swift
//
// Adoption, live-prefix fork and capacity-pressure integration for the
// opt-in shared COW radix cache. All entry points are inert unless the
// backend was constructed with `sharedRadixPrefixCache`; parent methods route
// through the unchanged PagedPrefixBlockIndex path when it is nil.

import Foundation

extension PagedKVBackend {
    /// Shared-radix rows require an unquantized native causal layout with no
    /// native/GLM binding and no step-owned attention. The cache constructor
    /// rejects quantized/QSA/extra-storage/bidirectional layouts before this;
    /// bindings attach after construction, so every row/publication entry
    /// re-checks.
    var sharedRadixLayoutEligible: Bool {
        !usesQuantizedStorage && nativeModelBinding == nil
            && glm5NextModelBinding == nil && !pool.usesStepOwnedAttention
    }

    /// Reserve pages, relieving unpinned shared-radix leaves if the pool
    /// refuses for lack of capacity. Parent behavior (no shared cache) is the
    /// original single `pool.reserve` call.
    func reserveWithSharedRadixRelief(_ needs: [PagedKVGroupKey: Int]) throws {
        guard let sharedRadixIndex else {
            try pool.reserve(needs)
            return
        }
        guard needs.values.contains(where: { $0 > 0 }) else { return }
        var attempts = 0
        while true {
            do {
                try pool.reserve(needs)
                return
            } catch let error as CBv2KVError {
                guard case .capacityExhausted(let needed, let available) = error,
                    attempts < 8
                else { throw error }
                let deficit = max(1, needed - available)
                let freed = sharedRadixIndex.evict(bytesNeeded: deficit)
                if freed <= 0 { throw error }
                attempts += 1
            }
        }
    }

    private func releaseRowPageReferences(_ handles: [PagedKVPageHandle]) {
        guard !handles.isEmpty else { return }
        var byGroup: [PagedKVGroupKey: [Int32]] = [:]
        for handle in handles {
            byGroup[handle.group, default: []].append(handle.page)
        }
        for key in byGroup.keys.sorted(by: { $0.description < $1.description }) {
            pool.freePages(group: key, pages: byGroup[key]!)
        }
    }

    /// Adopt a shared-radix match. Full-attention layers share canonical node
    /// pages zero-copy and reserve only their private suffix; windowed layers
    /// remain the parent replay path and reserve their rings. Page handles are
    /// retained before reservation so capacity-pressure eviction cannot remove
    /// the matched chain while its own reservation is being made.
    func makeSharedRadixSequenceState(
        sharing match: CBv2PagedPrefixMatch, plan: CBv2PrefixReusePlan,
        layerKinds: [CBv2LayerKind], maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        guard let sharedRadixIndex, sharedRadixLayoutEligible,
            let shared = sharedRadixIndex.resolve(constrainedBy: match)
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix prefix pages became stale")
        }
        guard layerKinds == self.layerKinds, shared.count == layerKinds.count else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix layer layout does not match paged backend")
        }
        try cbv2ValidateResidentPagedPrefixPlan(
            plan, layerKinds: layerKinds, maxLength: maxLength,
            reserveFullSequenceTokens: pool.segmentGrant != nil)
        guard plan.matchedBoundary == match.matchedTokens else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix prefix match does not match replay plan")
        }
        guard !plan.requiresExactWindowRestore else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix cannot restore exact sliding-window sidecars")
        }
        let pageSize = pool.config.pageSize
        let storedThrough =
            plan.strategy == .frozenFullReplay ? plan.matchedBoundary : plan.replayStart
        guard storedThrough > 0, storedThrough % pageSize == 0 else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix restore boundary \(storedThrough) is not page-aligned")
        }
        let installedPageCount = storedThrough / pageSize
        var installed = [[PagedKVPageHandle]?](repeating: nil, count: layerKinds.count)
        var allHandles: [PagedKVPageHandle] = []
        var credits: [Int: Int] = [:]
        var needs: [PagedKVGroupKey: Int] = [:]
        var sawOwningFull = false
        for (index, kind) in layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                guard shared[index] == nil else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix supplied pages for KV-shared layer \(index)")
                }
                continue
            }
            let groupKey = pool.groupKey(forLayer: index)
            let totalReserved = PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: pool.config)
            switch kind.attention {
            case .slidingWindow:
                guard shared[index] == nil else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix supplied mutable sliding pages at layer \(index)")
                }
                needs[groupKey, default: 0] += totalReserved
            case .full:
                guard let pages = shared[index], pages.count >= installedPageCount else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix is missing full-layer pages at layer \(index)")
                }
                guard installedPageCount <= totalReserved else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix prefix exceeds layer \(index) reservation")
                }
                let prefix = Array(pages.prefix(installedPageCount))
                guard
                    prefix.allSatisfy({
                        $0.group == groupKey && pool.isValid($0)
                    })
                else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix contains stale or foreign pages at layer \(index)")
                }
                installed[index] = prefix
                allHandles.append(contentsOf: prefix)
                credits[index] = installedPageCount
                needs[groupKey, default: 0] += totalReserved - installedPageCount
                sawOwningFull = true
            }
        }
        guard sawOwningFull else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix prefix has no storage-owning full layer")
        }
        let positiveNeeds = needs.filter { $0.value > 0 }
        guard pool.retainPages(allHandles) else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix page generation changed during adoption")
        }
        if !positiveNeeds.isEmpty {
            do {
                try reserveWithSharedRadixRelief(positiveNeeds)
            } catch {
                releaseRowPageReferences(allHandles)
                throw error
            }
        }
        do {
            try commitSlabs()
        } catch {
            if !positiveNeeds.isEmpty { pool.unreserve(positiveNeeds) }
            releaseRowPageReferences(allHandles)
            throw error
        }
        // Nonthrowing install: each row owns its retained pages exactly once.
        var states: [CBv2SequenceKV?] = []
        states.reserveCapacity(layerKinds.count)
        for (index, kind) in layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                states.append(nil)
                continue
            }
            let totalReserved = PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: pool.config)
            let row = PagedSequenceKV(
                pool: pool, kind: kind, groupKey: pool.groupKey(forLayer: index),
                maxLength: maxLength, reservedPages: totalReserved)
            switch kind.attention {
            case .slidingWindow:
                row.fastForward(to: plan.replayStart)
            case .full:
                let pages = installed[index]!
                row.adoptSharedPages(
                    pages, storedThrough: storedThrough, cursor: plan.replayStart,
                    frozenThrough: storedThrough,
                    sharedReservationCredit: credits[index] ?? 0,
                    protectSharedPrefixThrough: storedThrough)
            }
            states.append(row)
        }
        return states
    }

    /// Zero-copy fork of a live sequence's committed prefix into a fresh row
    /// set. The source must be a full-attention-only unquantized paged layout.
    /// `tokenCount` is block-aligned and must lie at or below every source
    /// row's committed frontier, so the source can only append or speculatively
    /// roll back above the forked boundary. Prefix blocks are first published
    /// into the shared radix tree (transferring their reservation from the
    /// source rows); the fork then adopts the canonical node pages and reserves
    /// only its private suffix. If cache publication cannot complete, the fork
    /// still succeeds zero-copy from the source rows with the conservative
    /// full-row reservation (no stale or evictable cache node is required).
    public func forkSharedRadixPrefix(
        from state: [CBv2SequenceKV?], tokens: [Int], through tokenCount: Int,
        maxLength: Int, cacheSalt: String? = nil
    ) throws -> [CBv2SequenceKV?] {
        guard let sharedRadixIndex else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix prefix cache is not configured")
        }
        guard sharedRadixIndex.acceptsOwnerSalt(cacheSalt) else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork requires a nonempty authenticated cacheSalt")
        }
        guard sharedRadixLayoutEligible else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork requires unquantized native paged rows")
        }
        guard layerKinds == self.layerKinds, state.count == layerKinds.count,
            tokenCount > 0, tokens.count >= tokenCount, maxLength >= tokenCount,
            tokenCount % sharedRadixIndex.config.blockSize == 0
        else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork needs a block-aligned prefix within tokens/maxLength")
        }
        for kind in layerKinds {
            if case .slidingWindow = kind.attention, kind.sharesKVWithLayer == nil {
                throw CBv2KVError.backendIneligible(
                    reason: "shared radix fork requires a full-attention-only layout")
            }
        }
        let pageSize = pool.config.pageSize
        let prefixPages = tokenCount / pageSize
        let blocks = tokenCount / sharedRadixIndex.config.blockSize
        guard prefixPages * pageSize == tokenCount, blocks > 0 else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork prefix is not page-aligned")
        }
        var sourcePages = [[PagedKVPageHandle]?](repeating: nil, count: layerKinds.count)
        var sawFull = false
        for (index, kind) in layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                guard state[index] == nil else {
                    throw CBv2KVError.backendIneligible(
                        reason: "KV-shared layer \(index) holds no row to fork")
                }
                continue
            }
            guard let row = state[index] as? PagedSequenceKV, row.pool === pool,
                !row.isReleased, row.windowSize == nil,
                row.groupKey == pool.groupKey(forLayer: index), row.baseOffset == 0,
                row.writtenHighWater >= tokenCount,
                tokenCount <= (row.speculativeBase ?? row.absoluteOffset),
                row.table.count >= prefixPages,
                let handles = row.prefixPageHandles(tokens: 0 ..< tokenCount),
                handles.count == prefixPages
            else {
                throw CBv2KVError.backendIneligible(
                    reason: "shared radix fork source row \(index) is not a committed full prefix")
            }
            for handle in handles where !(handle.group == row.groupKey && pool.isValid(handle)) {
                throw CBv2KVError.backendIneligible(
                    reason: "shared radix fork source contains stale pages at layer \(index)")
            }
            sourcePages[index] = handles
            sawFull = true
        }
        guard sawFull else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork has no storage-owning full layer")
        }

        let requestHasher = sharedRadixIndex.hasher(cacheSalt: cacheSalt)
        let chainHashes = requestHasher.chainHashes(tokens: tokens, maxBlocks: blocks)
        guard chainHashes.count == blocks else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork could not hash its prefix blocks")
        }
        let published = sharedRadixIndex.publish(
            state: state, chainHashes: chainHashes, blockIndices: 0 ..< blocks)
        var resolved: [[PagedKVPageHandle]?]?
        if published == blocks {
            let match = CBv2PagedPrefixMatch(
                chainHashes: chainHashes, matchedTokens: tokenCount,
                blockSize: sharedRadixIndex.config.blockSize)
            resolved = sharedRadixIndex.resolve(constrainedBy: match)
        }
        var adoptPages: [[PagedKVPageHandle]?] = sourcePages
        var adoptCredits: [Int: Int] = [:]
        var needs: [PagedKVGroupKey: Int] = [:]
        var allHandles: [PagedKVPageHandle] = []
        if let resolved,
            let cacheResolved = validatedForkPages(
                resolved, prefixPages: prefixPages, maxLength: maxLength, credits: &adoptCredits,
                needs: &needs, handles: &allHandles)
        {
            adoptPages = cacheResolved
        } else {
            // Conservative zero-copy fallback: use the source row pages with
            // full-row reservation; no cache node is required.
            adoptCredits = [:]
            needs = [:]
            allHandles = []
            for (index, kind) in layerKinds.enumerated() where kind.sharesKVWithLayer == nil {
                let totalReserved = PagedKVPool.pageDemand(
                    kind: kind, maxLength: maxLength, config: pool.config)
                guard let pages = sourcePages[index], pages.count == prefixPages else {
                    throw CBv2KVError.backendIneligible(
                        reason: "shared radix fork fallback source pages changed")
                }
                adoptPages[index] = pages
                needs[pool.groupKey(forLayer: index), default: 0] += totalReserved
                allHandles.append(contentsOf: pages)
            }
        }
        let positiveNeeds = needs.filter { $0.value > 0 }
        guard pool.retainPages(allHandles) else {
            throw CBv2KVError.backendIneligible(
                reason: "shared radix fork pages changed generation")
        }
        if !positiveNeeds.isEmpty {
            do {
                try reserveWithSharedRadixRelief(positiveNeeds)
            } catch {
                releaseRowPageReferences(allHandles)
                throw error
            }
        }
        do {
            try commitSlabs()
        } catch {
            if !positiveNeeds.isEmpty { pool.unreserve(positiveNeeds) }
            releaseRowPageReferences(allHandles)
            throw error
        }
        var states: [CBv2SequenceKV?] = []
        states.reserveCapacity(layerKinds.count)
        for (index, kind) in layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                states.append(nil)
                continue
            }
            let totalReserved = PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: pool.config)
            let row = PagedSequenceKV(
                pool: pool, kind: kind, groupKey: pool.groupKey(forLayer: index),
                maxLength: maxLength, reservedPages: totalReserved)
            let pages = adoptPages[index]!
            row.adoptSharedPages(
                pages, storedThrough: tokenCount, cursor: tokenCount,
                frozenThrough: tokenCount,
                sharedReservationCredit: adoptCredits[index] ?? 0,
                protectSharedPrefixThrough: tokenCount)
            states.append(row)
        }
        // The source rows now share their committed prefix with the fork or
        // the cache; running `publish` already protected inserted blocks, and
        // this also covers the conservative fallback path.
        for (index, kind) in layerKinds.enumerated() where kind.sharesKVWithLayer == nil {
            if let row = state[index] as? PagedSequenceKV {
                row.protectSharedPrefix(through: tokenCount)
            }
        }
        return states
    }

    private func validatedForkPages(
        _ resolved: [[PagedKVPageHandle]?], prefixPages: Int, maxLength: Int,
        credits: inout [Int: Int], needs: inout [PagedKVGroupKey: Int],
        handles: inout [PagedKVPageHandle]
    ) -> [[PagedKVPageHandle]?]? {
        guard resolved.count == layerKinds.count else { return nil }
        var pagesOut = [[PagedKVPageHandle]?](repeating: nil, count: layerKinds.count)
        for (index, kind) in layerKinds.enumerated() {
            if kind.sharesKVWithLayer != nil {
                guard resolved[index] == nil else { return nil }
                continue
            }
            let totalReserved = PagedKVPool.pageDemand(
                kind: kind, maxLength: maxLength, config: pool.config)
            guard prefixPages <= totalReserved, case .full = kind.attention else { return nil }
            let groupKey = pool.groupKey(forLayer: index)
            guard let pages = resolved[index], pages.count >= prefixPages else { return nil }
            let prefix = Array(pages.prefix(prefixPages))
            guard prefix.allSatisfy({ $0.group == groupKey && pool.isValid($0) }) else {
                return nil
            }
            pagesOut[index] = prefix
            credits[index] = prefixPages
            needs[groupKey, default: 0] += totalReserved - prefixPages
            handles.append(contentsOf: prefix)
        }
        return pagesOut
    }

    /// Close the opt-in shared radix cache to new insertions and evict all
    /// unpinned leaves. Pinned nodes remain until their rows release; row
    /// release drains them automatically when the cache is closed.
    @discardableResult
    public func closeSharedRadixPrefixCache() -> (bytes: Int, nodes: Int) {
        sharedRadixIndex?.close() ?? (0, 0)
    }

    /// Evict every unpinned shared-radix leaf (for example after draining rows
    /// or to reclaim cache budget). No-op when the shared cache is not configured.
    @discardableResult
    public func evictUnpinnedSharedRadixLeaves() -> (bytes: Int, nodes: Int) {
        sharedRadixIndex?.evictUnpinnedLeaves() ?? (0, 0)
    }

    /// Evict unpinned shared-radix leaves until at least `bytesNeeded` cache
    /// bytes are returned. Returns bytes actually freed; no-op off-path.
    @discardableResult
    public func evictSharedRadixPrefixCache(bytesNeeded: Int) -> Int {
        sharedRadixIndex?.evict(bytesNeeded: bytesNeeded) ?? 0
    }

    /// Explicitly publish an already-materialized prefix (for example one
    /// restored from a complete SSD checkpoint) into shared radix nodes ahead
    /// of the first finalized step. Returns the number of contiguous blocks
    /// cached.
    @discardableResult
    public func publishSharedRadixPrefix(
        state: [CBv2SequenceKV?], tokens: [Int], through tokenCount: Int,
        cacheSalt: String? = nil
    ) -> Int {
        guard let sharedRadixIndex, sharedRadixLayoutEligible,
            sharedRadixIndex.acceptsOwnerSalt(cacheSalt),
            state.allSatisfy({ ($0 as? PagedSequenceKV)?.speculativeBase == nil }),
            tokenCount > 0, tokens.count >= tokenCount
        else {
            return 0
        }
        let blocks = tokenCount / sharedRadixIndex.config.blockSize
        guard blocks > 0 else { return 0 }
        let requestHasher = sharedRadixIndex.hasher(cacheSalt: cacheSalt)
        let chainHashes = requestHasher.chainHashes(tokens: tokens, maxBlocks: blocks)
        guard chainHashes.count == blocks else { return 0 }
        return sharedRadixIndex.publish(
            state: state, chainHashes: chainHashes, blockIndices: 0 ..< blocks)
    }
}
