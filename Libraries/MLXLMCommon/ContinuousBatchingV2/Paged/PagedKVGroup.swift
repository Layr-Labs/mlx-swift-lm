import Foundation
import MLX

/// Page ownership for one attention geometry; storage may be fixed or segmented.
final class PagedKVGroup {
    let key: PagedKVGroupKey
    let pageSize: Int
    let dtype: DType
    let writeValidation: CBv2PagedKVWriteValidation
    /// Opt-in segmented allocator overhaul; false keeps every parent allocator
    /// path, metadata store and placement rule byte for byte.
    let allocatorV2Enabled: Bool
    private let fixedPageCount: Int
    var pageCount: Int { segmentLayout?.pageCount ?? fixedPageCount }
    /// `[pageCount, kvHeads, pageSize, headDim]`. STABLE arrays: written
    /// in place by the write kernels, never replaced (see file header).
    private let fixedK: MLXArray?
    private let fixedV: MLXArray?
    var kSlab: MLXArray {
        precondition(segmentLayout == nil)
        return fixedK!
    }
    var vSlab: MLXArray {
        precondition(segmentLayout == nil)
        return fixedV!
    }
    private(set) var segmentLayout: PagedKVSegmentLayout?
    private(set) var segments: [Int: PagedKVSegment] = [:]
    /// Evaluated free backings parked by `trimSegments`, by usable page count.
    /// Outside the committed set: no grant, floor or ledger coverage.
    private var retainedSegments: [Int: [PagedKVSegment]] = [:]
    /// Mirrored into the process-wide `CBv2RetainedKVSegments` gauge.
    private(set) var retainedSegmentBytes = 0 {
        didSet { CBv2RetainedKVSegments.recordRetained(retainedSegmentBytes - oldValue) }
    }
    var committedUsablePages: Int {
        guard segmentLayout != nil else { return usablePageCount }
        return segments.values.reduce(0) { $0 + $1.pages.count - 1 }
    }
    var committedSegmentBytes: Int { segments.values.reduce(0) { $0 + $1.allocatedBytes } }
    var committedLogicalBytes: Int { segments.values.reduce(0) { $0 + $1.byteCount } }
    /// Latest fence of the group's bulk-write chain (`[1]` int32). Gathers
    /// consume it so page reads order after every prior bulk write.
    var writeFence: MLXArray
    /// Free pages and the choice of the next one (`PagedKVFreePages`).
    private var freePages: PagedKVFreePages
    /// Opt-in copy-free/fragmentation-aware free-page index; nil runs parent.
    private var freePagesV2: PagedKVFreePagesV2?
    var freeList: [Int32] { freePagesV2?.elements ?? freePages.elements }
    /// Per-page active-owner metadata. A cached page may have count zero (in the
    /// free queue) or positive (shared by one or more request tables).
    private var metadataRefCounts: PagedKVPageMetadata<Int>
    /// Incremented immediately before a zero-ref page is reused for a write.
    /// Prefix metadata carries this generation to close page-id ABA races.
    private var metadataGenerations: PagedKVPageMetadata<UInt64>
    /// Parent array compatibility views for diagnostics and existing tests.
    /// Allocator paths read the metadata stores directly.
    var refCounts: [Int] { metadataRefCounts.values }
    var generations: [UInt64] { metadataGenerations.values }
    var metadataIsChunked: Bool {
        metadataRefCounts.isChunked && metadataGenerations.isChunked
    }

    @inline(__always)
    func refCount(at page: Int) -> Int { metadataRefCounts[page] }

    @inline(__always)
    func hasGeneration(at page: Int32) -> Bool {
        let index = Int(page)
        return index >= 0 && index < metadataGenerations.count
    }
    /// Allocator counters when the v2 path runs; nil on the parent path.
    var allocatorV2Stats: PagedKVAllocatorV2Stats? { freePagesV2?.stats }
    /// Pages currently held by sequences (refCount > 0).
    private(set) var pagesInUse: Int = 0
    /// Pages promised to admitted sequences (lazily materialized).
    var pagesReserved: Int = 0
    /// Pages queued for release by an in-flight speculative transaction
    /// (WS-3.2c). They keep `refCount > 0` until `drainDeferredFrees()`, so
    /// they cannot be recycled to another row while a round's captures
    /// still name them.
    var deferredFrees: [Int32] = []
    /// Which of this group's slabs `materializeSlabs` has ACTUALLY made
    /// resident. Tracked explicitly — set only after the slab's blocking
    /// eval returned — because MLX exposes no public "is this array
    /// evaluated" API (mlx-c's `_mlx_array_is_available` is documented
    /// internal and mlx-swift does not surface it). A retry after a
    /// partial commit re-attempts only the slabs still unset here, and an
    /// already-materialized pool commits for free (nothing left to eval).
    var kSlabMaterialized = false
    var vSlabMaterialized = false

    /// Bytes of ONE slab (K or V alone), poison page included — the unit
    /// `materializeSlabs` allocates and tracks.
    var keySlabBytes: Int {
        pageCount * key.kvHeads * pageSize * key.headDim * dtype.size
    }
    var valueSlabBytes: Int { pageCount * key.kvHeads * pageSize * key.valueHeadDim * dtype.size }
    /// Legacy equal-width diagnostic surface. Role-aware accounting uses the
    /// two explicit properties above, never this value for an asymmetric pair.
    var slabBytes: Int { keySlabBytes }

    /// Local page zero is inert and pinned in every backing buffer. Fixed
    /// slabs use global page zero; segmented kernels translate invalid/padded
    /// references to the first local page of an already-bound segment.
    static let poisonPage: Int32 = 0
    var poisonPage: Int32 { Self.poisonPage }

    /// Tenant capacity excludes each backing buffer's poison page.
    var usablePageCount: Int { segmentLayout == nil ? pageCount - 1 : committedUsablePages }

    /// Bytes of ONE page counting both K and V slabs.
    var pageBytes: Int {
        (try! key.bytesPerToken()) * pageSize
    }

    init(
        key: PagedKVGroupKey, pageCount: Int, pageSize: Int, dtype: DType,
        segmentLayout: PagedKVSegmentLayout? = nil,
        writeValidation: CBv2PagedKVWriteValidation = CBv2PagedKVWriteValidation(),
        allocatorV2: Bool = false
    ) {
        self.writeValidation = writeValidation
        let v2 = allocatorV2 && segmentLayout != nil
        self.allocatorV2Enabled = v2
        precondition(
            segmentLayout != nil || pageCount >= 2,
            "[PagedKVPool] group \(key) needs at least one usable page beyond the poison page")
        self.key = key
        self.pageSize = pageSize
        self.dtype = dtype
        self.fixedPageCount = pageCount
        let shape = [pageCount, key.kvHeads, pageSize, key.headDim]
        let valueShape = [pageCount, key.kvHeads, pageSize, key.valueHeadDim]
        self.segmentLayout = segmentLayout
        self.fixedK = segmentLayout == nil ? MLXArray.zeros(shape, dtype: dtype) : nil
        self.fixedV = segmentLayout == nil ? MLXArray.zeros(valueShape, dtype: dtype) : nil
        self.writeFence = MLXArray.zeros([1], dtype: .int32)
        // The poison page is excluded permanently.
        if v2, let segmentLayout {
            self.freePages = PagedKVFreePages(fixedPageCount: 2)
            self.freePagesV2 = PagedKVFreePagesV2(layout: segmentLayout)
        } else {
            self.freePages =
                segmentLayout.map { PagedKVFreePages(layout: $0) }
                ?? PagedKVFreePages(fixedPageCount: pageCount)
            self.freePagesV2 = nil
        }
        // The slabs are zero-initialised and no write can ever address the
        // poison page (every slot comes from an allocated page id), so
        // pinning its refcount at 1 is the whole of "permanently zeroed":
        // it can never be allocated, retained, freed or written.
        var counts = [Int](repeating: 0, count: pageCount)
        if let segmentLayout {
            for index in 0 ..< segmentLayout.segmentCount {
                counts[segmentLayout.range(index).lowerBound] = 1
            }
        } else {
            counts[Int(Self.poisonPage)] = 1
        }
        if v2 {
            var chunkedCounts = PagedKVPageMetadata<Int>.chunkedRepeating(0, count: pageCount)
            if let segmentLayout {
                for index in 0 ..< segmentLayout.segmentCount {
                    chunkedCounts[segmentLayout.range(index).lowerBound] = 1
                }
            } else {
                chunkedCounts[Int(Self.poisonPage)] = 1
            }
            self.metadataRefCounts = chunkedCounts
            self.metadataGenerations = PagedKVPageMetadata<UInt64>.chunkedRepeating(
                0, count: pageCount)
        } else {
            self.metadataRefCounts = .flat(counts)
            self.metadataGenerations = .flat([UInt64](repeating: 0, count: pageCount))
        }
    }

    deinit {
        // Parked backings die with the group; property observers do not run here.
        if retainedSegmentBytes != 0 {
            CBv2RetainedKVSegments.recordRetained(-retainedSegmentBytes)
        }
    }

    /// True when `page` is a page a sequence row can own. The poison page
    /// and out-of-range ids are not.
    func isAllocatable(_ page: Int32) -> Bool {
        segmentLayout?.isUsable(page)
            ?? (page != Self.poisonPage && page >= 0 && Int(page) < pageCount)
    }

    func currentHandle(_ page: Int32) -> PagedKVPageHandle {
        precondition(isAllocatable(page))
        return PagedKVPageHandle(
            group: key, page: page, generation: metadataGenerations[Int(page)])
    }

    func isValid(_ handle: PagedKVPageHandle) -> Bool {
        handle.group == key && isAllocatable(handle.page)
            && (segmentLayout.map { segments[$0.segmentIndex(page: handle.page)] != nil } ?? true)
            && metadataGenerations[Int(handle.page)] == handle.generation
    }

    private func freeContains(_ page: Int32) -> Bool {
        if let freePagesV2 { return freePagesV2.contains(page) }
        return freePages.contains(page)
    }

    private func freeRemove(_ page: Int32) {
        if freePagesV2 != nil {
            freePagesV2!.remove(page)
        } else {
            freePages.remove(page)
        }
    }

    private func freeMarkUncached(_ page: Int32) {
        if freePagesV2 != nil {
            freePagesV2!.markUncached(page)
        } else {
            freePages.markUncached(page)
        }
    }

    private func freeAddReleased(uncached: [Int32], cached: [Int32]) {
        if freePagesV2 != nil {
            freePagesV2!.addReleased(uncached: uncached, cached: cached)
        } else {
            freePages.addReleased(uncached: uncached, cached: cached)
        }
    }

    /// `hint`: the page this row layer allocated last, if any.
    func allocatePage(after hint: Int32? = nil, willReuse: (PagedKVPageHandle) -> Void) -> Int32 {
        let page: Int32
        if freePagesV2 != nil {
            guard let next = freePagesV2!.next(after: hint) else {
                preconditionFailure(
                    "[PagedKVPool] free list underflow for group \(key) — reservation accounting bug"
                )
            }
            page = next
        } else {
            guard let next = freePages.next(after: hint) else {
                preconditionFailure(
                    "[PagedKVPool] free list underflow for group \(key) — reservation accounting bug"
                )
            }
            page = next
        }
        precondition(
            isAllocatable(page),
            "[PagedKVPool] poison page escaped the free list for group \(key)")
        precondition(metadataRefCounts[Int(page)] == 0)
        // The prefix index is non-owning. Invalidate every alias while the
        // page still names its old generation, before it can be returned for
        // a write. The observer is internal/nonthrowing; it may only reorder
        // generation-valid zero-ref pages whose last aliases disappear.
        // This selected page stays queued until the callback returns, then is
        // removed explicitly below, so no half-allocation can escape.
        willReuse(currentHandle(page))
        freeRemove(page)
        let nextGeneration = metadataGenerations[Int(page)] &+ 1
        precondition(nextGeneration != 0, "page generation overflow in group \(key)")
        metadataGenerations[Int(page)] = nextGeneration
        metadataRefCounts[Int(page)] = 1
        pagesInUse += 1
        return page
    }

    /// Retain every handle after an all-or-nothing validation pass in the
    /// owning pool. A zero-ref cached page is resurrected from the middle of
    /// the free queue; an already-active page simply gains another owner.
    func retain(_ handle: PagedKVPageHandle) {
        precondition(isValid(handle))
        let index = Int(handle.page)
        if metadataRefCounts[index] == 0 {
            precondition(freeContains(handle.page))
            freeRemove(handle.page)
            pagesInUse += 1
        } else {
            precondition(!freeContains(handle.page))
        }
        metadataRefCounts[index] += 1
    }

    func reclassifyAsUncached(_ handle: PagedKVPageHandle) {
        guard isValid(handle) else { return }
        let index = Int(handle.page)
        guard metadataRefCounts[index] == 0, freeContains(handle.page) else { return }
        freeMarkUncached(handle.page)
    }

    /// Release in caller-supplied eviction order. vLLM frees a request's
    /// page tables tail-first; cached pages append in that same order so a
    /// branch suffix is reused before its more valuable ancestors. Uncached
    /// pages are reused before any cached page.
    func release<S: Sequence>(
        _ pages: S, isCached: (PagedKVPageHandle) -> Bool
    ) where S.Element == Int32 {
        var uncached: [Int32] = []
        var cached: [Int32] = []
        for page in pages {
            precondition(
                isAllocatable(page),
                "[PagedKVPool] free of the reserved poison page in group \(key) — a row "
                    + "should never have held it")
            let index = Int(page)
            precondition(
                metadataRefCounts[index] > 0, "double free of page \(page) in group \(key)")
            metadataRefCounts[index] -= 1
            guard metadataRefCounts[index] == 0 else { continue }
            precondition(!freeContains(page))
            pagesInUse -= 1
            if isCached(currentHandle(page)) {
                cached.append(page)
            } else {
                uncached.append(page)
            }
        }
        freeAddReleased(uncached: uncached, cached: cached)
    }

    /// Queue `page` for release at the end of a speculative transaction.
    /// The page keeps its refcount until the drain.
    func deferFree(_ page: Int32) {
        precondition(
            isAllocatable(page),
            "[PagedKVPool] deferred free of the reserved poison page in group \(key)")
        deferredFrees.append(page)
    }

    func drainDeferredFrees(isCached: (PagedKVPageHandle) -> Bool) {
        release(deferredFrees, isCached: isCached)
        deferredFrees.removeAll(keepingCapacity: true)
    }

    func segment(for page: Int32) -> PagedKVSegment {
        precondition(isAllocatable(page))
        guard let layout = segmentLayout, let segment = segments[layout.segmentIndex(page: page)]
        else {
            preconditionFailure("page has no committed segment")
        }
        return segment
    }

    struct GrowthPlan {
        let layout: PagedKVSegmentLayout
        let segmentIDs: [Int]
        let physicalBytes: Int
    }

    struct PreparedGrowth {
        let layout: PagedKVSegmentLayout
        let segments: [Int: PagedKVSegment]
        let refCounts: PagedKVPageMetadata<Int>
        let generations: PagedKVPageMetadata<UInt64>
        let freePages: PagedKVFreePages
        let freePagesV2: PagedKVFreePagesV2?
    }

    /// Metadata-only plan. Callers check aggregate bytes before materializing
    /// any candidate, then publish every group's replacement as one transaction.
    func planGrowth(usablePages: Int) throws -> GrowthPlan {
        precondition(segmentLayout != nil)
        let planned = try segmentLayout!.adding(
            usablePages: max(0, usablePages - committedUsablePages),
            excluding: Set(segments.keys))
        var physical = committedSegmentBytes
        for index in planned.segmentIDs {
            let (next, overflow) = physical.addingReportingOverflow(
                try planned.layout.allocationBytes(forSegment: index))
            guard !overflow else { throw CBv2CompleteCheckpointError.invalidManifest }
            physical = next
        }
        return GrowthPlan(
            layout: planned.layout, segmentIDs: planned.segmentIDs, physicalBytes: physical)
    }

    func prepareGrowth(
        _ plan: GrowthPlan, evaluate: (MLXArray) throws -> Void,
        admission: AdmissionV2? = nil, hostZeroed: Bool = false
    ) throws
        -> PreparedGrowth
    {
        var replacement = segments
        var counts = metadataRefCounts
        var versions = metadataGenerations
        var free = freePages
        var free2 = freePagesV2
        let appended = plan.layout.pageCount - pageCount
        if appended > 0 {
            counts.append(contentsOf: 0, count: appended)
            versions.append(contentsOf: 0, count: appended)
            if free2 != nil {
                free2!.extend(to: plan.layout)
            } else {
                free.extend(to: plan.layout)
            }
        }
        for index in plan.segmentIDs {
            let segment = try growthSegment(
                index: index, layout: plan.layout, evaluate: evaluate,
                admission: admission, hostZeroed: hostZeroed)
            replacement[index] = segment
            counts[segment.pages.lowerBound] = 1
            if free2 != nil {
                free2!.addFresh(segment.pages.dropFirst().lazy.map { Int32($0) })
            } else {
                free.addFresh(segment.pages.dropFirst().lazy.map { Int32($0) })
            }
        }
        return PreparedGrowth(
            layout: plan.layout, segments: replacement,
            refCounts: counts, generations: versions, freePages: free, freePagesV2: free2)
    }

    /// Only complete ownership swaps occur here. Preparation already performed
    /// all host/GPU allocation, so the pool can recheck its grant under lock.
    func installGrowth(_ prepared: PreparedGrowth) {
        segmentLayout = prepared.layout
        segments = prepared.segments
        metadataRefCounts = prepared.refCounts
        metadataGenerations = prepared.generations
        freePages = prepared.freePages
        freePagesV2 = prepared.freePagesV2
    }

    struct ImportPlan {
        let layout: PagedKVSegmentLayout
        let importedIDs: [Int]
        let sourceIDs: [Int]
        let growthIDs: [Int]
        let physicalBytes: Int
        let additionalReservedPages: Int
        let pages: [Int32]
    }

    struct PreparedImport {
        let growth: PreparedGrowth
        let pagesInUse: Int
        let pagesReserved: Int
    }

    /// Rebase only the staged M pages. Existing free backing supplies the
    /// remaining full-N promise before this planner creates any new segments.
    func planImport(
        _ source: CBv2PagedCheckpointStorage.Group,
        additionalReservedPages: Int
    ) throws -> ImportPlan {
        guard let current = segmentLayout,
            current.pageBytes == source.layout.pageBytes,
            current.maximumUsablePages == source.layout.maximumUsablePages,
            current.segmentTailPolicy == source.layout.segmentTailPolicy,
            current.tailQuantumPages == source.layout.tailQuantumPages,
            additionalReservedPages >= source.pages.count
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        let sourceIDs = source.segments.keys.sorted()
        let imported = try current.adding(
            usablePages: source.pages.count, excluding: Set(segments.keys))
        guard imported.segmentIDs.count == sourceIDs.count else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        var importedBytes = 0
        var pairs: [(old: Range<Int>, new: Range<Int>)] = []
        pairs.reserveCapacity(sourceIDs.count)
        for (old, new) in zip(sourceIDs, imported.segmentIDs) {
            let oldRange = source.layout.range(old)
            let newRange = imported.layout.range(new)
            guard oldRange.count == newRange.count else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
            importedBytes += source.segments[old]!.allocatedBytes
            pairs.append((oldRange, newRange))
        }
        // Fast path: source.pages is emitted in ascending segment/page order by
        // PagedCheckpointStorage. Validate and rebase it in one linear pass
        // without a full [Int32: Int32] page map; malformed or out-of-order
        // manifests fall back to the exact dictionary validation below.
        var rebased: [Int32]? = nil
        if !pairs.isEmpty || source.pages.isEmpty {
            var mapped: [Int32] = []
            mapped.reserveCapacity(source.pages.count)
            var pairIndex = 0
            var valid = true
            for page in source.pages {
                let old = Int(page)
                while pairIndex < pairs.count && old >= pairs[pairIndex].old.upperBound {
                    pairIndex += 1
                }
                guard pairIndex < pairs.count else {
                    valid = false
                    break
                }
                let pair = pairs[pairIndex]
                guard old > pair.old.lowerBound, old < pair.old.upperBound else {
                    valid = false
                    break
                }
                mapped.append(
                    Int32(old - pair.old.lowerBound + pair.new.lowerBound))
            }
            if valid { rebased = mapped }
        }
        let (promised, overflow) = pagesReserved.addingReportingOverflow(additionalReservedPages)
        guard !overflow else { throw CBv2CompleteCheckpointError.invalidManifest }
        let needed = max(0, promised - committedUsablePages - source.pages.count)
        let grown = try imported.layout.adding(
            usablePages: needed, excluding: Set(segments.keys).union(imported.segmentIDs))
        var physical = committedSegmentBytes + importedBytes
        for id in grown.segmentIDs {
            let (next, overflow) = physical.addingReportingOverflow(
                try grown.layout.allocationBytes(forSegment: id))
            guard !overflow else { throw CBv2CompleteCheckpointError.invalidManifest }
            physical = next
        }
        let pages: [Int32]
        if let rebased {
            pages = rebased
        } else {
            var pageMap: [Int32: Int32] = [:]
            for pair in pairs {
                for (oldPage, newPage) in zip(
                    pair.old.dropFirst(), pair.new.dropFirst())
                {
                    pageMap[Int32(oldPage)] = Int32(newPage)
                }
            }
            pages = try source.pages.map {
                guard let page = pageMap[$0] else {
                    throw CBv2CompleteCheckpointError.invalidManifest
                }
                return page
            }
        }
        return ImportPlan(
            layout: grown.layout, importedIDs: imported.segmentIDs, sourceIDs: sourceIDs,
            growthIDs: grown.segmentIDs, physicalBytes: physical,
            additionalReservedPages: additionalReservedPages,
            pages: pages)
    }

    /// All replacement dictionaries, tables and free queues are prepared
    /// before grant publication. Only missing suffix buffers allocate/evaluate.
    /// `hostZeroed` grows those suffix buffers like admission growth does
    /// (`PagedKVPoolConfig.hostZeroedSegments`): a VM-page-granular new
    /// segment wraps zero-fill-on-demand pages with no device fill, evaluator
    /// call or stream fence; any other keeps the device fill.
    func prepareImport(
        _ plan: ImportPlan, source: CBv2PagedCheckpointStorage.Group,
        evaluate: (MLXArray) throws -> Void,
        admission: AdmissionV2? = nil, hostZeroed: Bool = false
    ) throws -> PreparedImport {
        var replacement = segments
        var counts = metadataRefCounts
        var versions = metadataGenerations
        var free = freePages
        var free2 = freePagesV2
        let appended = plan.layout.pageCount - pageCount
        if appended > 0 {
            counts.append(contentsOf: 0, count: appended)
            versions.append(contentsOf: 0, count: appended)
            if free2 != nil {
                free2!.extend(to: plan.layout)
            } else {
                free.extend(to: plan.layout)
            }
        }
        for (old, new) in zip(plan.sourceIDs, plan.importedIDs) {
            replacement[new] = PagedKVSegment(
                rebasing: source.segments[old]!, index: new, layout: plan.layout)
            let range = plan.layout.range(new)
            counts[range.lowerBound] = 1
            for page in range.dropFirst() {
                precondition(counts[page] == 0)
                let next = versions[page] &+ 1
                guard next != 0 else { throw CBv2CompleteCheckpointError.invalidManifest }
                versions[page] = next
                counts[page] = 1
            }
        }
        for id in plan.growthIDs {
            let segment = try growthSegment(
                index: id, layout: plan.layout, evaluate: evaluate, admission: admission,
                hostZeroed: hostZeroed)
            replacement[id] = segment
            counts[segment.pages.lowerBound] = 1
            if free2 != nil {
                free2!.addFresh(segment.pages.dropFirst().lazy.map { Int32($0) })
            } else {
                free.addFresh(segment.pages.dropFirst().lazy.map { Int32($0) })
            }
        }
        return PreparedImport(
            growth: PreparedGrowth(
                layout: plan.layout, segments: replacement,
                refCounts: counts, generations: versions, freePages: free,
                freePagesV2: free2),
            pagesInUse: pagesInUse + plan.pages.count,
            pagesReserved: pagesReserved + plan.additionalReservedPages)
    }

    func installImport(_ prepared: PreparedImport) {
        installGrowth(prepared.growth)
        pagesInUse = prepared.pagesInUse
        pagesReserved = prepared.pagesReserved
    }

    /// Called only at the row-release host-sync boundary. Drop cached aliases
    /// before backing; generations survive retirement so reused page IDs cannot
    /// resurrect stale handles. Outstanding reservations retain enough free
    /// physical pages for every nonthrowing future write.
    func trimSegments(willRetire: (PagedKVPageHandle) -> Void) {
        var none = 0
        trimSegments(retainingUpTo: &none, willRetire: willRetire)
    }

    /// The backing `trimSegments` would retire now, without retiring it.
    var trimmableSegmentBytes: Int {
        guard segmentLayout != nil else { return 0 }
        var remaining = committedUsablePages
        var bytes = 0
        for index in segments.keys.sorted(by: >) {
            guard let segment = segments[index] else { continue }
            let usable = segment.pages.count - 1
            guard remaining - usable >= pagesReserved,
                segment.pages.dropFirst().allSatisfy({ metadataRefCounts[$0] == 0 })
            else { continue }
            remaining -= usable
            bytes += segment.allocatedBytes
        }
        return bytes
    }

    /// Same retirement, but parks backings that fit `budget` instead of
    /// dropping them. Returns true when any backing was dropped.
    @discardableResult
    func trimSegments(
        retainingUpTo budget: inout Int, willRetire: (PagedKVPageHandle) -> Void
    ) -> Bool {
        var noCachedBudget = 0
        return trimSegments(
            retainingUpTo: &budget, preservingCachedUpTo: &noCachedBudget,
            isCached: nil, willRetire: willRetire
        ).dropped
    }

    /// Same retirement, additionally keeping free segments that hold cached
    /// prefix pages committed up to `cachedBudget` (lowest segment index first
    /// so shared root segments survive ahead of newer suffixes).
    /// Returns whether any backing was dropped and the bytes of idle cached
    /// segments kept committed.
    @discardableResult
    func trimSegments(
        retainingUpTo budget: inout Int,
        preservingCachedUpTo cachedBudget: inout Int,
        isCached: ((PagedKVPageHandle) -> Bool)?,
        willRetire: (PagedKVPageHandle) -> Void
    ) -> (dropped: Bool, keptCachedBytes: Int) {
        guard segmentLayout != nil else { return (false, 0) }
        var remaining = committedUsablePages
        var dropped = false
        var keptCachedBytes = 0
        var preservedCachedIndices: Set<Int> = []

        if let isCached, cachedBudget > 0 {
            var trimmableCached: [(index: Int, usable: Int, bytes: Int)] = []
            var freeUsableAfterUncachedTrim = remaining
            for index in segments.keys.sorted(by: >) {
                guard let segment = segments[index] else { continue }
                let usable = segment.pages.count - 1
                let pages = segment.pages.dropFirst()
                guard pages.allSatisfy({ metadataRefCounts[$0] == 0 }) else { continue }
                if pages.contains(where: { isCached(currentHandle(Int32($0))) }) {
                    trimmableCached.append((index, usable, segment.allocatedBytes))
                } else if freeUsableAfterUncachedTrim - usable >= pagesReserved {
                    freeUsableAfterUncachedTrim -= usable
                }
            }
            var nonCachedRemaining =
                freeUsableAfterUncachedTrim - trimmableCached.reduce(0) { $0 + $1.usable }
            for entry in trimmableCached.reversed() {
                if nonCachedRemaining < pagesReserved {
                    // Already pinned by `pagesReserved` — keep without spending `cachedBudget`.
                    nonCachedRemaining += entry.usable
                    preservedCachedIndices.insert(entry.index)
                } else if entry.bytes <= cachedBudget {
                    cachedBudget -= entry.bytes
                    keptCachedBytes += entry.bytes
                    preservedCachedIndices.insert(entry.index)
                }
            }
            budget = max(0, budget - keptCachedBytes)
        }

        for index in segments.keys.sorted(by: >) {
            guard !preservedCachedIndices.contains(index),
                let segment = segments[index]
            else { continue }
            let usable = segment.pages.count - 1
            guard remaining - usable >= pagesReserved else { continue }
            let pages = segment.pages.dropFirst()
            guard pages.allSatisfy({ metadataRefCounts[$0] == 0 }) else { continue }
            for page in pages {
                let id = Int32(page)
                willRetire(currentHandle(id))
                freeRemove(id)
                let next = metadataGenerations[page] &+ 1
                precondition(next != 0, "page generation overflow")
                metadataGenerations[page] = next
            }
            segment.backing.invalidateCoverage()
            segments.removeValue(forKey: index)
            remaining -= usable
            if segment.allocatedBytes <= budget {
                budget -= segment.allocatedBytes
                retainedSegments[usable, default: []].append(segment)
                retainedSegmentBytes += segment.allocatedBytes
            } else {
                dropped = true
            }
        }
        return (dropped, keptCachedBytes)
    }

    func releaseRetainedSegments() {
        retainedSegments.removeAll()
        retainedSegmentBytes = 0
    }

    /// A parked backing of the same size class is reinstalled under the new
    /// range (no KV copy, fill or fence); otherwise allocate a new segment.
    /// Its stale pages are no different from recycled free pages: every read
    /// is bounded by a row's written length, and the poison page is never
    /// written.
    private func growthSegment(
        index: Int, layout: PagedKVSegmentLayout, evaluate: (MLXArray) throws -> Void,
        admission: AdmissionV2?, hostZeroed: Bool = false
    ) throws -> PagedKVSegment {
        let usable = layout.range(index).count - 1
        if let parked = retainedSegments[usable]?.popLast() {
            if retainedSegments[usable]?.isEmpty == true { retainedSegments[usable] = nil }
            retainedSegmentBytes -= parked.allocatedBytes
            // A backing covered by another admission is dropped, not reused.
            if admission.map({ parked.backing.belongs(to: $0) }) ?? true {
                let segment = PagedKVSegment(rebasing: parked, index: index, layout: layout)
                if let admission {
                    try segment.backing.cover(using: admission, bytes: segment.byteCount)
                }
                return segment
            }
        }
        return try PagedKVSegment(
            index: index, layout: layout, key: key, pageSize: pageSize,
            dtype: dtype, evaluate: evaluate, admission: admission, hostZeroed: hostZeroed)
    }

}
