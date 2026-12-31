// PagedSequenceKV.swift
//
// Per-sequence, per-layer KV state for the paged backend (WS-C).
//
// A `PagedSequenceKV` owns a page TABLE (`[Int32]` physical page ids into
// its group's slabs) plus its absolute position counter. There is no shared
// frontier: joining a batch adds an object, leaving drops it, and nothing a
// batchmate does can move this sequence's positions or evict its pages.
//
// Windowed layers use a RING of pages: token at absolute position `p` lives
// in table slot `(p / pageSize) % ringPages`, slot `p % pageSize`. That is a
// bijection onto `p % (ringPages * pageSize)`, i.e. the ring is a flat
// circular buffer of `ringPages * pageSize` TOKEN slots that happens to be
// paged. Eviction is therefore implicit overwrite keyed to absolute
// positions — the recent end always survives and no window masks over
// shared buffers exist. How far back that end reaches is
// `oldestValidPosition`, measured from the highest position ever WRITTEN
// rather than from the cursor: a rollback retreats the cursor, it does not
// un-write a slot.
//
// The ring is sized (`PagedKVPool.ringPageCount`) to cover the trailing
// window plus one speculative span (`CBv2PagedSpeculation
// .maxSpeculativeSpan`), so an MTP round overwrites only already-evicted
// slots. It does NOT carry a prefill-chunk term, and that is a PROPERTY OF
// THIS FILE, not a free choice made in the pool: both routes into the ring
// gather a chunk's window history BEFORE writing the chunk and concatenate
// the chunk tensor the caller already holds, so the widest range this row is
// ever asked for is `window - 1`. The serving route is
// `PagedLayerCache.prefillKV` calling `write` / `gatherRange` directly; the
// protocol route is this file's `update` (see there for who calls it). `maxWindowExposure` is where that promise is
// written down, and `PagedKVPool.ringPageCount` reads it — widen the
// exposure and the ring grows with it or the pool refuses to build.

import Foundation
import MLX

public final class PagedSequenceKV: CBv2SequenceKV, CBv2PagedSpeculativeRow, CBv2Qwen4IndexerRow {
    let pool: PagedKVPool
    let groupKey: PagedKVGroupKey
    /// Pool-issued monotonic identity (never reused, unlike a heap address).
    /// Device block-table caches fingerprint rows by (serial, tableVersion)
    /// so a new row can never alias a released one.
    let serial: UInt64
    /// Sliding window in tokens (nil == full attention).
    public let windowSize: Int?
    /// Ring capacity in pages for windowed layers (nil for full).
    let ringPages: Int?
    /// Worst-case pages this sequence may allocate (reserved at admission;
    /// the pool guarantees allocations up to this count cannot fail). A row
    /// created for its first tokens only grows it between steps
    /// (`PagedKVBackend.extendReservation`), never past `maxLength`'s pages.
    private(set) var reservedPages: Int
    /// Hard bound on `absoluteOffset` (from the request's maxLength).
    public let maxLength: Int
    /// Pages of this row's reservation whose charge was transferred to a
    /// shared-radix cache node on publication (or credited for a shared prefix
    /// adopted from the cache). Release unreserves `reservedPages - credit`.
    /// Zero on every ordinary row, preserving the parent byte-for-byte.
    private(set) var sharedPageCredit: Int = 0
    /// Token frontier through which this row's pages are shared with cache
    /// nodes or a fork. Rollback may not cross it, so a public rollback cannot
    /// overwrite an immutable shared page in place.
    private(set) var sharedPrefixProtectedThrough: Int = 0
    /// The prompt length the row was admitted with (`PagedKVBackend
    /// .makeSequenceState`); nil for rows made another way. Read only by
    /// Qwen4's charged prefill mirror, which holds the prompt and nothing more.
    public internal(set) var admittedPromptLength: Int?

    /// Physical page ids. Full: index == logical page. Windowed: index ==
    /// logical page % ringPages.
    private(set) var table: [Int32] = []
    /// Bumped whenever `table` changes — lets the layer cache reuse device
    /// block tables across steps that only append tokens within a page.
    private(set) var tableVersion: Int = 0
    private var selectedGatherPlanVersion = -1
    private var selectedGatherPlan: PagedSelectedGather.Plan?
    private var quantizedGatherPlanVersion = -1
    private var quantizedGatherPlan: (table: MLXArray, segmentIDs: [Int])?
    var gatherV2 = false {
        didSet {
            guard gatherV2 != oldValue else { return }
            selectedGatherPlan = nil
            selectedGatherPlanVersion = -1
            invalidateDevicePageTable()
            rebuildSegmentRefCounts()
        }
    }
    /// Expected O(1) per changed page. Rollback visits each removed page;
    /// membership changes require sorting the remaining segment IDs.
    private var segmentRefCounts: [Int: Int] = [:]
    private var sortedSegmentIDs: [Int] = []
    private var sortedSegmentIDsDirty = false
    /// Cached device page-table buffer and its valid prefix length in `table`.
    /// Rollbacks shrink `table` without invalidating the prefix, avoiding an
    /// full upload on rewind. Extension and COW still upload the whole table.
    private var devicePageTable: MLXArray?
    private var devicePageTableSyncedPrefix = 0

    public private(set) var absoluteOffset: Int = 0 {
        didSet { mutationGeneration &+= 1 }
    }
    /// Advances on every change of `absoluteOffset` (each write, rollback,
    /// fast-forward or restore), so a copy of the row's history taken at one
    /// generation (`PagedLayerCache`'s prefill mirror) is known current only
    /// while the generation is unchanged.
    public private(set) var mutationGeneration: UInt64 = 0
    /// Qwen4 QSA indexer sidecar. Same lifecycle as `CBv2FullSequenceKV`.
    public var qwen4IndexKeys: MLXArray?
    public var qwen4IndexTokenCount: Int?
    public var qwen4IndexPositionIds: MLXArray?
    public var qwen4PooledIndexKeys: MLXArray?
    public var qwen4PooledIndexBlocks: Int = 0
    /// Highest absolute position this row has ever WRITTEN. Equal to
    /// `absoluteOffset` for every row that never rolled back, and strictly
    /// greater afterwards: `rollback` retreats the cursor, it does not
    /// un-write the ring slots the rolled-back tokens landed in. Eviction is
    /// measured from here — see `oldestValidPosition`.
    private(set) var writtenHighWater: Int = 0
    /// Absolute position before which nothing was ever written here
    /// (nonzero only after `fastForward(to:)` for prefix-adopted rows).
    private(set) var baseOffset: Int = 0
    /// Absolute position through which this row's storage was adopted EXACT
    /// and must stay immutable: prefix reuse's `.frozenFullReplay` on an
    /// owning FULL layer. Zero for every ordinary row, and unreachable for
    /// windowed ones (`adoptFrozen` refuses them), so nothing about the ring
    /// changes.
    ///
    /// `absoluteOffset` still starts at the replay start C and advances
    /// through [C, M) exactly as a cold prefill would, so RoPE offsets,
    /// masks and `retainedCount` are untouched. What changes is that a write
    /// landing wholly below M does not touch storage.
    private(set) var frozenHighWater: Int = 0

    /// Absolute frontier as of `beginSpeculativeWrite()`; `nil` outside a
    /// speculative transaction. `rollback` may not cross it.
    private(set) var speculativeBase: Int?

    var nativeRecentOwner: PagedKVNativeRecentOwner?
    var quantizedConfirmedFrontier: Int?
    var retiredNativeRecentOwners: [PagedKVNativeRecentOwner] = []
    private var released = false
    var isReleased: Bool { released }
    private var immutableCopyScratch: CBv2CheckpointReservation?

    init(
        pool: PagedKVPool, kind: CBv2LayerKind, groupKey: PagedKVGroupKey,
        maxLength: Int, reservedPages: Int
    ) {
        self.pool = pool
        self.groupKey = groupKey
        self.serial = pool.nextRowSerial()
        switch kind.attention {
        case .full:
            self.windowSize = nil
            self.ringPages = nil
        case .slidingWindow(let window):
            self.windowSize = window
            self.ringPages = PagedKVPool.ringPageCount(window: window, config: pool.config)
        }
        self.maxLength = maxLength
        self.reservedPages = reservedPages
    }

    /// A borrowed cursor over `owner`'s pages for ONE window computed ahead of
    /// the verify pass that will decide whether it counts
    /// (`PagedLayerCache.speculativeWindowView`). It owns no page and no
    /// reservation: `owner.reserveAhead` already put every page it can write
    /// into the table copied here, so `ensurePage` never allocates through it,
    /// and dropping it has nothing to give back.
    private init(aheadOf owner: PagedSequenceKV, plan: PagedSelectedGather.Plan) {
        pool = owner.pool
        groupKey = owner.groupKey
        serial = owner.pool.nextRowSerial()
        windowSize = nil
        ringPages = nil
        maxLength = owner.maxLength
        // No allocation through a view: the table is already complete.
        reservedPages = owner.table.count
        isAheadView = true
        table = owner.table
        tableVersion = owner.tableVersion
        selectedGatherPlan = plan
        selectedGatherPlanVersion = owner.tableVersion
        absoluteOffset = owner.absoluteOffset
        writtenHighWater = owner.absoluteOffset
    }

    deinit {
        assert(
            released || isAheadView,
            "[PagedSequenceKV] leaked without release — pages still allocated")
    }

    // MARK: - One window ahead

    /// True only for `init(aheadOf:)` rows.
    private(set) var isAheadView = false

    /// Pages for `count` tokens past the frontier, allocated now and WITHOUT
    /// moving the cursor: the part of `reserveNativeWriteSlots` that the next
    /// window would do, one round early. It extends the same page plan and
    /// never goes past it: the pages must lie inside the reservation admission
    /// granted this row and inside its length bound, and the window in flight
    /// plus this one must fit the speculative headroom. A step-owned pool has
    /// no ticket for a window nobody planned, a row with frozen or copy-on-write
    /// storage may share its pages, and a ring would overwrite live history:
    /// all of those are refused before anything changes.
    ///
    /// The pages belong to this row like any other: the real window reuses them
    /// (`ensurePage` finds them in the table), a rollback frees them with the
    /// rejected tail, and `releaseStorage` frees what is left.
    func reserveAhead(count n: Int) -> PagedSequenceKV? {
        let size = pool.config.pageSize
        guard n > 0, !released, !isAheadView, !pool.usesStepOwnedAttention,
            groupKey.quantization == nil, !groupKey.isAsymmetric,
            windowSize == nil, ringPages == nil, baseOffset == 0, frozenHighWater == 0,
            immutableCopyScratch == nil, !pool.writeValidation.isFaulted,
            absoluteOffset > 0, absoluteOffset + n <= maxLength,
            (absoluteOffset + n - 1) / size < reservedPages,
            absoluteOffset + n - (speculativeBase ?? absoluteOffset) <= speculativeHeadroom
        else { return nil }
        for logical in (absoluteOffset / size) ... ((absoluteOffset + n - 1) / size) {
            _ = ensurePage(logicalPage: logical)
        }
        return PagedSequenceKV(aheadOf: self, plan: cachedSelectedGatherPlan())
    }

    /// Pure preflight check matching `reserveAhead(at:count:)` after pages up to
    /// `start - 1` have been written, so callers can avoid partial mutations.
    func canReserveAhead(at start: Int, count n: Int) -> Bool {
        let size = pool.config.pageSize
        return start >= absoluteOffset && n > 0 && !released && !isAheadView
            && !pool.usesStepOwnedAttention
            && groupKey.quantization == nil && !groupKey.isAsymmetric
            && windowSize == nil && ringPages == nil && baseOffset == 0 && frozenHighWater == 0
            && immutableCopyScratch == nil && !pool.writeValidation.isFaulted
            && absoluteOffset > 0 && start + n <= maxLength
            && (start + n - 1) / size < reservedPages
            && start + n - (speculativeBase ?? absoluteOffset) <= speculativeHeadroom
    }

    /// `reserveAhead` for a window that follows windows computed ahead
    /// themselves (a pair lead past its first attention layer): the pages for
    /// `[start, start + n)`, where `[absoluteOffset, start)` belongs to those
    /// earlier windows, whose pages are already in the table. The returned
    /// view's cursor is `start`. The same refusals as `reserveAhead`.
    func reserveAhead(at start: Int, count n: Int) -> PagedSequenceKV? {
        let size = pool.config.pageSize
        guard start > absoluteOffset, n > 0, !released, !isAheadView,
            !pool.usesStepOwnedAttention,
            groupKey.quantization == nil, !groupKey.isAsymmetric,
            windowSize == nil, ringPages == nil, baseOffset == 0, frozenHighWater == 0,
            immutableCopyScratch == nil, !pool.writeValidation.isFaulted,
            absoluteOffset > 0, start + n <= maxLength,
            (start + n - 1) / size < reservedPages,
            // Every position the window reads before its own is on a page.
            (start - 1) / size < table.count,
            start + n - (speculativeBase ?? absoluteOffset) <= speculativeHeadroom
        else { return nil }
        for logical in (start / size) ... ((start + n - 1) / size) {
            _ = ensurePage(logicalPage: logical)
        }
        let view = PagedSequenceKV(aheadOf: self, plan: cachedSelectedGatherPlan())
        view.absoluteOffset = start
        view.writtenHighWater = start
        return view
    }

    /// Whether `view` still describes the next `count` tokens of this row: same
    /// frontier, same pages. Pages the row added after the view was made (for
    /// windows further ahead, `reserveAhead(at:count:)`) do not matter: only
    /// the ones the view read and wrote, up to its cursor, must be the row's.
    func matchesAhead(_ view: PagedSequenceKV, count: Int) -> Bool {
        guard view.isAheadView, view.pool === pool, view.groupKey == groupKey, !released,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            immutableCopyScratch == nil, frozenHighWater == 0,
            view.absoluteOffset == absoluteOffset + count, view.absoluteOffset <= maxLength
        else { return false }
        if view.tableVersion == tableVersion { return view.table == table }
        let covered: Int = (view.absoluteOffset + pool.config.pageSize - 1) / pool.config.pageSize
        guard covered <= view.table.count, covered <= table.count else { return false }
        return view.table[0 ..< covered] == table[0 ..< covered]
    }

    /// Pages this row holds at most at its bound, `maxLength` (a windowed
    /// row's ring at most): what `PagedKVPool.pageDemand` charges for it.
    var pagesAtMaximumLength: Int {
        let pages = (maxLength + pool.config.pageSize - 1) / pool.config.pageSize
        return ringPages.map { min(pages, $0) } ?? pages
    }

    /// Transfer part of this row's reservation charge to a cache-owned node
    /// (or record a prefix credited by the cache on adoption). The pool
    /// reservation itself is conserved until release/eviction; this is only
    /// the row-side bookkeeping that keeps release balanced.
    func grantSharedPageCredit(_ pages: Int) {
        precondition(
            !released && pages >= 0 && sharedPageCredit + pages <= reservedPages,
            "[PagedSequenceKV] shared page credit \(pages) exceeds reservation")
        sharedPageCredit += pages
    }

    /// Raise the immutable shared-prefix floor after caching pages through a
    /// page-aligned token frontier. Writes above the frontier stay private;
    /// rollback into it is refused.
    func protectSharedPrefix(through tokenCount: Int) {
        guard !released, tokenCount > 0,
            tokenCount % pool.config.pageSize == 0, tokenCount <= maxLength
        else { return }
        sharedPrefixProtectedThrough = max(sharedPrefixProtectedThrough, tokenCount)
    }

    /// Raises the reservation once the pool reserved and backed the added
    /// pages (`PagedKVBackend.extendReservation`); never lowers it, never
    /// past the row's bound. Pages already allocated keep their places.
    func raiseReservedPages(to pages: Int) {
        precondition(
            !released && pages >= reservedPages && pages <= pagesAtMaximumLength,
            "[PagedSequenceKV] reservation of \(pages) pages outside \(reservedPages)...\(pagesAtMaximumLength)"
        )
        reservedPages = pages
    }

    // MARK: - CBv2SequenceKV

    /// Positions this row can still be asked to GATHER, ending at
    /// `absoluteOffset`.
    ///
    /// `min(written, window)` for a windowed row — the physically retained
    /// trailing window, phase-independent, and the same figure
    /// `CBv2WindowedSequenceKV.retainedCount` reports. It used to be
    /// `min(written, window - 1 + lastUpdateTokens)`, inflated after a bulk
    /// write because `update` gathered the chunk's attention view AFTER
    /// writing the chunk; that gather is now taken BEFORE the write, so the
    /// inflation has no remaining consumer and the ring no longer has to
    /// carry `maxPrefillChunk` to absorb it.
    ///
    /// NOTE that `update` still RETURNS more columns than this — up to
    /// `window - 1 + n` — because a chunk's earliest query must see its full
    /// window. That view is assembled, not gathered; contiguous windowed
    /// storage has the same relationship (`CBv2WindowedSequenceKV`'s header).
    public var retainedCount: Int {
        let written = absoluteOffset - baseOffset
        guard let window = windowSize else { return written }
        return min(written, Self.maxWindowExposure(window: window))
    }

    /// The widest range a windowed row of `window` can ask the ring for.
    ///
    /// THE definition, in one place, because two very different things read
    /// it: `retainedCount` above, and `PagedKVPool.ringPageCount`, which
    /// sizes the ring as `maxWindowExposure + maxSpeculativeSpan`. That is
    /// the mechanical coupling that keeps the 65-page ring honest — a change
    /// that re-widens what this row exposes cannot land without the ring
    /// growing to match, and `PagedKVPool.checkedRingPageCount` re-checks the
    /// relation at pool build.
    ///
    /// It is `window`, not `window - 1 + maxPrefillChunk`, ONLY because both
    /// write paths gather before they write. See the file header.
    static func maxWindowExposure(window: Int) -> Int { window }

    public var byteCount: Int {
        table.count * pool.group(groupKey).pageBytes
    }

    /// Append `keys`/`values` and return the KV a chunk of `n` queries
    /// attends: the pre-write window history followed by the chunk itself.
    ///
    /// WS-1.2, ROW HALF. The gather is taken BEFORE `write` for the same
    /// reason `PagedLayerCache.prefillKV` takes it before `row.write`, and
    /// for the same reason `CBv2WindowedSequenceKV.update` slices its ring
    /// before the slice-update: after the write the older part of the
    /// chunk's own window has been overwritten by the chunk's tail, and no
    /// gather order can recover it. Assembling it first is what holds the
    /// ring at `window + span` instead of `window - 1 + chunk + span`.
    ///
    /// Returns `[1, kvHeads, min(writtenBefore, window - 1) + n, headDim]`
    /// for a windowed row — WIDER than `retainedCount`, deliberately, so the
    /// chunk's earliest query still sees its whole window. The caller masks
    /// with `causal ∧ window`, exactly as on the contiguous backend.
    ///
    /// FULL rows keep the simple post-write gather: they overwrite nothing,
    /// so the read-after-write the fence already orders is exact.
    ///
    /// ## WHO CALLS THIS
    ///
    /// Not the serving path. `PagedLayerCache` never calls `row.update` — it
    /// calls `write` and `gatherRange` itself, because a frozen-replay row
    /// has to read its chunk half back out of the pages AFTER the cursor
    /// moves. This is the `CBv2SequenceKV` protocol-conformance path, and
    /// its callers are the tests and `PagedDecodeProfiler`.
    ///
    /// It is nonetheless the ROW HALF of the ring-sizing argument in this
    /// file's header and in `PagedKVPool.ringPageCount`, and it stays: a
    /// `CBv2SequenceKV` whose `update` gathered after writing would not be
    /// substitutable for the contiguous row, and the heavy row-level test
    /// coverage of ring behaviour runs through here.
    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if pool.refuseUnplannedAttentionMutation(
            "direct row update outside the cache ticket", dtype: groupKey.dtype)
        {
            return (keys, values)
        }
        guard !released else {
            pool.writeValidation.refuse(
                "write through a released paged row", expected: groupKey.dtype)
            return (keys, values)
        }
        guard pool.writeValidation.validate(keys: keys, values: values, expected: groupKey.dtype)
        else { return (keys, values) }
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey,
                rank: keys.ndim, batch: 1)
        else { return (keys, values) }
        var k = keys
        var v = values
        if k.ndim == 4 {
            precondition(k.dim(0) == 1, "per-sequence update requires batch dim 1")
            k = k.squeezed(axis: 0)
            v = v.squeezed(axis: 0)
        }
        guard let window = windowSize, k.dim(1) > 0 else {
            write(keys: k, values: v)
            return attendableViews()
        }
        // Pre-write history: at most `window - 1` positions, which is the
        // ONLY demand this path makes of the ring.
        let historyStart = max(baseOffset, absoluteOffset - (window - 1))
        let (historyKeys, historyValues) = gatherRange(
            start: historyStart, count: absoluteOffset - historyStart)
        write(keys: k, values: v)
        // The chunk lands in the slab under the native group dtype, so hand back the
        // values the slab will hold — otherwise this chunk is scored at a
        // precision no later decode over the same tokens can reproduce.
        let chunkKeys = k.expandedDimensions(axis: 0)
        let chunkValues = v.expandedDimensions(axis: 0)
        guard historyKeys.dim(2) > 0 else { return (chunkKeys, chunkValues) }
        return (
            concatenated([historyKeys, chunkKeys], axis: 2),
            concatenated([historyValues, chunkValues], axis: 2)
        )
    }

    public func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
        let (k, v) = attendableViews()
        return (k, v, absoluteOffset)
    }

    // MARK: - Speculative (MTP) transaction

    /// Positions this row can write past its confirmed frontier before a
    /// rollback would stop being value-exact.
    ///
    /// WINDOWED rows: the page ring aliases at `ringPages * pageSize`, which
    /// is strictly GREATER than `window` — `PagedKVPool.ringPageCount`
    /// reserves the window plus a speculative span (and must also cover a
    /// prefill chunk; see the caveat below). A write past the frontier
    /// therefore overwrites slots whose positions were `ringPages * pageSize`
    /// behind it: already evicted, outside every attendable window,
    /// unreachable by any later read. The slack between that alias distance
    /// and the window IS the headroom. Same argument as this file's header
    /// and as `pagedattention.metal` ("Windowed rings cannot alias: the
    /// overwritten slot held a position >= ring*S older than the query,
    /// outside every attendable window").
    ///
    /// This is the STATIC headroom, measured against `window`, and it is the
    /// formula frozen in `CBv2PagedSpeculativeRow`. It is now also the LIVE
    /// one: `retainedCount` is `min(written, window)` in every phase, so
    /// `guardSpeculativeSpan`'s two bounds coincide instead of the live one
    /// being the tighter of the pair. They are still checked separately —
    /// see there for why.
    ///
    /// FULL rows: no alias distance exists at all — every logical page owns
    /// its own table slot, and `rollback` frees the pages past the new
    /// frontier while every read stays bounded by `absoluteOffset`.
    public var speculativeHeadroom: Int {
        guard let window = windowSize, let ring = ringPages else { return .max }
        return ring * pool.config.pageSize - window
    }

    /// Eligibility is DERIVED from `speculativeHeadroom` — never from the
    /// attention kind.
    ///
    /// The gate this replaced was `windowSize == nil`, justified by a claim
    /// that the paged ring aliases within its window and so destroys the
    /// oldest in-window entries. That claim was false. It transplanted the
    /// CONTIGUOUS ring's problem (`CBv2WindowedSequenceKV` holds exactly
    /// `window` slots, so it genuinely aliases at `window` and genuinely
    /// needs data staging) onto the paged ring, which holds
    /// `ringPages * pageSize` slots — always at least a whole speculative
    /// span more than the window. Nothing a round overwrites is still
    /// readable, so the paged transaction is bookkeeping only: no staging
    /// buffer exists or is needed.
    ///
    /// Comparing against `CBv2PagedSpeculation.maxSpeculativeSpan` rather
    /// than against zero is what keeps the ring sizing and the MTP draft
    /// bound coupled: raise the span past what the ring reserves and rows go
    /// INELIGIBLE, instead of silently corrupting confirmed history.
    public var supportsSpeculativeWrites: Bool {
        (!pool.usesStepOwnedAttention || pool.nativeModelBinding?.supportsNativeMTP == true)
            && speculativeHeadroom >= CBv2PagedSpeculation.maxSpeculativeSpan
    }

    private weak var nativeSpeculationOwner: CBv2NativePagedMTPWork?

    public func beginSpeculativeWrite() {
        if pool.usesStepOwnedAttention {
            guard pool.nativeModelBinding?.supportsNativeMTP == true else {
                _ = pool.refuseUnplannedAttentionMutation(
                    "speculative row transactions", dtype: groupKey.dtype)
                return
            }
            guard let owner = CBv2NativePagedMTPWork.current, owner.authorizeBegin(self) else {
                _ = pool.refuseUnplannedAttentionMutation(
                    "unowned speculative row transaction", dtype: groupKey.dtype)
                return
            }
            nativeSpeculationOwner = owner
        }
        precondition(
            speculativeBase == nil,
            "[PagedSequenceKV] beginSpeculativeWrite while already armed")
        speculativeBase = absoluteOffset
    }

    public func commitSpeculativeWrite() {
        guard speculativeBase != nil else { return }
        if pool.usesStepOwnedAttention, nativeSpeculationOwner?.permitsFinalization(self) != true {
            nativeSpeculationOwner?.fail()
            _ = pool.refuseUnplannedAttentionMutation(
                "uncompleted speculative commit", dtype: groupKey.dtype)
            return
        }
        speculativeBase = nil
        nativeSpeculationOwner = nil
        // Pages `rollback` took out of the table were only QUEUED: the
        // round's gathers are lazy and still name those physical pages, so
        // handing them back before the round closes lets another row
        // allocate and rewrite them underneath a live capture. This is the
        // first moment no capture can reach them.
        pool.drainDeferredFrees()
    }

    /// Trap before a transaction writes further past its base than the ring
    /// can absorb.
    ///
    /// Two bounds. They evaluate to the same number today and are still
    /// written separately, because they answer different questions and are
    /// invalidated by different changes:
    ///
    ///  - STATIC: the span must fit the ring's slack over the window. This is
    ///    the eligibility bound, and a round already passed it at planning
    ///    time; it fires only for an over-long round.
    ///  - LIVE: the span must not reach the oldest position the row can still
    ///    be asked for. Writing position `p` destroys whatever held
    ///    `p - ringPages * pageSize`, so the round may not extend past
    ///    `absoluteOffset - retainedCount + ringPages * pageSize`. Under a
    ///    ring sized `window + span` this cannot fire; under an under-sized
    ///    one it fires HERE, naming the cause, instead of surfacing later as
    ///    a wrong-KV answer or as a bare "gather of evicted window range"
    ///    from `gatherRange`.
    ///
    /// The two coincide only because `retainedCount` is phase-independent
    /// (`min(written, window)`). It used to inflate to `window - 1 +
    /// lastUpdateTokens` after a bulk write, which left gemma-4 with 528
    /// tokens of margin at MTP time and 17 during a prefill chunk — two
    /// numbers nothing asserted, both by-products of chunk sizing. Anything
    /// that re-introduces a phase-dependent `retainedCount` splits them
    /// again, and this is where that shows up. Treat a violation here as a
    /// real defect, never as something slack can absorb.
    private func guardSpeculativeSpan(adding n: Int) {
        guard let base = speculativeBase else { return }
        let span = absoluteOffset + n - base
        precondition(
            span <= speculativeHeadroom,
            "[PagedSequenceKV] speculative span \(span) exceeds headroom "
                + "\(speculativeHeadroom) — rollback would not be value-exact")
        guard let ring = ringPages else { return }
        let ringTokens = ring * pool.config.pageSize
        let oldestAttendable = absoluteOffset - retainedCount
        precondition(
            absoluteOffset + n - ringTokens <= oldestAttendable,
            "[PagedSequenceKV] speculative write to \(absoluteOffset + n - 1) would evict "
                + "position \(absoluteOffset + n - 1 - ringTokens), still attendable from "
                + "\(retainedCount) plus the round. The ring holds "
                + "PagedSequenceKV.maxWindowExposure plus one speculative span and nothing "
                + "more — re-size the ring (PagedKVPool.ringPageCount) or shorten the round.")
    }

    public func rollback(_ n: Int) {
        if pool.usesStepOwnedAttention, speculativeBase != nil,
            nativeSpeculationOwner?.permitsFinalization(self) != true
        {
            nativeSpeculationOwner?.fail()
            _ = pool.refuseUnplannedAttentionMutation(
                "uncompleted speculative rollback", dtype: groupKey.dtype)
            return
        }
        precondition(n >= 0 && n <= absoluteOffset - baseOffset, "rollback past written tokens")
        precondition(
            absoluteOffset - n >= frozenHighWater,
            "rollback cannot cross the frozen high-water")
        precondition(
            absoluteOffset - n >= sharedPrefixProtectedThrough,
            "rollback cannot cross the protected shared prefix")
        if let base = speculativeBase {
            // Confirmed history is NOT recoverable by rewinding the counter:
            // the round's writes already overwrote the ring slots behind the
            // base, and a full row's pages past its frontier are queued for
            // release. Crossing the base would re-expose those slots as if
            // they still held their original positions.
            precondition(
                absoluteOffset - n >= base,
                "[PagedSequenceKV] rollback into confirmed history "
                    + "(\(absoluteOffset) - \(n) < speculative base \(base))")
        }
        guard n > 0 else { return }
        absoluteOffset -= n
        if ringPages == nil {
            // Full layer: release pages past the new frontier. Freed pages
            // may hold stale bytes; they are only ever re-read by their NEXT
            // owner after that owner writes them (all reads are bounded by
            // the owner's absoluteOffset), so no scrubbing pass is needed.
            let keepPages = (absoluteOffset + pool.config.pageSize - 1) / pool.config.pageSize
            if keepPages < table.count {
                if speculativeBase == nil {
                    pool.freePages(group: groupKey, pages: table[keepPages...].reversed())
                } else {
                    // Inside a round the release is DEFERRED to commit; see
                    // `commitSpeculativeWrite`. The pages stay out of the
                    // free list until then, so `ensurePage` will draw fresh
                    // ones — which cannot breach the reservation, because a
                    // transaction never writes after its rollback (the engine
                    // rolls back at finalize, EngineLoopV2+MTPFinalize).
                    pool.deferFreePages(
                        group: groupKey, pages: table[keepPages...].reversed())
                }
                if gatherV2 {
                    for page in table[keepPages...] { recordSegmentRefRemoved(page) }
                }
                table.removeSubrange(keepPages...)
                devicePageTableSyncedPrefix = min(devicePageTableSyncedPrefix, keepPages)
                tableVersion += 1
            }
        }
        // Windowed rings keep their pages; the rolled-back slots are
        // overwritten before they can re-enter any attendable range.
    }

    /// True when this row's backing storage can execute dynamic-tree sibling
    /// verification for an upcoming `tokens`-token verification window and
    /// compact the winning sibling branch via `promoteSiblingBranch(span:)`.
    /// Step-owned attention authorizes linear speculative writes separately;
    /// sibling promotion has no read/write ticket during finalization.
    /// Rejects quantized KV groups and rows whose live segments (plus any new
    /// pages that appending `tokens` may allocate) exceed
    /// `PagedLayerCache.modelAttentionMaximumBindings`.
    public func supportsSiblingVerification(appending tokens: Int) -> Bool {
        guard !pool.usesStepOwnedAttention, groupKey.quantization == nil else { return false }
        let group = pool.group(groupKey)
        guard let layout = group.segmentLayout else { return true }
        let pageSize = pool.config.pageSize
        let nextPages = (absoluteOffset + max(0, tokens) + pageSize - 1) / pageSize
        let effectivePages = ringPages.map { min(nextPages, $0) } ?? nextPages
        let extraPages = max(0, effectivePages - table.count)
        var segmentIDs = Set<Int>()
        segmentIDs.reserveCapacity(PagedLayerCache.modelAttentionMaximumBindings + 1)
        for page in table {
            segmentIDs.insert(layout.segmentIndex(page: page))
            if segmentIDs.count > PagedLayerCache.modelAttentionMaximumBindings {
                return false
            }
        }
        return segmentIDs.count + extraPages <= PagedLayerCache.modelAttentionMaximumBindings
    }

    /// Promote the sibling (last physical slot, `absoluteOffset - 1`) into its logical
    /// slot `pos + s` (`absoluteOffset - 1 - span`) in physical KV storage (SWA-wrap and
    /// segment-pool safe), then retreat `absoluteOffset` by `span` via `rollback(span)`.
    /// `span = k - s`: 1 for W=3, 2 for the W=4 root fork, 1 for the W=4 depth-1 fork.
    public func promoteSiblingBranch(span: Int) {
        precondition(
            groupKey.quantization == nil,
            "[PagedSequenceKV] promoteSiblingBranch(span:) is not supported on quantized KV groups (native recent buffer would be left stale)"
        )
        let srcPos = absoluteOffset - 1
        let dstPos = absoluteOffset - 1 - span
        precondition(
            span >= 1 && dstPos >= baseOffset && dstPos >= oldestValidPosition,
            "[PagedSequenceKV] promoteSiblingBranch underflow (\(absoluteOffset), span \(span), oldestValid \(oldestValidPosition))"
        )
        let (kSrc, vSrc) = gatherRange(start: srcPos, count: 1)
        let s = pool.config.pageSize
        let dstLogical = dstPos / s
        let dstPage = ringPages.map { table[dstLogical % $0] } ?? table[dstLogical]
        let dstSlot = dstPage * Int32(s) + Int32(dstPos % s)
        pool.writeTokens(
            group: groupKey, slots: [dstSlot],
            keys: kSrc.squeezed(axis: 0), values: vSrc.squeezed(axis: 0))
        rollback(span)
    }

    /// `DARKBLOOM_INKLING2_SIB_PROMOTE_BATCH` (default OFF; 1 = opt-in): promote every
    /// eligible row of one storage group with one gather and one write over
    /// all rows' slots (the same transfer kernels and bytes as the per-row
    /// path), instead of one gather and one write per row.
    private static let siblingPromotionBatchedFromEnvironment: Bool = CBv2MTPEnv.bool(
        "DARKBLOOM_INKLING2_SIB_PROMOTE_BATCH", default: false)
    @TaskLocal public static var siblingPromotionBatchedOverride: Bool? = nil
    public static var siblingPromotionBatched: Bool {
        siblingPromotionBatchedOverride ?? siblingPromotionBatchedFromEnvironment
    }

    /// `promoteSiblingBranch(span:)` for a set of rows. Rows that share a segmented,
    /// unquantized, symmetric group are copied together: all source slots are
    /// gathered in one dispatch per segment behind the group's write fence,
    /// then written to their destination slots; each row then rolls back `span`.
    /// Every other row takes the per-row path.
    public static func promoteSiblingBranch(rows: [any CBv2SequenceKV], span: Int) {
        guard siblingPromotionBatched else {
            for row in rows { row.promoteSiblingBranch(span: span) }
            return
        }
        var batches:
            [ObjectIdentifier: (pool: PagedKVPool, key: PagedKVGroupKey, rows: [PagedSequenceKV])] =
                [:]
        var order: [ObjectIdentifier] = []
        for row in rows {
            guard let paged = row as? PagedSequenceKV, paged.batchedPromotionEligible(span: span)
            else {
                row.promoteSiblingBranch(span: span)
                continue
            }
            let id = ObjectIdentifier(paged.pool.group(paged.groupKey))
            if batches[id] == nil {
                batches[id] = (paged.pool, paged.groupKey, [])
                order.append(id)
            }
            batches[id]!.rows.append(paged)
        }
        for id in order {
            let batch = batches[id]!
            if batch.rows.count == 1 {
                batch.rows[0].promoteSiblingBranch(span: span)
                continue
            }
            var sources: [Int32] = []
            var targets: [Int32] = []
            sources.reserveCapacity(batch.rows.count)
            targets.reserveCapacity(batch.rows.count)
            for row in batch.rows {
                let src = row.absoluteOffset - 1
                let dst = row.absoluteOffset - 1 - span
                sources.append(row.physicalSlot(position: src))
                targets.append(row.physicalSlot(position: dst))
            }
            let gathered = batch.pool.gatherSlots(group: batch.key, slots: sources)
            batch.pool.writeTokens(
                group: batch.key, slots: targets,
                keys: gathered[0].squeezed(axis: 0), values: gathered[1].squeezed(axis: 0))
            for row in batch.rows { row.rollback(span) }
        }
    }

    /// Synchronize (`eval`) every distinct storage group's `writeFence` for the
    /// given rows after in-place KV compaction (e.g. `promoteSiblingBranch`),
    /// ensuring compacted KV writes are visible before prefix-cache publication,
    /// checkpoint capture, or terminal release.
    public static func synchronizeWriteFences(rows: [any CBv2SequenceKV]) {
        var fences: [MLXArray] = []
        var seen = Set<ObjectIdentifier>()
        for row in rows {
            guard let paged = row as? PagedSequenceKV else { continue }
            let group = paged.pool.group(paged.groupKey)
            if seen.insert(ObjectIdentifier(group)).inserted {
                fences.append(group.writeFence)
            }
        }
        if !fences.isEmpty { eval(fences) }
    }

    /// Unquantized symmetric segmented row outside step-owned attention, whose
    /// promotion source and destination are resident (gatherRange's checks).
    func batchedPromotionEligible(span: Int) -> Bool {
        let dstPos = absoluteOffset - 1 - span
        return groupKey.quantization == nil && !groupKey.isAsymmetric
            && !pool.usesStepOwnedAttention
            && pool.group(groupKey).segmentLayout != nil
            && span >= 1 && dstPos >= baseOffset
            && dstPos >= oldestValidPosition
    }

    /// The pool slot (`page * pageSize + slot`) holding `position`.
    func physicalSlot(position: Int) -> Int32 {
        let s = pool.config.pageSize
        let logical = position / s
        let page = ringPages.map { table[logical % $0] } ?? table[logical]
        return page * Int32(s) + Int32(position % s)
    }

    // MARK: - Writes

    /// Append `keys`/`values` (`[kvHeads, n, headDim]`) at the current
    /// frontier via ONE in-place write-kernel dispatch. Never throws: the
    /// pool guarantees pages up to the admission-time reservation.
    ///
    /// CALLERS THAT BYPASS `update`/`PagedLayerCache` — today the kernel
    /// differential harness (`CBv2PagedKernelTests.Fixture.addRow`) and
    /// `PagedDecodeProfiler` — are bounded by `maxPrefillChunk` and nothing
    /// else. That is the ROW half of the ring's sizing
    /// (`PagedKVPool.ringPageCount`): a chunk longer than the ring would put
    /// two of its own tokens in one physical slot inside a single dispatch,
    /// with no ordering between them. They used to be bounded far more
    /// tightly, by `ringTokens - window + 1`, because a direct write left
    /// `retainedCount` inflated to `window - 1 + n`; it no longer does.
    /// (Prefix ADOPTION is not in this list: `PagedKVBackend
    /// .makeSequenceState(adopting:)` writes only FULL rows, behind
    /// `precondition(state.windowSize == nil)`, and its windowed half goes
    /// through `fastForward` plus engine replay.)
    func write(keys: MLXArray, values: MLXArray) {
        guard pool.writeValidation.validate(keys: keys, values: values, expected: groupKey.dtype)
        else { return }
        guard !released else {
            pool.writeValidation.refuse(
                "write through a released paged row", expected: groupKey.dtype)
            return
        }
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values,
                group: groupKey, rank: 3, batch: nil)
        else { return }
        let n = keys.dim(1)
        guard n > 0 else { return }
        guard pool.authorizeAttentionWrite(row: self, count: n) else { return }
        if absoluteOffset + n <= frozenHighWater {
            // Frozen replay (`adoptFrozen`): storage below M is the adopted
            // prefix and must stay byte-exact, so the cursor advances and
            // nothing is written.
            absoluteOffset += n
            writtenHighWater = max(writtenHighWater, absoluteOffset)
            return
        }
        precondition(
            absoluteOffset >= frozenHighWater,
            "frozen replay chunk crosses M (\(absoluteOffset) + \(n) vs \(frozenHighWater)) "
                + "— the plan's clampedChunk must split at M")
        precondition(
            absoluteOffset + n <= maxLength,
            "write past maxLength (\(absoluteOffset) + \(n) > \(maxLength))")
        if windowSize != nil {
            precondition(
                n <= pool.config.maxPrefillChunk,
                "windowed update of \(n) tokens exceeds maxPrefillChunk "
                    + "\(pool.config.maxPrefillChunk) — the ring cannot hold it")
        }
        guardSpeculativeSpan(adding: n)
        do { try prepareImmutableWrite(count: n) } catch {
            pool.writeValidation.record(error)
            return
        }
        let s = pool.config.pageSize

        // Physical destination (page * pageSize + slot) per token.
        var slots = [Int32]()
        slots.reserveCapacity(n)
        for i in 0 ..< n {
            let pos = absoluteOffset + i
            let physical = ensurePage(logicalPage: pos / s)
            slots.append(physical * Int32(s) + Int32(pos % s))
        }
        do { try appendNativeRecent(keys: keys, values: values) } catch {
            pool.writeValidation.record(error)
            return
        }
        pool.writeTokens(group: groupKey, slots: slots, keys: keys, values: values)

        absoluteOffset += n
        writtenHighWater = max(writtenHighWater, absoluteOffset)
    }

    /// `write`'s bookkeeping for a write several rows share (Qwen4 exact
    /// multirow attention): the same checks, page reservations and cursor
    /// advance `write` performs for `count` tokens, returning the physical
    /// slots instead of writing them; the caller writes every row's slots in
    /// one `pool.writeTokens`. Only plain native rows qualify (no frozen
    /// replay, window ring or quantized recent rows); nil, with nothing
    /// changed, otherwise. The caller validated the tensors' dtype and shape.
    func reserveNativeWriteSlots(count n: Int) -> [Int32]? {
        guard n > 0, !released, groupKey.quantization == nil, !groupKey.isAsymmetric,
            windowSize == nil, absoluteOffset >= frozenHighWater, !pool.usesStepOwnedAttention,
            absoluteOffset + n <= maxLength
        else { return nil }
        guard pool.authorizeAttentionWrite(row: self, count: n) else { return nil }
        guardSpeculativeSpan(adding: n)
        do { try prepareImmutableWrite(count: n) } catch {
            pool.writeValidation.record(error)
            return nil
        }
        let s = pool.config.pageSize
        var slots = [Int32]()
        slots.reserveCapacity(n)
        for i in 0 ..< n {
            let pos = absoluteOffset + i
            let physical = ensurePage(logicalPage: pos / s)
            slots.append(physical * Int32(s) + Int32(pos % s))
        }
        absoluteOffset += n
        writtenHighWater = max(writtenHighWater, absoluteOffset)
        return slots
    }

    /// `gatherRange`'s physical slots for a gather several rows share: the
    /// same checks and page walk, oldest to newest. Nil for rows `gatherRange`
    /// serves another way (quantized recent rows, window rings).
    func nativeGatherSlots(start: Int, count: Int) -> [Int32]? {
        guard count > 0, groupKey.quantization == nil, !groupKey.isAsymmetric,
            ringPages == nil, !pool.usesStepOwnedAttention,
            pool.authorizeAttentionRead(row: self, start: start, count: count)
        else { return nil }
        precondition(start >= baseOffset && start + count <= absoluteOffset)
        precondition(start >= oldestValidPosition, "gather of evicted range")
        let s = pool.config.pageSize
        var slots = [Int32]()
        slots.reserveCapacity(count)
        for position in start ..< start + count {
            slots.append(table[position / s] * Int32(s) + Int32(position % s))
        }
        return slots
    }

    /// Reserve the destination for ONE decode token and advance the
    /// frontier WITHOUT touching storage — the paged decode kernel writes
    /// the tile in place (fused write, see PagedAttentionKernel.decode).
    /// Host Int math only; never a device sync.
    func prepareDecodeWrite() -> (page: Int32, slot: Int) {
        if pool.refuseUnplannedAttentionMutation(
            "cursor-only fused decode writes", dtype: groupKey.dtype)
        {
            return (0, 0)
        }
        precondition(
            absoluteOffset + 1 <= maxLength,
            "write past maxLength (\(absoluteOffset) + 1 > \(maxLength))")
        precondition(
            absoluteOffset >= frozenHighWater, "decode write inside the frozen region")
        guardSpeculativeSpan(adding: 1)
        do { try prepareImmutableWrite(count: 1) } catch {
            pool.writeValidation.record(error)
            return (0, 0)
        }
        return commitDecodeWrite()
    }

    /// Caller has prepared the entire cohort's fallible writes.
    func commitDecodeWrite() -> (page: Int32, slot: Int) {
        let s = pool.config.pageSize
        let page = ensurePage(logicalPage: absoluteOffset / s)
        let slot = absoluteOffset % s
        absoluteOffset += 1
        writtenHighWater = max(writtenHighWater, absoluteOffset)
        return (page, slot)
    }

    private func ensurePage(logicalPage lp: Int) -> Int32 {
        let slotIndex: Int
        if let ring = ringPages {
            slotIndex = lp % ring
        } else {
            slotIndex = lp
        }
        while table.count <= slotIndex {
            precondition(
                table.count < reservedPages,
                "[PagedSequenceKV] allocation past reservation (\(reservedPages) pages) — "
                    + "admission accounting bug")
            let page = pool.allocatePage(group: groupKey, after: table.last)
            table.append(page)
            recordSegmentRefAdded(page)
            tableVersion += 1
        }
        return table[slotIndex]
    }

    private func recordSegmentRefAdded(_ page: Int32) {
        guard gatherV2, let layout = pool.group(groupKey).segmentLayout else { return }
        let segment = layout.segmentIndex(page: page)
        let count = (segmentRefCounts[segment] ?? 0) + 1
        segmentRefCounts[segment] = count
        if count == 1 { sortedSegmentIDsDirty = true }
    }

    private func recordSegmentRefRemoved(_ page: Int32) {
        guard gatherV2, let layout = pool.group(groupKey).segmentLayout else { return }
        let segment = layout.segmentIndex(page: page)
        guard let previous = segmentRefCounts[segment] else {
            preconditionFailure(
                "[PagedSequenceKV] segment refcount underflow for segment \(segment)")
        }
        if previous == 1 {
            segmentRefCounts.removeValue(forKey: segment)
            sortedSegmentIDsDirty = true
        } else {
            segmentRefCounts[segment] = previous - 1
        }
    }

    private func rebuildSegmentRefCounts() {
        segmentRefCounts.removeAll(keepingCapacity: true)
        sortedSegmentIDs.removeAll(keepingCapacity: true)
        sortedSegmentIDsDirty = false
        guard gatherV2, let layout = pool.group(groupKey).segmentLayout else { return }
        for page in table {
            segmentRefCounts[layout.segmentIndex(page: page), default: 0] += 1
        }
        if !segmentRefCounts.isEmpty {
            sortedSegmentIDs = segmentRefCounts.keys.sorted()
        }
    }

    private func invalidateDevicePageTable() {
        devicePageTable = nil
        devicePageTableSyncedPrefix = 0
        quantizedGatherPlan = nil
        quantizedGatherPlanVersion = -1
    }

    private func currentSegmentIDs() -> [Int] {
        if sortedSegmentIDsDirty {
            sortedSegmentIDs = segmentRefCounts.keys.sorted()
            sortedSegmentIDsDirty = false
        }
        return sortedSegmentIDs
    }

    private func ensureSelectedGatherPlan() -> PagedSelectedGather.Plan {
        if selectedGatherPlanVersion == tableVersion, let plan = selectedGatherPlan {
            return plan
        }
        if !gatherV2 {
            let plan = PagedSelectedGather.prepare(group: pool.group(groupKey), pages: table)
            selectedGatherPlan = plan
            selectedGatherPlanVersion = tableVersion
            return plan
        }
        let deviceTable: MLXArray
        if let existing = devicePageTable, devicePageTableSyncedPrefix == table.count,
            !table.isEmpty
        {
            deviceTable = existing
        } else {
            let uploaded = MLXArray(table)
            devicePageTable = uploaded
            devicePageTableSyncedPrefix = table.count
            deviceTable = uploaded
        }
        let plan = PagedSelectedGather.Plan(
            table: deviceTable, segmentIDs: currentSegmentIDs(), pageCount: table.count)
        selectedGatherPlan = plan
        selectedGatherPlanVersion = tableVersion
        return plan
    }

    func quantizedSelectedGatherPlan() -> (table: MLXArray, segmentIDs: [Int])? {
        let group = pool.group(groupKey)
        guard let layout = group.segmentLayout, !table.isEmpty else { return nil }
        if quantizedGatherPlanVersion == tableVersion, let plan = quantizedGatherPlan {
            return plan
        }
        guard table.allSatisfy(group.isAllocatable) else { return nil }
        let segmentIDs = Array(Set(table.map { layout.segmentIndex(page: $0) })).sorted()
        let deviceTable = MLXArray(table)
        let plan: (table: MLXArray, segmentIDs: [Int]) = (
            table: deviceTable, segmentIDs: segmentIDs
        )
        quantizedGatherPlan = plan
        quantizedGatherPlanVersion = tableVersion
        return plan
    }

    // MARK: - Reads

    /// Gathered `[1, kvHeads, retainedCount, headDim]` views over the
    /// attendable range, oldest to newest, in the pool dtype. The views
    /// are lazy reads of the live slabs — consume them within the current
    /// engine step and drop them: the slabs are mutated in place, so a
    /// stale unevaluated gather could observe recycled pages.
    ///
    /// PHASE-INDEPENDENT for a windowed row: `retainedCount` is
    /// `min(written, window)` whatever the row last did, so this can never
    /// out-run the ring and `snapshot()` is serviceable immediately after a
    /// full-size chunk write. It could not be, before the row half of WS-1.2:
    /// a `maxPrefillChunk` write left `retainedCount` at `window - 1 + chunk`
    /// and this tripped `gatherRange`'s eviction precondition on any ring
    /// sized for the window alone.
    func attendableViews() -> (keys: MLXArray, values: MLXArray) {
        let retained = retainedCount
        let start = absoluteOffset - retained
        return gatherRange(start: start, count: retained)
    }

    var supportsQwen4SelectedGather: Bool {
        !groupKey.isAsymmetric && !released && windowSize == nil && baseOffset == 0
            && frozenHighWater == 0
    }

    func gatherSelected(_ indices: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        precondition(supportsQwen4SelectedGather)
        if groupKey.quantization != nil {
            do {
                return try PagedQuantizedSelectedGather.gather(row: self, indices: indices)
            } catch {
                pool.writeValidation.record(error)
                let shape = [1, groupKey.kvHeads, indices.size, groupKey.headDim]
                return (
                    MLXArray.zeros(shape, dtype: groupKey.dtype),
                    MLXArray.zeros(shape, dtype: groupKey.dtype)
                )
            }
        }
        let group = pool.group(groupKey)
        let plan = ensureSelectedGatherPlan()
        return PagedSelectedGather.gather(
            group: group, plan: plan, indices: indices, length: absoluteOffset)
    }

    /// `gatherSelected(Qwen4ExpCompactQSA.tokenIndices(selected, queryOffset,
    /// keyTokens))` with the slots computed in the gather kernel
    /// (`PagedSelectedBlockGather`). Unquantized groups only.
    var supportsQwen4SelectedBlockGather: Bool {
        supportsQwen4SelectedGather && groupKey.quantization == nil
    }

    func gatherSelectedBlocks(_ selected: MLXArray, queryOffset: Int, keyTokens: Int)
        -> (keys: MLXArray, values: MLXArray)
    {
        precondition(supportsQwen4SelectedBlockGather)
        let group = pool.group(groupKey)
        let plan = ensureSelectedGatherPlan()
        if PagedJointSelectedGather.active, gatherV2, selected.ndim == 3,
            let rows = PagedJointSelectedGather.gather(
                group: group,
                requests: [jointGatherRequest(offset: queryOffset, keyTokens: keyTokens)],
                selected: selected, width: selected.dim(1), headsFirst: true)
        {
            return PagedSelectedBlockGather.keysAndValues(rows, views: true)
        }
        return PagedSelectedBlockGather.gather(
            group: group, plan: plan, selected: selected,
            queryOffset: queryOffset, keyTokens: keyTokens, length: absoluteOffset,
            vectorized: gatherV2)
    }

    func jointGatherRequest(offset: Int, keyTokens: Int) -> PagedJointSelectedGather.Request {
        .init(
            plan: ensureSelectedGatherPlan(), offset: offset, keyTokens: keyTokens,
            length: absoluteOffset)
    }

    /// Tests: the table version the selected-gather plan was built for (-1
    /// before the first selected gather) and its segments.
    var selectedGatherPlanForTesting: (version: Int, segmentIDs: [Int]?) {
        (selectedGatherPlanVersion, selectedGatherPlan?.segmentIDs)
    }

    /// Whether `gatherSelectedBlocks(_:queryOffset:keyTokens:into:)` can take
    /// `queries` queries of this row (`PagedSelectedBlockGather.accepts`).
    /// Checked before the write.
    func canGatherSelectedBlocks(queries: Int = 1, into batch: PagedSelectedBlockBatch) -> Bool {
        supportsQwen4SelectedBlockGather && (queries == 1 || gatherV2)
            && PagedSelectedBlockGather.accepts(
                group: pool.group(groupKey), batch: batch, queries: queries)
    }

    /// `gatherSelectedBlocks` of `1 ... 6` queries written into the next
    /// contiguous slots of `batch` (the same rows; Qwen4 A3B batched sparse
    /// rows). Returns the first slot.
    func gatherSelectedBlocks(
        _ selected: MLXArray, queryOffset: Int, keyTokens: Int,
        into batch: PagedSelectedBlockBatch, slotsPerThreadgroup: Int = 1
    ) -> Int {
        let queries = selected.ndim == 3 ? selected.dim(1) : 0
        precondition(canGatherSelectedBlocks(queries: queries, into: batch))
        let group = pool.group(groupKey)
        let plan = ensureSelectedGatherPlan()
        return PagedSelectedBlockGather.gather(
            group: group, plan: plan, selected: selected,
            queryOffset: queryOffset, keyTokens: keyTokens, length: absoluteOffset,
            into: batch, vectorized: gatherV2, slotsPerThreadgroup: slotsPerThreadgroup)
    }

    /// Oldest absolute position this row still physically holds.
    ///
    /// Same concept, same name, as `CBv2WindowedSequenceKV
    /// .oldestValidPosition` on the contiguous backend, and monotonically
    /// non-decreasing for the same reason: destroyed history can never be
    /// re-exposed. The paged ring holds exactly `ringPages * pageSize`
    /// tokens behind the highest position ever WRITTEN, so this is measured
    /// from `writtenHighWater`, never from `absoluteOffset`.
    ///
    /// THAT DISTINCTION IS THE WHOLE POINT. A rolled-back speculative round
    /// put real bytes in the slots of `[writtenHighWater - ringTokens,
    /// writtenHighWater)` before the cursor retreated; measuring from the
    /// retreated cursor calls the oldest `maxSpeculativeSpan` of those
    /// tokens live when they in fact hold the REJECTED draft's K/V, and a
    /// gather that reaches them returns it with no trap and no telemetry.
    /// No shipping caller reaches that band — the widest ask is
    /// `maxWindowExposure`, which the ring clears by a whole speculative
    /// span by construction (`PagedKVPool.ringPageCount`) — so this was
    /// never a wrong answer in the field. It is the difference between a
    /// guard that is exact and one that merely happens to be unreached, and
    /// the margin it was leaning on is 8 tokens.
    ///
    /// NOT the inverse of `retainedCount`, unlike on the contiguous row.
    /// `retainedCount` is the POLICY exposure (`min(written, window)`); this
    /// is PHYSICAL residency, which is `maxSpeculativeSpan` wider. Reads are
    /// bounded by the first and checked against the second.
    ///
    /// FULL rows evict nothing (every logical page owns a table slot), so
    /// the only floor is `baseOffset` — which also floors windowed rows that
    /// have not yet written a whole ring.
    var oldestValidPosition: Int {
        guard let ring = ringPages else { return baseOffset }
        return max(baseOffset, writtenHighWater - ring * pool.config.pageSize)
    }

    /// Gather an arbitrary written range (used by prefill fallback and
    /// snapshots). `start` is an absolute position.
    ///
    /// THE EVICTION GUARD IS A TOKEN TEST AND THAT IS CORRECT. Do not
    /// "harden" it into the page-span test `lpLast - lpFirst + 1 <=
    /// ringPages` that the loop below appears to want: the ring is a flat
    /// circular buffer of `ringPages * pageSize` TOKEN slots — position `p`
    /// lives at `(table[(p / pageSize) % ringPages], p % pageSize)`, a
    /// bijection onto `p % (ringPages * pageSize)` — so the page list built
    /// below always names the CANONICAL slot of every requested position.
    /// Nothing is ever mis-addressed; a read is exact iff every position in
    /// it is still resident, and the oldest one bounds the rest. That is
    /// this precondition, exactly: neither loose nor conservative.
    ///
    /// A legal range MAY therefore span `ringPages + 1` logical pages and
    /// repeat one physical page. That is the buffer WRAPPING, not aliasing.
    /// The two occurrences take disjoint slot ranges — `[start % pageSize,
    /// pageSize)` from the first, `[0, (start + count - 1) % pageSize]` from
    /// the last — and the guard is what forces them disjoint, by capping
    /// `count` at `ringPages * pageSize` (with `start + count <=
    /// absoluteOffset`, that puts the last slot strictly below the first).
    /// Refusing a `ringPages + 1` span would abort the daemon on reads that
    /// are byte-exact. `CBv2PagedGatherRangeGuardTests` pins both halves,
    /// including the 66-page / 1,026-token case at gemma-4 geometry.
    ///
    /// `views` (Qwen4's prompt-chunk gather): a segmented pool returns K and V
    /// as views of its one combined gather (`PagedKVPool.gather`).
    func gatherRange(start: Int, count: Int, views: Bool = false) -> (
        keys: MLXArray, values: MLXArray
    ) {
        guard pool.authorizeAttentionRead(row: self, start: start, count: count) else {
            return (
                MLXArray.zeros([1, groupKey.kvHeads, 0, groupKey.headDim], dtype: groupKey.dtype),
                MLXArray.zeros(
                    [1, groupKey.kvHeads, 0, groupKey.valueHeadDim], dtype: groupKey.dtype)
            )
        }
        guard count > 0 else {
            return pool.gather(group: groupKey, pages: [], firstSlot: 0, count: 0)
        }
        precondition(start >= baseOffset && start + count <= absoluteOffset)
        precondition(
            start >= oldestValidPosition,
            "gather of evicted range: \(start) is older than this row's oldest resident "
                + "position \(oldestValidPosition) (window \(windowSize ?? 0), ring "
                + "\(ringPages ?? 0) pages, written high water \(writtenHighWater), frontier "
                + "\(absoluteOffset))")
        if groupKey.quantization != nil, start + count > nativeRecentStart {
            let nativeStart = max(start, nativeRecentStart)
            if let native = nativeRecentRange(
                start: nativeStart, count: start + count - nativeStart)
            {
                let k = native.keys.expandedDimensions(axis: 0)
                let v = native.values.expandedDimensions(axis: 0)
                guard nativeStart > start else { return (k, v) }
                let older = gatherRange(start: start, count: nativeStart - start, views: views)
                return (
                    concatenated([older.keys, k], axis: 2),
                    concatenated([older.values, v], axis: 2)
                )
            }
        }
        if views, let covering = gatherRangeCovering(start: start, count: count) {
            return covering
        }
        let s = pool.config.pageSize
        let lpFirst = start / s
        let lpLast = (start + count - 1) / s
        var pages: [Int32] = []
        pages.reserveCapacity(lpLast - lpFirst + 1)
        for lp in lpFirst ... lpLast {
            let idx = ringPages.map { lp % $0 } ?? lp
            pages.append(table[idx])
        }
        return pool.gather(
            group: groupKey, pages: pages, firstSlot: start % s, count: count, views: views)
    }

    /// Whether `gatherRangeCovering` can read this row (any in-range span).
    var supportsRangeCovering: Bool {
        supportsQwen4SelectedGather && ringPages == nil && !pool.usesStepOwnedAttention
            && PagedCoveringRangeGather.accepts(group: pool.group(groupKey))
    }

    /// Cached `PagedSelectedGather.Plan` keyed by `tableVersion` so repeated
    /// decode/verify steps within the same page do not rebuild the page-table
    /// `MLXArray`.
    func cachedSelectedGatherPlan() -> PagedSelectedGather.Plan {
        let group = pool.group(groupKey)
        if selectedGatherPlanVersion != tableVersion || selectedGatherPlan == nil {
            selectedGatherPlan = PagedSelectedGather.prepare(group: group, pages: table)
            selectedGatherPlanVersion = tableVersion
        }
        return selectedGatherPlan!
    }

    /// `gatherRange(start:count:)` of a windowless, unquantized row of a
    /// segmented pool, read by `PagedCoveringRangeGather` (no zero-filled
    /// destination; K and V views of one output; the same rows, witness and
    /// fence). Nil, before any dispatch, where not covered (Qwen4 A3B dense
    /// decode reads, `PagedLayerCache.qwen4AttendDense`).
    func gatherRangeCovering(start: Int, count: Int) -> (keys: MLXArray, values: MLXArray)? {
        let group = pool.group(groupKey)
        guard count > 0, supportsRangeCovering,
            start >= baseOffset, start >= oldestValidPosition, start + count <= absoluteOffset
        else { return nil }
        let plan = ensureSelectedGatherPlan()
        return PagedCoveringRangeGather.gather(
            group: group, plan: plan, start: start, count: count,
            length: absoluteOffset)
    }

    /// Bytes `gatherRange` returns for `count` positions of an unquantized
    /// row (K `[1, kvHeads, count, headDim]` and V `[1, kvHeads, count,
    /// valueHeadDim]` in the group dtype), known before building the gather.
    /// Nil for a quantized row or on overflow.
    func gatheredByteCount(count: Int) -> Int? {
        guard groupKey.quantization == nil, count >= 0 else { return nil }
        var bytes = pool.group(groupKey).dtype.size
        for factor in [groupKey.kvHeads, count, groupKey.headDim + groupKey.valueHeadDim] {
            let (product, overflow) = bytes.multipliedReportingOverflow(by: factor)
            guard !overflow else { return nil }
            bytes = product
        }
        return bytes
    }

    /// Modular table length the decode kernel divides by to resolve a
    /// logical page to a physical one (`phys = table[logicalPage % len]`).
    ///
    /// WINDOWED rows MUST report the FULL ring length, never `table.count`.
    /// Pages are placed at `logicalPage % ringPages` (`ensurePage`), but the
    /// physical table is grown LAZILY only up to the slots the writes/replay
    /// touched. A prefix-adopted row (`fastForward` then a trailing replay
    /// that covers less than the ring) can leave `table.count < ringPages`;
    /// feeding that as the divisor makes the kernel wrap at the wrong length
    /// and alias the WRONG physical pages during decode. The ring length is
    /// the divisor the writes used, so it is the only correct divisor.
    /// Every position the decode actually attends was written, so its ring
    /// slot (`< table.count`) is allocated — the larger divisor never indexes
    /// an unallocated slot.
    ///
    /// FULL rows keep `table.count` (identity modulo: `table.count` already
    /// exceeds every logical page a full row can reach).
    var decodeTableLength: Int { ringPages ?? table.count }

    /// This row's `seqinfo` entry for a decode dispatch attending `range`.
    ///
    /// The only supported way to build one from a row: it is what stops a
    /// caller reaching for `table.count`, which is the divergence that
    /// motivated `decodeTableLength` and which the profiler had.
    /// `attendRange` is a parameter rather than `decodeAttendRange` because
    /// MTP rectangular verification attends a column BEHIND the frontier.
    func seqInfoRow(
        attending range: (start: Int, length: Int),
        writeTarget: (page: Int32, slot: Int)? = nil
    ) -> PagedAttentionKernel.SeqInfoRow {
        PagedAttentionKernel.SeqInfoRow(
            attendStart: range.start,
            attendLength: range.length,
            tableLength: decodeTableLength,
            writePage: writeTarget?.page ?? 0,
            writeSlot: writeTarget?.slot ?? 0)
    }

    /// Kernel-facing row descriptor for decode: the absolute range the
    /// current query may attend to, plus the (modular) table length.
    /// All plain Swift Int math — never a device sync.
    var decodeAttendRange: (start: Int, length: Int) {
        let qPos = absoluteOffset - 1
        precondition(qPos >= baseOffset, "decode before any token was written")
        var start = baseOffset
        if let window = windowSize {
            start = max(start, qPos - window + 1)
        }
        return (start, qPos - start + 1)
    }

    // MARK: - Lifecycle

    /// Advance the position counter without writing storage. Only valid on
    /// a fresh WINDOWED state during prefix-cache adoption: the engine
    /// recomputes the trailing window tokens for windowed layers, and those
    /// recomputed tokens must land at their true absolute positions.
    public func fastForward(to offset: Int) {
        if pool.refuseUnplannedAttentionMutation(
            "unpriced prefix fast-forward", dtype: groupKey.dtype)
        {
            return
        }
        precondition(windowSize != nil, "fastForward is only for windowed layers")
        precondition(
            table.isEmpty && absoluteOffset == 0 && baseOffset == 0,
            "fastForward requires a fresh state")
        precondition(offset >= 0 && offset <= maxLength)
        absoluteOffset = offset
        baseOffset = offset
        writtenHighWater = offset
    }

    // MARK: - Page-native prefix sharing

    /// Opt-in, same-pool snapshots include partial pages. Every future write
    /// through this row first makes shared destination pages private.
    func immutableSnapshot(through count: Int) throws -> PagedImmutableSnapshot {
        guard !released, windowSize == nil, baseOffset == 0, frozenHighWater == 0,
            groupKey.quantization == nil,
            !pool.usesStepOwnedAttention
                || (pool.glm5NextPayloadBinding != nil
                    && pool.activeAttentionWork == nil
                    && pool.attentionWorkOwners.values.allSatisfy({ $0.completed })),
            count >= 0, count <= absoluteOffset,
            speculativeBase.map({ count <= $0 }) ?? true
        else { throw PagedImmutableSnapshotError.ineligible }
        try enableImmutableCopyOnWrite()
        let pages = count == 0 ? 0 : (count - 1) / pool.config.pageSize + 1
        let handles = table.prefix(pages).map { pool.currentHandle(group: groupKey, page: $0) }
        guard handles.count == pages else { throw PagedImmutableSnapshotError.ineligible }
        return try PagedImmutableSnapshot(
            pool: pool, group: groupKey, handles: handles, tokenCount: count)
    }

    func adoptImmutableSnapshot(_ snapshot: PagedImmutableSnapshot) throws {
        guard !released, windowSize == nil, baseOffset == 0, table.isEmpty,
            absoluteOffset == 0, snapshot.pool === pool, snapshot.group == groupKey,
            snapshot.tokenCount <= maxLength, snapshot.handles.count <= reservedPages,
            snapshot.handles.allSatisfy({ pool.isValid($0) })
        else { throw PagedImmutableSnapshotError.ineligible }
        try enableImmutableCopyOnWrite()
        guard pool.retainPages(snapshot.handles) else { throw PagedImmutableSnapshotError.stale }
        table = snapshot.handles.map(\.page)
        rebuildSegmentRefCounts()
        invalidateDevicePageTable()
        tableVersion += 1
        absoluteOffset = snapshot.tokenCount
        writtenHighWater = snapshot.tokenCount
    }

    private func enableImmutableCopyOnWrite() throws {
        guard immutableCopyScratch == nil else { return }
        guard groupKey.quantization == nil,
            !pool.usesStepOwnedAttention || pool.glm5NextPayloadBinding != nil,
            pool.config.segmentSizeBytes != nil,
            let admission = pool.memoryAdmission
        else { throw PagedImmutableSnapshotError.ineligible }
        immutableCopyScratch = try admission.reserveTransient(
            bytes: pool.immutableCopyScratchBytes(group: groupKey))
        // GLM's destination-page promises belong to the consuming step, not
        // the row: retiring the row must not refund an in-flight clone.
    }

    struct ImmutablePageCopy {
        let logicalPage: Int
        let source: PagedKVPageHandle
        let initializedTokens: Int
    }

    /// Metadata only, shared by planning and mutation so the paid destinations
    /// match the exact shared pages touched by this write (including rewinds).
    func immutableCopiesForWrite(count: Int) throws -> [ImmutablePageCopy] {
        guard !released, count >= 0, count <= maxLength - absoluteOffset else {
            throw PagedImmutableSnapshotError.ineligible
        }
        guard immutableCopyScratch != nil, count > 0 else { return [] }
        let size = pool.config.pageSize
        var copies: [ImmutablePageCopy] = []
        for logical in (absoluteOffset / size) ... ((absoluteOffset + count - 1) / size) {
            guard logical < table.count else { continue }
            let old = pool.currentHandle(group: groupKey, page: table[logical])
            guard (pool.refCount(for: old) ?? 0) > 1 else { continue }
            let initialized = max(0, min(size, absoluteOffset - logical * size))
            copies.append(.init(logicalPage: logical, source: old, initializedTokens: initialized))
        }
        return copies
    }

    struct RectangularCopyPlan {
        private var remaining: [PagedKVPageHandle: Int] = [:]
        private(set) var copies = 0

        mutating func needsCopy(_ source: PagedKVPageHandle, references: Int?) throws -> Bool {
            guard let count = remaining[source] ?? references, count > 0 else {
                throw PagedImmutableSnapshotError.stale
            }
            // Only the final writer with no outside reader can keep the original.
            remaining[source] = count - 1
            if count == 1 { return false }
            copies += 1
            return true
        }
    }

    /// Copy shared pages before publishing any replacement or advancing a cursor.
    static func stageRectangularWrites(
        _ rows: [PagedSequenceKV], columns: Int, beforeReservation: ((Int) throws -> Void)?
    ) throws {
        guard let first = rows.first else { throw PagedImmutableSnapshotError.ineligible }
        let pool = first.pool
        guard
            !pool.refuseUnplannedAttentionMutation(
                "cursor-only fused decode writes", dtype: first.groupKey.dtype)
        else { throw PagedImmutableSnapshotError.ineligible }
        var staged: [(PagedSequenceKV, ImmutablePageCopy, Int32)] = []
        let group = pool.group(first.groupKey)
        var plan = RectangularCopyPlan()
        var copies: [Int: [ImmutablePageCopy]] = [:]
        for (index, row) in rows.enumerated() {
            guard row.pool === pool, row.groupKey == first.groupKey else {
                throw PagedImmutableSnapshotError.ineligible
            }
            for copy in try row.immutableCopiesForWrite(count: columns) {
                if try plan.needsCopy(copy.source, references: pool.refCount(for: copy.source)) {
                    copies[index, default: []].append(copy)
                }
            }
        }
        guard plan.copies == 0 || plan.copies <= group.freeList.count else {
            throw PagedImmutableSnapshotError.ineligible
        }
        let fence = group.writeFence
        do {
            for (index, row) in rows.enumerated() {
                try beforeReservation?(index)
                for copy in copies[index] ?? [] {
                    let page = try pool.cloneImmutablePage(
                        copy.source, initializedTokens: copy.initializedTokens)
                    staged.append((row, copy, page))
                }
                try pool.writeValidation.check()
            }
        } catch {
            for (row, _, page) in staged { pool.freePages(group: row.groupKey, pages: [page]) }
            group.writeFence = fence
            throw error
        }
        for (row, copy, page) in staged {
            row.installReplacement(copy, page: page, deferred: false)
        }
    }

    private func prepareImmutableWrite(count: Int) throws {
        for copy in try immutableCopiesForWrite(count: count) {
            let deferred: Bool
            let replacement: Int32
            if pool.usesStepOwnedAttention {
                guard let binding = pool.glm5NextPayloadBinding, let work = pool.activeAttentionWork
                else {
                    throw PagedImmutableSnapshotError.ineligible
                }
                replacement = try binding.clonePage(copy, row: self, work: work)
                deferred = true
            } else {
                replacement = try pool.cloneImmutablePage(
                    copy.source, initializedTokens: copy.initializedTokens)
                deferred = false
            }
            installReplacement(copy, page: replacement, deferred: deferred)
        }
    }

    private func installReplacement(
        _ copy: ImmutablePageCopy, page replacement: Int32, deferred: Bool
    ) {
        let oldPage = table[copy.logicalPage]
        table[copy.logicalPage] = replacement
        recordSegmentRefRemoved(oldPage)
        recordSegmentRefAdded(replacement)
        devicePageTableSyncedPrefix = min(devicePageTableSyncedPrefix, copy.logicalPage)
        tableVersion += 1
        if !deferred { pool.freePages(group: groupKey, pages: [copy.source.page]) }
    }

    /// Generation-checked handles for an immutable, page-aligned range of a
    /// FULL row. Publication never exposes a partial frontier page: an adopter
    /// must be able to append without copy-on-write.
    func prefixPageHandles(tokens range: Range<Int>) -> [PagedKVPageHandle]? {
        guard windowSize == nil, !released else { return nil }
        let pageSize = pool.config.pageSize
        guard range.lowerBound >= 0, range.upperBound <= writtenHighWater,
            range.lowerBound % pageSize == 0, range.upperBound % pageSize == 0
        else { return nil }
        let pageRange = (range.lowerBound / pageSize) ..< (range.upperBound / pageSize)
        guard pageRange.upperBound <= table.count else { return nil }
        return table[pageRange].map {
            pool.currentHandle(group: groupKey, page: $0)
        }
    }

    /// Segment page counts built before entering `PagedKVGrant.publish`, so
    /// publication installs the row's segment metadata as a pure ownership
    /// swap instead of rescanning `table` under the grant lock.
    struct PreparedSegmentRefCounts {
        fileprivate let counts: [Int: Int]
        fileprivate let sortedIDs: [Int]

        init(pages: [Int32], layout: PagedKVSegmentLayout) {
            var counts: [Int: Int] = [:]
            for page in pages {
                counts[layout.segmentIndex(page: page), default: 0] += 1
            }
            self.counts = counts
            self.sortedIDs = counts.isEmpty ? [] : counts.keys.sorted()
        }
    }

    private func installSegmentRefCounts(_ prepared: PreparedSegmentRefCounts) {
        segmentRefCounts = prepared.counts
        sortedSegmentIDs = prepared.sortedIDs
        sortedSegmentIDsDirty = false
    }

    /// Install pages whose retains were acquired transactionally by the pool.
    /// FULL rows only; the row takes ownership of exactly one reference per
    /// handle and releases it through the normal table lifecycle.
    func adoptSharedPages(
        _ handles: [PagedKVPageHandle], storedThrough: Int, cursor: Int,
        frozenThrough: Int, sharedReservationCredit: Int = 0,
        protectSharedPrefixThrough: Int? = nil
    ) {
        precondition(windowSize == nil, "shared-page adoption is full-attention only")
        precondition(
            table.isEmpty && absoluteOffset == 0 && baseOffset == 0,
            "shared-page adoption requires a fresh row")
        let pageSize = pool.config.pageSize
        precondition(storedThrough == handles.count * pageSize)
        precondition(storedThrough <= maxLength && handles.count <= reservedPages)
        precondition(cursor >= 0 && cursor <= storedThrough)
        precondition(frozenThrough == 0 || frozenThrough == storedThrough)
        precondition(frozenThrough == 0 ? cursor == storedThrough : cursor <= frozenThrough)
        precondition(
            protectSharedPrefixThrough.map { $0 > 0 && $0 <= storedThrough } ?? true)
        for handle in handles {
            precondition(handle.group == groupKey && pool.isValid(handle))
        }
        precondition(
            sharedReservationCredit >= 0
                && sharedReservationCredit <= reservedPages)
        table = handles.map(\.page)
        rebuildSegmentRefCounts()
        invalidateDevicePageTable()
        tableVersion += 1
        absoluteOffset = cursor
        writtenHighWater = storedThrough
        frozenHighWater = frozenThrough
        if let protectSharedPrefixThrough {
            sharedPrefixProtectedThrough = max(
                sharedPrefixProtectedThrough, protectSharedPrefixThrough)
        }
        if sharedReservationCredit > 0 {
            grantSharedPageCredit(sharedReservationCredit)
        }
    }

    /// Imported pages have one exclusive owner. Their final page may be
    /// partial; appending at M cannot mutate another row's prefix. The table
    /// was prepared before publication and is moved here without mapping.
    func adoptExclusiveCheckpointPages(
        _ pages: [Int32], storedThrough: Int,
        segmentRefs: PreparedSegmentRefCounts? = nil
    ) {
        precondition(windowSize == nil && !released)
        precondition(table.isEmpty && absoluteOffset == 0 && baseOffset == 0)
        precondition(storedThrough > 0 && storedThrough <= maxLength)
        precondition(pages.count == (storedThrough - 1) / pool.config.pageSize + 1)
        precondition(pages.count <= reservedPages)
        table = pages
        if let segmentRefs, gatherV2 {
            installSegmentRefCounts(segmentRefs)
        } else {
            rebuildSegmentRefCounts()
        }
        invalidateDevicePageTable()
        tableVersion += 1
        absoluteOffset = storedThrough
        writtenHighWater = storedThrough
    }

    /// A private complete-checkpoint ring was filled at its absolute slots.
    /// Only [retainedStart, storedThrough) is initialized history; speculative
    /// margin and earlier slots must never be exposed by cursor rollback.
    func adoptHistoricalWindowPages(
        _ pages: [Int32], retainedStart: Int, storedThrough: Int,
        segmentRefs: PreparedSegmentRefCounts? = nil
    ) {
        precondition(windowSize != nil && !released)
        precondition(table.isEmpty && absoluteOffset == 0 && baseOffset == 0)
        precondition(storedThrough > 0 && storedThrough <= maxLength)
        precondition(retainedStart == max(0, storedThrough - windowSize!))
        precondition(pages.count == reservedPages && pages.count <= ringPages!)
        table = pages
        if let segmentRefs, gatherV2 {
            installSegmentRefCounts(segmentRefs)
        } else {
            rebuildSegmentRefCounts()
        }
        invalidateDevicePageTable()
        tableVersion += 1
        baseOffset = retainedStart
        absoluteOffset = storedThrough
        writtenHighWater = storedThrough
    }

    /// A row prepared off-lock but never published owns no pages/reservation.
    func discardUninstalledCheckpointRow() {
        precondition(table.isEmpty && absoluteOffset == 0 && !released)
        released = true
    }

    /// Adopt `[0, M)` as immutable storage with the logical cursor at C.
    /// FULL rows only; call once, on a fresh row, before anything else.
    /// `keys`/`values` are `[kvHeads, M, headDim]`.
    ///
    /// Prefix reuse's `.frozenFullReplay` (WS-4.1): the matched prefix is
    /// exact cached K/V, but the replay range `[C, M)` has to run through the
    /// model anyway so the SLIDING layers rebuild their windows. Replaying it
    /// through an ordinary row would overwrite the exact full-attention K/V
    /// with projections computed from sliding rows that do not have their
    /// windows yet. `frozenHighWater` makes those writes cursor-only.
    ///
    /// Windowed rows are refused outright, so nothing here interacts with the
    /// ring: `ringPages` is nil for every row that can reach this.
    func adoptFrozen(keys: MLXArray, values: MLXArray, replayStart: Int) {
        if pool.refuseUnplannedAttentionMutation("unpriced prefix adoption", dtype: groupKey.dtype)
        {
            return
        }
        precondition(windowSize == nil, "frozen adoption is only for full-attention rows")
        precondition(
            table.isEmpty && absoluteOffset == 0 && baseOffset == 0,
            "frozen adoption requires a fresh row")
        let m = keys.dim(1)
        precondition(replayStart >= 0 && replayStart <= m, "frozen adoption needs 0 <= C <= M")
        write(keys: keys, values: values)
        frozenHighWater = m
        absoluteOffset = replayStart
    }

    /// Return every page to the pool and release the reservation.
    /// O(pages) metadata, no device work. Idempotent.
    ///
    /// RECYCLE INVARIANT: the freed pages may be handed to a new row whose
    /// bulk writes have no graph edge to THIS row's in-flight reads (the
    /// no-write kernel variants and gathers consume fences but never
    /// advance them). Callers must therefore only release a row after its
    /// last consuming step has been host-synced (the engine's finalize
    /// discipline — releases happen on the engine thread between steps).
    /// A release-without-host-sync fast path would race silently.
    func releaseStorage() {
        precondition(!isAheadView, "[PagedSequenceKV] a borrowed view owns no storage")
        guard !released else { return }
        released = true
        nativeRecentOwner = nil
        retiredNativeRecentOwners.removeAll()
        if speculativeBase != nil {
            // Released mid-round: the row finished in flight, so the deferred
            // release fence tears it down and `commitSpeculativeWrite` never
            // runs. Draining here is what keeps its queued pages from being
            // orphaned, and it is safe under the RECYCLE INVARIANT above —
            // releases only happen between host-synced steps, so no lazy
            // capture can still name a queued page.
            speculativeBase = nil
            pool.drainDeferredFrees()
        }
        // Tail-first release gives equally recent cached pages leaf-biased
        // eviction: divergent suffix pages re-enter the LRU before ancestors.
        pool.freePages(group: groupKey, pages: table.reversed())
        table.removeAll()
        segmentRefCounts.removeAll()
        sortedSegmentIDs.removeAll()
        sortedSegmentIDsDirty = false
        selectedGatherPlan = nil
        selectedGatherPlanVersion = -1
        invalidateDevicePageTable()
        tableVersion += 1
        pool.unreserve([groupKey: reservedPages - sharedPageCredit])
        immutableCopyScratch = nil
    }
}
