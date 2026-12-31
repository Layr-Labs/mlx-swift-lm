// PagedLayerCache.swift
//
// Batch-facing per-layer cache for the paged backend (WS-C): the
// `CBv2AttendingLayerCache` that owns BOTH the KV update and the attention
// dispatch, so models and the scheduler never see the storage layout.
//
// Attention paths (numerically pinned — one path per phase, never switching
// mask representation across steps):
//   - decode (`L == 1`, any B, including B == 1): the paged Metal kernel
//     for Gemma/GPT-OSS. Qwen4 QSA (Flash-Next) writes the token into
//     pages and attends with the same mask-free SDPA as contiguous —
//     live 1K T=0 flipped by token 16 on the segmented kernel while
//     prefill last-logits still matched. Native page-boundary writes and
//     reads remain active.
//   - prefill chunk (`B == 1`, `L > 1`): per-request SDPA over gathered
//     pages. Qwen4 text blocks use `CBv2AttentionV1.maskMode` — the same
//     `.causal` / window-array choice as the contiguous backend — so a
//     multi-chunk Qwen4 prefill cannot drift across MLX's mask
//     specializations (MLX #3384). Other models and vision keep absolute BOOL
//     overlay; softcap still uses the composed reference (SDPA cannot
//     express softcap). The chunk is attended in QUERY BLOCKS
//     (`CBv2AttentionV1.queryBlockSize`, shared kill switch
//     `DARKBLOOM_CBV2_ATTN_QUERY_BLOCK`), which bounds the materialized
//     score tensor at `[1, queryHeads, block, visible]` instead of
//     `[1, queryHeads, chunk, retained]`. Full-attention text chunks with a
//     head geometry MLX fuses take ONE symbolic `.causal` call instead
//     (`CBv2AttentionV1.usesFusedCausalPrefill`, shared with contiguous):
//     the fused kernel materializes no scores, so there is nothing to bound.
//   - PACKED prefill (`B > 1`, `L > 1`, WS-2.1): the SAME per-request chunk
//     path, run once per row and concatenated on the batch axis — the
//     storage-agnostic rectangular loop `CBv2AttentionV1.updateAndAttend`
//     already uses, ported to paged storage. Each row gathers its OWN pages
//     and masks in its OWN absolute coordinates, so a packed row is
//     BIT-IDENTICAL to that row run alone and cross-row contamination is
//     impossible by construction rather than by mask arithmetic. Requires
//     WS-0.2p's query blocking to already bound the per-row score tensor,
//     which it does.
//   - VISION span chunk (`B == 1`, `L > 1`, spans bound through
//     `CBv2SpanMaskBinding`, WS-2.2): the same mask, OR-ed with a
//     bidirectional-within-block overlay. Because this file's mask is
//     ALREADY materialized in absolute coordinates, the overlay is two
//     comparisons against the block bounds — no chunk-end coordinate
//     reconstruction, and no escape from a symbolic mode. Span chunks stay
//     UNBLOCKED: a block's visible span is causal, and a bidirectional query
//     may attend keys AFTER its own position.
//   - MTP rectangular verification (`CBv2MTPRectangularSerializing`, `L > 1`
//     with `B` rows): the decode kernel again, one query COLUMN at a time,
//     so each column is bit-identical to that column run as a standalone
//     `L == 1` decode. No new kernel and no multi-query attention.
//
// Rows with different retained lengths are handled internally: the caller
// never pads and never builds masks.

import Foundation
import MLX
import MLXFast

public final class PagedLayerCache: CBv2AttendingLayerCache {
    var attentionMetadata: CBv2AttentionMetadataForward?
    var attentionPacket: CBv2AttentionPacketForward?

    public let layerIndex: Int
    public let kind: CBv2LayerKind
    let pool: PagedKVPool
    /// The pool this cache's pages live in: one per engine, so attention cores
    /// shared by engines key per-engine state by it.
    package var poolIdentity: ObjectIdentifier { ObjectIdentifier(pool) }
    package var glm5NextModelBinding: GLM5NextPagedModelBinding?

    package func advanceGLM5NextOffsets(by count: Int) {
        precondition(glm5NextModelBinding != nil)
        advancePositionOffsets(by: count)
    }
    /// Optional attention-logit soft cap. Not part of the contract's
    /// `updateAndAttend` signature, so it is layer-cache configuration
    /// (from model config) instead.
    public let attentionSoftcap: Float?
    /// Dispatch identity, not a performance or parity qualification claim.
    public var nativeAttentionPath: String {
        kind.headDim != kind.valueHeadDim
            ? "paged_native_gathered" : "paged_native_fused_or_existing_fallback"
    }

    private var pagedRows: [PagedSequenceKV] = []

    // Per-row absolute RoPE offsets `[B]` (int32). REBUILT from the rows'
    // host integers only on membership changes (`setRows`, counted by
    // `positionOffsetsHostRebuilds`); ADVANCED inside `updateAndAttend` from
    // `hostPositionOffsets`, which moves in lockstep. The advanced array is
    // built from those host integers, so a step launches no GPU kernel per
    // layer for it and no lazy `+ L` chain forms; the values are the ones an
    // on-device `+ L` would produce. The step loop never syncs on it.
    private var cachedPositionOffsets: MLXArray = MLXArray([] as [Int32])
    /// Item 25: the host values `cachedPositionOffsets` holds, advanced in
    /// lockstep with it (every advance builds it from these). A per-step frontier
    /// check reads these instead of syncing the device array per layer.
    public private(set) var hostPositionOffsets: [Int32] = []

    package static let skipNoOps =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_SKIP_DECODE_NOOPS"] != "0"

    private func advancePositionOffsets(by length: Int, fused: MLXArray? = nil) {
        hostPositionOffsets = hostPositionOffsets.map { $0 + Int32(length) }
        cachedPositionOffsets =
            fused
            ?? (Self.skipNoOps
                ? MLXArray(hostPositionOffsets) : cachedPositionOffsets + Int32(length))
    }
    /// Times `positionOffsets` was rebuilt from host integers (test hook);
    /// must only move on batch membership changes, never inside the step loop.
    private(set) var positionOffsetsHostRebuilds = 0

    /// Fence of this layer's latest direct verify write, with the row, the
    /// frontier it produced and the row's `mutationGeneration` then: any other
    /// write or rollback since makes it stale. The group's `writeFence` runs through every layer
    /// of a pass; a window computed ahead must wait for THIS layer's write only.
    private var lastDirectWrite:
        (serial: UInt64, frontier: Int, generation: UInt64, fence: MLXArray)?
    /// Non-nil on `speculativeWindowView` caches only.
    package private(set) var aheadWindow: AheadWindow?

    /// What one attention layer of a window computed ahead produced, besides
    /// its output. Nothing here has touched the owner's cursor, rope offsets or
    /// index history.
    package final class AheadWindow {
        package let owner: PagedLayerCache
        let ownerSerial: UInt64
        package let frontier: Int
        package let width: Int
        /// The write this window orders after; its own write's fence once built.
        fileprivate(set) var fence: MLXArray
        fileprivate(set) var slots: [Int32] = []
        /// The window's K/V write and attention were built by the direct launch.
        package fileprivate(set) var isComplete = false
        /// Set where the layer left the one path a view supports.
        package var failed = false
        /// The raw index keys and positions the owner appends on adoption.
        package var indexWindow: (rawKeys: MLXArray, positions: MLXArray)?

        fileprivate init(
            owner: PagedLayerCache, serial: UInt64, frontier: Int, width: Int, fence: MLXArray
        ) {
            self.owner = owner
            ownerSerial = serial
            self.frontier = frontier
            self.width = width
            self.fence = fence
        }
    }

    // Device block-table cache: rebuilt only when a row's page table
    // changes (page allocated / rollback / composition change), not on
    // every step. Fingerprinted by the pool-issued row SERIAL (never
    // reused), not ObjectIdentifier — a heap address can be recycled after
    // a finished request's row deallocates, and a same-shape decode would
    // then attend the FINISHED request's page ids (cross-request read).
    private var cachedTables: MLXArray?
    private var cachedTablesFingerprint: [(serial: UInt64, tableVersion: Int)] = []
    /// Times the device tables were rebuilt (test/telemetry hook).
    private(set) var tablesRebuildCount = 0
    /// Segment bindings and tables of model-owned attention kernels
    /// (`attendWithModelKernel`), fingerprinted like `cachedTables`.
    var modelAttentionSegmentTables: CBv2ModelAttentionSegmentTables?
    /// Work items and buckets of model-owned attention calls over more
    /// segments than one dispatch binds.
    let modelAttentionBuckets = CBv2ModelAttentionBucketCache()

    /// One immutable metadata plan; never owns segment storage or a write fence.
    let segmentDispatchCache = PagedSegmentDispatchCache()
    /// Test hook: segmented decode as it ran before decode-metadata reuse —
    /// a fresh dispatch plan, zero-filled merge scratch and a private seqinfo
    /// upload on every call. It is the exactness reference; output and KV
    /// bytes must not differ.
    var segmentDecodeReference = false

    // Kernel params `{softcap, scale, 0…}` are constant across steps for a
    // layer; cache the device array keyed on the scale actually passed.
    private var cachedParams: MLXArray?
    private var cachedParamsScale: Float?

    // Sinks prepared for the kernel (fp32, >= 8 elements). Models pass the
    // same parameter array every step, so key the cache on object identity.
    private var cachedSinks: MLXArray?
    private var cachedSinksSource: ObjectIdentifier?

    /// WS-3.4 (`CBv2MTPRectangularSerializing`): while set, a rectangular
    /// `[B, *, L > 1, *]` call is attended one query column at a time, so
    /// each column is bit-identical to that column run as a standalone
    /// `L == 1` decode. The engine sets it for the duration of an MTP
    /// verification round and clears it in a `defer`.
    package var mtpSerializesRectangularAttention = false
    package var mtpBatchesRectangularAttention = false
    public private(set) var mtpBatchedAttentionCalls = 0
    /// Opt-in, default off: a rectangular round writes its columns' K/V, then
    /// attends every (row, column) pair as one row of a single segmented
    /// decode dispatch, each over that column's own range. The decode kernel
    /// gives a row the same arithmetic whatever its batchmates (fixed
    /// partition length), and a row without a fused write reads from the
    /// slab the bytes a fused-write step reads from its inputs. Rounds it
    /// cannot take fall back to the column loop.
    package var mtpBatchesRectangularColumnsAsRows = false
    /// Rounds attended as decode rows (test hook).
    public private(set) var mtpColumnsAsRowsCalls = 0
    var beforeRectangularReservationForTesting: ((Int) throws -> Void)?
    /// Diagnosis (`DARKBLOOM_PAGED_ENGINE_TRACE=1`): segment dispatch plan
    /// hits/rebuilds and host nanoseconds, nil when tracing is off.
    public static let engineTrace =
        ProcessInfo.processInfo.environment["DARKBLOOM_PAGED_ENGINE_TRACE"] == "1"
    public var segmentDispatchTrace: String? {
        guard let s = segmentDispatchCache.statistics else { return nil }
        return "hits=\(s.hits) rebuilds=\(s.rebuilds) bypasses=\(s.bypasses)"
            + " key_ns=\(s.keyNanoseconds) prep_ns=\(s.preparationNanoseconds)"
    }

    /// WS-1.2. The KV a KV-shared sibling needs in order to attend THIS
    /// layer's most recent prompt chunk, ONE ENTRY PER ROW of that chunk
    /// pass (packed prefill runs `B` rows through it — WS-2.1). A borrower
    /// runs AFTER the source wrote, so it cannot reproduce the pre-write
    /// view by gathering; the source has to keep it.
    ///
    /// LOAD-BEARING UNDER THE RING THAT SHIPPED, and free today only by
    /// model accident. Do not quote a formula here; read
    /// `PagedKVPool.ringPageCount`. Its CACHE bound no longer carries a
    /// `maxPrefillChunk` term — it sizes to `maxWindowExposure(window) +
    /// maxSpeculativeSpan` — precisely BECAUSE this file gathers a chunk
    /// before writing it. Under that ring a borrower can no longer
    /// re-derive the view by gathering after the fact: the older part of
    /// the chunk's window has already been overwritten by the chunk's own
    /// tail, and no gather order recovers it. This array is where the
    /// source keeps it.
    ///
    /// It costs nothing today only because neither supported model has a
    /// borrower: gemma-4 and gpt-oss both run `num_kv_shared_layers: 0`, so
    /// `LayerCacheBankV2` clears `retainsChunkForBorrowers` on every layer
    /// (see this file's `CBv2KVSourceChunkRetaining` conformance). That is a
    /// MODEL FACT, not a property of this design — a checkpoint with a
    /// non-zero shared-KV tail switches the retention on and then depends on
    /// it for correctness. Do not delete it as unused.
    private var retainedPrefillKV: [PrefillKV] = []
    private var retainedQuantizedViews: [PagedQuantizedBorrowedView] = []
    /// Defaults to `true` so a cache used outside a bank is correct; the
    /// bank turns it off for every layer no sibling borrows — which is all
    /// of them for both supported models, so neither pays a byte.
    private var retainsChunkForBorrowers = true
    /// Prompt-chunk query blocks that reuse one sliding mask over equal-length,
    /// one-block-strided key spans run as one batched SDPA call
    /// (`attendUniformQueryBlocks`). Byte-identical to one call per block;
    /// `false` (tests only) restores the per-block calls.
    var batchesUniformQueryBlocks = true
    /// Selection evidence for tests: batched calls issued by this cache.
    private(set) var batchedQueryBlockCallsForTesting = 0
    /// Selection evidence for tests: `writePromptKVWithoutAttention` calls.
    private(set) var kvOnlyPromptWritesForTesting = 0
    /// Shared multirow gathers this layer took at a stepped capacity
    /// (`PagedGatherCapacity`).
    private(set) var sharedGatherCapacityForTesting = 0

    /// Item 23 (paged prefill reads its history once). A prompt chunk used to
    /// gather the row's WHOLE history out of the pages per attention layer
    /// (`gatherRange`: zero-filled destination, record kernel, fence) and then
    /// concatenate the chunk onto it: O(context) bytes per chunk per layer,
    /// O(context^2 / chunk) per prompt (9B at 30K: first token 9.2 s paged vs
    /// 7.1 s contiguous). While a full-attention row is in its prompt, this
    /// cache keeps a contiguous MIRROR of the row's attended range, written
    /// in place chunk by chunk exactly as the contiguous row writes its own
    /// buffer, so a chunk attends a VIEW of the mirror and the pages are only
    /// written. The mirror holds the very bytes the pages hold (same dtype,
    /// same values: the write path refuses a chunk whose dtype is not the
    /// group's), so the attended keys/values are bit-identical to the gather.
    /// It is transient: dropped when the row leaves the prompt (the first
    /// decode or verification call), on any membership change, and on release.
    /// Rows the mirror cannot serve exactly (windowed, frozen replay, a pool
    /// with step-owned attention work, a dtype mismatch, a quantized KV layer)
    /// keep the gather.
    /// Kill switch: `DARKBLOOM_PAGED_PREFILL_MIRROR=0`.
    ///
    /// OPT-IN per cache (`prefillMirrorAllowed`): the mirror is transient
    /// memory the pool does not charge (one copy of the prefilling row's KV),
    /// so only an owner that budgets for it turns it on. The cluster's
    /// one-request stage host does; the single-Mac engine does not.
    public var prefillMirrorAllowed = false
    /// Qwen4 (`Qwen4ExpPrefillMirror.arm`): a prompt chunk the mirror does not
    /// serve writes its rows first and gathers the row's whole range once,
    /// instead of gathering the history and concatenating the chunk (two
    /// arrays of the range). The pages hold the chunk at the pool dtype, which
    /// is the chunk's own dtype here, so the rows attended are the same.
    public var qwen4BoundedPrefillGather = false
    /// Qwen4 (`Qwen4ExpPrefillMirror.arm`): that one gathered range's K and V
    /// are views of the combined gather (`PagedSequenceKV.gatherRange(views:)`)
    /// instead of two copies taken while the combined destination is live,
    /// which held two ranges' bytes during the layer. Same values.
    public var qwen4PrefillGatherViews = false
    /// Qwen4 (`Qwen4ExpPrefillMirror.arm`): the mirror is allocated once for
    /// the row's prompt (`PagedSequenceKV.admittedPromptLength`) and its bytes
    /// reserved through admission (`AdmissionV2.reserveTransient`); a refused
    /// reservation serves the chunk without a mirror. The mirror stays while
    /// its row lives, bound or not (a decode step of another row rebinding the
    /// bank no longer drops it), until the row's first decode or verification
    /// window releases it, the row is released, or the cache goes.
    public var qwen4ChargedMirror = false
    private var boundedMirror = false
    private(set) var qwen4IndexCapacityV2 = false

    func configureQwen4Cache(_ policy: Qwen4CachePolicy) {
        boundedMirror = policy.mirror
        qwen4IndexCapacityV2 = policy.index
        for row in pagedRows { row.gatherV2 = policy.gather }
    }
    /// Qwen4 (`Qwen4ExpPrefillMirror.arm`): a charged mirror needs the pool's
    /// admission (`PagedKVPool.memoryAdmission`). On a pool with none bound the
    /// reservation is refused, so the chunk takes the bounded gather (the same
    /// rows), where before it made the mirror with no reservation and, charged,
    /// past the arming rule. Default false: the mirror as before.
    public var qwen4MirrorRequiresAdmission = false
    /// Tests only: the reservation in place of the pool's admission.
    @TaskLocal static var qwen4MirrorReservationOverride:
        (@Sendable (Int) throws -> CBv2CheckpointReservation?)?
    /// Test/telemetry hooks: charged mirrors made and reservations refused.
    public private(set) var prefillMirrorReservations = 0
    public private(set) var prefillMirrorRefusals = 0
    package static let prefillMirrorEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_PAGED_PREFILL_MIRROR"] != "0"
    package final class PrefillMirror {
        let serial: UInt64
        let start: Int
        var keys: MLXArray
        var values: MLXArray
        /// Qwen4's charged mirror: the admission reservation of its bytes,
        /// released when this mirror goes (`CBv2CheckpointReservation`
        /// releases on deinit), and its row while that row lives.
        var reservation: CBv2CheckpointReservation?
        var charged = false
        weak var row: PagedSequenceKV?
        /// Tokens held, starting at absolute position `start`.
        var count: Int
        /// The row's `mutationGeneration` after the mirror's last write. Any
        /// other write or rollback of the row since then advances the row's
        /// generation, and the mirror is rebuilt rather than reused.
        var generation: UInt64 = 0
        /// A charged mirror another row's decode or verification call keeps
        /// (`dropPrefillMirrorsForDecodeCall`, `qwen4MirrorKeepEnabled`).
        var keptAcrossOtherDecodes = false
        init(serial: UInt64, start: Int, keys: MLXArray, values: MLXArray, count: Int) {
            self.serial = serial
            self.start = start
            self.keys = keys
            self.values = values
            self.count = count
        }
    }
    private var prefillMirrors: [UInt64: PrefillMirror] = [:]
    /// Mirror capacity grows with the prompt (twice the rows held, at least
    /// `mirrorMinimumTokens`, in steps of `mirrorGranuleTokens`, at most the
    /// row's maximum length) instead of starting at the row's maximum length:
    /// a request's `max_tokens` would otherwise zero-fill (and fault in) K/V
    /// for its whole output before its prompt's second chunk, in every
    /// mirrored layer. A grown mirror copies the rows it holds.
    /// Kill (the row's maximum length at once):
    /// DARKBLOOM_QWEN4_PREFILL_MIRROR_GROW=0.
    package static let mirrorGrowthEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_MIRROR_GROW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    package static let mirrorMinimumTokens = 16384
    package static let mirrorGranuleTokens = 4096
    /// Above this capacity, grow in bounded `mirrorLargeStepTokens` increments
    /// rather than doubling (`2 * needed`), avoiding 128K -> 256K 2x cliffs.
    package static let mirrorLargeThresholdTokens = 32768
    package static let mirrorLargeStepTokens = 16384
    /// Tests only: (minimum, granule) in place of the two constants.
    @TaskLocal package static var mirrorGrowthOverride: (Int, Int)?

    static func mirrorCapacity(
        needed: Int, maximum: Int, growth: Bool = PagedLayerCache.mirrorGrowthEnabled,
        bounded: Bool = false
    ) -> Int {
        guard growth else { return maximum }
        let (minimum, granule) = mirrorGrowthOverride ?? (mirrorMinimumTokens, mirrorGranuleTokens)
        let wanted: Int
        if bounded && mirrorGrowthOverride == nil && needed > mirrorLargeThresholdTokens / 2 {
            let step = mirrorLargeStepTokens
            let stepped =
                needed > Int.max - (step - 1)
                ? maximum
                : ((needed + step - 1) / step) * step
            wanted = max(mirrorLargeThresholdTokens, stepped)
        } else {
            let doubled = max(2 * needed, minimum)
            wanted = (doubled + granule - 1) / granule * granule
        }
        return min(maximum, max(needed, wanted))
    }
    /// Test/telemetry hooks: history gathers issued by prompt chunks, and
    /// chunks served from a mirror.
    public private(set) var prefillHistoryGathers = 0
    public private(set) var prefillMirrorChunks = 0
    /// Verification windows served by the multi-query kernel (item 24).
    public private(set) var mtpMultiQueryCalls = 0
    public var prefillMirrorBytes: Int {
        prefillMirrors.values.reduce(0) { $0 + $1.keys.nbytes + $1.values.nbytes }
    }
    /// Same identity and frontier checks as the update path, before arming a final suffix.
    package func hasLivePrefillMirror(for row: PagedSequenceKV) -> Bool {
        guard let mirror = prefillMirrors[row.serial] else { return false }
        return mirror.start == row.baseOffset && mirror.count == row.absoluteOffset - mirror.start
            && mirror.generation == row.mutationGeneration
    }

    package func dropPrefillMirrors() { if !prefillMirrors.isEmpty { prefillMirrors = [:] } }
    /// `PagedKVBackend.release`: a released row's charged mirror.
    package func dropPrefillMirror(serial: UInt64) { prefillMirrors[serial] = nil }

    /// The bytes a charged mirror reserves: K and V for `tokens` rows, each
    /// at the allocator's upper bound. nil on overflow.
    static func qwen4MirrorBytes(heads: Int, tokens: Int, dim: Int, dtype: DType) -> Int? {
        let (a, o1) = heads.multipliedReportingOverflow(by: tokens)
        let (b, o2) = a.multipliedReportingOverflow(by: dim)
        let (logical, o3) = b.multipliedReportingOverflow(by: dtype.size)
        guard !o1, !o2, !o3 else { return nil }
        let physical =
            Memory.allocationFootprintPolicy()?.upperBound(byteCount: logical) ?? logical
        let (total, o4) = physical.multipliedReportingOverflow(by: 2)
        return o4 ? nil : total
    }

    /// Where a charged mirror's prompt ends: the row's admitted prompt; its
    /// maximum length where that is unknown (nil, or 0 for a row admitted
    /// before its prompt was known).
    static func qwen4MirrorPromptEnd(_ row: PagedSequenceKV) -> Int {
        guard let prompt = row.admittedPromptLength, prompt > 0 else { return row.maxLength }
        return prompt
    }

    private func reserveQwen4Mirror(bytes: Int) throws -> CBv2CheckpointReservation? {
        if let override = Self.qwen4MirrorReservationOverride { return try override(bytes) }
        guard let admission = pool.memoryAdmission else {
            if qwen4MirrorRequiresAdmission {
                throw CBv2KVError.capacityExhausted(needed: bytes, available: 0)
            }
            return nil
        }
        return try admission.reserveTransient(bytes: bytes)
    }
    /// Qwen4 (`Qwen4ExpPrefillMirror.release`): drop only the mirrors of the
    /// rows bound to this call, a decode or verification window whose rows
    /// have left their prompts. A row still prefilling keeps its mirror.
    package func dropPrefillMirrorsOfBoundRows() {
        guard !prefillMirrors.isEmpty else { return }
        for row in pagedRows { prefillMirrors[row.serial] = nil }
    }

    /// A decode or verification call through `updateAndAttend` ends its bound
    /// rows' prompts and drops every mirror, as before, except a Qwen4 charged
    /// mirror of a row that is not bound and not released: a row still
    /// prefilling between another row's decode steps. Dropping it made that
    /// row's next chunk rebuild the mirror (zero-filled at the prompt's size)
    /// and seed it with one whole-history gather per QSA layer: in a mixed
    /// step (a row decoding densely beside a long prompt) every chunk paid a
    /// cost that grows with the prompt's context. Kept, the chunk finds it
    /// current (its row's generation is unchanged: another row's call writes
    /// none of its rows), so the same rows are attended. Only charged mirrors
    /// (Qwen4 `qwen4_moe` by default) are kept; every other mirror drops as
    /// before. Kill: DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP=0 (read once).
    package static let qwen4MirrorKeepEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var qwen4MirrorKeepOverride: Bool?

    private func dropPrefillMirrorsForDecodeCall() {
        guard !prefillMirrors.isEmpty else { return }
        let bound = Set(pagedRows.map(\.serial))
        prefillMirrors = prefillMirrors.filter { serial, mirror in
            !bound.contains(serial) && mirror.charged && mirror.keptAcrossOtherDecodes
                && (mirror.row.map { !$0.isReleased } ?? false)
        }
    }

    /// Engine-queue-only observation of the ACTUAL retained source state.
    /// Scalars only: no array/view, evaluation, loan close or accounting change.
    package var retainedSourceChunkWitnessForTesting:
        (retainsForBorrowers: Bool, chunks: Int, workLoans: Int)
    {
        (
            retainsChunkForBorrowers, retainedPrefillKV.count,
            retainedPrefillKV.reduce(0) { $0 + ($1.workLoan == nil ? 0 : 1) }
        )
    }

    /// WS-2.2 (`CBv2SpanMaskBinding`). The bidirectional image spans of the
    /// ONE vision prefill chunk currently being built, in ABSOLUTE token
    /// coordinates — the same coordinates this file's masks already live in,
    /// so the overlay needs no translation. The engine binds it immediately
    /// before that chunk's graph build and unbinds it immediately after, so
    /// it is ALWAYS nil for decode, text chunks, and other requests' chunks.
    private(set) var boundSpanContext: CBv2SpanChunkContext?

    /// Qwen4 QSA indexer side-state for the currently bound B1 row.
    public var qwen4IndexKeys: MLXArray?
    public var qwen4IndexTokenCount: Int?
    public var qwen4IndexPositionIds: MLXArray?
    public var qwen4PooledIndexKeys: MLXArray?
    public var qwen4PooledIndexBlocks: Int = 0
    /// Set only by Qwen4 call sites (`DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE`):
    /// `clearQwen4IndexerState` drops the released arrays on
    /// `CBv2Qwen4IndexerRelease`'s queue. False: the protocol default's behaviour.
    public var qwen4AsyncIndexerRelease = false

    public init(
        layerIndex: Int, kind: CBv2LayerKind, pool: PagedKVPool,
        attentionSoftcap: Float? = nil
    ) {
        self.layerIndex = layerIndex
        self.kind = kind
        self.pool = pool
        self.attentionSoftcap = attentionSoftcap
        if Self.engineTrace { segmentDispatchCache.statistics = .init() }
        if pool.groupKey(forLayer: layerIndex).quantization != nil {
            pool.quantizedAttentionCaches[layerIndex] = .init(self)
        }
        if pool.usesStepOwnedAttention {
            if pool.attentionWorkCaches[layerIndex]?.value != nil {
                pool.attentionWorkEngineRefusal =
                    "step-owned paging requires one exact cache per layer"
            } else {
                pool.attentionWorkCaches[layerIndex] = .init(self)
            }
        }
    }

    /// Called only after the actual producer/borrower step has completed.
    /// Drop aliases before native recent generations retire their charges.
    func completeQuantizedAttentionStep() {
        retainedQuantizedViews = []
    }

    // MARK: - Rows

    public var rows: [CBv2SequenceKV] { pagedRows }

    /// Set the current batch rows (row order == batch row order). O(B);
    /// join = append a row object, leave = drop it — no storage moves.
    /// (Contract `CBv2AttendingLayerCache.setRows` — the canonical binding.)
    public func setRows(_ rows: [CBv2SequenceKV]) {
        if kind.headDim != kind.valueHeadDim {
            let valid = rows.allSatisfy { row in
                guard let row = row as? PagedSequenceKV else { return false }
                return row.pool === pool && !row.isReleased
                    && row.groupKey == pool.groupKey(forLayer: layerIndex)
            }
            guard valid, Set(rows.map(ObjectIdentifier.init)).count == rows.count,
                rows.count <= (pool.config.gatheredAttention?.maximumBatchSize ?? 0)
            else {
                pool.writeValidation.refuse(
                    "invalid/released/aliased asymmetric row binding or explicit batch limit",
                    expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                return
            }
        }
        precondition(
            kind.sharesKVWithLayer == nil || rows.isEmpty,
            "KV-shared layers own no rows; attention borrows via attendBorrowing")
        if pagedRows.count == 1 {
            CBv2Qwen4IndexerBind.harvest(self, into: pagedRows[0])
        }
        let nextRows = rows.map { row -> PagedSequenceKV in
            guard let paged = row as? PagedSequenceKV else {
                fatalError("[PagedLayerCache] rows must be PagedSequenceKV from the same backend")
            }
            precondition(
                paged.pool === pool && paged.groupKey == pool.groupKey(forLayer: layerIndex),
                "row group \(paged.groupKey) does not match layer kind")
            return paged
        }
        if nextRows.count != pagedRows.count
            || !zip(nextRows, pagedRows).allSatisfy({ $0.serial == $1.serial })
        {
            segmentDispatchCache.clear()
            pool.segmentSeqinfo.clear()
        }
        retainedQuantizedViews = []
        pagedRows = nextRows
        if !prefillMirrors.isEmpty {
            let bound = Set(nextRows.map(\.serial))
            prefillMirrors = prefillMirrors.filter { serial, mirror in
                bound.contains(serial)
                    || (mirror.charged && mirror.row.map { !$0.isReleased } ?? false)
            }
        }
        rebuildPositionOffsets()
        retainedPrefillKV = []
        if pagedRows.count == 1, CBv2Qwen4IndexerBind.restore(self, from: pagedRows[0]) {
            return
        }
        clearQwen4IndexerState()
    }

    /// Per-row absolute RoPE offsets `[B]` (device int32). Read BEFORE
    /// `updateAndAttend` for the step — it holds the PRE-update offsets of
    /// the tokens about to be processed (snapshot semantics). KV-shared
    /// layers own no rows, so their own value is empty (they reuse the
    /// source layer's pre-update capture).
    public var positionOffsets: MLXArray { cachedPositionOffsets }

    private func rebuildPositionOffsets() {
        positionOffsetsHostRebuilds += 1
        CBv2CoreInstrumentation.recordPositionOffsetsHostRebuild()
        hostPositionOffsets = pagedRows.map { Int32($0.absoluteOffset) }
        cachedPositionOffsets = MLXArray(hostPositionOffsets)
    }

    // MARK: - Attention

    private func faultOutput(_ queries: MLXArray) -> MLXArray {
        // Preserve the legacy dtype-fault identity contract for uniform rows.
        if kind.headDim == kind.valueHeadDim { return queries }
        return MLXArray.zeros(
            [
                queries.ndim == 4 ? queries.dim(0) : max(1, pagedRows.count),
                kind.queryHeads, queries.ndim == 4 ? queries.dim(2) : 1, kind.valueHeadDim,
            ], dtype: queries.dtype)
    }

    /// Scalar/shape checks only; no eval, item, page allocation or cursor edit.
    private func validateGatheredCall(
        queries: MLXArray, rows: [PagedSequenceKV],
        writing: Bool, sinks: MLXArray?
    ) -> Bool {
        guard kind.headDim != kind.valueHeadDim else { return true }
        guard !pool.writeValidation.isFaulted else { return false }
        guard let limits = pool.config.gatheredAttention, pool.gatheredAttentionIsPrepared,
            pool.segmentGrant != nil, boundSpanContext == nil,
            !mtpSerializesRectangularAttention, !mtpBatchesRectangularAttention,
            attentionMetadata == nil, attentionPacket == nil
        else {
            return pool.writeValidation.refuse(
                "asymmetric gathered attention owner is unprepared or optional MTP/span/packet path is unqualified",
                expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
        }
        guard queries.ndim == 4, queries.dim(0) == rows.count, !rows.isEmpty,
            rows.count <= limits.maximumBatchSize, queries.dim(1) == kind.queryHeads,
            queries.dim(2) > 0, queries.dim(2) <= limits.maximumQueryTokens,
            queries.dim(3) == kind.headDim,
            [.float16, .bfloat16, .float32].contains(queries.dtype),
            queries.dtype == pool.layerDTypes[layerIndex],
            Set(rows.map(\.serial)).count == rows.count,
            rows.allSatisfy({ row in
                guard row.pool === pool, !row.isReleased,
                    let end = CBv2KVGeometry.add(row.absoluteOffset, writing ? queries.dim(2) : 0)
                else { return false }
                return row.groupKey == pool.groupKey(forLayer: layerIndex)
                    && end <= row.maxLength && end <= limits.maximumContextTokens
                    && (!writing || row.windowSize == nil
                        || queries.dim(2) <= pool.config.maxPrefillChunk)
                    && (!writing || row.absoluteOffset >= row.frozenHighWater
                        || end <= row.frozenHighWater)
                    && (writing || queries.dim(2) <= row.absoluteOffset)
            }),
            !kind.hasSinks || sinks == nil
                || (sinks!.shape == [kind.queryHeads]
                    && [.float16, .bfloat16, .float32].contains(sinks!.dtype)
                    && (queries.dtype == .float32 || sinks!.dtype == queries.dtype))
        else {
            return pool.writeValidation.refuse(
                "asymmetric query/row/sink geometry or explicit execution bound exceeded",
                expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
        }
        return true
    }

    private func beginAttentionWork(queries: MLXArray, rows: [PagedSequenceKV]) -> Bool {
        guard pool.usesStepOwnedAttention else { return true }
        guard pool.activeAttentionLayer == nil,
            pool.activeAttentionWork?.consume(
                layer: layerIndex, rows: rows,
                queries: queries.dim(2), softcap: attentionSoftcap != nil) == true
        else {
            return pool.writeValidation.refuse(
                "missing/stale/repeated attention cache ticket",
                expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
        }
        pool.activeAttentionLayer = layerIndex
        return true
    }

    private func finishAttentionCall(_ output: MLXArray) -> MLXArray {
        pool.activeAttentionWork?.retainRoots([output, cachedPositionOffsets])
        return output
    }

    /// Append already-projected trusted K/V without evaluating attention.
    /// This is used by embedded assistants when authoritative target history
    /// advances their private paged cache. It deliberately shares the same
    /// native write validation and page ownership as `updateAndAttend`.
    public func appendTrusted(keys: MLXArray, values: MLXArray) -> [MLXArray] {
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return [keys, values] }
        guard kind.headDim == kind.valueHeadDim else {
            pool.writeValidation.refuse(
                "asymmetric assistant trusted-append path is not qualified",
                expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
            return []
        }
        precondition(kind.sharesKVWithLayer == nil && pagedRows.count == keys.dim(0))
        precondition(keys.ndim == 4 && values.shape == keys.shape)
        var roots: [MLXArray] = []
        roots.reserveCapacity(pagedRows.count * 2)
        for (index, row) in pagedRows.enumerated() {
            let k = keys[index]
            let v = values[index]
            row.write(keys: k, values: v)
            roots.append(k)
            roots.append(v)
        }
        rebuildPositionOffsets()
        retainedPrefillKV = []
        // The slab mutation is represented by the group's write fence, not
        // by the projected source tensors. Return it so callers that publish
        // one trusted chunk before constructing the next establish the same
        // generation ordering as updateAndAttend.
        roots.append(contentsOf: innerState())
        return roots
    }

    public func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return faultOutput(queries) }
        // Validate every owner before any column can advance, including serial fallback.
        if mtpSerializesRectangularAttention, queries.ndim == 4 {
            let columns = queries.dim(2)
            guard columns > 0, Set(pagedRows.map(\.serial)).count == pagedRows.count,
                pagedRows.allSatisfy({ row in
                    let used = row.absoluteOffset - (row.speculativeBase ?? row.absoluteOffset)
                    return !row.isReleased && row.absoluteOffset >= row.frozenHighWater
                        && (row.speculativeBase == nil || columns <= row.speculativeHeadroom - used)
                        && row.absoluteOffset <= row.maxLength - columns
                })
            else {
                pool.writeValidation.refuse(
                    "invalid rectangular KV write range or duplicate/released owner",
                    expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                return faultOutput(queries)
            }
        }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values,
                group: pool.groupKey(forLayer: layerIndex), rank: 4, batch: pagedRows.count,
                tokens: queries.ndim == 4 ? queries.dim(2) : nil, layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: pagedRows, writing: true, sinks: sinks)
        else {
            return faultOutput(queries)
        }
        precondition(kind.sharesKVWithLayer == nil, "shared layers must call attendBorrowing")
        guard beginAttentionWork(queries: queries, rows: pagedRows) else {
            return faultOutput(queries)
        }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }
        let b = queries.dim(0)
        let l = queries.dim(2)
        precondition(b == pagedRows.count, "queries batch \(b) != rows \(pagedRows.count)")
        // Stage native COW before selecting a serial, gathered or batched writer.
        // Step-owned gathers use their own preplanned page reservations.
        let packed = pool.groupKey(forLayer: layerIndex).quantization != nil
        if mtpSerializesRectangularAttention, !packed,
            !(pool.usesStepOwnedAttention && usesGatheredNativeDecode),
            !stageRectangle(pagedRows, columns: l)
        {
            return faultOutput(queries)
        }
        // Sinks apply only to layers that declare them (same gate as
        // CBv2AttentionV1) — a sink-free layer must ignore a passed array.
        let effectiveSinks = kind.hasSinks ? sinks : nil

        let metadata = attentionMetadata?.begin(
            cache: self, queries: queries, keys: keys, values: values, scale: scale,
            sinks: sinks, softcap: attentionSoftcap, spans: boundSpanContext != nil)
        let packet = attentionPacket?.begin(
            cache: self, queries: queries, keys: keys, values: values, scale: scale,
            sinks: sinks, softcap: attentionSoftcap, spans: boundSpanContext != nil)
        let output: MLXArray
        if packed {
            guard boundSpanContext == nil || b == 1 else {
                pool.writeValidation.refuse(
                    "packed vision spans require a single source row",
                    expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                return faultOutput(queries)
            }
            retainedPrefillKV = []
            let result = PagedQuantizedLayerOperation.write(
                queries: queries, keys: keys, values: values, rows: pagedRows, kind: kind,
                params: params(scale: scale), sinks: preparedSinks(effectiveSinks),
                softcap: attentionSoftcap != nil, spans: boundSpanContext,
                source: pool.kernelSource,
                windowProducer: { [self] row, k, v in
                    let raw = prefillKVWritingChunk(
                        row: row, chunkKeys: k, chunkValues: v,
                        dtype: pool.layerDTypes[layerIndex])
                    return PagedQuantizedNativeView(
                        start: raw.start,
                        keys: raw.keys.squeezed(axis: 0), values: raw.values.squeezed(axis: 0),
                        owner: nil)
                })
            guard !pool.writeValidation.isFaulted else {
                retainedQuantizedViews = []
                return faultOutput(queries)
            }
            retainedQuantizedViews = retainsChunkForBorrowers ? result.views : []
            output = result.output
        } else if l == 1 {
            retainedPrefillKV = []
            dropPrefillMirrorsForDecodeCall()
            if usesGatheredNativeDecode {
                output = decodeExactSDPA(
                    queries: queries, keys: keys, values: values,
                    rows: pagedRows, scale: scale, sinks: effectiveSinks)
            } else {
                // Decode: reserve each row's destination host-side; the kernel
                // writes the tiles IN PLACE before attending (fused write —
                // the slabs are never versioned through MLX ops).
                let targets: [(page: Int32, slot: Int)]
                if mtpSerializesRectangularAttention {
                    targets = pagedRows.map { $0.commitDecodeWrite() }
                } else {
                    targets = pagedRows.map { $0.prepareDecodeWrite() }
                }
                guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
                output = dispatchDecode(
                    queries: queries,
                    newKeys: keys.squeezed(axis: 2),
                    newValues: values.squeezed(axis: 2),
                    writeTargets: targets,
                    rows: pagedRows, scale: scale, sinks: effectiveSinks, metadata: metadata,
                    packet: packet)
            }
        } else if mtpSerializesRectangularAttention {
            // MTP rectangular verification: the round batches the
            // weight-bound model body across the `1 + k` columns, but
            // attention is serialised per column. Each column reserves its
            // own destination and the kernel fuses the write, exactly as a
            // standalone decode step would. This branch is checked BEFORE
            // the prompt-chunk branch: an MTP round's `[B, 1 + k]` call is
            // rectangular VERIFICATION, never a packed prompt chunk.
            retainedPrefillKV = []
            dropPrefillMirrorsForDecodeCall()
            output = attendRectangularColumns(
                queries: queries, keys: keys, values: values,
                rows: pagedRows, scale: scale, sinks: effectiveSinks)
        } else {
            precondition(
                boundSpanContext == nil || b == 1,
                "[PagedLayerCache] span-bearing chunks are never packed")
            // Prompt chunk. `b == 1` is the ordinary per-request shape;
            // `b > 1` is WS-2.1 PACKED prefill, which is the SAME work run
            // once per row. Nothing here reads a batchmate: the gather
            // walks THIS row's page table, the write lands in THIS row's
            // pages, and the mask is built from THIS row's absolute
            // positions. That is why a packed row is bit-identical to the
            // row run alone, and why cross-row contamination is not a
            // property the mask has to establish.
            //
            // WS-1.2: assemble each chunk's KV BEFORE writing it, so this
            // path only ever asks the ring for `window - 1` tokens. The
            // chunk's own K/V need no gather at all — they are the
            // arguments. A row in a FROZEN REPLAY is the one exception, and
            // it is why the write lives inside `prefillKVWritingChunk`
            // instead of out here: that row's chunk half comes from the
            // pages too, and it has to be read AFTER the cursor moves.
            //
            // Gathering AFTER the write instead asks for
            // `window - 1 + chunk` (`retainedCount` with
            // `lastUpdateTokens == chunk`), which is exactly the term that
            // would force `ringPageCount` to carry `maxPrefillChunk` again
            // and put gemma-4's windowed layers back at the 97 pages a
            // 1,024-token window used to cost. With the gather hoisted the
            // ring only has to satisfy `ringPages * pageSize >= window - 1`,
            // which is what let it drop to `window + maxSpeculativeSpan`
            // (65 pages; derive it from `ringPageCount`). Under that sizing a
            // post-write gather is not merely wasteful, it aborts the
            // process on `gatherRange`'s eviction precondition for any
            // windowed chunk past `pageSize + 1` tokens.
            //
            // The batch-axis decomposition is `CBv2AttentionV1.packedPerRow`,
            // shared with the contiguous backend so "packed" cannot mean two
            // different things depending on storage. Only the per-row BODY
            // is paged's own, and it has to be: contiguous updates the row
            // and masks in relative coordinates, this gathers pages before
            // writing and masks in absolute ones.
            var views: [PrefillKV] = []
            views.reserveCapacity(b)
            let chunkSinks = prefillSinks(effectiveSinks, queryDType: queries.dtype)
            output = CBv2AttentionV1.packedPerRow(batch: b) { index, slice in
                let row = pagedRows[index]
                let rawKV = prefillKVWritingChunk(
                    row: row, chunkKeys: slice(keys), chunkValues: slice(values),
                    dtype: queries.dtype)
                let kv = prepareRetainedWork(rawKV, row: row)
                views.append(kv)
                return prefillAttend(
                    queries: slice(queries), kv: kv, scale: scale, sinks: chunkSinks)
            }
            retainedPrefillKV = retainsChunkForBorrowers ? views : []
        }
        guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
        // Advance offsets ON-DEVICE (uniform L for every row in the call:
        // decode is [B,1], a prompt chunk is [1,chunk], and a packed group
        // is [B,chunk] with one common chunk length) — the rows just
        // advanced their absolute counters by exactly L, so the cached
        // device array tracks them without a per-step host rebuild.
        advancePositionOffsets(by: l)
        return finishAttentionCall(output)
    }

    /// Whether `writePromptKVWithoutAttention` may stand in for this layer's
    /// prompt-chunk `updateAndAttend`: plain native K/V whose attention call
    /// carries nothing beyond the write and the offset advance — no quantized
    /// group, step-owned tickets, metadata/packet observer, span, MTP mode,
    /// borrower retention or asymmetric heads. Scalars only.
    public var acceptsPromptKVWithoutAttention: Bool {
        !pagedRows.isEmpty && !pool.writeValidation.isFaulted
            && kind.headDim == kind.valueHeadDim && kind.sharesKVWithLayer == nil
            && pool.groupKey(forLayer: layerIndex).quantization == nil
            && !pool.usesStepOwnedAttention && attentionMetadata == nil
            && attentionPacket == nil && boundSpanContext == nil
            && !mtpSerializesRectangularAttention && !mtpBatchesRectangularAttention
            && !retainsChunkForBorrowers
    }

    /// Commit a `[B, Hkv, L > 1, D]` prompt chunk exactly as `updateAndAttend`
    /// would — same validation, same per-row `PagedSequenceKV.write` of the
    /// same tensors, same on-device offset advance — but build no history
    /// view and attend nothing. For a caller that never reads the layer's
    /// output (the final layer of a `.evaluationOnly` prompt chunk). The
    /// write is committed through `innerState()`, as for every prompt chunk.
    public func writePromptKVWithoutAttention(keys: MLXArray, values: MLXArray) {
        precondition(acceptsPromptKVWithoutAttention, "KV-only prompt write is not qualified")
        precondition(keys.ndim == 4 && keys.dim(2) > 1, "KV-only write is for prompt chunks")
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex),
            pool.writeValidation.validateShape(
                keys: keys, values: values,
                group: pool.groupKey(forLayer: layerIndex), rank: 4, batch: pagedRows.count,
                tokens: keys.dim(2), layerIndex: layerIndex)
        else { return }
        let b = keys.dim(0)
        precondition(b == pagedRows.count, "keys batch \(b) != rows \(pagedRows.count)")
        for (index, row) in pagedRows.enumerated() {
            let rowKeys = b == 1 ? keys : keys[index ..< (index + 1)]
            let rowValues = b == 1 ? values : values[index ..< (index + 1)]
            row.write(keys: rowKeys.squeezed(axis: 0), values: rowValues.squeezed(axis: 0))
        }
        retainedPrefillKV = []
        kvOnlyPromptWritesForTesting += 1
        advancePositionOffsets(by: keys.dim(2))
    }

    /// Commit all `L` K/V tokens of a B1 full-attention prompt chunk, then run
    /// blocked SDPA on only the trailing `tailQueryRows` queries (used on
    /// layer 39 when earlier query rows are discarded: `DARKBLOOM_QWEN4_LAST_LAYER_ATTN_LAST_BLOCK`).
    /// Returns `[1, QH, tailQueryRows, D]` bit-identical to the trailing slice
    /// of `updateAndAttend`, or `nil` before any state mutation if ineligible.
    public func qwen4AttendDensePrefillTail(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        scale: Float, tailQueryRows: Int
    ) -> MLXArray? {
        guard acceptsPromptKVWithoutAttention, pagedRows.count == 1,
            kind.attention == .full, !kind.isBidirectional,
            queries.ndim == 4, queries.dim(0) == 1,
            keys.ndim == 4, values.ndim == 4,
            keys.dim(0) == 1, values.dim(0) == 1,
            keys.dim(2) == queries.dim(2), values.dim(2) == queries.dim(2)
        else { return nil }
        let l = queries.dim(2)
        let blockSize = CBv2AttentionV1.queryBlockSize
        guard tailQueryRows > 0, tailQueryRows < l,
            tailQueryRows % blockSize == 0, (l - tailQueryRows) % blockSize == 0,
            CBv2AttentionV1.shouldBlockQueries(l),
            !CBv2AttentionV1.usesFusedCausalPrefill(
                kind: kind, queries: queries, values: values, softcap: attentionSoftcap,
                hasSpanContext: false),
            !pagedRows[0].isReleased,
            pagedRows[0].frozenHighWater <= pagedRows[0].absoluteOffset
        else { return nil }
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex),
            pool.writeValidation.validateShape(
                keys: keys, values: values,
                group: pool.groupKey(forLayer: layerIndex), rank: 4, batch: 1,
                tokens: l, layerIndex: layerIndex)
        else { return nil }
        let row = pagedRows[0]
        let kv = prefillKVWritingChunk(
            row: row, chunkKeys: keys, chunkValues: values, dtype: queries.dtype)
        let output = prefillAttend(
            queries: queries, kv: kv, scale: scale, sinks: nil,
            startOffset: l - tailQueryRows)
        retainedPrefillKV = []
        advancePositionOffsets(by: l)
        return finishAttentionCall(output)
    }

    /// Commit a B1 full-attention prompt chunk (`history + L <= 512`) and run
    /// fused NAX attention + gate (`[1, L, 4096]`). Returns nil before any state
    /// change when ineligible; caller then keeps the parent path.
    public func qwen4AttendDensePrefillGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float
    ) -> MLXArray? {
        guard pagedRows.count == 1, kind.qwen4IndexerCompressRatio != nil,
            kind.attention == .full, !kind.isBidirectional, kind.headDim == 256,
            kind.valueHeadDim == 256, kind.sharesKVWithLayer == nil,
            attentionSoftcap == nil, boundSpanContext == nil, attentionMetadata == nil,
            attentionPacket == nil, !pool.usesStepOwnedAttention,
            !pool.writeValidation.isFaulted,
            pool.groupKey(forLayer: layerIndex).quantization == nil,
            queries.dim(2) >= 128, queries.dim(2) == keys.dim(2),
            !pagedRows[0].isReleased, pagedRows[0].windowSize == nil,
            pagedRows[0].frozenHighWater <= pagedRows[0].absoluteOffset,
            CBv2Qwen4CausalSoftmax.canAttendPrefillGated(
                queries: queries, keys: keys, values: values, gate: gate,
                historyCount: pagedRows[0].absoluteOffset - pagedRows[0].baseOffset,
                blockSize: CBv2AttentionV1.queryBlockSize),
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return nil }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: pool.groupKey(forLayer: layerIndex),
                rank: 4, batch: 1, tokens: queries.dim(2), layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: pagedRows, writing: true, sinks: nil),
            beginAttentionWork(queries: queries, rows: pagedRows)
        else { return nil }
        let kv = prefillKVWritingChunk(
            row: pagedRows[0], chunkKeys: keys, chunkValues: values, dtype: queries.dtype)
        let fused =
            CBv2Qwen4CausalSoftmax.attendPrefillGated(
                queries: queries, keys: cast(kv.keys, to: queries.dtype),
                values: cast(kv.values, to: queries.dtype), gate: gate, scale: scale,
                blockSize: CBv2AttentionV1.queryBlockSize)
            ?? (prefillAttend(queries: queries, kv: kv, scale: scale, sinks: nil)
            .transposed(0, 2, 1, 3) * sigmoid(gate)).reshaped(1, queries.dim(2), -1)
        retainedPrefillKV = []
        advancePositionOffsets(by: queries.dim(2))
        return finishAttentionCall(fused)
    }

    /// Write K/V without leftover dense SDPA so gathered QSA can attend the
    /// selected blocks only. B1 full-attention rows only.
    public func updateKVAndAdvanceOffsets(
        keys: MLXArray, values: MLXArray
    ) -> [(keys: MLXArray, values: MLXArray)] {
        guard kind.headDim == kind.valueHeadDim else {
            pool.writeValidation.refuse(
                "asymmetric Qwen selected/last-query specialization is unqualified",
                expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
            return []
        }
        precondition(
            kind.sharesKVWithLayer == nil,
            "PagedLayerCache: KV-shared layer \(layerIndex) owns no storage")
        precondition(
            pagedRows.count == keys.dim(0), "PagedLayerCache: K/V batch does not match rows")
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        var views: [(keys: MLXArray, values: MLXArray)] = []
        views.reserveCapacity(pagedRows.count)
        let length = keys.dim(2)
        if length == 1 {
            // A decode write bypasses the prompt mirror: its rows have left
            // their prompts, so their mirrors go (they would miss these rows).
            // Another row's charged mirror kept across decode calls stays
            // (`dropPrefillMirrorsForDecodeCall`): this call writes none of
            // that row's pages.
            dropPrefillMirrorsForDecodeCall()
            for (rowIndex, row) in pagedRows.enumerated() {
                row.write(
                    keys: keys[rowIndex ..< rowIndex + 1].squeezed(axis: 0),
                    values: values[rowIndex ..< rowIndex + 1].squeezed(axis: 0))
                views.append(row.attendableViews())
            }
        } else {
            for (rowIndex, row) in pagedRows.enumerated() {
                let kv = prefillKVWritingChunk(
                    row: row,
                    chunkKeys: keys[rowIndex ..< rowIndex + 1],
                    chunkValues: values[rowIndex ..< rowIndex + 1],
                    dtype: keys.dtype)
                views.append((kv.keys, kv.values))
            }
        }
        advancePositionOffsets(by: length)
        return views
    }

    public func qwen4CanGatherSelectedKV(keys: MLXArray, values: MLXArray) -> Bool {
        guard !pool.writeValidation.isFaulted, pagedRows.count == 1, kind.sharesKVWithLayer == nil,
            !retainsChunkForBorrowers, boundSpanContext == nil,
            // Five chained drafts plus the target seed use six columns.
            keys.ndim == 4, keys.dim(0) == 1, (1 ... 6).contains(keys.dim(2)),
            keys.shape == values.shape, keys.dtype == values.dtype,
            pagedRows[0].supportsQwen4SelectedGather
        else { return false }
        let group = pool.group(pagedRows[0].groupKey)
        return keys.dtype == group.dtype && keys.dim(1) == group.key.kvHeads
            && keys.dim(3) == group.key.headDim
    }

    public func qwen4UpdateAndGatherSelectedKV(
        keys: MLXArray, values: MLXArray, tokenIndices: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        precondition(qwen4CanGatherSelectedKV(keys: keys, values: values))
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        // Decode or a verify window, written past the prompt mirror: drop its
        // row's mirror. Another row's charged mirror kept across decode calls
        // stays (`dropPrefillMirrorsForDecodeCall`).
        dropPrefillMirrorsForDecodeCall()
        let row = pagedRows[0]
        row.write(keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        advancePositionOffsets(by: keys.dim(2))
        return row.gatherSelected(tokenIndices)
    }

    public func qwen4CanGatherSelectedBlocks(keys: MLXArray, values: MLXArray) -> Bool {
        qwen4CanGatherSelectedKV(keys: keys, values: values)
            && pagedRows[0].supportsQwen4SelectedBlockGather
    }

    /// Whether this cache's row uses the vectorized selected-block gather
    /// kernels (the multi-slot batched gather's precondition).
    public var qwen4SelectedGatherVectorized: Bool {
        pagedRows.first?.gatherV2 ?? false
    }

    public func qwen4UpdateAndGatherSelectedBlocks(
        keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray, queryOffset: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        precondition(qwen4CanGatherSelectedBlocks(keys: keys, values: values))
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        // Decode or a verify window, written past the prompt mirror: drop its
        // row's mirror. Another row's charged mirror kept across decode calls
        // stays (`dropPrefillMirrorsForDecodeCall`).
        dropPrefillMirrorsForDecodeCall()
        let row = pagedRows[0]
        row.write(keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        advancePositionOffsets(by: keys.dim(2))
        return row.gatherSelectedBlocks(
            selectedBlocks, queryOffset: queryOffset, keyTokens: queryOffset + keys.dim(2))
    }

    /// `qwen4UpdateAndGatherSelectedBlocks` for a reader that takes the selected rows
    /// from the pages itself: the same write and advance, then nil once `reading` has
    /// the pages (it must call their `finished`). Where they can't be handed out
    /// (`PagedJointSelectedGather.pages`), the copy as above.
    package func qwen4UpdateAndReadSelectedBlocks(
        keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray, queryOffset: Int,
        reading: (PagedJointPages) -> Void
    ) -> (keys: MLXArray, values: MLXArray)? {
        precondition(qwen4CanGatherSelectedBlocks(keys: keys, values: values))
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        dropPrefillMirrorsForDecodeCall()
        let row = pagedRows[0]
        let width = keys.dim(2)
        row.write(keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        advancePositionOffsets(by: width)
        if PagedJointSelectedGather.active, row.gatherV2, !pool.usesStepOwnedAttention,
            !pool.writeValidation.isFaulted, row.absoluteOffset == queryOffset + width,
            let pages = PagedJointSelectedGather.pages(
                group: pool.group(row.groupKey),
                requests: [
                    row.jointGatherRequest(offset: queryOffset, keyTokens: queryOffset + width)
                ], width: width)
        {
            reading(pages)
            return nil
        }
        return row.gatherSelectedBlocks(
            selectedBlocks, queryOffset: queryOffset, keyTokens: queryOffset + width)
    }

    /// `qwen4CanGatherSelectedBlocks` for 1...6 query columns (decode or MTP
    /// verify) whose gather goes into `batch` (`PagedSelectedBlockBatch`).
    /// Checked before any write.
    public func qwen4CanGatherSelectedBlocks(
        keys: MLXArray, values: MLXArray, into batch: PagedSelectedBlockBatch
    ) -> Bool {
        qwen4CanGatherSelectedBlocks(keys: keys, values: values)
            && pagedRows[0].canGatherSelectedBlocks(queries: keys.dim(2), into: batch)
    }

    /// `qwen4UpdateAndGatherSelectedBlocks` of 1...6 query columns (Qwen4 A3B
    /// batched sparse decode or verify rows): the same write and advance, then
    /// the same rows gathered into contiguous slots of `batch` instead of
    /// arrays of its own. Returns the first slot.
    public func qwen4UpdateAndGatherSelectedBlocks(
        keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray, queryOffset: Int,
        into batch: PagedSelectedBlockBatch, slotsPerThreadgroup: Int = 1
    ) -> Int {
        precondition(qwen4CanGatherSelectedBlocks(keys: keys, values: values, into: batch))
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        // Decode or a verify window, written past the prompt mirror: drop its
        // row's mirror. Another row's charged mirror kept across decode calls
        // stays (`dropPrefillMirrorsForDecodeCall`).
        dropPrefillMirrorsForDecodeCall()
        let row = pagedRows[0]
        row.write(keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        advancePositionOffsets(by: keys.dim(2))
        return row.gatherSelectedBlocks(
            selectedBlocks, queryOffset: queryOffset, keyTokens: queryOffset + keys.dim(2),
            into: batch, slotsPerThreadgroup: slotsPerThreadgroup)
    }

    /// `qwen4UpdateAndGatherSelectedBlocks(_:into:)` for every request of a
    /// layer's window at once (`PagedJointSelectedGather`): the same checks,
    /// reservations and advances in the same order, then one write and one
    /// gather. `selected` is `[1, requests * W, 512]`, `batch` empty and exactly
    /// as large; `joined` are the arrays `keys` and `values` were cut from. False, with nothing changed, where the requests must take
    /// their own launches. After the first reservation there is no way back:
    /// either every request's slots are filled or a fault is recorded here, and
    /// the engine rejects the step, as after a refused `write`.
    package static func qwen4UpdateAndGatherSelectedBlocks(
        together caches: [PagedLayerCache], keys: [MLXArray], values: [MLXArray],
        joined: (keys: MLXArray, values: MLXArray)? = nil,
        selected: MLXArray, offsets: [Int], into batch: PagedSelectedBlockBatch,
        reading: ((PagedJointPages) -> Void)? = nil
    ) -> Bool {
        guard PagedJointSelectedGather.active, let first = caches.first,
            (2 ... PagedJointSelectedGather.maximumRequests).contains(caches.count),
            keys.count == caches.count, values.count == caches.count,
            offsets.count == caches.count, batch.count == 0
        else { return false }
        let pool = first.pool
        let groupKey = pool.groupKey(forLayer: first.layerIndex)
        let group = pool.group(groupKey)
        let width = keys[0].dim(2)
        guard batch.capacity == caches.count * width,
            PagedJointSelectedGather.accepts(group: group), !pool.usesStepOwnedAttention,
            !pool.writeValidation.isFaulted,
            joined.map({ [$0.keys, $0.values] })?.allSatisfy({
                $0.shape == [caches.count, 2, width, 256] && $0.dtype == groupKey.dtype
            }) ?? true,
            Set(caches.map { ObjectIdentifier($0.pagedRows[0]) }).count == caches.count,
            caches.indices.allSatisfy({ index in
                let cache = caches[index]
                let row = cache.pagedRows[0]
                return cache.pool === pool && cache.layerIndex == first.layerIndex
                    && cache.pagedRows.count == 1 && keys[index].shape == [1, 2, width, 256]
                    && cache.qwen4CanGatherSelectedBlocks(
                        keys: keys[index], values: values[index], into: batch)
                    && cache.qwen4SelectedGatherVectorized
                    && offsets[index] >= PagedJointSelectedGather.minimumOffset
                    && row.groupKey == groupKey && !row.isReleased && row.windowSize == nil
                    && row.ringPages == nil && row.absoluteOffset == offsets[index]
                    && row.absoluteOffset >= row.frozenHighWater
                    && row.absoluteOffset + width <= row.maxLength
                    && pool.writeValidation.validate(
                        keys: keys[index], values: values[index], expected: groupKey.dtype)
            })
        else { return false }
        var slots: [Int32] = []
        for (index, cache) in caches.enumerated() {
            CBv2LayerSubmission.layerBoundary(
                layer: cache.layerIndex, [keys[index], values[index]])
            cache.dropPrefillMirrorsForDecodeCall()
            guard PagedJointSelectedGather.refusedRequest != index,
                let reserved = cache.pagedRows[0].reserveNativeWriteSlots(count: width)
            else {
                pool.writeValidation.refuse(
                    "a request of a joint write could not reserve its slots",
                    expected: groupKey.dtype, layerIndex: cache.layerIndex)
                return true
            }
            slots += reserved
            cache.advancePositionOffsets(by: width)
        }
        CBv2WayCounts.took(.jointWrite, caches.count)
        PagedBoundRowsTransfer.write(
            group: group, slots: slots, keys: joined?.keys ?? concatenated(keys, axis: 0),
            values: joined?.values ?? concatenated(values, axis: 0))
        let requests = caches.enumerated().map { index, cache in
            cache.pagedRows[0].jointGatherRequest(
                offset: offsets[index], keyTokens: offsets[index] + width)
        }
        if let reading,
            let pages = PagedJointSelectedGather.pages(
                group: group, requests: requests, width: width)
        {
            reading(pages)
            return true
        }
        if let rows = PagedJointSelectedGather.gather(
            group: group, requests: requests, selected: selected, width: width)
        {
            batch.fill(rows, group: group)
        } else {  // more segments than one launch binds
            CBv2WayCounts.took(.splitCopy, caches.count)
            for (index, cache) in caches.enumerated() {
                let base = index * width
                _ = cache.pagedRows[0].gatherSelectedBlocks(
                    selected[0..., base ..< base + width], queryOffset: offsets[index],
                    keyTokens: offsets[index] + width, into: batch)
            }
        }
        if batch.count != batch.capacity {
            pool.writeValidation.refuse(
                "a joint gather left rows without their keys and values",
                expected: groupKey.dtype, layerIndex: first.layerIndex)
        }
        return true
    }

    public func attendBorrowing(
        source: CBv2AttendingLayerCache,
        queries: MLXArray, scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries])
        if kind.headDim != kind.valueHeadDim {
            // A shared storage group proves geometry, not model-layer ownership.
            // Refuse the wrong producer before gathering or borrowing chunk views.
            guard let owner = kind.sharesKVWithLayer,
                let source = source as? PagedLayerCache, source.pool === pool,
                source.layerIndex == owner, source.kind.sharesKVWithLayer == nil,
                source.kind.headDim == kind.headDim, source.kind.valueHeadDim == kind.valueHeadDim,
                source.kind.kvHeads == kind.kvHeads, source.kind.attention == kind.attention,
                validateGatheredCall(
                    queries: queries, rows: source.pagedRows, writing: false, sinks: sinks)
            else {
                pool.writeValidation.refuse(
                    "invalid asymmetric borrower/source binding",
                    expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                return faultOutput(queries)
            }
        }
        precondition(kind.sharesKVWithLayer != nil, "attendBorrowing requires a KV-shared layer")
        guard let src = source as? PagedLayerCache else {
            fatalError("[PagedLayerCache] can only borrow from another PagedLayerCache")
        }
        guard beginAttentionWork(queries: queries, rows: src.pagedRows) else {
            return faultOutput(queries)
        }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }
        precondition(
            kind.attention == src.kind.attention,
            "KV-shared layer must share the source layer's attention type")
        let l = queries.dim(2)
        // Same sink gate as updateAndAttend, keyed on THIS layer's kind.
        let effectiveSinks = kind.hasSinks ? sinks : nil
        if pool.groupKey(forLayer: layerIndex).quantization != nil {
            guard src.layerIndex == kind.sharesKVWithLayer, src.pool === pool,
                src.retainedQuantizedViews.count == queries.dim(0)
            else {
                pool.writeValidation.refuse(
                    "packed borrower requires its actual source view",
                    expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                return faultOutput(queries)
            }
            let outputs = src.retainedQuantizedViews.enumerated().map { index, view in
                PagedQuantizedLayerOperation.attend(
                    queries: queries[index ..< index + 1], view: view, kind: kind,
                    params: params(scale: scale), sinks: preparedSinks(effectiveSinks),
                    softcap: attentionSoftcap != nil, spans: boundSpanContext,
                    source: pool.kernelSource)
            }
            return finishAttentionCall(
                outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0))
        } else if l == 1 {
            if usesGatheredNativeDecode {
                return finishAttentionCall(
                    decodeExactSDPA(
                        queries: queries, keys: nil, values: nil,
                        rows: src.pagedRows, scale: scale, sinks: effectiveSinks))
            }
            return dispatchDecode(
                queries: queries, rows: src.pagedRows, scale: scale, sinks: effectiveSinks,
                tableProvider: src)
        } else if mtpSerializesRectangularAttention {
            // Same per-column serialisation, minus the writes: the source
            // layer owns the KV and already wrote all L columns. That is
            // precisely why the columns need an explicit `qPosFromEnd` —
            // the source rows' `absoluteOffset` has ALREADY advanced by L,
            // so `decodeAttendRange` on its own would resolve every column
            // to the last one.
            return attendRectangularColumns(
                queries: queries, keys: nil, values: nil,
                rows: src.pagedRows, scale: scale, sinks: effectiveSinks,
                tableProvider: src)
        } else {
            let b = queries.dim(0)
            precondition(
                b == src.pagedRows.count,
                "borrowed chunk batch \(b) != source rows \(src.pagedRows.count)")
            // The source assembled `gather(window history) ++ chunk` before
            // it wrote, and the post-write ring cannot reproduce the older
            // part of it (WS-1.2), so the borrower attends the SOURCE's
            // retained views rather than re-gathering — one per packed row,
            // in row order. `retainsChunkForBorrowers` is only ever cleared
            // for a layer no sibling borrows from, so reaching this with no
            // retained views means the bank wired the KV-sharing graph
            // wrong.
            guard src.retainedPrefillKV.count == b else {
                if pool.usesStepOwnedAttention {
                    pool.writeValidation.refuse(
                        "sealed borrower has no producer chunk loan",
                        expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                    return faultOutput(queries)
                }
                fatalError(
                    "[PagedLayerCache] layer \(layerIndex) borrows from layer "
                        + "\(src.layerIndex), which retained \(src.retainedPrefillKV.count) "
                        + "chunk views for \(b) rows — the source was told it has no "
                        + "borrowers, or it last ran a decode step")
            }
            // Same shared batch-axis decomposition as the owning path.
            let chunkSinks = prefillSinks(effectiveSinks, queryDType: queries.dtype)
            let output = CBv2AttentionV1.packedPerRow(batch: b) { index, slice in
                let kv = src.retainedPrefillKV[index]
                if pool.usesStepOwnedAttention {
                    let row = src.pagedRows[index]
                    guard let work = pool.activeAttentionWork, let loan = kv.workLoan,
                        loan.generation == work.generation, loan.layer == src.layerIndex,
                        loan.serial == row.serial,
                        loan.range == (kv.queryStart ..< (kv.queryStart + l))
                    else {
                        pool.writeValidation.refuse(
                            "borrowed prefill loan does not match the sealed producer generation/range",
                            expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
                        return faultOutput(slice(queries))
                    }
                }
                precondition(
                    kv.queryCount == l,
                    "borrowed chunk is \(kv.queryCount) tokens, queries are \(l)")
                return prefillAttend(
                    queries: slice(queries), kv: kv, scale: scale, sinks: chunkSinks)
            }
            return finishAttentionCall(output)
        }
    }

    // MARK: - Decode path (paged kernel)

    /// Flash-Next QSA: page write + gather + contiguous SDPA. The segmented
    /// Metal decode kernel is still native paging, but it is not 1K-exact
    /// on this artifact. Default stays on the exact path.
    private var usesGatheredNativeDecode: Bool {
        kind.headDim != kind.valueHeadDim
            || (kind.qwen4IndexerCompressRatio != nil
                && attentionSoftcap == nil
                && !kind.isBidirectional)
    }

    /// Write (when this layer owns KV), gather the visible page range, and
    /// attend with mask-free SDPA — the same terminal contiguous decode uses.
    private func decodeExactSDPA(
        queries: MLXArray, keys: MLXArray?, values: MLXArray?,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?,
        qPosFromEnd: Int = 0
    ) -> MLXArray {
        precondition((keys == nil) == (values == nil))
        let b = queries.dim(0)
        precondition(b == rows.count, "exact paged decode batch \(b) != rows \(rows.count)")
        let querySinks = prefillSinks(sinks, queryDType: queries.dtype)
        if b > 1, qPosFromEnd == 0, let keys, let values,
            let shared = decodeExactSharedTransfers(
                queries: queries, keys: keys, values: values, rows: rows, scale: scale,
                sinks: querySinks)
        {
            return shared
        }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(b)
        for index in 0 ..< b {
            let row = rows[index]
            if let keys, let values {
                precondition(qPosFromEnd == 0, "owning exact decode writes the frontier column")
                row.write(
                    keys: keys[index ..< index + 1].squeezed(axis: 0),
                    values: values[index ..< index + 1].squeezed(axis: 0))
            }
            let range = attendRange(row: row, qPosFromEnd: qPosFromEnd)
            let (gatheredKeys, gatheredValues) = row.gatherRange(
                start: range.start, count: range.length)
            let query = queries[index ..< index + 1]
            if let softcap = attentionSoftcap {
                outputs.append(
                    PagedAttentionReference.composedAttention(
                        queries: query,
                        keys: cast(gatheredKeys, to: query.dtype),
                        values: cast(gatheredValues, to: query.dtype),
                        scale: scale, sinks: querySinks, softcap: softcap))
            } else {
                outputs.append(
                    MLXFast.scaledDotProductAttention(
                        queries: query,
                        keys: cast(gatheredKeys, to: query.dtype),
                        values: cast(gatheredValues, to: query.dtype),
                        scale: scale, mask: .none, sinks: querySinks))
            }
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
    }

    /// `decodeExactSDPA` for several owning rows of a segmented native pool
    /// with one write and one gather pass shared by the rows
    /// (`sharedRowWriteAndGather`); each row runs the same SDPA on the same
    /// values (its slice of the shared read). Nil, before any row changes,
    /// where a row needs the per-row loop.
    private func decodeExactSharedTransfers(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?
    ) -> MLXArray? {
        guard keys.ndim == 4, keys.dim(2) == 1 else { return nil }
        switch sharedRowWriteAndGather(keys: keys, values: values, rows: rows) {
        case .ineligible:
            return nil
        case .fault:
            return faultOutput(queries)
        case .rows(let gathered):
            // Qwen4 QSA rows below the two-pass threshold: one launch for every
            // row (`PagedRowsVectorSDPA`, each row's own call's bits).
            if kind.qwen4IndexerCompressRatio != nil, sinks == nil,
                let combined = lastSharedGather,
                let attended = PagedRowsVectorSDPA.attend(
                    queries: queries, keys: combined.keys, values: combined.values,
                    rows: combined.ranges, scale: scale)
            {
                lastSharedGather = nil
                PagedSharedRowTransfersInvocation.record(rows: rows.count)
                return attended
            }
            lastSharedGather = nil
            var outputs: [MLXArray] = []
            outputs.reserveCapacity(rows.count)
            for (index, kv) in gathered.enumerated() {
                outputs.append(
                    MLXFast.scaledDotProductAttention(
                        queries: queries[index ..< index + 1],
                        keys: cast(kv.keys, to: queries.dtype),
                        values: cast(kv.values, to: queries.dtype),
                        scale: scale, mask: .none, sinks: sinks))
            }
            PagedSharedRowTransfersInvocation.record(rows: rows.count)
            return concatenated(outputs, axis: 0)
        }
    }

    enum SharedRowTransfer {
        case ineligible
        case fault
        /// Each row's final visible range `[1, kvHeads, count, D]`.
        case rows([(keys: MLXArray, values: MLXArray)])
    }

    /// Several owning rows' `[B, kvHeads, L, D]` K/V written and read in
    /// shared passes on a segmented native pool: every row's slots are
    /// reserved exactly as its own `write` reserves them, the columns land
    /// in the same pages, and each row's visible range is read in the same
    /// order (one gather over the rows' concatenated slots). Ineligible,
    /// before any row changes, where a row needs `write`/`gatherRange`'s
    /// other branches (frozen replay, windows, quantized or asymmetric
    /// groups, step-owned attention, soft caps).
    /// `DARKBLOOM_CBV2_PAGED_SHARED_ROW_TRANSFERS=0` keeps one write and one
    /// gather per row.
    private func sharedRowWriteAndGather(
        keys: MLXArray, values: MLXArray, rows: [PagedSequenceKV]
    ) -> SharedRowTransfer {
        let group = pool.group(pool.groupKey(forLayer: layerIndex))
        guard keys.ndim == 4 else { return .ineligible }
        let l = keys.dim(2)
        guard Self.sharedRowTransfers, rows.count > 1, attentionSoftcap == nil, l >= 1,
            group.segmentLayout != nil, group.key.quantization == nil,
            !group.key.isAsymmetric, !pool.usesStepOwnedAttention,
            values.shape == keys.shape, keys.dim(0) == rows.count,
            rows.allSatisfy({
                $0.pool === pool && !$0.isReleased && $0.windowSize == nil
                    && $0.ringPages == nil && $0.groupKey == group.key
                    && $0.absoluteOffset >= $0.frozenHighWater
                    && $0.absoluteOffset + l <= $0.maxLength
            }),
            pool.writeValidation.validate(
                keys: keys, values: values, expected: group.dtype, layerIndex: layerIndex)
        else { return .ineligible }
        var writeSlots: [Int32] = []
        writeSlots.reserveCapacity(rows.count * l)
        for row in rows {
            // A refused reservation records its own fault; the engine
            // rejects this graph and retires the cohort.
            guard let slots = row.reserveNativeWriteSlots(count: l) else { return .fault }
            writeSlots.append(contentsOf: slots)
        }
        let heads = group.key.kvHeads
        pool.writeTokens(
            group: group.key, slots: writeSlots,
            keys: keys.transposed(1, 0, 2, 3).reshaped(heads, rows.count * l, -1),
            values: values.transposed(1, 0, 2, 3).reshaped(heads, rows.count * l, -1))
        guard !pool.writeValidation.isFaulted else { return .fault }
        var readSlots: [Int32] = []
        var ranges: [(start: Int, count: Int)] = []
        ranges.reserveCapacity(rows.count)
        for row in rows {
            let range = row.decodeAttendRange
            guard let slots = row.nativeGatherSlots(start: range.start, count: range.length)
            else { return .fault }
            ranges.append((readSlots.count, range.length))
            readSlots.append(contentsOf: slots)
        }
        // Qwen4 A3B multirow rows (`PagedGatherCapacity`): the gather at a
        // capacity rounded up to a token step, so its allocation's size holds
        // across steps; every caller reads only `ranges` (the first
        // `readSlots.count` columns). nil elsewhere: today's exact size.
        let capacity = PagedGatherCapacity.capacity(forTotal: readSlots.count)
        if capacity != nil { sharedGatherCapacityForTesting += 1 }
        let combined = PagedSegmentTransfers.gatherCombined(
            group: group, slots: readSlots, capacity: capacity)
        // Views of the one gather (an integer subscript would copy it).
        // `[1, kvHeads, columns, D]`, columns >= every range's end.
        let allKeys = combined[0 ..< 1].squeezed(axis: 0)
        let allValues = combined[1 ..< 2].squeezed(axis: 0)
        lastSharedGather = (allKeys, allValues, ranges)
        return .rows(
            ranges.map { range in
                let columns = range.start ..< range.start + range.count
                return (allKeys[0..., 0..., columns, 0...], allValues[0..., 0..., columns, 0...])
            })
    }

    /// The shared gather of the last `sharedRowWriteAndGather` (every row's
    /// range in one `[1, kvHeads, total, D]` pair), for its caller only.
    private var lastSharedGather:
        (keys: MLXArray, values: MLXArray, ranges: [(start: Int, count: Int)])?

    static let sharedRowTransfers: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PAGED_SHARED_ROW_TRANSFERS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Write every owning column, gather the final visible range once, then
    /// mask-free SDPA each query against the prefix it already used. Sliding
    /// windows can move `start` per column, so those stay on the per-column
    /// gather. Same terminal as `decodeExactSDPA`; only the gather is shared.
    /// One symbolic-`.causal` SDPA on the rectangle failed frozen 1K
    /// (`c3040910…` vs `54e2a1f5…`): at 1,024+ keys MLX takes its two-pass
    /// kernel, whose blocking depends on the key count. Below that threshold
    /// Qwen4 QSA windows take one causal call (`PagedCausalVectorVerify`,
    /// which states why each column keeps its bits there).
    private func decodeExactRectangularSDPA(
        queries: MLXArray, keys: MLXArray?, values: MLXArray?,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?
    ) -> MLXArray? {
        precondition((keys == nil) == (values == nil))
        let width = queries.dim(2)
        guard width > 1, rows.allSatisfy({ $0.windowSize == nil }) else { return nil }
        let b = queries.dim(0)
        precondition(b == rows.count, "exact rectangular batch \(b) != rows \(rows.count)")
        // Several owning rows (an MTP cohort's verify windows) share one write
        // and one read pass; each row keeps the same pages and values.
        var shared: [(keys: MLXArray, values: MLXArray)]?
        if let keys, let values {
            switch sharedRowWriteAndGather(keys: keys, values: values, rows: rows) {
            case .rows(let gathered):
                shared = gathered
                lastSharedGather = nil
                PagedSharedRowTransfersInvocation.record(rows: rows.count)
            case .fault:
                return faultOutput(queries)
            case .ineligible:
                for index in 0 ..< b {
                    rows[index].write(
                        keys: keys[index ..< index + 1].squeezed(axis: 0),
                        values: values[index ..< index + 1].squeezed(axis: 0))
                }
            }
        }
        let querySinks = CBv2AttentionV1.sdpaSinks(sinks, queryDType: queries.dtype)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(b)
        for index in 0 ..< b {
            let row = rows[index]
            let finalRange = row.decodeAttendRange
            let (gatheredKeys, gatheredValues) =
                shared?[index]
                ?? row.gatherRange(start: finalRange.start, count: finalRange.length)
            let attnKeys = cast(gatheredKeys, to: queries.dtype)
            let attnValues = cast(gatheredValues, to: queries.dtype)
            if PagedCausalVectorVerify.applies(
                enabled: kind.qwen4IndexerCompressRatio != nil, width: width,
                queryHeads: queries.dim(1), kvHeads: attnKeys.dim(1),
                keysStart: finalRange.start, keys: finalRange.length,
                columnLengths: (0 ..< width).map {
                    attendRange(row: row, qPosFromEnd: width - 1 - $0)
                }, twoPass: true)
            {
                // One causal vector-kernel call: column t visits exactly the
                // keys of its own prefix, in the same per-simdgroup order.
                outputs.append(
                    MLXFast.scaledDotProductAttention(
                        queries: queries[index ..< index + 1], keys: attnKeys, values: attnValues,
                        scale: scale, mask: .causal, sinks: querySinks))
                PagedCausalVectorVerify.record(width: width, keys: finalRange.length)
                continue
            }
            var columns: [MLXArray] = []
            columns.reserveCapacity(width)
            for t in 0 ..< width {
                let visible = attendRange(row: row, qPosFromEnd: width - 1 - t)
                precondition(
                    visible.start == finalRange.start,
                    "unwindowed rectangular column moved gather start")
                precondition(
                    visible.length <= finalRange.length,
                    "unwindowed rectangular column exceeds the shared gather")
                let query = queries[index ..< index + 1, 0..., t ..< (t + 1), 0...]
                columns.append(
                    MLXFast.scaledDotProductAttention(
                        queries: query,
                        keys: attnKeys[0..., 0..., 0 ..< visible.length, 0...],
                        values: attnValues[0..., 0..., 0 ..< visible.length, 0...],
                        scale: scale, mask: .none, sinks: querySinks))
            }
            outputs.append(concatenated(columns, axis: 2))
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
    }

    /// One fused kernel dispatch for the batch. `newKeys`/`newValues`
    /// (`[B, kvHeads, D]`) with per-row `writeTargets` make pass A write
    /// the step's tiles in place before attending; both are nil on the
    /// KV-borrowing path (the owning layer already wrote).
    ///
    /// `qPosFromEnd` is how many positions BEFORE each row's frontier this
    /// query sits: 0 (the default) is the row's last written position, i.e.
    /// ordinary decode. Only MTP rectangular verification on a KV-borrowing
    /// layer passes a non-zero value.
    private func dispatchDecode(
        queries: MLXArray,
        newKeys: MLXArray? = nil,
        newValues: MLXArray? = nil,
        writeTargets: [(page: Int32, slot: Int)]? = nil,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?,
        tableProvider: PagedLayerCache? = nil,
        qPosFromEnd: Int = 0, metadata: CBv2AttentionMetadataObservation? = nil,
        packet: CBv2AttentionPacketObservation? = nil
    ) -> MLXArray {
        precondition((newKeys == nil) == (writeTargets == nil))
        let provider = tableProvider ?? self
        let group = pool.group(rows[0].groupKey)
        guard !group.key.isAsymmetric else {
            pool.writeValidation.refuse(
                "asymmetric direct fused dispatch is unqualified", expected: group.dtype,
                layerIndex: layerIndex)
            return faultOutput(queries)
        }
        if group.segmentLayout != nil {
            let descriptors = rows.enumerated().map { index, row in
                PagedSegmentDispatchPlan.Row(
                    pages: row.table,
                    info: row.seqInfoRow(
                        attending: attendRange(row: row, qPosFromEnd: qPosFromEnd),
                        writeTarget: writeTargets?[index]),
                    identity: .init(serial: row.serial, tableVersion: row.tableVersion))
            }
            let result = PagedSegmentAttention.decode(
                queries: queries, newKeys: newKeys, newValues: newValues,
                group: group, rows: descriptors, sinks: preparedSinks(sinks),
                params: params(scale: scale), softcap: attentionSoftcap != nil,
                source: pool.kernelSource,
                dispatchCache: segmentDecodeReference ? nil : segmentDispatchCache,
                // Keep the merge scratch zero-filled. With uninitialized scratch,
                // CI's paravirtual GPU saw batched rows diverge from rows run alone.
                zeroFilledScratch: true,
                seqinfoCache: segmentDecodeReference ? nil : pool.segmentSeqinfo
            ).expandedDimensions(axis: 2)
            let output = result.dtype == queries.dtype ? result : result.asType(queries.dtype)
            metadata?.finishPaged(
                group: group, kernelOutputDType: result.dtype, output: output,
                dispatch: "paged_segmented_decode")
            packet?.finishPaged(
                group: group, row: rows[0], kernelOutputDType: result.dtype, output: output,
                dispatch: "paged_segmented_decode")
            return output
        }
        let tables = provider.deviceTables(rows: rows)

        let (seqinfo, maxAttendLength) = PagedAttentionKernel.seqinfo(
            rows.enumerated().map { i, row in
                row.seqInfoRow(
                    attending: attendRange(row: row, qPosFromEnd: qPosFromEnd),
                    writeTarget: writeTargets?[i])
            })

        let out: MLXArray
        let nextFence: MLXArray?
        do {
            (out, nextFence) = try PagedAttentionKernel.decode(
                queries: queries,
                newKeys: newKeys,
                newValues: newValues,
                kSlab: group.kSlab,
                vSlab: group.vSlab,
                tables: tables,
                seqinfo: seqinfo,
                maxAttendLength: maxAttendLength,
                sinks: preparedSinks(sinks),
                params: params(scale: scale),
                softcap: attentionSoftcap != nil,
                pageSize: pool.config.pageSize,
                writeFence: group.writeFence,
                kernelSource: pool.kernelSource
            )
        } catch {
            pool.writeValidation.record(error)
            return queries
        }

        // The fused write advanced the group's write-fence chain: later
        // slab readers (KV-borrowing layers, next steps' dispatches,
        // gathers) consume it and order after this dispatch's writes.
        if let nextFence {
            group.writeFence = nextFence
        }
        // [B, QH, D] -> [B, QH, 1, D], back in the model dtype.
        var result = out.expandedDimensions(axis: 2)
        if result.dtype != queries.dtype {
            result = result.asType(queries.dtype)
        }
        metadata?.finishPaged(
            group: group, kernelOutputDType: out.dtype, output: result,
            dispatch: "paged_fixed_decode")
        packet?.finishPaged(
            group: group, row: rows[0], kernelOutputDType: out.dtype, output: result,
            dispatch: "paged_fixed_decode")
        return result
    }

    /// The absolute range a query `qPosFromEnd` positions before `row`'s
    /// frontier may attend, in the `(start, length)` form the kernel wants.
    ///
    /// `qPosFromEnd == 0` DELEGATES to the row's own `decodeAttendRange`, so
    /// the ordinary decode path keeps exactly one definition of the range
    /// and this generalisation cannot drift from it.
    private func attendRange(
        row: PagedSequenceKV, qPosFromEnd: Int
    ) -> (start: Int, length: Int) {
        guard qPosFromEnd > 0 else { return row.decodeAttendRange }
        let qPos = row.absoluteOffset - 1 - qPosFromEnd
        precondition(
            qPos >= row.baseOffset,
            "[PagedLayerCache] rectangular column \(qPosFromEnd) back from "
                + "\(row.absoluteOffset) precedes the row's base \(row.baseOffset)")
        var start = row.baseOffset
        if let window = row.windowSize {
            start = max(start, qPos - window + 1)
        }
        return (start, qPos - start + 1)
    }

    /// MTP rectangular verification (WS-3.4): attend `[B, *, L, *]` one
    /// query column at a time over the EXISTING fused decode dispatch.
    ///
    /// Non-nil `keys`/`values` mean this layer OWNS the KV: each column
    /// reserves its own destination (`prepareDecodeWrite`) and the kernel
    /// fuses the write, so column `t` attends `[max(base, qPos - window + 1),
    /// qPos]` with `qPos` its own absolute position — bit-identical to that
    /// column run as a standalone `L == 1` decode. Nil means a KV-borrowing
    /// layer whose source already wrote every column, so the columns walk
    /// BACKWARD from the source rows' already-advanced frontier.
    /// Opt-in cohort/verify paged multi-query attention (`DARKBLOOM_QWEN4_MULTI_ROW_PAGED_ATTENTION=1`):
    /// every owning row writes its window and attends all columns in one
    /// multi-query partition pass over its paged KV, instead of gathering the
    /// range and running one SDPA call per column. Default off: this is a
    /// reduction-order path and needs exact greedy parity / quality gates.
    static let multiRowPagedVerifyAttention: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MULTI_ROW_PAGED_ATTENTION"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()

    private func attendRectangularColumnsPagedMultiQuery(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?
    ) -> MLXArray? {
        guard Self.multiRowPagedVerifyAttention, usesGatheredNativeDecode,
            mtpSerializesRectangularAttention, !mtpBatchesRectangularAttention,
            queries.ndim == 4, keys.ndim == 4, values.shape == keys.shape,
            queries.dim(0) == rows.count, keys.dim(0) == rows.count,
            queries.dim(2) == keys.dim(2),
            (1 ... 8).contains(queries.dim(2)),
            kind.qwen4IndexerCompressRatio != nil, attentionSoftcap == nil,
            !kind.isBidirectional, kind.headDim == kind.valueHeadDim,
            kind.sharesKVWithLayer == nil, boundSpanContext == nil,
            attentionMetadata == nil, attentionPacket == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            PagedMTPBatchedColumns.enabled,
            let groupKey = rows.first?.groupKey,
            groupKey == pool.groupKey(forLayer: layerIndex),
            groupKey.quantization == nil, !groupKey.isAsymmetric
        else { return nil }
        let l = queries.dim(2)
        guard
            rows.allSatisfy({
                $0.pool === pool && !$0.isReleased && $0.groupKey == groupKey
                    && $0.windowSize == nil && $0.ringPages == nil
                    && $0.baseOffset == 0
                    && $0.absoluteOffset >= $0.frozenHighWater
                    && $0.absoluteOffset + l <= $0.maxLength
            })
        else { return nil }
        let group = pool.group(groupKey)
        guard PagedMultiQueryAttention.enabled,
            PagedMultiQueryAttention.eligible(
                columns: l, queryHeads: queries.dim(1), headDim: queries.dim(3), group: group,
                allowSingleColumn: true)
        else { return nil }
        for index in rows.indices {
            guard
                PagedMTPBatchedColumns.eligible(
                    queries: queries[index ..< index + 1], row: rows[index], group: group,
                    allowSingleColumn: true)
            else { return nil }
        }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(rows.count)
        for index in rows.indices {
            let slice = index ..< index + 1
            mtpBatchedAttentionCalls += 1
            let result = PagedMTPBatchedColumns.attend(
                queries: queries[slice], keys: keys[slice], values: values[slice],
                row: rows[index], group: group, sinks: preparedSinks(sinks),
                params: params(scale: scale), softcap: attentionSoftcap != nil,
                source: pool.kernelSource, dispatchCache: segmentDispatchCache,
                allowSingleColumn: true)
            outputs.append(result.output)
            if result.multiQuery { mtpMultiQueryCalls += 1 }
        }
        if pool.writeValidation.isFaulted { return faultOutput(queries) }
        return concatenated(outputs, axis: 0)
    }

    private func attendRectangularColumns(
        queries: MLXArray, keys: MLXArray?, values: MLXArray?,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?,
        tableProvider: PagedLayerCache? = nil
    ) -> MLXArray {
        precondition((keys == nil) == (values == nil))
        precondition(
            rows.count == queries.dim(0),
            "rectangular verification needs one row per query batch entry")
        let l = queries.dim(2)
        var outputs: [MLXArray] = []
        if let newKeys = keys, let newValues = values,
            let mqa = attendRectangularColumnsPagedMultiQuery(
                queries: queries, keys: newKeys, values: newValues, rows: rows,
                scale: scale, sinks: sinks)
        {
            return mqa
        }
        if usesGatheredNativeDecode {
            if let fused = decodeExactRectangularSDPA(
                queries: queries, keys: keys, values: values,
                rows: rows, scale: scale, sinks: sinks)
            {
                return fused
            }
            outputs.reserveCapacity(l)
            for t in 0 ..< l {
                let column = queries[0..., 0..., t ..< (t + 1), 0...]
                if let newKeys = keys, let newValues = values {
                    outputs.append(
                        decodeExactSDPA(
                            queries: column,
                            keys: newKeys[0..., 0..., t ..< (t + 1), 0...],
                            values: newValues[0..., 0..., t ..< (t + 1), 0...],
                            rows: rows, scale: scale, sinks: sinks))
                } else {
                    outputs.append(
                        decodeExactSDPA(
                            queries: column, keys: nil, values: nil,
                            rows: rows, scale: scale, sinks: sinks,
                            qPosFromEnd: l - 1 - t))
                }
            }
            return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
        }
        if mtpBatchesRectangularAttention, PagedMTPBatchedColumns.enabled, tableProvider == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            boundSpanContext == nil, attentionMetadata == nil, attentionPacket == nil,
            rows.count > 1, let keys, let values,
            keys.dim(0) == rows.count, keys.dim(2) == l, values.shape == keys.shape
        {
            // A cohort: each row's window as its own batched-columns call (one
            // chunk write and one multi-query pass per row instead of one
            // decode dispatch per column). Checked before `attendColumnsAsDecodeRows`
            // so full-attention layers share one KV scan per row when a drafter
            // opts into both paths.
            let groups = rows.map { pool.group($0.groupKey) }
            let perRow = rows.indices.map { index in
                (
                    queries: queries[index ..< (index + 1)],
                    keys: keys[index ..< (index + 1)],
                    values: values[index ..< (index + 1)]
                )
            }
            if rows.indices.allSatisfy({
                keys.dtype == groups[$0].dtype && values.dtype == groups[$0].dtype
                    && PagedMTPBatchedColumns.eligible(
                        queries: perRow[$0].queries, row: rows[$0], group: groups[$0])
            }) {
                var outputs: [MLXArray] = []
                outputs.reserveCapacity(rows.count)
                for index in rows.indices {
                    mtpBatchedAttentionCalls += 1
                    let result = PagedMTPBatchedColumns.attend(
                        queries: perRow[index].queries, keys: perRow[index].keys,
                        values: perRow[index].values,
                        row: rows[index], group: groups[index],
                        sinks: preparedSinks(sinks),
                        params: params(scale: scale),
                        softcap: attentionSoftcap != nil, source: pool.kernelSource,
                        dispatchCache: segmentDispatchCache)
                    if pool.writeValidation.isFaulted { return faultOutput(queries) }
                    outputs.append(result.output)
                    if result.multiQuery { mtpMultiQueryCalls += 1 }
                }
                return concatenated(outputs, axis: 0)
            }
        }
        if mtpBatchesRectangularAttention, PagedMTPBatchedColumns.enabled, tableProvider == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            boundSpanContext == nil, attentionMetadata == nil, attentionPacket == nil,
            rows.count == 1, let keys, let values,
            keys.dim(0) == 1, keys.dim(2) == l, values.shape == keys.shape
        {
            let group = pool.group(rows[0].groupKey)
            if keys.dtype == group.dtype, values.dtype == group.dtype,
                PagedMTPBatchedColumns.eligible(queries: queries, row: rows[0], group: group)
            {
                mtpBatchedAttentionCalls += 1
                let result = PagedMTPBatchedColumns.attend(
                    queries: queries, keys: keys, values: values,
                    row: rows[0], group: group, sinks: preparedSinks(sinks),
                    params: params(scale: scale),
                    softcap: attentionSoftcap != nil, source: pool.kernelSource,
                    dispatchCache: segmentDispatchCache)
                guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
                if result.multiQuery { mtpMultiQueryCalls += 1 }
                return result.output
            }
        }
        if mtpBatchesRectangularColumnsAsRows, tableProvider == nil, let keys, let values,
            let output = attendColumnsAsDecodeRows(
                queries: queries, keys: keys, values: values, rows: rows, scale: scale,
                sinks: sinks)
        {
            return output
        }
        outputs.reserveCapacity(l)
        for t in 0 ..< l {
            let column = queries[0..., 0..., t ..< (t + 1), 0...]
            if let newKeys = keys, let newValues = values {
                guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
                let targets = rows.map { $0.commitDecodeWrite() }
                outputs.append(
                    dispatchDecode(
                        queries: column,
                        newKeys: newKeys[0..., 0..., t ..< (t + 1), 0...].squeezed(axis: 2),
                        newValues: newValues[0..., 0..., t ..< (t + 1), 0...].squeezed(axis: 2),
                        writeTargets: targets,
                        rows: rows, scale: scale, sinks: sinks,
                        tableProvider: tableProvider))
            } else {
                outputs.append(
                    dispatchDecode(
                        queries: column, rows: rows, scale: scale, sinks: sinks,
                        tableProvider: tableProvider, qPosFromEnd: l - 1 - t))
            }
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }

    private func stageRectangle(_ rows: [PagedSequenceKV], columns: Int) -> Bool {
        do {
            try PagedSequenceKV.stageRectangularWrites(
                rows, columns: columns,
                beforeReservation: beforeRectangularReservationForTesting)
            return true
        } catch {
            pool.writeValidation.record(error)
            return false
        }
    }

    /// `mtpBatchesRectangularColumnsAsRows`: `[B, QH, L, D]` as `B * L`
    /// decode rows of one segmented dispatch. Nil, before anything is
    /// written, for a round this path does not take.
    ///
    /// Each row first writes its `L` columns as one chunk. Column `t` of a
    /// row then attends `[max(base, qPos - window + 1), qPos]` with `qPos`
    /// its own position, the range a one-token step at `qPos` attends. The
    /// windowed ring holds the window plus a speculative span, so the
    /// round's writes leave every column's window in place.
    private func attendColumnsAsDecodeRows(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        rows: [PagedSequenceKV], scale: Float, sinks: MLXArray?
    ) -> MLXArray? {
        let (b, qh, l, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        guard (2 ... CBv2PagedSpeculation.maxSpeculativeSpan).contains(l), !rows.isEmpty,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            PagedAttentionKernel.partitionTargetThreadgroups == 0,
            boundSpanContext == nil, attentionMetadata == nil, attentionPacket == nil,
            keys.dim(0) == b, keys.dim(2) == l, values.shape == keys.shape
        else { return nil }
        let group = pool.group(rows[0].groupKey)
        guard group.segmentLayout != nil, !group.key.isAsymmetric, group.key.quantization == nil,
            keys.dtype == group.dtype, values.dtype == group.dtype,
            rows.allSatisfy({ row in
                row.groupKey == rows[0].groupKey && !row.isReleased
                    && row.absoluteOffset >= row.frozenHighWater
                    && row.absoluteOffset + l <= row.maxLength
                    && (row.windowSize == nil
                        || (l <= pool.config.maxPrefillChunk && row.speculativeHeadroom >= l))
            })
        else { return nil }
        for (index, row) in rows.enumerated() {
            row.write(keys: keys[index], values: values[index])
        }
        guard !pool.writeValidation.isFaulted else { return faultOutput(queries) }
        var descriptors: [PagedSegmentDispatchPlan.Row] = []
        descriptors.reserveCapacity(b * l)
        for row in rows {
            for t in 0 ..< l {
                descriptors.append(
                    PagedSegmentDispatchPlan.Row(
                        pages: row.table,
                        info: row.seqInfoRow(
                            attending: attendRange(row: row, qPosFromEnd: l - 1 - t)),
                        identity: .init(serial: row.serial, tableVersion: row.tableVersion)))
            }
        }
        let result = PagedSegmentAttention.decode(
            queries: queries.transposed(0, 2, 1, 3).reshaped(b * l, qh, d),
            newKeys: nil, newValues: nil, group: group, rows: descriptors,
            sinks: preparedSinks(sinks), params: params(scale: scale),
            softcap: attentionSoftcap != nil, source: pool.kernelSource,
            dispatchCache: segmentDecodeReference ? nil : segmentDispatchCache,
            zeroFilledScratch: true,
            seqinfoCache: segmentDecodeReference ? nil : pool.segmentSeqinfo)
        mtpColumnsAsRowsCalls += 1
        CBv2WayCounts.took(.draftColumns, b)
        let output = result.reshaped(b, l, qh, d).transposed(0, 2, 1, 3)
        return output.dtype == queries.dtype ? output : output.asType(queries.dtype)
    }

    /// Kernel params `{softcap, scale, 0…}`, cached across steps.
    private func params(scale: Float) -> MLXArray {
        if let cached = cachedParams, cachedParamsScale == scale {
            return cached
        }
        var values: [Float] = [attentionSoftcap ?? 1.0, scale]
        values.append(contentsOf: [Float](repeating: 0, count: 8 - values.count))
        let params = MLXArray(values)
        cachedParams = params
        cachedParamsScale = scale
        return params
    }

    /// Sinks prepared for the merge kernel: fp32, padded to >= 8 elements
    /// so the generated signature keeps the `device` address space.
    private func preparedSinks(_ sinks: MLXArray?) -> MLXArray? {
        guard let sinks else { return nil }
        if let cached = cachedSinks, cachedSinksSource == ObjectIdentifier(sinks) {
            return cached
        }
        var s = sinks.asType(.float32).reshaped([-1])
        if s.dim(0) < 8 {
            s = concatenated([s, MLXArray.zeros([8 - s.dim(0)], dtype: .float32)])
        }
        cachedSinks = s
        cachedSinksSource = ObjectIdentifier(sinks)
        return s
    }

    /// Sinks prepared for the PREFILL SDPA terminal (`attendQueryBlock`),
    /// computed ONCE per `updateAndAttend` / `attendBorrowing` call.
    ///
    /// The narrowing itself is `CBv2AttentionV1.sdpaSinks` — the shared
    /// primitive that documents why fp16 queries with fp32 sinks are a
    /// SIGTRAP rather than a rounding wart. Only the hoisting is paged's
    /// own, and it has to be: `attendQueryBlock` runs once per query BLOCK
    /// per packed ROW, so casting at the terminal rebuilds the same
    /// one-element conversion for every row, block and layer of a chunk.
    /// Slicing preserves dtype, so the top-level `queries.dtype` is exactly
    /// the dtype every per-row / per-block slice presents.
    ///
    /// This is the SDPA terminal's contract only. The decode leg's
    /// `preparedSinks` (fp32, padded to 8) is the KERNEL's, and the two must
    /// not be merged: narrowing before `preparedSinks` widens back to fp32
    /// would round-trip fp32 sinks through fp16, and a fresh array per step
    /// would also miss that function's identity cache.
    private func prefillSinks(_ sinks: MLXArray?, queryDType: DType) -> MLXArray? {
        guard let sinks else { return nil }
        // A softcap routes `attendQueryBlock` to the composed fp32
        // reference, which widens the sinks itself — narrowing first would
        // be a real precision loss. Same carve-out as
        // `CBv2AttentionV1.dispatchSinks`.
        guard attentionSoftcap == nil else { return sinks }
        return CBv2AttentionV1.sdpaSinks(sinks, queryDType: queryDType)
    }

    /// Device `[B, maxPages]` int32 block tables, rebuilt only when some
    /// row's identity (pool serial) or page table changed since the last
    /// dispatch. Internal (not private) for regression tests.
    func deviceTables(rows: [PagedSequenceKV]) -> MLXArray {
        let fingerprint = rows.map { (serial: $0.serial, tableVersion: $0.tableVersion) }
        if let cached = cachedTables,
            fingerprint.count == cachedTablesFingerprint.count,
            zip(fingerprint, cachedTablesFingerprint).allSatisfy({ $0 == $1 })
        {
            return cached
        }
        tablesRebuildCount += 1
        // Pad to >= 8 columns so the kernel signature's address space is
        // stable across batch shapes (see PagedAttentionKernel), and pad
        // with the group's POISON page rather than the literal `0` (WS-0.5).
        // Page 0 is not a sentinel: the free list used to be built reversed
        // and popped with `removeLast()`, so page 0 was the FIRST page handed
        // to the first tenant, and a table slot padded with it named that
        // tenant's live KV. The poison page is reserved out of the free list,
        // refcount-pinned and permanently zeroed, so a slot the kernel should
        // never reach reads zeros instead of another request's tokens.
        let maxPages = max(8, rows.map { $0.table.count }.max() ?? 0)
        let poison = pool.poisonPage(group: pool.groupKey(forLayer: layerIndex))
        var flat = [Int32](repeating: poison, count: rows.count * maxPages)
        for (i, row) in rows.enumerated() {
            flat.replaceSubrange(
                (i * maxPages) ..< (i * maxPages + row.table.count), with: row.table)
        }
        let tables = MLXArray(flat, [rows.count, maxPages])
        cachedTables = tables
        cachedTablesFingerprint = fingerprint
        return tables
    }

    // MARK: - Prefill path (per-request SDPA over `gather ++ chunk`)

    /// Exactly the KV one prompt chunk attends: the window history gathered
    /// from the ring BEFORE the chunk was written, followed by the chunk
    /// itself, plus the absolute position of the first key.
    ///
    /// Assembling this before the write is WS-1.2. It is also what a
    /// KV-borrowing sibling has to be handed, because after the write the
    /// older part of it is no longer in the ring.
    private struct PrefillKV {
        /// `[1, kvHeads, historyCount + queryCount, headDim]`.
        let keys: MLXArray
        let values: MLXArray
        /// Absolute position of key column 0.
        let start: Int
        /// Absolute position of the chunk's first query, which is also the
        /// first key column contributed by the chunk itself.
        let queryStart: Int
        var workLoan: CBv2PagedAttentionLoan? = nil

        /// Keys that predate the chunk — the index of the first query
        /// within `keys`, and the offset every block bound is shifted by.
        var historyCount: Int { queryStart - start }
        var queryCount: Int { keys.dim(2) - historyCount }
    }

    private func prepareRetainedWork(_ value: PrefillKV, row: PagedSequenceKV) -> PrefillKV {
        guard let owner = pool.activeAttentionWork else { return value }
        // An H=0 direct projection may be a tiny view of a much larger parent.
        // Detach its raw bits so a cache loan never retains that unknown parent
        // beyond this producer step. History concat/gather already owns a fresh
        // exact role-shaped destination. No dtype or attention math changes.
        //
        // When every input of `where` holds one element (a broadcast
        // scalar), MLX keeps the one-element buffer and the broadcast
        // strides. `contiguous` then writes the full row-major destination.
        // For the usual full result it shares the buffer and copies nothing.
        func compact(_ input: MLXArray) -> MLXArray {
            let dtype: DType = input.dtype.size == 2 ? .uint16 : .uint32
            let bits = input.view(dtype: dtype)
            return contiguous(MLX.where(MLXArray(true), bits, bits)).view(dtype: input.dtype)
        }
        let direct = value.historyCount == 0 && row.frozenHighWater <= value.queryStart
        let keys = direct ? compact(value.keys) : value.keys
        let values = direct ? compact(value.values) : value.values
        owner.retainCompactRoots([keys, values])
        var result = PrefillKV(
            keys: keys, values: values, start: value.start, queryStart: value.queryStart)
        result.workLoan = owner.makeLoan(
            keys: keys, values: values, layer: layerIndex,
            serial: row.serial, range: value.queryStart ..< (value.queryStart + value.queryCount))
        return result
    }

    /// Write this chunk into `row` and return exactly the KV it attends.
    ///
    /// The write lives in here rather than at the call site because the two
    /// shapes below need the gather on OPPOSITE sides of it, and a caller
    /// that has to remember which order applies gets it wrong.
    ///
    /// ORDINARY (`frozenHighWater <= absoluteOffset` — every windowed row,
    /// and every row that never adopted a frozen prefix). Gather the window
    /// history BEFORE the write and splice on the chunk tensor the layer was
    /// handed. That order is WS-1.2: it is the only reason the ring can be
    /// `window + span` rather than `window - 1 + chunk + span`, and gathering
    /// after the write here aborts the process on `gatherRange`'s eviction
    /// precondition. The chunk's own K/V need no gather at all — they are
    /// the arguments.
    ///
    /// FROZEN REPLAY (`frozenHighWater > absoluteOffset`). Gather the WHOLE
    /// view, chunk included, from the row's pages AFTER the write. During
    /// prefix reuse's `.frozenFullReplay` the layer is handed projections
    /// computed by SLIDING rows that do not have their windows back yet, so
    /// the chunk tensor is POISONED — but this row's storage through M is the
    /// adopted, exact K/V, so the chunk's own positions can simply be read.
    /// That is what `CBv2FrozenReplayFullSequenceKV.update` does on the
    /// contiguous backend (it discards the replayed projections and returns
    /// the cached keys for the whole chunk, diagonal included), and matching
    /// it is what makes a frozen paged replay exact from the same position
    /// contiguous is — no `+ maxPrefillChunk` of extra replay.
    ///
    /// Four things make the post-write gather here safe, and it is safe ONLY
    /// because all four hold:
    ///  1. `PagedSequenceKV.adoptFrozen` refuses windowed rows, so a frozen
    ///     row has `ringPages == nil`. There is no ring, so no page the
    ///     chunk could have recycled and no eviction branch to trip.
    ///  2. `PagedSequenceKV.write` is CURSOR-ONLY below M: it advances
    ///     `absoluteOffset` and touches no storage. There is no
    ///     read-after-write to order, and the bytes read are the adopted
    ///     ones, written once at adoption and host-synced since.
    ///  3. Moving the cursor first is what makes the read legal:
    ///     `gatherRange` bounds at `absoluteOffset`, which after the write
    ///     is exactly `queryStart + chunk`. (Same range as post-write
    ///     `attendableViews()`, spelled out because it is the frozen region
    ///     that is wanted, not whatever `retainedCount` currently means.)
    ///  4. A frozen chunk never straddles M — `CBv2PrefixReusePlan
    ///     .clampedChunk` splits there and `write` traps if it did not — so
    ///     the range read is wholly cached.
    private func prefillKVWritingChunk(
        row: PagedSequenceKV, chunkKeys: MLXArray, chunkValues: MLXArray, dtype: DType
    ) -> PrefillKV {
        let queryStart = row.absoluteOffset
        let chunkLength = chunkKeys.dim(2)
        let rowKeys = chunkKeys.squeezed(axis: 0)
        let rowValues = chunkValues.squeezed(axis: 0)

        if row.frozenHighWater > queryStart {
            precondition(
                row.windowSize == nil,
                "[PagedLayerCache] layer \(layerIndex): a windowed row cannot be frozen")
            row.write(keys: rowKeys, values: rowValues)
            let start = row.baseOffset
            let (frozenKeys, frozenValues) = row.gatherRange(
                start: start, count: queryStart + chunkLength - start)
            return PrefillKV(
                keys: cast(frozenKeys, to: dtype), values: cast(frozenValues, to: dtype),
                start: start, queryStart: queryStart)
        }

        var start = row.baseOffset
        if let window = row.windowSize {
            start = max(start, queryStart - window + 1)
        }
        // The chunk lands in the slab under the POOL dtype, so attend the
        // values the slab will hold. Otherwise prefill would score these
        // tokens at a precision no later decode over them can reproduce,
        // which is exactly the kind of per-phase drift this file pins out.
        let chunkK = chunkKeys
        let chunkV = chunkValues
        if let mirrored = mirroredPrefillKV(
            row: row, start: start, queryStart: queryStart, chunkKeys: chunkK,
            chunkValues: chunkV, rowKeys: rowKeys, rowValues: rowValues, dtype: dtype)
        {
            return mirrored
        }
        guard start < queryStart else {
            row.write(keys: rowKeys, values: rowValues)
            return PrefillKV(
                keys: cast(chunkK, to: dtype), values: cast(chunkV, to: dtype),
                start: queryStart, queryStart: queryStart)
        }
        prefillHistoryGathers += 1
        if qwen4BoundedPrefillGather, chunkK.dtype == row.groupKey.dtype,
            chunkV.dtype == row.groupKey.dtype
        {
            row.write(keys: rowKeys, values: rowValues)
            let (rangeKeys, rangeValues) = row.gatherRange(
                start: start, count: queryStart + chunkLength - start,
                views: qwen4PrefillGatherViews)
            return PrefillKV(
                keys: cast(rangeKeys, to: dtype), values: cast(rangeValues, to: dtype),
                start: start, queryStart: queryStart)
        }
        let (historyKeys, historyValues) = row.gatherRange(
            start: start, count: queryStart - start)
        row.write(keys: rowKeys, values: rowValues)
        return PrefillKV(
            keys: concatenated([cast(historyKeys, to: dtype), cast(chunkK, to: dtype)], axis: 2),
            values: concatenated(
                [cast(historyValues, to: dtype), cast(chunkV, to: dtype)], axis: 2),
            start: start, queryStart: queryStart)
    }

    /// Item 23: serve a full-attention prompt chunk from the row's contiguous
    /// mirror (see `prefillMirrors`). Returns nil when the mirror cannot serve
    /// the chunk exactly; the caller then gathers as before. The first chunk
    /// of a row that already holds history (an adopted prefix) seeds the
    /// mirror with ONE gather; every later chunk reads none.
    private func mirroredPrefillKV(
        row: PagedSequenceKV, start: Int, queryStart: Int,
        chunkKeys: MLXArray, chunkValues: MLXArray,
        rowKeys: MLXArray, rowValues: MLXArray, dtype: DType
    ) -> PrefillKV? {
        // An MTP verify window is not a prompt chunk: it never reads or keeps
        // the mirror. Its rejected columns are rolled back in the pages only,
        // and later decode / compact verify writes bypass the mirror, so a
        // mirror kept across rounds could match the window's offset by count
        // while holding rows the pages no longer hold.
        guard prefillMirrorAllowed, Self.prefillMirrorEnabled, !mtpSerializesRectangularAttention,
            row.windowSize == nil,
            start == row.baseOffset,
            pool.groupKey(forLayer: layerIndex).quantization == nil,
            !pool.usesStepOwnedAttention, kind.sharesKVWithLayer == nil,
            kind.headDim == kind.valueHeadDim, boundSpanContext == nil,
            chunkKeys.dim(0) == 1, chunkKeys.dtype == row.groupKey.dtype,
            chunkValues.dtype == row.groupKey.dtype
        else {
            prefillMirrors[row.serial] = nil
            return nil
        }
        let n = chunkKeys.dim(2)
        let end = queryStart + n
        let maximum = row.maxLength - start
        guard end - start <= maximum else {
            prefillMirrors[row.serial] = nil
            return nil
        }
        var mirror = prefillMirrors[row.serial]
        // Reuse only a mirror no other write or rollback has touched since its
        // own write: a rolled-back row refilled to the same length through a
        // path that writes the pages alone (decode, compact verification)
        // would otherwise serve the rolled-back rows' K/V.
        if let existing = mirror,
            existing.start != start || existing.count != queryStart - start
                || existing.generation != row.mutationGeneration
        {
            // A charged mirror's reservation goes before a new one is taken.
            if existing.charged { prefillMirrors[row.serial] = nil }
            mirror = nil
        }
        if let existing = mirror, existing.charged, existing.keys.dim(2) < end - start {
            // A charged mirror holds the admitted prompt; a row past it is
            // served without one.
            prefillMirrors[row.serial] = nil
            return nil
        }
        if let existing = mirror, existing.keys.dim(2) < end - start {
            let grown = Self.mirrorCapacity(
                needed: end - start, maximum: maximum, bounded: boundedMirror)
            let held = existing.count
            let keys = MLXArray.zeros(
                [1, chunkKeys.dim(1), grown, chunkKeys.dim(3)], dtype: chunkKeys.dtype)
            let values = MLXArray.zeros(
                [1, chunkValues.dim(1), grown, chunkValues.dim(3)], dtype: chunkValues.dtype)
            if held > 0 {
                keys[0..., 0..., 0 ..< held, 0...] = existing.keys[0..., 0..., 0 ..< held, 0...]
                values[0..., 0..., 0 ..< held, 0...] = existing.values[0..., 0..., 0 ..< held, 0...]
            }
            existing.keys = keys
            existing.values = values
        }
        var reservation: CBv2CheckpointReservation?
        if mirror == nil, qwen4ChargedMirror {
            let prompt = Self.qwen4MirrorPromptEnd(row) - start
            let capacity = min(maximum, max(end - start, prompt))
            guard
                let bytes = Self.qwen4MirrorBytes(
                    heads: chunkKeys.dim(1), tokens: capacity, dim: chunkKeys.dim(3),
                    dtype: chunkKeys.dtype)
            else { return nil }
            do {
                reservation = try reserveQwen4Mirror(bytes: bytes)
            } catch {
                prefillMirrorRefusals += 1
                return nil
            }
            prefillMirrorReservations += 1
        }
        if mirror == nil {
            let capacity =
                qwen4ChargedMirror
                ? min(maximum, max(end - start, Self.qwen4MirrorPromptEnd(row) - start))
                : Self.mirrorCapacity(needed: end - start, maximum: maximum, bounded: boundedMirror)
            let keys = MLXArray.zeros(
                [1, chunkKeys.dim(1), capacity, chunkKeys.dim(3)], dtype: chunkKeys.dtype)
            let values = MLXArray.zeros(
                [1, chunkValues.dim(1), capacity, chunkValues.dim(3)], dtype: chunkValues.dtype)
            let made = PrefillMirror(
                serial: row.serial, start: start, keys: keys, values: values, count: 0)
            if qwen4ChargedMirror {
                made.reservation = reservation
                made.charged = true
                made.row = row
                made.keptAcrossOtherDecodes =
                    Self.qwen4MirrorKeepOverride ?? Self.qwen4MirrorKeepEnabled
                pool.qwen4ChargedMirrorCaches[row.serial, default: []].append(
                    PagedLayerCacheWeakBox(cache: self))
            }
            if queryStart > start {
                // One gather seeds the history this row already holds.
                prefillHistoryGathers += 1
                let (historyKeys, historyValues) = row.gatherRange(
                    start: start, count: queryStart - start,
                    views: qwen4PrefillGatherViews)
                made.keys[0..., 0..., 0 ..< (queryStart - start), 0...] = historyKeys
                made.values[0..., 0..., 0 ..< (queryStart - start), 0...] = historyValues
                made.count = queryStart - start
            }
            mirror = made
        }
        guard let mirror else { return nil }
        row.write(keys: rowKeys, values: rowValues)
        mirror.generation = row.mutationGeneration
        let lo = queryStart - start
        let hi = end - start
        mirror.keys[0..., 0..., lo ..< hi, 0...] = chunkKeys
        mirror.values[0..., 0..., lo ..< hi, 0...] = chunkValues
        mirror.count = hi
        prefillMirrors[row.serial] = mirror
        prefillMirrorChunks += 1
        return PrefillKV(
            keys: cast(mirror.keys[0..., 0..., 0 ..< hi, 0...], to: dtype),
            values: cast(mirror.values[0..., 0..., 0 ..< hi, 0...], to: dtype),
            start: start, queryStart: queryStart)
    }

    @inline(__always)
    private func cast(_ array: MLXArray, to dtype: DType) -> MLXArray {
        array.dtype == dtype ? array : array.asType(dtype)
    }

    /// Per-request SDPA over the assembled chunk view, in QUERY BLOCKS
    /// (WS-0.2p).
    ///
    /// The score tensor is MATERIALIZED at `[1, queryHeads, L, kL]` whenever
    /// MLX takes its composed fallback (every head_dim it does not fuse, and
    /// the softcap reference), so an unblocked chunk holds a tensor linear in
    /// the chunk length AND the history. Blocking pins it at
    /// `[1, queryHeads, block, visible]` — that is what keeps the activation
    /// reserve independent of `prefillChunkSize` — and on a sliding layer it
    /// also drops the attention work that lies outside every query's window.
    /// The fused causal route at the top materializes no scores at all, so
    /// it sits inside that bound without blocking.
    ///
    /// Three things this loop deliberately does NOT do:
    ///  1. It does not call `CBv2AttentionV1.attendQueryBlocks`: that is
    ///     private. Qwen4 text blocks use that type's public `maskMode`
    ///     and the same `queryBlockBounds`, so paged and contiguous cannot
    ///     pick different MLX mask specializations for the same (L, kL,
    ///     window). Other models and vision preserve the absolute BOOL mask.
    ///  2. It does not gather per block. Consecutive blocks' visible spans
    ///     overlap by `window - 1` on a sliding layer and completely on a
    ///     full layer (`visibleStart == 0` for every block), so a per-block
    ///     gather is a 3-4x pessimisation. `prefillKVWritingChunk` gathers
    ///     ONCE and each block SLICES the result.
    ///  3. It does not rebuild the position vectors per block. They are host
    ///     `arange`s that get uploaded; rebuilding them in the loop repeats
    ///     nearly the whole history once per block on a full layer.
    ///
    /// The kill switch is `CBv2AttentionV1`'s, shared with the contiguous
    /// backend: `DARKBLOOM_CBV2_ATTN_QUERY_BLOCK=0` restores the single
    /// unblocked call on BOTH backends. There is no paged-only knob. Likewise
    /// `DARKBLOOM_TTFT_FUSED_CAUSAL_PREFILL=0` returns fused-eligible chunks
    /// to each backend's blocked path.
    ///
    /// `sinks` arrives already prepared for the SDPA terminal (see
    /// `prefillSinks`) — this function and `attendQueryBlock` forward it
    /// unchanged rather than casting inside the block loop.
    private func prefillAttend(
        queries: MLXArray, kv: PrefillKV, scale: Float, sinks: MLXArray?,
        startOffset: Int = 0
    ) -> MLXArray {
        let l = queries.dim(2)
        let historyCount = kv.historyCount
        precondition(
            kv.queryCount == l,
            "[PagedLayerCache] chunk view holds \(kv.queryCount) query columns, got \(l)")
        let k = cast(kv.keys, to: queries.dtype)
        let v = cast(kv.values, to: queries.dtype)
        let keyCount = k.dim(2)

        // Fused causal route (`CBv2AttentionV1.usesFusedCausalPrefill`, the
        // same predicate contiguous uses). Every `prefillKVWritingChunk` view
        // holds keys `[start, queryStart + l)`, so the queries are its trailing
        // `l` columns and MLX's bottom-right `.causal` is exactly the absolute
        // `kpos <= qpos` mask below. No mask, positions or blocks.
        if startOffset == 0,
            CBv2AttentionV1.usesFusedCausalPrefill(
                kind: kind, queries: queries, values: v, softcap: attentionSoftcap,
                hasSpanContext: boundSpanContext != nil)
        {
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: k, values: v, scale: scale, mask: .causal, sinks: sinks)
        }

        // Absolute positions: the queries are the trailing `l` key columns.
        // Built ONCE and sliced per block — because they are absolute, a
        // block's mask is exactly the corresponding slice of the whole
        // chunk's mask.
        let qStart = kv.queryStart
        let kStart = kv.start
        let qpos = MLXArray(Int32(qStart) ..< Int32(qStart + l)).expandedDimensions(axis: 1)
        let kpos = MLXArray(Int32(kStart) ..< Int32(kStart + keyCount)).expandedDimensions(
            axis: 0)

        // Span-bearing vision chunks (WS-2.2) keep the SINGLE unblocked
        // call. A block's key slice ends at the LATEST query's own position,
        // which is exactly the causal bound a bidirectional span is there to
        // escape: an image query must be able to attend keys AFTER itself
        // inside its own block, and those columns are not in the slice.
        // The overlay itself lives in `attendQueryBlock`, so the mask stays
        // defined in one place either way.
        guard boundSpanContext == nil, !kind.isBidirectional,
            CBv2AttentionV1.shouldBlockQueries(l)
        else {
            return attendQueryBlock(
                queries: queries, keys: k, values: v,
                qpos: qpos, kpos: kpos, queryStart: qStart,
                scale: scale, sinks: sinks)
        }

        // Block bounds are SHARED with the contiguous backend
        // (`CBv2AttentionV1.queryBlockBounds`), with this chunk's own
        // `historyCount`. That arithmetic is the activation-reserve bound;
        // two copies of it can drift into attending different spans.
        var window: Int?
        if case .slidingWindow(let w) = kind.attention { window = w }
        let blockSize = CBv2AttentionV1.queryBlockSize
        var outputs: [MLXArray] = []
        outputs.reserveCapacity((l + blockSize - 1) / blockSize)
        let canReuseSlidingMask =
            boundSpanContext == nil && !kind.isBidirectional && attentionSoftcap == nil
            && kind.qwen4IndexerCompressRatio == nil
        // Each block's first query is (visible keys - queries) positions after
        // its first visible key, clamped or not, so equal (query, key) counts
        // give identical Boolean masks. Retain only the last shape within this
        // row's call; never retain Q/K/V or page views.
        var cachedSlidingMask: (queryCount: Int, keyCount: Int, mask: MLXArray)?
        // Multiply all query rows by `scale` once before the block loop when
        // every block in this chunk takes `CBv2Qwen4CausalSoftmax.attend`
        // (`DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE`, saves 30 launches per prompt).
        let activeQueries: MLXArray
        let queriesPrescaled: Bool
        let span = l - startOffset
        let tailCount = span % blockSize
        if span > blockSize, CBv2Qwen4CausalSoftmax.prescaleEnabled,
            CBv2Qwen4CausalSoftmax.isVerified,
            kind.qwen4IndexerCompressRatio != nil, window == nil, !kind.isBidirectional,
            boundSpanContext == nil, attentionSoftcap == nil, sinks == nil,
            queries.dtype == .bfloat16, queries.dim(0) == 1,
            queries.dim(3) == CBv2Qwen4CausalSoftmax.headDim,
            k.dtype == .bfloat16, v.dtype == .bfloat16,
            k.dim(0) == 1, v.dim(0) == 1,
            k.dim(3) == CBv2Qwen4CausalSoftmax.headDim, v.dim(3) == CBv2Qwen4CausalSoftmax.headDim,
            k.dim(1) > 0, k.dim(1) == v.dim(1), queries.dim(1) % k.dim(1) == 0,
            blockSize > 8, blockSize < 1024, tailCount == 0 || tailCount > 8,
            keyCount <= CBv2Qwen4CausalSoftmax.maxKeys
        {
            activeQueries = multiply(MLXArray(scale, dtype: queries.dtype), queries)
            queriesPrescaled = true
        } else {
            activeQueries = queries
            queriesPrescaled = false
        }
        var offset = startOffset
        while offset < l {
            let count = min(blockSize, l - offset)
            let (visibleStart, visibleEnd) = CBv2AttentionV1.queryBlockBounds(
                historyCount: historyCount, offset: offset, count: count, window: window)
            let blockQPos = qpos[offset ..< (offset + count), 0...]
            let blockKPos = kpos[0..., visibleStart ..< visibleEnd]
            let visibleCount = visibleEnd - visibleStart
            var preparedMask: MLXArray?
            if canReuseSlidingMask, let window, count > 1, visibleCount > window {
                if let cached = cachedSlidingMask,
                    cached.queryCount == count, cached.keyCount == visibleCount
                {
                    preparedMask = cached.mask
                } else {
                    let mask = prefillCausalMask(qpos: blockQPos, kpos: blockKPos, window: window)
                    cachedSlidingMask = (count, visibleCount, mask)
                    preparedMask = mask
                }
            }
            // A run of full blocks that share this block's reused mask, key
            // count and one-block key stride is the same per-block work; it
            // goes to MLX as ONE batched call (`attendUniformQueryBlocks`).
            if let mask = preparedMask, count == blockSize,
                let mostBlocks = batchedQueryBlockLimit(
                    queries: queries, keys: k, values: v, sinks: sinks)
            {
                var blocks = 1
                while blocks < mostBlocks, offset + (blocks + 1) * blockSize <= l {
                    let next = CBv2AttentionV1.queryBlockBounds(
                        historyCount: historyCount, offset: offset + blocks * blockSize,
                        count: blockSize, window: window)
                    guard next.visibleStart == visibleStart + blocks * blockSize,
                        next.visibleEnd - next.visibleStart == visibleCount
                    else { break }
                    blocks += 1
                }
                if blocks > 1 {
                    outputs.append(
                        attendUniformQueryBlocks(
                            queries: queries, keys: k, values: v, queryOffset: offset,
                            blocks: blocks, blockSize: blockSize, visibleStart: visibleStart,
                            visibleCount: visibleCount, mask: mask, scale: scale, sinks: sinks))
                    offset += blocks * blockSize
                    continue
                }
            }
            outputs.append(
                attendQueryBlock(
                    queries: activeQueries[0..., 0..., offset ..< (offset + count), 0...],
                    keys: k[0..., 0..., visibleStart ..< visibleEnd, 0...],
                    values: v[0..., 0..., visibleStart ..< visibleEnd, 0...],
                    qpos: blockQPos, kpos: blockKPos,
                    queryStart: qStart, scale: scale, sinks: sinks, preparedMask: preparedMask,
                    prescaled: queriesPrescaled))
            offset += count
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
    }

    /// How many uniform query blocks may share one SDPA call, nil for one call
    /// per block: one source row, the GPU stream, and one of
    /// - a head geometry MLX serves with its fused full-attention kernel for an
    ///   array mask (both the NAX and the legacy steel kernel). Those kernels
    ///   compute every (block, head, query tile) in its own threadgroup from
    ///   per-batch strides, so a block's bytes do not depend on how many blocks
    ///   share the launch;
    /// - head_dim 256 on NAX (Gemma 4's sliding layers), which MLX composes from
    ///   two GEMMs and a softmax. `steel_matmul_regular_axpby_nax` picks its
    ///   tiles from M, N and K alone and gives every (batch, tile) its own
    ///   threadgroup, so the bytes are the same again. More than one head keeps
    ///   a single block on that batched kernel too. The legacy GEMM picks its
    ///   tiles from the batch size, so without NAX it keeps one call per block.
    private func batchedQueryBlockLimit(
        queries: MLXArray, keys: MLXArray, values: MLXArray, sinks: MLXArray?
    ) -> Int? {
        guard batchesUniformQueryBlocks, queries.ndim == 4, keys.ndim == 4, values.ndim == 4,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            queries.dim(3) == values.dim(3), keys.dim(3) == queries.dim(3)
        else { return nil }
        switch queries.dim(3) {
        case 64, 72, 80, 96, 128:
            return MiMoV26NAXGatherQMM.gpuStream(.default) ? Int.max : nil
        case 256:
            guard CBv2AttentionV1.composedBlockGroup > 1, sinks == nil, keys.dim(1) > 1,
                queries.dtype == .bfloat16 || queries.dtype == .float16,
                MiMoV26NAXGatherQMM.naxAvailable, MiMoV26NAXGatherQMM.gpuStream(.default)
            else { return nil }
            return CBv2AttentionV1.composedBlockGroup
        default:
            return nil
        }
    }

    /// `blocks` consecutive full query blocks starting at `queryOffset`, whose
    /// visible key spans all hold `visibleCount` keys and start one block
    /// apart, attended as ONE SDPA call over the batch axis:
    /// Q `[blocks, H, blockSize, D]` (a reshape of the chunk's queries),
    /// K/V `[blocks, Hkv, visibleCount, D]` (overlapping strided windows of
    /// the assembled view — no gather or copy) and the shared reused mask.
    ///
    /// Each block sees exactly the queries, keys, values, `kL`, mask bits,
    /// sinks and kernel specialization (alignment/mask/sink constants) of its
    /// own `attendQueryBlock` call, so its output bytes are identical. The
    /// result is the `[1, H, blocks * blockSize, Dv]` view of MLX's
    /// query-major output, which is already the o_proj row layout.
    private func attendUniformQueryBlocks(
        queries: MLXArray, keys: MLXArray, values: MLXArray, queryOffset: Int,
        blocks: Int, blockSize: Int, visibleStart: Int, visibleCount: Int,
        mask: MLXArray, scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        let heads = queries.dim(1)
        let q = queries[0..., 0..., queryOffset ..< (queryOffset + blocks * blockSize), 0...]
            .reshaped(1, heads, blocks, blockSize, queries.dim(3))
            .transposed(0, 2, 1, 3, 4)
            .squeezed(axis: 0)
        // Strides address the row-major `[1, Hkv, kL, D]` layout `asStrided`
        // flattens to (the assembled view is already row-contiguous).
        func windows(_ x: MLXArray) -> MLXArray {
            let (kvHeads, keyCount, dim) = (x.dim(1), x.dim(2), x.dim(3))
            precondition(visibleStart + (blocks - 1) * blockSize + visibleCount <= keyCount)
            return asStrided(
                x, [blocks, kvHeads, visibleCount, dim],
                strides: [blockSize * dim, keyCount * dim, dim, 1], offset: visibleStart * dim)
        }
        let output = MLXFast.scaledDotProductAttention(
            queries: q, keys: windows(keys), values: windows(values), scale: scale,
            mask: .array(mask), sinks: sinks)
        batchedQueryBlockCallsForTesting += 1
        return output.transposed(0, 2, 1, 3)
            .reshaped(1, blocks * blockSize, heads, output.dim(3))
            .transposed(0, 2, 1, 3)
    }

    /// Preserve the absolute Boolean expression for every paged prefill
    /// block, including cold blocks and one-query tails. Reuse never changes
    /// the SDPA mask representation to symbolic causal or mask-free.
    private func prefillCausalMask(qpos: MLXArray, kpos: MLXArray, window: Int?) -> MLXArray {
        var mask = kpos .<= qpos
        if let window {
            mask = mask & (kpos .> (qpos - Int32(window)))
        }
        return mask
    }

    /// One query block. Qwen4 text blocks share `CBv2AttentionV1.maskMode` with
    /// contiguous SDPA so a 512+512+remainder Qwen4 prefill cannot flip
    /// tokens just because paged used `.array` and contiguous used
    /// `.causal`. `qpos`/`kpos` stay absolute for vision-span overlay and
    /// the softcap BOOL path; those callers still materialize the same
    /// causal-and-window base the unblocked call would have produced.
    ///
    /// A bound span context (WS-2.2) OR-s a bidirectional-within-block
    /// overlay onto that base, matching MLXVLM Gemma4's
    /// `gemma4BidirectionalVisionMask` (`baseMask ∨ sameBlock`) and
    /// `CBv2AttentionV1.spanChunkMask` term for term. This is where paged
    /// composes MORE directly than contiguous: contiguous builds its base in
    /// RELATIVE coordinates (`boolMask(L:kL:window:)`) and has to
    /// reconstruct absolute `qAbs`/`kAbs` from `context.chunkEnd` to place
    /// the blocks; `qpos`/`kpos` are already absolute here, so the block
    /// bounds are compared directly against them and the two coordinate
    /// systems cannot drift apart.
    private func attendQueryBlock(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        qpos: MLXArray, kpos: MLXArray, queryStart: Int,
        scale: Float, sinks: MLXArray?, preparedMask: MLXArray? = nil,
        prescaled: Bool = false
    ) -> MLXArray {
        var window: Int?
        if case .slidingWindow(let w) = kind.attention { window = w }

        if kind.qwen4IndexerCompressRatio != nil,
            boundSpanContext == nil, attentionSoftcap == nil
        {
            // `.causal` blocks MLX composes: the mask joins the softmax launch.
            if window == nil, !kind.isBidirectional, sinks == nil, queries.dim(2) > 1,
                let fused = CBv2Qwen4CausalSoftmax.attend(
                    queries: queries, keys: keys, values: values, scale: scale,
                    prescaled: prescaled)
            {
                return fused
            }
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale,
                mask: CBv2AttentionV1.maskMode(
                    L: queries.dim(2), kL: keys.dim(2), window: window,
                    bidirectional: kind.isBidirectional),
                sinks: sinks)
        }

        var mask = preparedMask ?? prefillCausalMask(qpos: qpos, kpos: kpos, window: window)
        if kind.isBidirectional {
            var reverse = (kpos .>= qpos) .&& (kpos .>= Int32(queryStart))
            if let window {
                reverse = reverse .&& (kpos .< (qpos + Int32(window)))
            }
            mask = mask .|| reverse
        }
        if let spans = boundSpanContext {
            for block in spans.blocks {
                let lo = Int32(block.tokenOffset)
                let hi = Int32(block.end)
                let qIn = (qpos .>= lo) .&& (qpos .< hi)  // [q, 1]
                let kIn = (kpos .>= lo) .&& (kpos .< hi)  // [1, kL]
                mask = mask .|| (qIn .&& kIn)
            }
        }

        if let softcap = attentionSoftcap {
            // SDPA cannot express logit softcapping — composed path, pinned
            // for softcap configs. It takes the same blocking, or a capped
            // config would keep the full unblocked peak.
            return PagedAttentionReference.composedAttention(
                queries: queries, keys: keys, values: values, scale: scale,
                boolMask: mask, sinks: sinks, softcap: softcap)
        }

        // `sinks` already promotes to the output dtype: the caller narrowed
        // it once per dispatch through `prefillSinks`. Do not re-cast here —
        // that is the per-block, per-row rebuild the hoist exists to remove.
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale,
            mask: .array(mask), sinks: sinks)
    }
}

// MARK: - Legacy KVCache conformance

/// Same shape as `CBv2LayerCache`'s conformance: lets the paged cache
/// travel through existing `[KVCache]` model plumbing (the models' v2
/// branches downcast to `CBv2AttendingLayerCache`); every legacy mutation
/// path TRAPS — v2-adapted models must call `updateAndAttend`.
extension PagedLayerCache: KVCache {
    /// Legacy scalar offset: max row offset. Host integers only — no sync.
    public var offset: Int {
        pagedRows.reduce(0) { max($0, $1.absoluteOffset) }
    }

    public var maxSize: Int? {
        switch kind.attention {
        case .full: return nil
        case .slidingWindow(let window): return window
        }
    }

    /// Prompt attention can use its direct chunk tensors without reading the
    /// freshly written pages. Include that write explicitly in the step eval
    /// set, even when the prompt produces the terminal token: otherwise the
    /// lazy fence can retain source/segment arrays after the row is retired.
    /// The position chain also rides this set so it cannot grow with steps.
    public func innerState() -> [MLXArray] {
        innerState(suspendedPrefill: false)
    }

    func innerState(suspendedPrefill: Bool) -> [MLXArray] {
        guard !pool.writeValidation.isFaulted else { return [] }
        guard kind.sharesKVWithLayer == nil, !pagedRows.isEmpty else {
            return [cachedPositionOffsets]
        }
        var arrays = [
            cachedPositionOffsets, pool.group(pool.groupKey(forLayer: layerIndex)).writeFence,
        ]
        // The mirror's in-place writes ride the step evaluation, as a
        // contiguous row's buffer does, so the next chunk's update can donate.
        for mirror in prefillMirrors.values {
            arrays.append(mirror.keys)
            arrays.append(mirror.values)
        }
        if pagedRows.count > 1 {
            arrays.append(contentsOf: pagedRows.flatMap(CBv2Qwen4IndexerFrontier.evaluationState))
        } else if suspendedPrefill || (qwen4IndexCapacityV2 && !Qwen4ExpQsaBankRoots.skip()) {
            // Dense prompt attention can leave the index unused when a slice yields.
            let local = [qwen4IndexKeys, qwen4IndexPositionIds, qwen4PooledIndexKeys].compactMap {
                $0
            }
            if !local.isEmpty {
                arrays.append(contentsOf: local)
            } else {
                arrays.append(contentsOf: CBv2Qwen4IndexerFrontier.evaluationState(pagedRows[0]))
            }
        }
        if let fence = qwen4PooledWriteFence {
            arrays.append(fence)
        }
        arrays.append(contentsOf: pagedRows.flatMap(\.nativeRecentEvaluationRoots))
        return arrays
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError(
            "PagedLayerCache.update(keys:values:) is unsupported — v2-adapted models must call updateAndAttend (layer \(layerIndex))"
        )
    }

    public var state: [MLXArray] {
        get { [] }
        set {
            fatalError("PagedLayerCache has no serializable state (layer \(layerIndex))")
        }
    }

    public var metaState: [String] {
        get { [] }
        set {
            fatalError("PagedLayerCache has no metaState (layer \(layerIndex))")
        }
    }

    public var isTrimmable: Bool { false }

    @discardableResult
    public func trim(_ n: Int) -> Int { 0 }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        fatalError(
            "PagedLayerCache.makeMask is unsupported — v2 attention owns its masks (layer \(layerIndex))"
        )
    }

    public func copy() -> any KVCache {
        fatalError(
            "PagedLayerCache.copy is unsupported — v2 rows are engine-owned (layer \(layerIndex))")
    }
}

// MARK: - MTP rectangular verification

/// WS-3.4. `PagedLayerCache` honours the flag with a per-column loop over
/// the existing fused decode dispatch (`attendRectangularColumns`), so a
/// paged bank takes the rectangular verification path instead of the
/// `preconditionFailure` the engine used to hit on any cache that is not the
/// `final` `CBv2LayerCache`. See `PagedSeamContract.swift`.
extension PagedLayerCache: CBv2Qwen4GatheredCache {
    public var qwen4HasWriteFault: Bool { pool.writeValidation.isFaulted }
    public func qwen4ValidateProjectedKV(keys: MLXArray, values: MLXArray) -> Bool {
        pool.writeValidation.validate(
            keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
            layerIndex: layerIndex)
    }
    public var qwen4SerializesRectangularAttention: Bool { mtpSerializesRectangularAttention }
    public func qwen4RefuseWindow(_ reason: String) -> Bool {
        pool.writeValidation.refuse(
            reason, expected: pool.layerDTypes[layerIndex], layerIndex: layerIndex)
        return true
    }
}

extension PagedLayerCache: CBv2Qwen4BatchScopeProviding {
    public func qwen4BeginBatchScope() -> CBv2Qwen4BatchScope {
        precondition(kind.sharesKVWithLayer == nil && kind.attention == .full)
        precondition(boundSpanContext == nil, "Qwen4 batched decode cannot bind a prefill span")
        let owners = pagedRows
        let views = owners.enumerated().map { index, row -> PagedLayerCache in
            let view = PagedLayerCache(
                layerIndex: layerIndex, kind: kind, pool: pool,
                attentionSoftcap: attentionSoftcap)
            view.setRetainsChunkForBorrowers(retainsChunkForBorrowers)
            view.mtpSerializesRectangularAttention = mtpSerializesRectangularAttention
            view.pagedRows = [row]
            view.cachedPositionOffsets = cachedPositionOffsets[index ..< index + 1]
            view.hostPositionOffsets = [hostPositionOffsets[index]]
            _ = CBv2Qwen4IndexerBind.restore(view, from: row)
            return view
        }
        return CBv2Qwen4BatchScope(
            rows: owners, caches: views,
            commit: { [self] length in
                precondition(
                    pagedRows.count == owners.count
                        && zip(pagedRows, owners).allSatisfy { $0 === $1 })
                advancePositionOffsets(by: length)
                retainedPrefillKV =
                    retainsChunkForBorrowers ? views.flatMap(\.retainedPrefillKV) : []
                clearQwen4IndexerState()
            },
            release: { [self] in clearQwen4IndexerState() })
    }
}

extension PagedLayerCache {
    /// Qwen4 mixed multirow batches (`Qwen4ExpAttention.attendRowsSplit`): a
    /// bank over `indices` of this bank's rows (the same sequence owners and
    /// their position offsets) for one dense attention call over just those
    /// rows. Like `qwen4BeginBatchScope`'s views it borrows the owners and
    /// holds no KV of its own; this bank's offsets still advance once, through
    /// the batch scope's `finish`. Nil where this bank retains or shares KV,
    /// binds a span, quantizes KV or owns step tickets (a second cache of
    /// the layer would take over the pool's per-layer registration), or
    /// `indices` are not two or more distinct rows.
    public func qwen4SubsetBank(_ indices: [Int]) -> PagedLayerCache? {
        guard indices.count >= 2, Set(indices).count == indices.count,
            indices.allSatisfy({ pagedRows.indices.contains($0) }),
            kind.sharesKVWithLayer == nil, kind.attention == .full,
            boundSpanContext == nil, !retainsChunkForBorrowers,
            pool.groupKey(forLayer: layerIndex).quantization == nil,
            !pool.usesStepOwnedAttention
        else { return nil }
        let view = PagedLayerCache(
            layerIndex: layerIndex, kind: kind, pool: pool, attentionSoftcap: attentionSoftcap)
        view.setRetainsChunkForBorrowers(false)
        view.mtpSerializesRectangularAttention = mtpSerializesRectangularAttention
        view.mtpBatchesRectangularAttention = mtpBatchesRectangularAttention
        view.pagedRows = indices.map { pagedRows[$0] }
        view.cachedPositionOffsets = concatenated(
            indices.map { cachedPositionOffsets[$0 ..< $0 + 1] }, axis: 0)
        view.hostPositionOffsets = indices.map { hostPositionOffsets[$0] }
        return view
    }
}

// MARK: - One window computed ahead

extension PagedLayerCache {
    /// A cache for running this layer on the `width` tokens that follow the
    /// window in flight, before that window is verified. The layer code runs
    /// unchanged on it: it reads the owner's pages, writes past the owner's
    /// frontier into pages `reserveAhead` put there, and keeps its own cursor
    /// and rope offsets. Nothing of it is visible to the owner until
    /// `adoptAhead`. Nil, with no state changed, where the layer's latest write
    /// was not the direct verify launch or the row refuses the pages.
    package func speculativeWindowView(width: Int) -> PagedLayerCache? {
        guard aheadWindow == nil, (2 ... 8).contains(width), pagedRows.count == 1,
            PagedDirectVectorSDPA.isEnabled,
            kind.qwen4IndexerCompressRatio != nil, kind.sharesKVWithLayer == nil,
            kind.attention == .full, boundSpanContext == nil, !retainsChunkForBorrowers,
            attentionMetadata == nil, attentionPacket == nil,
            hostPositionOffsets.count == 1
        else { return nil }
        let row = pagedRows[0]
        guard let last = lastDirectWrite, last.serial == row.serial,
            last.frontier == row.absoluteOffset, last.generation == row.mutationGeneration,
            hostPositionOffsets[0] == Int32(row.absoluteOffset),
            row.absoluteOffset + width <= PagedDirectVectorSDPA.maximumKeys,
            let ahead = row.reserveAhead(count: width)
        else { return nil }
        let view = PagedLayerCache(
            layerIndex: layerIndex, kind: kind, pool: pool, attentionSoftcap: attentionSoftcap)
        view.setRetainsChunkForBorrowers(false)
        // The engine sets this on its own caches for the length of a verify
        // forward only; this window is one.
        view.mtpSerializesRectangularAttention = true
        view.pagedRows = [ahead]
        view.cachedPositionOffsets = cachedPositionOffsets
        view.hostPositionOffsets = hostPositionOffsets
        view.aheadWindow = AheadWindow(
            owner: self, serial: row.serial, frontier: row.absoluteOffset, width: width,
            fence: last.fence)
        return view
    }

    /// A window after this complete window computed ahead: the same layer for
    /// the `width` tokens that follow it, ordered after this window's write
    /// (the pair lead past its first attention layer, two and three windows
    /// past the owner's frontier). It reads the owner's pages through its own
    /// frontier, the earlier windows' slots included, and writes past them
    /// into pages the owner's row reserves now. Its owner is the real cache, so
    /// it is adopted like any window once the windows before it were
    /// (`canAdoptAhead` then finds the owner's frontier at its own). Nil, with
    /// nothing changed, where this window is not complete or the row refuses.
    package func speculativeWindowViewAfter(width: Int) -> PagedLayerCache? {
        guard let parent = aheadWindow, parent.isComplete, !parent.failed,
            (2 ... 8).contains(width), pagedRows.count == 1, !qwen4HasWriteFault,
            hostPositionOffsets.count == 1
        else { return nil }
        let owner = parent.owner
        let start = parent.frontier + parent.width
        let row = pagedRows[0]
        guard let last = lastDirectWrite, last.serial == row.serial, last.frontier == start,
            last.generation == row.mutationGeneration, row.absoluteOffset == start,
            hostPositionOffsets[0] == Int32(start),
            owner.pagedRows.count == 1, owner.pagedRows[0].serial == parent.ownerSerial,
            !owner.qwen4HasWriteFault,
            start + width <= PagedDirectVectorSDPA.maximumKeys,
            let ahead = owner.pagedRows[0].reserveAhead(at: start, count: width)
        else { return nil }
        let view = PagedLayerCache(
            layerIndex: layerIndex, kind: kind, pool: pool, attentionSoftcap: attentionSoftcap)
        view.setRetainsChunkForBorrowers(false)
        view.mtpSerializesRectangularAttention = true
        view.pagedRows = [ahead]
        // This window's offsets after its own write: the next one's start.
        view.cachedPositionOffsets = cachedPositionOffsets
        view.hostPositionOffsets = hostPositionOffsets
        view.aheadWindow = AheadWindow(
            owner: owner, serial: parent.ownerSerial, frontier: start, width: width,
            fence: parent.fence)
        return view
    }

    /// The last window layer may wait for the end of the pass in flight, to
    /// run in the time the GPU would otherwise idle. Int32, so `* 0` is exact.
    package func delayAheadWindow(until root: MLXArray) {
        guard let aheadWindow, !aheadWindow.isComplete else { return }
        aheadWindow.fence =
            aheadWindow.fence + root.reshaped([-1])[0 ..< 1].asType(.int32) * Int32(0)
    }

    /// The pool's write chain around a set of windows computed ahead.
    package final class AheadChain {
        let group: PagedKVGroup
        let before: MLXArray
        let joined: MLXArray
        init(group: PagedKVGroup, before: MLXArray, joined: MLXArray) {
            self.group = group
            self.before = before
            self.joined = joined
        }
        /// Adopted: every later write depends on the early ones through the
        /// layers' own values, and the pass before them has been read back.
        package func restoreAfterAdoption() {
            if group.writeFence === joined { group.writeFence = before }
        }
    }

    /// Make every later write of the group wait for the early writes as well as
    /// for the pass in flight. Without it a rejected window's late write could
    /// land on top of the real one, or on a page another layer was given.
    /// Called whether or not the windows will be used.
    package static func finishAheadWindows(_ views: [PagedLayerCache]) -> AheadChain? {
        let built = views.filter { $0.aheadWindow.map { $0.isComplete || $0.failed } ?? false }
        guard let first = built.first else { return nil }
        let group = first.pool.group(first.pool.groupKey(forLayer: first.layerIndex))
        let before = group.writeFence
        for view in built {
            precondition(
                view.pool.group(view.pool.groupKey(forLayer: view.layerIndex)) === group,
                "early windows of one model share one page group")
        }
        // Each early write orders after the one before it through the layers'
        // values, so the last fence carries them all. A failed layer may still
        // hold the fence it was given, which carries none: then join them all.
        // A fence's value means nothing (launches count it up); `maximum` is one
        // launch that reads both and cannot overflow.
        let windows = built.map { $0.aheadWindow! }
        let joined =
            windows.contains { $0.failed }
            ? windows.reduce(before) { maximum($0, $1.fence) }
            : maximum(before, windows.last!.fence)
        group.writeFence = joined
        return AheadChain(group: group, before: before, joined: joined)
    }

    /// Every check of `adoptAhead`, with nothing changed.
    package func canAdoptAhead(_ view: PagedLayerCache) -> Bool {
        guard let window = view.aheadWindow, window.owner === self, window.isComplete,
            !window.failed, window.indexWindow != nil, pagedRows.count == 1,
            view.pagedRows.count == 1, window.slots.count == window.width
        else { return false }
        let row = pagedRows[0]
        return row.serial == window.ownerSerial && row.absoluteOffset == window.frontier
            && hostPositionOffsets == [Int32(window.frontier)]
            && view.hostPositionOffsets == [Int32(window.frontier + window.width)]
            && qwen4SerializesRectangularAttention
            && row.matchesAhead(view.pagedRows[0], count: window.width)
    }

    /// The bookkeeping `qwen4AttendDenseGated` does for this window, without
    /// its launch: the same reservation call on the real row (whose slots must
    /// be the ones the early launch wrote), then the rope offsets.
    package func adoptAhead(_ view: PagedLayerCache) {
        precondition(canAdoptAhead(view), "early attention window adopted without its checks")
        let window = view.aheadWindow!
        let row = pagedRows[0]
        retainedPrefillKV = []
        dropPrefillMirrorsForDecodeCall()
        let slots = row.reserveNativeWriteSlots(count: window.width)
        precondition(
            slots == window.slots && row.absoluteOffset == window.frontier + window.width,
            "early attention window wrote other slots than the row grants")
        lastDirectWrite = (
            row.serial, row.absoluteOffset, row.mutationGeneration, window.fence
        )
        advancePositionOffsets(by: window.width, fused: view.cachedPositionOffsets)
    }

    /// Check mode: the K/V of `[start, start + count)` as the pages hold them,
    /// ordered after every write of the group so far.
    package func storedKVForCheck(start: Int, count: Int) -> [MLXArray] {
        let (keys, values) = pagedRows[0].gatherRange(start: start, count: count)
        return [keys, values]
    }

    /// Check mode: cursor and page table of the one bound row.
    /// The table is given up to the cursor's page: pages reserved further
    /// ahead (for later windows) are not this row's state yet.
    package var rowStateForCheck: (offset: Int, host: [Int32], table: [Int32], device: MLXArray) {
        let row = pagedRows[0]
        let covered = (row.absoluteOffset + pool.config.pageSize - 1) / pool.config.pageSize
        return (
            row.absoluteOffset, hostPositionOffsets, Array(row.table.prefix(covered)),
            cachedPositionOffsets
        )
    }
}

extension PagedLayerCache: CBv2MTPRectangularSerializing {}

// MARK: - KV-borrow chunk retention

/// WS-1.2. A KV-shared sibling attends this layer's assembled chunk view,
/// and the shrunk ring cannot reproduce the older part of it once the chunk
/// is written, so the source has to keep it. Retention is ON by default (a
/// cache used without a bank stays correct) and `CBv2LayerCacheBank` turns
/// it off for every layer no sibling borrows — all of them for gemma-4
/// (`num_kv_shared_layers: 0`) and gpt-oss, so neither model pays for it.
extension PagedLayerCache: CBv2KVSourceChunkRetaining {
    public func setRetainsChunkForBorrowers(_ retains: Bool) {
        retainsChunkForBorrowers = retains
        if !retains {
            retainedPrefillKV = []
            retainedQuantizedViews = []
        }
    }
}

// MARK: - Packed prefill (WS-2.1)

/// The affirmative claim `CBv2LayerCacheBank.supportsPackedPrefill` reads.
///
/// `updateAndAttend`'s prompt-chunk branch loops over the bound rows and
/// runs each one through the SAME `prefillKVWritingChunk` / `prefillAttend`
/// sequence a `[1, chunk]` call runs, then concatenates on the batch axis.
/// No tensor in that sequence spans two rows: the gather walks one row's
/// page table, the write lands in one row's pages, and the mask is built
/// from one row's absolute positions. A packed row is therefore
/// bit-identical to that row run alone, which is what this claim asserts.
extension PagedLayerCache: CBv2PackedPrefillCapableCache {
    /// Type-level form of the same claim, for callers that must decide
    /// BEFORE any pool or cache exists — see
    /// `honorsSpanMaskContextsByConstruction` for why that matters.
    public static let keepsRowsIndependentWhenPackedByConstruction = true

    public var keepsRowsIndependentWhenPacked: Bool {
        Self.keepsRowsIndependentWhenPackedByConstruction
    }
}

// MARK: - Vision span masks (WS-2.2)

/// The affirmative claim `CBv2LayerCacheBank.supportsMultimodalSpans` reads,
/// plus the binding it refines.
///
/// The bound context reaches the mask: `prefillAttend` forces the single
/// unblocked call while it is set, and `attendQueryBlock` OR-s the
/// bidirectional-within-block overlay onto the absolute-coordinate base
/// mask. Both are exercised by `CBv2PagedPackedSpanTests`.
extension PagedLayerCache: CBv2MultimodalSpanCapableCache {
    /// The SAME claim, readable without an instance.
    ///
    /// The provider's slot policy has to decide whether a VLM slot may
    /// route to paged before it builds anything, so it cannot ask a live
    /// cache. It could hardcode `true` on its side; that is precisely the
    /// "capability ASSUMED rather than asked" defect, because the assumption
    /// would then live in a different repository from the implementation and
    /// would not move when this file does.
    ///
    /// Instead there is exactly ONE boolean. The engine's own submit-time
    /// gate (`CBv2LayerCacheBank.supportsMultimodalSpans`) reads the instance
    /// property below, which returns this constant; the provider's routing
    /// gate reads this constant directly. Regress the overlay and both flip
    /// together — production stops routing vision here in the same edit that
    /// stops honouring it.
    ///
    /// The residual gap a type-level claim cannot close is that the constant
    /// is not derived from the mask code. That is what
    /// `CBv2PagedPackedSpanTests.typeLevelClaimsMatchARealPagedBank` and the
    /// span-behaviour tests are for: the first pins the constant to what a
    /// real bank of real caches answers, the rest pin the answer to the
    /// numbers.
    public static let honorsSpanMaskContextsByConstruction = true

    public func bindSpanContext(_ context: CBv2SpanChunkContext?) {
        boundSpanContext = context
    }

    public var honorsSpanMaskContexts: Bool {
        !pool.usesStepOwnedAttention && Self.honorsSpanMaskContextsByConstruction
    }
}

// MARK: - Model-owned attention kernels

/// What a model-owned paged attention kernel reads for one call: the layer
/// group's storage, each row's page table and geometry, the write fence, and
/// whether the kernel also writes the call's tokens.
package struct CBv2ModelAttentionPages {
    package enum Storage {
        /// Fixed slabs `[pages, kvHeads, pageSize, headDim]`; entries are page ids.
        case slab(keys: MLXArray, values: MLXArray)
        /// Segments `[2, pages, kvHeads, pageSize, headDim]` (keys, then values);
        /// entries are `binding << 24 | local page`, `binding` indexing the array.
        case segments([MLXArray])
        /// More segments than one dispatch binds (calls of up to
        /// `CBv2ModelAttentionBucketing.maximumQueries` tokens): entries are
        /// page ids, and each bucket is one dispatch's segments and work items.
        case segmentBuckets([Bucket])
    }

    /// One dispatch's share of a bucketed call.
    package struct Bucket {
        /// Segments `[2, pages, kvHeads, pageSize, headDim]`, at most
        /// `CBv2ModelAttentionBucketing.maximumSegments`.
        package let segments: [MLXArray]
        /// int32 `[2 * maximumSegments]`: each segment's first page id and page
        /// count (its poison page included), zero past `segments`.
        package let ranges: MLXArray
        /// int32 `[2 * itemCount]`: (row, partition) work items. Partition `z`
        /// of row `r` is the absolute partition `lowest / partitionTokens + z`,
        /// `lowest` the row's lowest attended key (`max(base, queryStart -
        /// window + 1)` sliding, `base` full). Every page an item reads (keys
        /// in `[lowest, queryStart)`) and, for `z == 0`, every page the row's
        /// tokens are written to, is in `segments`. Each item of the call is in
        /// exactly one bucket.
        package let items: MLXArray
        package let itemCount: Int
    }

    package struct Row: Hashable, Sendable {
        /// Absolute position of the call's first token.
        package let queryStart: Int
        /// Oldest position the row may attend.
        package let base: Int
        /// Length the logical page index wraps at (ring length or table length).
        package let tableLength: Int
    }

    package let storage: Storage
    /// `[B, >= 8]` int32 table entries, padded with an inert page.
    package let tables: MLXArray
    package let rows: [Row]
    /// Sliding window of the layer, nil for full attention.
    package let window: Int?
    package let writeFence: MLXArray
    /// The kernel writes the call's tokens: position `queryStart + i` of row
    /// `r` to slot `pos % pageSize` of the page that `tables[r][(pos / pageSize)
    /// % tableLength]` names. Those slots were reserved for exactly these
    /// tokens (`prepareDecodeWrite`, checked against the tables). False when
    /// the cache writes them after the kernel.
    package let writesTokens: Bool
}

/// How a model kernel splits a call whose rows touch more segments than one
/// dispatch binds: one work item per (row, absolute `partitionTokens`
/// partition), at most `maximumSegments` segments per dispatch, for calls of
/// at most `maximumQueries` tokens.
package struct CBv2ModelAttentionBucketing: Sendable, Equatable {
    package let partitionTokens: Int
    package let maximumQueries: Int
    package let maximumSegments: Int

    package init(partitionTokens: Int, maximumQueries: Int, maximumSegments: Int) {
        self.partitionTokens = partitionTokens
        self.maximumQueries = maximumQueries
        self.maximumSegments = maximumSegments
    }
}

/// How often model-owned attention calls bound pages in place, bound them in
/// several segment buckets, or fell back to the gathered copy (diagnostics).
package final class CBv2ModelAttentionCounters: @unchecked Sendable {
    private let lock = NSLock()
    private var counts = (calls: 0, gathered: 0, buckets: 0)

    package var snapshot: (calls: Int, gathered: Int, buckets: Int) { lock.withLock { counts } }
    package func reset() { lock.withLock { counts = (0, 0, 0) } }
    func record(gathered: Bool, buckets: Int = 1) {
        lock.withLock {
            counts.calls += 1
            if gathered { counts.gathered += 1 }
            counts.buckets += buckets
        }
    }
}

extension PagedLayerCache {
    /// Most segment buffers one model-kernel call binds.
    package static let modelAttentionMaximumBindings = 16
    /// Local pages an in-place segment table entry addresses (its low 24 bits).
    package static let modelAttentionMaximumLocalPages = 1 << 24
    package static let modelAttentionCounters = CBv2ModelAttentionCounters()

    /// In-place segment table entries, `binding << 24 | local page`, for each
    /// row's pages, `width` per row and zero past a row's pages. Nil when a
    /// page's binding or local page does not fit its field (the call then reads
    /// the gathered copy).
    package static func modelAttentionSegmentEntries(
        tables: [[Int32]], width: Int, binding: (Int32) -> Int, localPage: (Int32) -> Int
    ) -> [Int32]? {
        var flat = [Int32](repeating: 0, count: tables.count * width)
        for (index, table) in tables.enumerated() {
            for (slot, page) in table.enumerated() {
                let (bound, local) = (binding(page), localPage(page))
                guard (0 ..< modelAttentionMaximumBindings).contains(bound),
                    (0 ..< modelAttentionMaximumLocalPages).contains(local)
                else { return nil }
                flat[index * width + slot] = Int32(bound << 24 | local)
            }
        }
        return flat
    }

    /// Attention by a model-owned kernel over this layer's pages, with the
    /// same write validation, page ownership and offset advance as
    /// `updateKVAndAdvanceOffsets`.
    ///
    /// `keys`/`values` are the call's new tokens `[B, kvHeads, L, headDim]`. The
    /// kernel attends each row's history below `queryStart` from the pages and
    /// the call's own tokens from its inputs, and returns its output and the
    /// next write fence. When `L <= fusedWriteTokens` and no sliding ring can
    /// lose attended history, the slots are reserved here (and checked to be the
    /// ones the tables name) and the kernel writes the tokens; otherwise the
    /// cache writes them after the kernel, behind its
    /// fence. A call whose rows touch more segments than one dispatch binds
    /// is split into segment buckets when the kernel takes `bucketing` and the
    /// call has at most `bucketing.maximumQueries` tokens; otherwise it reads a
    /// gathered copy of exactly those pages (same values, same bits).
    /// Returns nil after a write-validation fault.
    /// Variant of `attendWithModelKernel(keys:values:...)` for fused-prep callers
    /// that write new K/V directly from raw projections inside `kernel` when
    /// `pages.writesTokens` is true and only materialize fallback `(keys, values)`
    /// when `gatheredWrite`, `!fused`, or a kernel fallback actually needs them.
    package func attendWithModelKernel(
        queries l: Int, batch b: Int, kvHeads: Int, headDim: Int, dtype: DType,
        boundaryArrays: @autoclosure () -> [MLXArray],
        fusedWriteTokens: Int,
        bucketing: CBv2ModelAttentionBucketing? = nil,
        fallbackKV: () -> (keys: MLXArray, values: MLXArray),
        _ kernel: (CBv2ModelAttentionPages) -> (output: MLXArray, writeFence: MLXArray)
    ) -> MLXArray? {
        let expected = pool.layerDTypes[layerIndex]
        let groupKey = pool.groupKey(forLayer: layerIndex)
        guard !pool.writeValidation.isFaulted else { return nil }
        guard dtype == expected else {
            pool.writeValidation.record(
                CBv2PagedKVWriteError(
                    layerIndex: layerIndex, expected: expected, keys: dtype, values: dtype))
            return nil
        }
        guard l >= 0, b == pagedRows.count, kvHeads == groupKey.kvHeads,
            headDim == groupKey.headDim, headDim == groupKey.valueHeadDim
        else {
            pool.writeValidation.refuse(
                "projected K/V shape differs from native role geometry", expected: groupKey.dtype,
                layerIndex: layerIndex)
            return nil
        }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, boundaryArrays())
        return attendWithModelKernelValidated(
            queries: l, expected: expected, groupKey: groupKey,
            fusedWriteTokens: fusedWriteTokens, bucketing: bucketing,
            writeKeysValues: {
                let kv = fallbackKV()
                guard
                    pool.writeValidation.validate(
                        keys: kv.keys, values: kv.values, expected: expected,
                        layerIndex: layerIndex),
                    pool.writeValidation.validateShape(
                        keys: kv.keys, values: kv.values, group: groupKey, rank: 4,
                        batch: pagedRows.count, tokens: l, layerIndex: layerIndex)
                else { return nil }
                return kv
            }, kernel)
    }

    package func attendWithModelKernel(
        keys: MLXArray, values: MLXArray, fusedWriteTokens: Int,
        bucketing: CBv2ModelAttentionBucketing? = nil,
        _ kernel: (CBv2ModelAttentionPages) -> (output: MLXArray, writeFence: MLXArray)
    ) -> MLXArray? {
        let dtype = pool.layerDTypes[layerIndex]
        let groupKey = pool.groupKey(forLayer: layerIndex)
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: dtype, layerIndex: layerIndex),
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey, rank: 4, batch: pagedRows.count,
                layerIndex: layerIndex)
        else { return nil }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])
        return attendWithModelKernelValidated(
            queries: keys.dim(2), expected: dtype, groupKey: groupKey,
            fusedWriteTokens: fusedWriteTokens, bucketing: bucketing,
            writeKeysValues: { (keys, values) }, kernel)
    }

    private func attendWithModelKernelValidated(
        queries l: Int, expected dtype: DType, groupKey: PagedKVGroupKey,
        fusedWriteTokens: Int, bucketing: CBv2ModelAttentionBucketing?,
        writeKeysValues: () -> (keys: MLXArray, values: MLXArray)?,
        _ kernel: (CBv2ModelAttentionPages) -> (output: MLXArray, writeFence: MLXArray)
    ) -> MLXArray? {
        guard kind.headDim == kind.valueHeadDim, kind.sharesKVWithLayer == nil,
            !pagedRows.isEmpty, groupKey.quantization == nil, !groupKey.isAsymmetric,
            boundSpanContext == nil
        else {
            pool.writeValidation.refuse(
                "model attention kernel needs uniform, unquantized, unshared, span-free rows",
                expected: dtype, layerIndex: layerIndex)
            return nil
        }
        let rows = pagedRows
        let pageSize = pool.config.pageSize
        let group = pool.group(rows[0].groupKey)
        let window = rows[0].windowSize
        let starts = rows.map(\.absoluteOffset)
        let fused =
            l <= fusedWriteTokens
            && rows.allSatisfy { row in
                row.absoluteOffset >= row.frozenHighWater
                    && (row.windowSize.map { l + $0 - 1 <= (row.ringPages ?? 0) * pageSize }
                        ?? true)
            }
        var targets: [(page: Int32, slot: Int)] = []
        if fused {
            targets.reserveCapacity(rows.count * l)
            for row in rows {
                for _ in 0 ..< l { targets.append(row.prepareDecodeWrite()) }
            }
            guard !pool.writeValidation.isFaulted else { return nil }
            // The kernel derives each token's slot from the row's table; it
            // must be exactly the reserved one.
            for (index, row) in rows.enumerated() {
                let length = max(1, row.decodeTableLength)
                for i in 0 ..< l {
                    let target = targets[index * l + i]
                    let position = starts[index] + i
                    let logical = (position / pageSize) % length
                    guard logical < row.table.count, row.table[logical] == target.page,
                        position % pageSize == target.slot
                    else {
                        pool.writeValidation.refuse(
                            "reserved decode slot differs from the table's slot",
                            expected: dtype, layerIndex: layerIndex)
                        return nil
                    }
                }
            }
        }
        let descriptors = zip(rows, starts).map { row, start in
            CBv2ModelAttentionPages.Row(
                queryStart: start, base: row.baseOffset, tableLength: max(1, row.decodeTableLength))
        }

        var gatheredWrite = false
        let pages: CBv2ModelAttentionPages
        if let layout = group.segmentLayout {
            let fingerprint = rows.map { (serial: $0.serial, tableVersion: $0.tableVersion) }
            let segmentTables: CBv2ModelAttentionSegmentTables
            if let cached = modelAttentionSegmentTables,
                cached.fingerprint.count == fingerprint.count,
                zip(cached.fingerprint, fingerprint).allSatisfy({ $0 == $1 })
            {
                segmentTables = cached
            } else {
                // The segments the rows' pages live in. A fused write's slot is
                // in one of those pages (checked against the tables above); the
                // union with the write targets makes their segments explicit.
                var ids = Set(rows.flatMap { $0.table.map { layout.segmentIndex(page: $0) } })
                if fused { ids.formUnion(targets.map { layout.segmentIndex(page: $0.page) }) }
                let order = ids.sorted()
                let binding = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($1, $0) })
                var tables: MLXArray?
                // Bound in place only when there is something to bind (rows with
                // no pages yet, a fresh prompt's first chunk, have nothing: the
                // pool may not even hold a segment), one dispatch can bind it and
                // every page fits the entry encoding.
                let width = max(8, rows.map(\.table.count).max() ?? 0)
                if !order.isEmpty && order.count <= Self.modelAttentionMaximumBindings
                    && order.allSatisfy({ group.segments[$0] != nil }),
                    let flat = Self.modelAttentionSegmentEntries(
                        tables: rows.map(\.table), width: width,
                        binding: { binding[layout.segmentIndex(page: $0)]! },
                        localPage: { layout.localPage($0) })
                {
                    tables = MLXArray(flat, [rows.count, width])
                }
                segmentTables = CBv2ModelAttentionSegmentTables(
                    fingerprint: fingerprint, order: order, binding: binding, tables: tables)
                modelAttentionSegmentTables = segmentTables
            }
            let storages = segmentTables.order.compactMap { group.segments[$0]?.storage }
            if let tables = segmentTables.tables, storages.count == segmentTables.order.count {
                pages = CBv2ModelAttentionPages(
                    storage: .segments(storages), tables: tables, rows: descriptors,
                    window: window, writeFence: group.writeFence, writesTokens: fused)
                Self.modelAttentionCounters.record(gathered: false)
            } else if let bucketing, l <= bucketing.maximumQueries,
                segmentTables.order.count > Self.modelAttentionMaximumBindings,
                let buckets = modelAttentionBucketList(
                    rows: rows, starts: starts, l: l, window: window, fused: fused,
                    group: group, layout: layout, bucketing: bucketing)
            {
                // More segments than one dispatch binds: one dispatch per
                // bucket, reading the pages in place through page-id tables.
                pages = CBv2ModelAttentionPages(
                    storage: .segmentBuckets(buckets), tables: deviceTables(rows: rows),
                    rows: descriptors, window: window, writeFence: group.writeFence,
                    writesTokens: fused)
                Self.modelAttentionCounters.record(gathered: false, buckets: buckets.count)
            } else {
                // No pages yet, or more segments than one dispatch binds and
                // no bucketing for this call: a gathered copy of exactly the
                // pages the call reads (same values, same bits); reserved slots
                // are written behind the kernel's fence.
                pages = gatheredModelAttentionPages(
                    rows: rows, starts: starts, window: window, group: group)
                gatheredWrite = fused
                Self.modelAttentionCounters.record(gathered: true)
            }
        } else {
            Self.modelAttentionCounters.record(gathered: false)
            pages = CBv2ModelAttentionPages(
                storage: .slab(keys: group.kSlab, values: group.vSlab),
                tables: deviceTables(rows: rows), rows: descriptors, window: window,
                writeFence: group.writeFence, writesTokens: fused)
        }

        let result = kernel(pages)
        group.writeFence = result.writeFence
        if gatheredWrite {
            guard let (keys, values) = writeKeysValues() else { return nil }
            // Slots were reserved but the kernel read a gathered copy: scatter the
            // tokens into their reserved pages behind the kernel's fence.
            for (index, row) in rows.enumerated() {
                let slots = targets[(index * l) ..< ((index + 1) * l)].map {
                    $0.page * Int32(pageSize) + Int32($0.slot)
                }
                pool.writeTokens(
                    group: row.groupKey, slots: slots, keys: keys[index], values: values[index])
            }
        } else if !fused {
            guard let (keys, values) = writeKeysValues() else { return nil }
            for (index, row) in rows.enumerated() {
                row.write(keys: keys[index], values: values[index])
            }
        }
        retainedPrefillKV = []
        advancePositionOffsets(by: l)
        return result.output
    }

    /// The buckets of a call over more segments than one dispatch binds, nil
    /// when some item would need more than `maximumSegments` segments or a
    /// page lies outside the pool's live segments (the caller then gathers).
    private func modelAttentionBucketList(
        rows: [PagedSequenceKV], starts: [Int], l: Int, window: Int?, fused: Bool,
        group: PagedKVGroup, layout: PagedKVSegmentLayout,
        bucketing: CBv2ModelAttentionBucketing
    ) -> [CBv2ModelAttentionPages.Bucket]? {
        let s = pool.config.pageSize
        let tokens = bucketing.partitionTokens
        guard tokens > 0, tokens % s == 0, bucketing.maximumSegments > 0 else { return nil }
        let cache = modelAttentionBuckets
        var keys: [CBv2ModelAttentionBucketCache.RowKey] = []
        keys.reserveCapacity(rows.count)
        for (row, start) in zip(rows, starts) {
            let lowest = window.map { max(row.baseOffset, start - $0 + 1) } ?? row.baseOffset
            let firstPartition = lowest / tokens
            keys.append(
                .init(
                    serial: row.serial, tableVersion: row.tableVersion,
                    tableLength: max(1, row.decodeTableLength), firstPage: lowest / s,
                    lastPage: start > lowest ? (start - 1) / s : -1,
                    firstPartition: firstPartition,
                    partitions: (start + l - 1) / tokens - firstPartition + 1,
                    writePages: fused ? (start / s) ... ((start + l - 1) / s) : nil))
        }
        let plan: CBv2ModelAttentionBucketCache.Plan
        if let cached = cache.plan, cached.keys == keys, cached.bucketing == bucketing {
            plan = cached
        } else {
            var items: [CBv2ModelAttentionBucketCache.RowItems] = []
            items.reserveCapacity(rows.count)
            for (row, key) in zip(rows, keys) {
                if let cached = cache.rows[key.serial], cached.key == key,
                    cached.pagesPerPartition == tokens / s
                {
                    items.append(cached)
                    continue
                }
                guard
                    let made = CBv2ModelAttentionBucketCache.RowItems(
                        table: row.table, key: key, pagesPerPartition: tokens / s,
                        layout: layout, maximumSegments: bucketing.maximumSegments)
                else { return nil }
                cache.rows[key.serial] = made
                items.append(made)
            }
            if cache.rows.count > 2 * rows.count + 16 {
                let live = Set(keys.map(\.serial))
                cache.rows = cache.rows.filter { live.contains($0.key) }
            }
            plan = CBv2ModelAttentionBucketCache.Plan(
                keys: keys, bucketing: bucketing, rows: items, layout: layout)
            cache.plan = plan
        }
        var buckets: [CBv2ModelAttentionPages.Bucket] = []
        buckets.reserveCapacity(plan.buckets.count)
        for bucket in plan.buckets {
            var storages: [MLXArray] = []
            for id in bucket.segments {
                guard let storage = group.segments[id]?.storage else { return nil }
                storages.append(storage)
            }
            buckets.append(
                .init(
                    segments: storages, ranges: bucket.ranges, items: bucket.items,
                    itemCount: bucket.itemCount))
        }
        return buckets
    }

    /// A slab copy of the pages each row's first query reads: positions
    /// `[lowest key, queryStart)` page-aligned, with a zero page 0; row `r`'s
    /// table maps logical page `p` to its copy at `p % pageCount`.
    private func gatheredModelAttentionPages(
        rows: [PagedSequenceKV], starts: [Int], window: Int?, group: PagedKVGroup
    ) -> CBv2ModelAttentionPages {
        let s = pool.config.pageSize
        let kvHeads = group.key.kvHeads
        let headDim = group.key.headDim
        let zeroPage = MLXArray.zeros([1, kvHeads, s, headDim], dtype: group.dtype)
        var keyPages: [MLXArray] = [zeroPage]
        var valuePages: [MLXArray] = [zeroPage]
        var tables: [[Int32]] = []
        var descriptors: [CBv2ModelAttentionPages.Row] = []
        var next = 1
        for (row, start) in zip(rows, starts) {
            let lowest = window.map { max(row.baseOffset, start - $0 + 1) } ?? row.baseOffset
            let first = (lowest / s) * s
            let count = max(1, (start - first + s - 1) / s)
            func paged(_ x: MLXArray) -> MLXArray {
                // [1, kvHeads, count * s, headDim] -> [count, kvHeads, s, headDim]
                x.reshaped(kvHeads, count, s, headDim).transposed(1, 0, 2, 3)
            }
            if start > lowest {
                let (k, v) = row.gatherRange(start: lowest, count: start - lowest)
                let lead = lowest - first
                let tail = count * s - (start - first)
                func pad(_ x: MLXArray) -> MLXArray {
                    var parts: [MLXArray] = []
                    if lead > 0 {
                        parts.append(MLXArray.zeros([1, kvHeads, lead, headDim], dtype: x.dtype))
                    }
                    parts.append(x)
                    if tail > 0 {
                        parts.append(MLXArray.zeros([1, kvHeads, tail, headDim], dtype: x.dtype))
                    }
                    return parts.count == 1 ? x : concatenated(parts, axis: 2)
                }
                keyPages.append(paged(pad(k)))
                valuePages.append(paged(pad(v)))
            } else {
                let zeros = MLXArray.zeros([count, kvHeads, s, headDim], dtype: group.dtype)
                keyPages.append(zeros)
                valuePages.append(zeros)
            }
            var table = [Int32](repeating: 0, count: max(8, count))
            for logical in (first / s) ..< (first / s + count) {
                table[logical % count] = Int32(next + logical - first / s)
            }
            tables.append(table)
            descriptors.append(.init(queryStart: start, base: row.baseOffset, tableLength: count))
            next += count
        }
        let width = tables.map(\.count).max()!
        let flat = tables.flatMap { $0 + [Int32](repeating: 0, count: width - $0.count) }
        return CBv2ModelAttentionPages(
            storage: .slab(
                keys: concatenated(keyPages, axis: 0), values: concatenated(valuePages, axis: 0)),
            tables: MLXArray(flat, [rows.count, width]), rows: descriptors, window: window,
            writeFence: group.writeFence, writesTokens: false)
    }
}

/// Cached segment bindings and tables of a model-owned attention call: the
/// sorted segments the rows touch, each segment's binding index, and the
/// `binding << 24 | local page` tables (nil past the binding limit).
package struct CBv2ModelAttentionSegmentTables {
    let fingerprint: [(serial: UInt64, tableVersion: Int)]
    let order: [Int]
    let binding: [Int: Int]
    let tables: MLXArray?
}

/// Work items of bucketed model-attention calls on one layer: each row's
/// items and their segments, rebuilt only when the row's table, attended
/// pages or partitions change, and the last call's buckets, reused while no
/// row changed. Host metadata only: segment storage is looked up per call.
package final class CBv2ModelAttentionBucketCache {
    /// Everything a row's items depend on. Pages are logical (absolute
    /// position / page size); the table maps them modulo `tableLength`.
    struct RowKey: Equatable {
        let serial: UInt64
        let tableVersion: Int
        let tableLength: Int
        /// Page of the lowest attended key.
        let firstPage: Int
        /// Page of the last history key (`queryStart - 1`), -1 without history.
        let lastPage: Int
        let firstPartition: Int
        let partitions: Int
        /// Pages the call's tokens are written to by the kernel, if it writes.
        let writePages: ClosedRange<Int>?
    }

    struct RowItems {
        let key: RowKey
        let pagesPerPartition: Int
        /// Sorted segments of all the row's items.
        let segments: [Int]
        /// Item `z`'s sorted segments: `itemSegments[bounds[z] ..< bounds[z + 1]]`.
        let itemSegments: [Int]
        let bounds: [Int]

        /// Item `z` reads logical pages `max(p * pagesPerPartition, firstPage)`
        /// through `min((p + 1) * pagesPerPartition - 1, lastPage)` with `p =
        /// firstPartition + z`; item 0 also holds the write pages. Nil when a
        /// page is missing from the table or an item needs more than
        /// `maximumSegments` segments.
        init?(
            table: [Int32], key: RowKey, pagesPerPartition: Int, layout: PagedKVSegmentLayout,
            maximumSegments: Int
        ) {
            self.key = key
            self.pagesPerPartition = pagesPerPartition
            var itemSegments: [Int] = []
            var bounds = [0]
            var all = Set<Int>()
            bounds.reserveCapacity(key.partitions + 1)
            func segment(_ logical: Int) -> Int? {
                let index = logical % key.tableLength
                guard index < table.count else { return nil }
                let page = table[index]
                guard page >= 0, Int(page) < layout.pageCount else { return nil }
                return layout.segmentIndex(page: page)
            }
            for z in 0 ..< key.partitions {
                let p = key.firstPartition + z
                var segments: [Int] = []
                let lo = max(p * pagesPerPartition, key.firstPage)
                let hi = min((p + 1) * pagesPerPartition - 1, key.lastPage)
                var logical = lo
                while logical <= hi {
                    guard let id = segment(logical) else { return nil }
                    if !segments.contains(id) { segments.append(id) }
                    logical += 1
                }
                if z == 0, let writes = key.writePages {
                    for logical in writes {
                        guard let id = segment(logical) else { return nil }
                        if !segments.contains(id) { segments.append(id) }
                    }
                }
                guard segments.count <= maximumSegments else { return nil }
                segments.sort()
                itemSegments.append(contentsOf: segments)
                bounds.append(itemSegments.count)
                all.formUnion(segments)
            }
            self.segments = all.sorted()
            self.itemSegments = itemSegments
            self.bounds = bounds
        }
    }

    struct Bucket {
        let segments: [Int]
        let ranges: MLXArray
        let items: MLXArray
        let itemCount: Int
    }

    /// One call's buckets: rows in order, each row's items together while
    /// they fit the open bucket, a new bucket when they do not, and a row
    /// whose items need more than one bucket split item by item.
    struct Plan {
        let keys: [RowKey]
        let bucketing: CBv2ModelAttentionBucketing
        let buckets: [Bucket]

        init(
            keys: [RowKey], bucketing: CBv2ModelAttentionBucketing, rows: [RowItems],
            layout: PagedKVSegmentLayout
        ) {
            self.keys = keys
            self.bucketing = bucketing
            let limit = bucketing.maximumSegments
            var buckets: [Bucket] = []
            var open: [Int] = []
            var items: [Int32] = []
            func union(_ a: [Int], _ b: ArraySlice<Int>) -> [Int] {
                var result = a
                for id in b where !a.contains(id) { result.append(id) }
                return result
            }
            func close() {
                guard !items.isEmpty else { return }
                let ids = open.sorted()
                var ranges = [Int32](repeating: 0, count: 2 * limit)
                for (k, id) in ids.enumerated() {
                    let range = layout.range(id)
                    ranges[2 * k] = Int32(range.lowerBound)
                    ranges[2 * k + 1] = Int32(range.count)
                }
                buckets.append(
                    Bucket(
                        segments: ids, ranges: MLXArray(ranges), items: MLXArray(items),
                        itemCount: items.count / 2))
                open.removeAll(keepingCapacity: true)
                items.removeAll(keepingCapacity: true)
            }
            for (index, row) in rows.enumerated() {
                let whole = union(open, row.segments[...])
                if whole.count <= limit || row.segments.count <= limit {
                    if whole.count > limit { close() }
                    open = union(open, row.segments[...])
                    for z in 0 ..< row.key.partitions {
                        items.append(Int32(index))
                        items.append(Int32(z))
                    }
                    continue
                }
                for z in 0 ..< row.key.partitions {
                    let needed = row.itemSegments[row.bounds[z] ..< row.bounds[z + 1]]
                    var next = union(open, needed)
                    if next.count > limit {
                        close()
                        next = Array(needed)
                    }
                    open = next
                    items.append(Int32(index))
                    items.append(Int32(z))
                }
            }
            close()
            self.buckets = buckets
        }
    }

    var rows: [UInt64: RowItems] = [:]
    var plan: Plan?
}

/// Calls that wrote and read several rows' K/V in shared passes
/// (`decodeExactSharedTransfers`). Test and diagnostic witness only.
public enum PagedSharedRowTransfersInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) { lock.withLock { (calls, rowCount) } }
}

extension PagedLayerCache {
    /// Qwen4 A3B dense decode reads (`DARKBLOOM_QWEN4_DENSE_DECODE_READ`; the
    /// Qwen4 attention calls this with its flag on, in place of
    /// `updateAndAttend`). For one row of a segmented native pool on a Qwen4
    /// QSA layer kind, it runs exactly `updateAndAttend`'s sequence for that
    /// case: a one-token window through `decodeExactSDPA`, or an MTP verify
    /// window (2 ... 8 tokens) through `attendRectangularColumns` /
    /// `decodeExactRectangularSDPA`'s one-row causal vector call. It uses the
    /// same validations, write, offsets, mirror drop, retained roots and SDPA.
    /// The single difference is the read: `PagedSequenceKV.gatherRangeCovering`,
    /// i.e. the same rows, completion witness and fence publication with no
    /// zero-filled destination, and K and V as views instead of two copies.
    /// Nil, before ANY state change, outside that case (the caller then calls
    /// `updateAndAttend`).
    public func qwen4AttendDense(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float
    ) -> MLXArray? {
        let groupKey = pool.groupKey(forLayer: layerIndex)
        guard pagedRows.count == 1, queries.ndim == 4, queries.dim(0) == 1, keys.ndim == 4,
            values.shape == keys.shape, keys.dim(0) == 1, keys.dim(2) == queries.dim(2),
            kind.qwen4IndexerCompressRatio != nil, attentionSoftcap == nil,
            !kind.isBidirectional, kind.headDim == kind.valueHeadDim,
            kind.sharesKVWithLayer == nil, boundSpanContext == nil,
            attentionMetadata == nil, attentionPacket == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            groupKey.quantization == nil, usesGatheredNativeDecode
        else { return nil }
        let row = pagedRows[0]
        let l = queries.dim(2)
        guard row.supportsRangeCovering, row.groupKey == groupKey, row.pool === pool,
            row.absoluteOffset >= row.frozenHighWater
        else { return nil }
        if l > 1 {
            // `decodeExactRectangularSDPA`'s one-row causal vector call, with
            // the ranges it will compute after the write (windowless row).
            let keysAfter = row.absoluteOffset + l - row.baseOffset
            guard mtpSerializesRectangularAttention,
                PagedCausalVectorVerify.applies(
                    enabled: true, width: l, queryHeads: queries.dim(1),
                    kvHeads: keys.dim(1), keysStart: row.baseOffset, keys: keysAfter,
                    columnLengths: (0 ..< l).map {
                        (start: row.baseOffset, length: keysAfter - (l - 1 - $0))
                    }, twoPass: true)
            else { return nil }
        }
        // `updateAndAttend`, in order.
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return faultOutput(queries) }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey, rank: 4, batch: 1,
                tokens: l, layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: pagedRows, writing: true, sinks: nil)
        else {
            return faultOutput(queries)
        }
        guard beginAttentionWork(queries: queries, rows: pagedRows) else {
            return faultOutput(queries)
        }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }
        retainedPrefillKV = []
        dropPrefillMirrorsForDecodeCall()
        let frontier = row.absoluteOffset
        row.write(keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        let output: MLXArray
        if pool.writeValidation.isFaulted || row.absoluteOffset != frontier + l {
            // A refused write recorded its fault; the engine rejects this
            // graph. Shape-only output, offsets advanced as `updateAndAttend`
            // advances them.
            output = faultOutput(queries)
        } else if l == 1,
            let mqa = qwen4AttendPagedMultiQueryRow(
                queries: queries, row: row, group: pool.group(groupKey), scale: scale)
        {
            output = mqa
        } else if l == 1 {
            // `decodeExactSDPA` (one owning row).
            let range = attendRange(row: row, qPosFromEnd: 0)
            guard let gathered = row.gatherRangeCovering(start: range.start, count: range.length)
            else { preconditionFailure("Qwen4 dense read: the prevalidated row refused its range") }
            output = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: cast(gathered.keys, to: queries.dtype),
                values: cast(gathered.values, to: queries.dtype),
                scale: scale, mask: .none,
                sinks: prefillSinks(nil, queryDType: queries.dtype))
        } else {
            // `decodeExactRectangularSDPA` (one owning row, causal vector).
            let finalRange = row.decodeAttendRange
            precondition(
                PagedCausalVectorVerify.applies(
                    enabled: kind.qwen4IndexerCompressRatio != nil, width: l,
                    queryHeads: queries.dim(1), kvHeads: keys.dim(1),
                    keysStart: finalRange.start, keys: finalRange.length,
                    columnLengths: (0 ..< l).map {
                        attendRange(row: row, qPosFromEnd: l - 1 - $0)
                    }, twoPass: true),
                "Qwen4 dense read: the prevalidated verify window left the causal vector call")
            guard
                let gathered = row.gatherRangeCovering(
                    start: finalRange.start, count: finalRange.length)
            else { preconditionFailure("Qwen4 dense read: the prevalidated row refused its range") }
            output = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: cast(gathered.keys, to: queries.dtype),
                values: cast(gathered.values, to: queries.dtype),
                scale: scale, mask: .causal,
                sinks: CBv2AttentionV1.sdpaSinks(nil, queryDType: queries.dtype))
            PagedCausalVectorVerify.record(width: l, keys: finalRange.length)
        }
        advancePositionOffsets(by: l)
        Qwen4DenseDecodeReadInvocation.record(width: l)
        return finishAttentionCall(output)
    }

    /// Zero-copy fused write + direct paged exact-vector SDPA + sigmoid output
    /// gate (`DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA`). Returns `(output, true)` with
    /// contiguous gated `[1, L, HQ * D]` output when the fused kernel ran,
    /// `(output, false)` with ungated `[1, HQ, L, D]` output if fallback was
    /// taken after slot reservation or on a validation fault, or `nil` before
    /// any state change when ineligible.
    public func qwen4AttendDenseGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        prework: Qwen4QKPrework? = nil
    ) -> (output: MLXArray, gated: Bool)? {
        guard let aheadWindow else {
            return qwen4AttendDenseGatedWindow(
                queries: queries, keys: keys, values: values, gate: gate, scale: scale,
                prework: prework)
        }
        // A window computed ahead: the same launch, ordered after this layer's
        // own write in the pass in flight instead of after that pass's last one.
        // The group's chain is restored here; `finishAheadWindows` joins the two.
        let group = pool.group(pool.groupKey(forLayer: layerIndex))
        let chain = group.writeFence
        group.writeFence = aheadWindow.fence
        defer { group.writeFence = chain }
        let result =
            aheadWindow.failed || aheadWindow.isComplete
            ? nil
            : qwen4AttendDenseGatedWindow(
                queries: queries, keys: keys, values: values, gate: gate, scale: scale,
                // This window's prepared q/k came from its own cache offsets.
                // The normal direct launch checks the layout and load verdict.
                prework: CBv2MTPCopyPrefixScope.adjacent?.started == true ? prework : nil)
        aheadWindow.fence = group.writeFence
        guard let result, result.gated, !pool.writeValidation.isFaulted else {
            // Never continue on a path that could write outside the view. The
            // shape-only result is dropped with the whole window.
            aheadWindow.failed = true
            return (queries, false)
        }
        aheadWindow.isComplete = true
        return result
    }

    public static func qwen4Pair8SDPAActive(_ dtype: DType) -> Bool {
        PagedDirectVectorSDPA.pair8Active(dtype)
    }

    /// Paired 8-row direct paged write + causal gated SDPA for two consecutive
    /// 4-row verify windows (`self` = Window A, returns new ahead `viewB` = Window B).
    /// Reads historical K/V ONCE across all 8 queries and writes both windows' KV
    /// slots in one Metal launch (`PagedDirectVectorSDPA.writeAndAttendGatedPair8`).
    /// Returns `nil` before any state mutation when ineligible.
    public func qwen4AttendDenseGatedPair8(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float
    ) -> (
        first: MLXArray, second: MLXArray, joined: MLXArray, sums: MLXArray, viewB: PagedLayerCache
    )? {
        guard PagedDirectVectorSDPA.pair8Active(queries.dtype) else { return nil }
        let groupKey = pool.groupKey(forLayer: layerIndex)
        guard pagedRows.count == 1, queries.shape == [1, 16, 8, PagedDirectVectorSDPA.headDim],
            keys.shape == [1, 2, 8, PagedDirectVectorSDPA.headDim],
            values.shape == keys.shape,
            gate.shape == [1, 8, 16, PagedDirectVectorSDPA.headDim],
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype,
            kind.qwen4IndexerCompressRatio != nil, attentionSoftcap == nil,
            !kind.isBidirectional, kind.attention == .full,
            kind.headDim == PagedDirectVectorSDPA.headDim,
            kind.headDim == kind.valueHeadDim,
            kind.sharesKVWithLayer == nil, boundSpanContext == nil,
            attentionMetadata == nil, attentionPacket == nil,
            !retainsChunkForBorrowers, hostPositionOffsets.count == 1,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            groupKey.quantization == nil, !groupKey.isAsymmetric,
            usesGatheredNativeDecode, mtpSerializesRectangularAttention
        else { return nil }
        if let awA = aheadWindow {
            guard !awA.failed, !awA.isComplete else { return nil }
        }
        let group = pool.group(groupKey)
        guard group.dtype == queries.dtype,
            group.pageSize == PagedDirectVectorSDPA.pageSize,
            group.segmentLayout != nil, group.segments.count == 1
        else { return nil }
        let rowA = pagedRows[0]
        let frontier = rowA.absoluteOffset
        let owner: PagedLayerCache
        let ownerSerial: UInt64
        if let awA = aheadWindow {
            owner = awA.owner
            ownerSerial = awA.ownerSerial
            guard owner.pagedRows.count == 1, owner.pagedRows[0].serial == ownerSerial,
                !owner.qwen4HasWriteFault, awA.frontier == frontier, awA.width == 4
            else { return nil }
        } else {
            owner = self
            ownerSerial = rowA.serial
        }
        let ownerRow = owner.pagedRows[0]
        guard !rowA.isReleased, rowA.supportsRangeCovering,
            rowA.groupKey == groupKey, rowA.pool === pool,
            rowA.windowSize == nil, rowA.ringPages == nil,
            rowA.baseOffset == 0, rowA.frozenHighWater == 0,
            frontier > 0, frontier >= rowA.frozenHighWater,
            frontier + 8 <= rowA.maxLength,
            frontier + 8 <= PagedDirectVectorSDPA.maximumKeys,
            hostPositionOffsets[0] == Int32(frontier),
            ownerRow.canReserveAhead(at: frontier + 4, count: 4),
            PagedCausalVectorVerify.applies(
                enabled: true, width: 8, queryHeads: 16, kvHeads: 2,
                keysStart: 0, keys: frontier + 8,
                columnLengths: (0 ..< 8).map { (start: 0, length: frontier + 1 + $0) })
        else { return nil }
        let probePlan = rowA.cachedSelectedGatherPlan()
        guard probePlan.segmentIDs.count == 1,
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return nil }

        let savedChain: MLXArray?
        if let awA = aheadWindow {
            savedChain = group.writeFence
            group.writeFence = awA.fence
        } else {
            savedChain = nil
        }
        defer {
            if let savedChain { group.writeFence = savedChain }
        }

        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey, rank: 4, batch: 1,
                tokens: 8, layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: pagedRows, writing: true, sinks: nil),
            beginAttentionWork(queries: queries, rows: pagedRows)
        else { return nil }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }

        retainedPrefillKV = []
        dropPrefillMirrorsForDecodeCall()
        guard let writeSlotsA = rowA.reserveNativeWriteSlots(count: 4),
            !pool.writeValidation.isFaulted, rowA.absoluteOffset == frontier + 4
        else { return nil }
        let aheadBOpt: PagedSequenceKV? =
            aheadWindow == nil
            ? rowA.reserveAhead(count: 4)
            : ownerRow.reserveAhead(at: frontier + 4, count: 4)
        guard let aheadB = aheadBOpt,
            let writeSlotsB = aheadB.reserveNativeWriteSlots(count: 4),
            !pool.writeValidation.isFaulted, aheadB.absoluteOffset == frontier + 8
        else {
            aheadWindow?.failed = true
            return nil
        }
        let plan = aheadB.cachedSelectedGatherPlan()
        guard plan.segmentIDs.count == 1,
            let segment = group.segments[plan.segmentIDs[0]],
            pool.authorizeAttentionRead(row: aheadB, start: 0, count: frontier + 8),
            let direct = PagedDirectVectorSDPA.writeAndAttendGatedPair8(
                queries: queries, keys: keys, values: values, gate: gate,
                group: group, segment: segment, plan: plan,
                pages: aheadB.table, offsets: cachedPositionOffsets,
                writeSlotsA: writeSlotsA, writeSlotsB: writeSlotsB,
                frontier: frontier, scale: scale)
        else {
            aheadWindow?.failed = true
            return nil
        }
        PagedCausalVectorVerify.record()
        PagedCausalVectorVerify.record()
        let fence = group.writeFence
        lastDirectWrite = (rowA.serial, frontier + 4, rowA.mutationGeneration, fence)
        if let awA = aheadWindow {
            awA.slots = writeSlotsA
            awA.fence = fence
            awA.isComplete = true
        }
        advancePositionOffsets(by: 4, fused: direct.nextOffsetsA)
        Qwen4DenseDecodeReadInvocation.record(width: 4)

        let viewB = PagedLayerCache(
            layerIndex: layerIndex, kind: kind, pool: pool, attentionSoftcap: attentionSoftcap)
        viewB.setRetainsChunkForBorrowers(false)
        viewB.mtpSerializesRectangularAttention = true
        viewB.pagedRows = [aheadB]
        viewB.cachedPositionOffsets = direct.nextOffsetsB
        viewB.hostPositionOffsets = [Int32(frontier + 8)]
        viewB.lastDirectWrite = (aheadB.serial, frontier + 8, aheadB.mutationGeneration, fence)
        let awB = AheadWindow(
            owner: owner, serial: ownerSerial, frontier: frontier + 4, width: 4, fence: fence)
        awB.slots = writeSlotsB
        awB.isComplete = true
        viewB.aheadWindow = awB
        Qwen4DenseDecodeReadInvocation.record(width: 4)

        let out = finishAttentionCall(direct.output)
        return (out[0..., 0 ..< 4, 0...], out[0..., 4 ..< 8, 0...], out, direct.sums, viewB)
    }

    private func qwen4AttendDenseGatedWindow(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        prework: Qwen4QKPrework? = nil
    ) -> (output: MLXArray, gated: Bool)? {
        guard PagedDirectVectorSDPA.isEnabled else { return nil }
        let groupKey = pool.groupKey(forLayer: layerIndex)
        guard pagedRows.count == 1, queries.ndim == 4, queries.dim(0) == 1, keys.ndim == 4,
            values.shape == keys.shape, keys.dim(0) == 1, keys.dim(2) == queries.dim(2),
            gate.ndim == 4, gate.dim(0) == 1, gate.dim(1) == queries.dim(2),
            gate.dim(2) == queries.dim(1), gate.dim(3) == queries.dim(3),
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype,
            kind.qwen4IndexerCompressRatio != nil, attentionSoftcap == nil,
            !kind.isBidirectional, kind.headDim == PagedDirectVectorSDPA.headDim,
            kind.headDim == kind.valueHeadDim,
            kind.sharesKVWithLayer == nil, boundSpanContext == nil,
            attentionMetadata == nil, attentionPacket == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            groupKey.quantization == nil, !groupKey.isAsymmetric,
            usesGatheredNativeDecode
        else { return nil }
        let group = pool.group(groupKey)
        guard group.dtype == queries.dtype,
            group.pageSize == PagedDirectVectorSDPA.pageSize,
            group.segmentLayout != nil
        else { return nil }
        let row = pagedRows[0]
        let l = queries.dim(2)
        guard (1 ... 8).contains(l), !row.isReleased,
            row.supportsRangeCovering, row.groupKey == groupKey, row.pool === pool,
            row.windowSize == nil, row.ringPages == nil,
            row.baseOffset == 0, row.frozenHighWater == 0,
            row.absoluteOffset >= row.frozenHighWater,
            row.absoluteOffset + l <= row.maxLength,
            row.absoluteOffset + l <= PagedDirectVectorSDPA.maximumKeys
        else { return nil }
        if l > 1 {
            let keysAfter = row.absoluteOffset + l
            guard mtpSerializesRectangularAttention,
                PagedCausalVectorVerify.applies(
                    enabled: true, width: l, queryHeads: queries.dim(1),
                    kvHeads: keys.dim(1), keysStart: 0, keys: keysAfter,
                    columnLengths: (0 ..< l).map {
                        (start: 0, length: keysAfter - (l - 1 - $0))
                    })
            else { return nil }
        }
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return (faultOutput(queries), false) }
        // With `prework` the window's own launch can norm and rope q/k; the
        // submission then holds their projections, not the separate launch.
        CBv2LayerSubmission.layerBoundary(
            layer: layerIndex,
            prework.flatMap {
                PagedDirectVectorSDPA.preworkActive(queries.dtype)
                    ? [$0.rawQueries, $0.rawKeys, values] : nil
            } ?? [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey, rank: 4, batch: 1,
                tokens: l, layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: pagedRows, writing: true, sinks: nil)
        else {
            return (faultOutput(queries), false)
        }
        guard beginAttentionWork(queries: queries, rows: pagedRows) else {
            return (faultOutput(queries), false)
        }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }
        retainedPrefillKV = []
        dropPrefillMirrorsForDecodeCall()
        let frontier = row.absoluteOffset
        guard let writeSlots = row.reserveNativeWriteSlots(count: l),
            !pool.writeValidation.isFaulted, row.absoluteOffset == frontier + l
        else {
            advancePositionOffsets(by: l)
            return (finishAttentionCall(faultOutput(queries)), false)
        }
        let plan = row.cachedSelectedGatherPlan()
        if plan.segmentIDs.count == 1,
            let segment = group.segments[plan.segmentIDs[0]],
            pool.authorizeAttentionRead(row: row, start: 0, count: frontier + l),
            let direct = PagedDirectVectorSDPA.writeAndAttendGated(
                queries: queries, keys: keys, values: values, gate: gate,
                group: group, segment: segment, plan: plan,
                pages: row.table, offsets: cachedPositionOffsets,
                writeSlots: writeSlots, frontier: frontier, scale: scale, prework: prework)
        {
            if l > 1 { PagedCausalVectorVerify.record() }
            lastDirectWrite = (
                row.serial, frontier + l, row.mutationGeneration, group.writeFence
            )
            aheadWindow?.slots = writeSlots
            advancePositionOffsets(by: l, fused: direct.nextOffsets)
            Qwen4DenseDecodeReadInvocation.record(width: l)
            return (finishAttentionCall(direct.output), true)
        }
        // Multi-segment fallback: commit reserved slots and finish via covering gather.
        pool.writeTokens(
            group: group.key, slots: writeSlots,
            keys: keys.squeezed(axis: 0), values: values.squeezed(axis: 0))
        let output: MLXArray
        if pool.writeValidation.isFaulted {
            output = faultOutput(queries)
        } else if l == 1 {
            let range = attendRange(row: row, qPosFromEnd: 0)
            guard let gathered = row.gatherRangeCovering(start: range.start, count: range.length)
            else { preconditionFailure("Qwen4 dense read: the prevalidated row refused its range") }
            output = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: cast(gathered.keys, to: queries.dtype),
                values: cast(gathered.values, to: queries.dtype),
                scale: scale, mask: .none,
                sinks: prefillSinks(nil, queryDType: queries.dtype))
        } else {
            let finalRange = row.decodeAttendRange
            guard
                let gathered = row.gatherRangeCovering(
                    start: finalRange.start, count: finalRange.length)
            else { preconditionFailure("Qwen4 dense read: the prevalidated row refused its range") }
            output = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: cast(gathered.keys, to: queries.dtype),
                values: cast(gathered.values, to: queries.dtype),
                scale: scale, mask: .causal,
                sinks: CBv2AttentionV1.sdpaSinks(nil, queryDType: queries.dtype))
            PagedCausalVectorVerify.record()
        }
        advancePositionOffsets(by: l)
        Qwen4DenseDecodeReadInvocation.record(width: l)
        return (finishAttentionCall(output), false)
    }
}

/// `PagedLayerCache.qwen4AttendDense` calls that took the covering read (tests).
public enum Qwen4DenseDecodeReadInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (decode: 0, verify: 0)
    static func record(width: Int) {
        lock.withLock { if width == 1 { counts.decode += 1 } else { counts.verify += 1 } }
    }
    public static func snapshot() -> (decode: Int, verify: Int) { lock.withLock { counts } }
}

/// A weak reference to a layer cache (`PagedKVPool.qwen4ChargedMirrorCaches`).
package struct PagedLayerCacheWeakBox {
    weak var cache: PagedLayerCache?
}

extension PagedLayerCache {
    /// Qwen4 A3B dense multirow decode (`DARKBLOOM_QWEN4_DENSE_ROWS_READ`; the
    /// Qwen4 attention calls this with its flag on, in place of the bank's
    /// `updateAndAttend`). For two or more owning rows of a segmented native
    /// pool on a Qwen4 QSA layer kind, each with one decode token, it runs
    /// exactly `updateAndAttend`'s sequence for that case (`decodeExactSDPA` →
    /// `decodeExactSharedTransfers` → `sharedRowWriteAndGather`): the same
    /// validations, layer boundary, mirror drop, per-row slot reservations,
    /// read ranges, gather capacity, rows SDPA (or the per-row fallback),
    /// offset advance and retained roots. The single difference is the
    /// transfers: `PagedBoundRowsTransfer` writes every row's column and reads
    /// every row's range in one launch per segment binding batch, where
    /// `PagedSegmentTransfers` launches once per segment (and copies the
    /// transposed K/V for each write launch). Same slots, bytes, zero tail,
    /// completion witness and fence publication. Nil, before ANY state change,
    /// outside that case (the caller then calls `updateAndAttend`).
    public func qwen4AttendRowsDense(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float
    ) -> MLXArray? {
        let groupKey = pool.groupKey(forLayer: layerIndex)
        let rows = pagedRows
        let b = rows.count
        guard b >= 2, Self.sharedRowTransfers, queries.ndim == 4, queries.dim(0) == b,
            queries.dim(2) == 1, keys.ndim == 4, values.shape == keys.shape, keys.dim(0) == b,
            keys.dim(2) == 1, kind.qwen4IndexerCompressRatio != nil, attentionSoftcap == nil,
            !kind.isBidirectional, kind.headDim == kind.valueHeadDim,
            kind.sharesKVWithLayer == nil, boundSpanContext == nil,
            attentionMetadata == nil, attentionPacket == nil,
            !pool.usesStepOwnedAttention, !pool.writeValidation.isFaulted,
            groupKey.quantization == nil, !groupKey.isAsymmetric, usesGatheredNativeDecode
        else { return nil }
        let group = pool.group(groupKey)
        // `sharedRowWriteAndGather`'s eligibility (its dtype check passes once
        // `updateAndAttend`'s has: the two expected dtypes are equal).
        guard PagedBoundRowsTransfer.accepts(group: group),
            group.dtype == pool.layerDTypes[layerIndex],
            rows.allSatisfy({
                $0.pool === pool && !$0.isReleased && $0.windowSize == nil
                    && $0.ringPages == nil && $0.groupKey == group.key
                    && $0.absoluteOffset >= $0.frozenHighWater
                    && $0.absoluteOffset + 1 <= $0.maxLength
            })
        else { return nil }
        // `updateAndAttend`, in order.
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex)
        else { return faultOutput(queries) }
        CBv2LayerSubmission.layerBoundary(layer: layerIndex, [queries, keys, values])
        guard
            pool.writeValidation.validateShape(
                keys: keys, values: values, group: groupKey, rank: 4, batch: b, tokens: 1,
                layerIndex: layerIndex),
            validateGatheredCall(queries: queries, rows: rows, writing: true, sinks: nil)
        else {
            return faultOutput(queries)
        }
        guard beginAttentionWork(queries: queries, rows: rows) else {
            return faultOutput(queries)
        }
        defer { if pool.usesStepOwnedAttention { pool.activeAttentionLayer = nil } }
        retainedPrefillKV = []
        dropPrefillMirrorsForDecodeCall()
        if Self.multiRowPagedVerifyAttention, PagedMTPBatchedColumns.enabled,
            PagedMultiQueryAttention.enabled,
            PagedMultiQueryAttention.eligible(
                columns: 1, queryHeads: queries.dim(1), headDim: queries.dim(3), group: group,
                allowSingleColumn: true)
        {
            var eligible = true
            for index in rows.indices {
                if !PagedMTPBatchedColumns.eligible(
                    queries: queries[index ..< index + 1], row: rows[index], group: group,
                    allowSingleColumn: true)
                {
                    eligible = false
                    break
                }
            }
            if eligible {
                var outputs: [MLXArray] = []
                outputs.reserveCapacity(b)
                for index in rows.indices {
                    mtpBatchedAttentionCalls += 1
                    let result = PagedMTPBatchedColumns.attend(
                        queries: queries[index ..< index + 1],
                        keys: keys[index ..< index + 1],
                        values: values[index ..< index + 1],
                        row: rows[index], group: group, sinks: nil,
                        params: params(scale: scale), softcap: false,
                        source: pool.kernelSource, dispatchCache: segmentDispatchCache,
                        allowSingleColumn: true)
                    outputs.append(result.output)
                    if result.multiQuery { mtpMultiQueryCalls += 1 }
                }
                let out =
                    pool.writeValidation.isFaulted
                    ? faultOutput(queries) : concatenated(outputs, axis: 0)
                Qwen4DenseRowsReadInvocation.record(rows: b)
                advancePositionOffsets(by: 1)
                return finishAttentionCall(out)
            }
        }
        // `decodeExactSDPA` → `decodeExactSharedTransfers`.
        let querySinks = prefillSinks(nil, queryDType: queries.dtype)
        let output: MLXArray
        switch qwen4BoundRowsWriteAndGather(keys: keys, values: values, rows: rows, group: group) {
        case .fault:
            output = faultOutput(queries)
        case .rows(let allKeys, let allValues, let ranges):
            if querySinks == nil,
                let attended = PagedRowsVectorSDPA.attend(
                    queries: queries, keys: allKeys, values: allValues, rows: ranges, scale: scale)
            {
                output = attended
            } else {
                var outputs: [MLXArray] = []
                outputs.reserveCapacity(b)
                for (index, range) in ranges.enumerated() {
                    let columns = range.start ..< range.start + range.count
                    outputs.append(
                        MLXFast.scaledDotProductAttention(
                            queries: queries[index ..< index + 1],
                            keys: cast(allKeys[0..., 0..., columns, 0...], to: queries.dtype),
                            values: cast(allValues[0..., 0..., columns, 0...], to: queries.dtype),
                            scale: scale, mask: .none, sinks: querySinks))
                }
                output = concatenated(outputs, axis: 0)
            }
            PagedSharedRowTransfersInvocation.record(rows: b)
            Qwen4DenseRowsReadInvocation.record(rows: b)
        }
        advancePositionOffsets(by: 1)
        return finishAttentionCall(output)
    }

    private func qwen4AttendPagedMultiQueryRow(
        queries: MLXArray, row: PagedSequenceKV, group: PagedKVGroup, scale: Float
    ) -> MLXArray? {
        guard Self.multiRowPagedVerifyAttention, PagedMTPBatchedColumns.enabled,
            PagedMultiQueryAttention.enabled,
            queries.ndim == 4, queries.dim(0) == 1, queries.dim(2) == 1,
            row.pool === pool, !row.isReleased, row.windowSize == nil, row.baseOffset == 0,
            row.absoluteOffset >= row.frozenHighWater, row.absoluteOffset + 1 <= row.maxLength,
            row.groupKey == group.key, group.segmentLayout != nil,
            !group.key.isAsymmetric, !pool.writeValidation.isFaulted,
            PagedAttentionKernel.partitionTargetThreadgroups == 0,
            PagedMultiQueryAttention.eligible(
                columns: 1, queryHeads: queries.dim(1), headDim: queries.dim(3), group: group,
                allowSingleColumn: true)
        else { return nil }
        let heads = queries.dim(1)
        let width = queries.dim(3)
        let batch = queries.transposed(0, 2, 1, 3).reshaped(1, heads, width)
        let result = PagedMultiQueryAttention.attend(
            queries: batch, row: row, group: group, sinks: nil,
            params: params(scale: scale), softcap: false, source: pool.kernelSource,
            dispatchCache: segmentDispatchCache)
        let output = result.reshaped(1, 1, heads, width).transposed(0, 2, 1, 3)
        return output.dtype == queries.dtype ? output : output.asType(queries.dtype)
    }

    enum Qwen4BoundRowsTransfer {
        case fault
        /// The one gather's K and V views `[1, kvHeads, columns, D]` and each
        /// row's range in them.
        case rows(MLXArray, MLXArray, [(start: Int, count: Int)])
    }

    /// `sharedRowWriteAndGather` after its eligibility checks, with the bound
    /// transfers: every row's slot reserved exactly as there (row by row; a
    /// refusal leaves the earlier rows advanced, as there), one write of every
    /// row's column, then every row's visible range read in the same order at
    /// the same capacity.
    private func qwen4BoundRowsWriteAndGather(
        keys: MLXArray, values: MLXArray, rows: [PagedSequenceKV], group: PagedKVGroup
    ) -> Qwen4BoundRowsTransfer {
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: group.dtype, layerIndex: layerIndex)
        else { return .fault }
        var writeSlots: [Int32] = []
        writeSlots.reserveCapacity(rows.count)
        for row in rows {
            // A refused reservation records its own fault; the engine
            // rejects this graph and retires the cohort.
            guard let slots = row.reserveNativeWriteSlots(count: 1) else { return .fault }
            writeSlots.append(contentsOf: slots)
        }
        PagedBoundRowsTransfer.write(group: group, slots: writeSlots, keys: keys, values: values)
        guard !pool.writeValidation.isFaulted else { return .fault }
        var readSlots: [Int32] = []
        var ranges: [(start: Int, count: Int)] = []
        ranges.reserveCapacity(rows.count)
        for row in rows {
            let range = row.decodeAttendRange
            guard let slots = row.nativeGatherSlots(start: range.start, count: range.length)
            else { return .fault }
            ranges.append((readSlots.count, range.length))
            readSlots.append(contentsOf: slots)
        }
        let capacity = PagedGatherCapacity.capacity(forTotal: readSlots.count)
        if capacity != nil { sharedGatherCapacityForTesting += 1 }
        let combined = PagedBoundRowsTransfer.gather(
            group: group, slots: readSlots, capacity: capacity)
        // Views of the one gather (an integer subscript would copy it).
        return .rows(
            combined[0 ..< 1].squeezed(axis: 0), combined[1 ..< 2].squeezed(axis: 0), ranges)
    }
}

/// `PagedLayerCache.qwen4AttendRowsDense` calls that took the bound transfers
/// (tests).
public enum Qwen4DenseRowsReadInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (calls: 0, rows: 0)
    static func record(rows: Int) {
        lock.withLock {
            counts.calls += 1
            counts.rows += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) { lock.withLock { counts } }
}

/// Where `PagedLayerCache.clearQwen4IndexerState` drops a released Qwen4
/// indexer side-state when its cache's `qwen4AsyncIndexerRelease` is set
/// (`DARKBLOOM_QWEN4_ASYNC_INDEXER_RELEASE`): a serial utility queue. A long
/// row's side-state can hold a long chain of graph nodes and completion events;
/// freeing it on the engine queue held the next request's enqueue for ~13 ms.
/// Only where the frees run changes: the arrays are already unreachable from the
/// cache, and MLX arrays, buffers and Metal events are released thread-safely.
public enum CBv2Qwen4IndexerRelease {
    static let queue = DispatchQueue(label: "com.eigen.cbv2.qwen4-indexer-release", qos: .utility)
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (handed: 0, released: 0)

    private final class Held: @unchecked Sendable {
        var arrays: [MLXArray]
        init(_ arrays: [MLXArray]) { self.arrays = arrays }
    }

    static func hand(_ arrays: [MLXArray]) {
        let held = Held(arrays)
        lock.withLock { counts.handed += 1 }
        queue.async {
            held.arrays.removeAll()
            lock.withLock { counts.released += 1 }
        }
    }

    /// Side-states handed to the queue and not yet released.
    public static var hasPending: Bool { lock.withLock { counts.handed != counts.released } }
    /// Returns once every side-state handed so far is released (engine shutdown
    /// awaits it before the process memory owner closes, so freed-later arrays
    /// are gone before the model's memory counts as released).
    public static func drained() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            queue.async { continuation.resume() }
        }
    }
    /// Tests: side-states handed to the queue, and those already released.
    public static func snapshot() -> (handed: Int, released: Int) { lock.withLock { counts } }
}

extension PagedLayerCache {
    /// `CBv2Qwen4GatheredCache.clearQwen4IndexerState`, the same final state.
    /// With `qwen4AsyncIndexerRelease` (set only by Qwen4 call sites) the
    /// released arrays' last references drop on `CBv2Qwen4IndexerRelease`'s
    /// queue instead of the caller's (the engine queue at idle). Unset: exactly
    /// the protocol default's assignments.
    public func clearQwen4IndexerState() {
        guard qwen4AsyncIndexerRelease else {
            qwen4IndexKeys = nil
            qwen4IndexTokenCount = nil
            qwen4IndexPositionIds = nil
            qwen4PooledIndexKeys = nil
            qwen4PooledIndexBlocks = 0
            return
        }
        let held = [qwen4IndexKeys, qwen4IndexPositionIds, qwen4PooledIndexKeys].compactMap { $0 }
        qwen4IndexKeys = nil
        qwen4IndexTokenCount = nil
        qwen4IndexPositionIds = nil
        qwen4PooledIndexKeys = nil
        qwen4PooledIndexBlocks = 0
        if !held.isEmpty { CBv2Qwen4IndexerRelease.hand(held) }
    }
}

extension PagedLayerCache: CBv2LastQueryPrefillLayerCache {
    private static let lastQueryEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PAGED_LAST_QUERY"] != "0"

    public var supportsLastQueryPrefill: Bool {
        Self.lastQueryEnabled && !pagedRows.isEmpty && !pool.writeValidation.isFaulted
            && kind.attention == .full && kind.headDim == kind.valueHeadDim
            && kind.sharesKVWithLayer == nil && attentionSoftcap == nil
            && pool.groupKey(forLayer: layerIndex).quantization == nil
            && !pool.usesStepOwnedAttention && attentionMetadata == nil
            && attentionPacket == nil && boundSpanContext == nil
            && !mtpSerializesRectangularAttention && !mtpBatchesRectangularAttention
    }

    public func updateAndAttendLastQuery(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        precondition(
            supportsLastQueryPrefill,
            "[PagedLayerCache] last-query prefill requires a native full-attention layer")
        precondition(
            queries.ndim == 4 && keys.ndim == 4 && values.ndim == 4,
            "[PagedLayerCache] last-query prefill tensors must be rank 4")
        let b = queries.dim(0)
        let kvL = keys.dim(2)
        precondition(
            b > 0 && b == pagedRows.count && keys.dim(0) == b && values.dim(0) == b,
            "[PagedLayerCache] last-query prefill batch mismatch")
        precondition(
            queries.dim(2) == 1 && kvL > 1 && values.dim(2) == kvL,
            "[PagedLayerCache] last-query prefill requires qL=1 and kvL>1")
        precondition(
            queries.dim(1) == kind.queryHeads && queries.dim(3) == kind.headDim,
            "[PagedLayerCache] last-query prefill Q shape does not match layer kind")
        guard
            pool.writeValidation.validate(
                keys: keys, values: values, expected: pool.layerDTypes[layerIndex],
                layerIndex: layerIndex),
            pool.writeValidation.validateShape(
                keys: keys, values: values,
                group: pool.groupKey(forLayer: layerIndex), rank: 4, batch: pagedRows.count,
                tokens: kvL, layerIndex: layerIndex)
        else { return faultOutput(queries) }
        let effectiveSinks = kind.hasSinks ? sinks : nil
        let chunkSinks = prefillSinks(effectiveSinks, queryDType: queries.dtype)
        var views: [PrefillKV] = []
        views.reserveCapacity(b)
        let output = CBv2AttentionV1.packedPerRow(batch: b) { index, slice in
            let row = pagedRows[index]
            let kv = prefillKVWritingChunk(
                row: row, chunkKeys: slice(keys), chunkValues: slice(values),
                dtype: queries.dtype)
            views.append(kv)
            return MLXFast.scaledDotProductAttention(
                queries: slice(queries),
                keys: cast(kv.keys, to: queries.dtype),
                values: cast(kv.values, to: queries.dtype),
                scale: scale, mask: .none, sinks: chunkSinks)
        }
        retainedPrefillKV = retainsChunkForBorrowers ? views : []
        advancePositionOffsets(by: kvL)
        return finishAttentionCall(output)
    }
}
