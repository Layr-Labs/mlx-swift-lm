// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXFast
import MLXLMCommon
#if canImport(os)
import os
#else
private typealias OSAllocatedUnfairLock = LinuxMutex
#endif

/// Paged attention for Inkling 2 layers: `eager_attention_forward` of the
/// sliding and full attention layers, read straight from the engine's pages.
///
/// For query `i` of row `b` at absolute position `qpos = queryStart + i` and
/// query head `h` (kv head `h / gqa`):
///
///     logit[k] = scale * q.k + bias[h, i, qpos - k]   (bias only for distance < 1024)
///     out      = softmax([logits over k in [lo, qpos]] ++ [sink[h, i]])[:-1] @ V
///
/// with `lo = max(base, qpos - window + 1)` for sliding layers and `base` for
/// full ones. The sink is an extra logit with a zero value.
///
/// Keys before `queryStart` come from the pages; the call's own `L` tokens come
/// from `newKeys`/`newValues`, so a prefill chunk never reads a ring slot its own
/// write would overwrite. Each query's arithmetic is fixed by its own inputs:
/// the output bits do not depend on the batch, on `L`, on the chunking, or on
/// which kernel ran (split or sequential).
public enum Inkling2PagedAttention {

    public static let pageSize = 16
    /// Tokens per partition. Part of the arithmetic: changing it changes bits.
    public static let partitionTokens = 128
    /// Keys per online-softmax tile (one page). Part of the arithmetic.
    public static let tileKeys = 16
    /// Inkling 2's relative-bias extent (distances `0 ..< 1024` carry a bias)
    /// and relative-state width. Calls may use any extent and widths up to
    /// `maximumRelativeDim`; both come from `proj`'s shape.
    public static let relativeExtent = 1024
    public static let relativeDim = 16
    public static let maximumRelativeDim = 16
    /// Queries per row up to which `.automatic` picks the split kernel.
    public static let splitMaximumQueries = 16
    /// Largest float32 partial buffer `.automatic` lets the split kernel
    /// allocate; above it the sequential kernel (no partials, same bits) runs.
    public static let splitPartialsLimit = 1 << 30
    public static let supportedHeadDims: Set<Int> = [64, 128]

    /// Most segment buffers one call may bind. Calls bind one of two counts
    /// per pass whatever the pool holds: `fewSegmentBindings` when the call
    /// touches that few, else the pass's maximum (fused
    /// `fusedMaximumSegmentBindings`, every other pass `maximumSegments`);
    /// unused bindings repeat segment 0 and are never selected. So the kernels
    /// compiled do not depend on the pool's segment count, and a warm-up with
    /// one small and one large call covers them.
    public static let maximumSegments = 16
    /// Bindings of a call over at most this many segments (one-row calls:
    /// binding 8 or 16 there cost the M5 Max 10 % of a one-row step).
    public static let fewSegmentBindings = 2

    /// Fused `attentionPrep` + `fused8Body` toggle (`DARKBLOOM_INKLING2_FUSED_ATTN_PREP=0` disables).
    public static let fusedAttnPrepEnabled = Inkling2DecodeSwitches.envFlag(
        "DARKBLOOM_INKLING2_FUSED_ATTN_PREP")
    @TaskLocal public static var fusedAttnPrepOverride: Bool? = nil
    public static var fusedAttnPrepActive: Bool {
        Inkling2DecodeSwitches.paged8Active && (fusedAttnPrepOverride ?? fusedAttnPrepEnabled)
    }

    private static let directPrefixEnabled = Inkling2DecodeSwitches.envFlag(
        "DARKBLOOM_INKLING2_ATTN_DIRECT_PREFIX")

    private static let shortPrefixEnabled = Inkling2DecodeSwitches.envFlag(
        "DARKBLOOM_INKLING2_ATTN_PAGE_MASK")

    /// Coalesced `uint4` K/Q in-warp transpose for `fused8Body`/`fused8PrepBody`/`split8Core`
    /// (`DARKBLOOM_INKLING2_FUSED8_U4_OPT`, default `3`: bit 0 = K/Q `uint4` ON for the full key pages;
    /// bit 1 = the page holding `qstart` in the same `uint4` form in the fused-prep attention; `1` = the
    /// record's behaviour, `0` for A/B).
    nonisolated(unsafe) public static var fused8U4Opt: Int = Inkling2Env.int(
        "DARKBLOOM_INKLING2_FUSED8_U4_OPT", default: 3)

    /// `DARKBLOOM_INKLING2_CS_ROLL` (default 64; 0 = the record's kernel): the fused-prep attention's
    /// final partition merge one partition per step, same arithmetic in the same order (`fusedPrepBodyCS`).
    public static let csRoll: Int =
        Inkling2Env.int("DARKBLOOM_INKLING2_CS_ROLL", default: 64) & 64

    /// `DARKBLOOM_INKLING2_PREFILL_ATTN_GRID` (default 3; 0 = the record's kernel): dense r8 prefill bits
    /// 1 = threadgroups ordered (query tile, block, kv head), 2 = early first value load. Same bits.
    public static let prefillAttnGrid: Int = {
        let bits = Inkling2Env.int("DARKBLOOM_INKLING2_PREFILL_ATTN_GRID", default: 3) & 3
        // A missing anchor keeps the record kernel, name included.
        let found = [false, true].allSatisfy {
            Inkling2PagedAttentionMetal.prefillGridSource(
                Inkling2PagedAttentionMetal.prefillSource(combineValueStages: $0), bits: bits)
                != nil
        }
        return found ? bits : 0
    }()

    /// Exact threadgroup memory footprint (bytes) of `split8Body` / `fused8Body`.
    static func split8ThreadgroupBytes(headDim: Int) -> Int {
        let pairsCap = 8
        let pfBytes = 8 * 128 * 4
        let oBytes = 2 * pairsCap * headDim * 4
        let scratchBytes = (3 * 8 * 8 + 2 * 16 + 8) * 4 + 8
        return pfBytes + oBytes + scratchBytes
    }

    /// Exact threadgroup memory footprint (bytes) of `sequential8Body`.
    static func sequential8ThreadgroupBytes(headDim: Int) -> Int {
        let pairsCap = 8
        let pfFloats = max(8 * 128, pairsCap * (headDim + 2))
        let pfBytes = pfFloats * 4
        let roBytes = pairsCap * headDim * 4
        let scratchBytes = (3 * 8 * 8 + 8) * 4 + 8
        return pfBytes + roBytes + scratchBytes
    }

    /// Exact threadgroup memory footprint (bytes) of `fused8PrepBody`.
    static func fused8PrepThreadgroupBytes(
        headDim: Int, relativeWidth: Int, elementSize: Int
    ) -> Int {
        let pairsCap = 8
        let prepBytes =
            (pairsCap * headDim + pairsCap * relativeWidth + pairsCap + 4 * headDim + 4 * headDim)
            * elementSize
        return prepBytes + split8ThreadgroupBytes(headDim: headDim)
    }

    /// `DARKBLOOM_INKLING2_W21_RING_BIAS=0` keeps the carried-bias dense r8 prefill: otherwise one
    /// sequence of 64...1024 tokens (`QPT == 16`, `GQA == 3`, `REL == 1024`) reuses the eight
    /// overlapping relative distances from a threadgroup ring (same products, bit-identical).
    static let w21RingBias = Inkling2DecodeSwitches.envFlag("DARKBLOOM_INKLING2_W21_RING_BIAS")
    @TaskLocal static var w21RingBiasOverride: Bool? = nil
    static var w21RingBiasActive: Bool { w21RingBiasOverride ?? w21RingBias }

    /// Predicate gating the `w21RingBias` threadgroup ring optimization (`extent == 1024`,
    /// `64 <= l <= 1024`); sequences above `extent` (such as `l = 2048` or `l = 4096`) fall back
    /// cleanly to the carried-bias dense r8 prefill path.
    static func usesW21RingBias(
        prefillReg8: Bool, b: Int, tokenMajor: Bool, dtype: DType, qpt: Int, gqa: Int,
        relativeWidth: Int, extent: Int, l: Int
    ) -> Bool {
        prefillReg8 && w21RingBiasActive && b == 1 && tokenMajor
            && dtype == .bfloat16 && qpt == 16 && gqa == 3 && relativeWidth == 16
            && extent == 1024 && l >= 64 && l <= extent
    }

    /// Inputs for fused `attentionPrep` + `fused8Body` decode/verify attention (`KS == 4`, `L <= 4`).
    public struct FusedPrepInputs {
        public let products: MLXArray
        public let queryScale: MLXArray
        public let relativeScale: MLXArray
        public let keyStatic: MLXArray
        public let valueStatic: MLXArray
        public let convPrev: MLXArray
        public let params: MLXArray
        public let ntot: Int
        public let ro: Int
        public let so: Int
        public let ko: Int
        public let vo: Int
        public let kdo: Int
        public let vdo: Int
        /// Full-attention layer flag. Inside `fused8PrepBody`, full-attention log scaling derives
        /// positions from `plan.rows[b].queryStart + t`; callers with explicit `positionIds` that
        /// may diverge from cache offsets must fall back to unfused `attentionPrepKernel` + `attend`.
        public let isFull: Bool
        public let referenceRounding: Bool
        public let capture: Bool
        /// Column offset of the output-gate logits in `products`: when set, the epilogue stores
        /// `bf16(bf16(attn) * sigmoid(gate))` (exactly the oProj kernels' gate) instead of `attn`.
        public var gateOffset: Int? = nil
        /// When true (with `gateOffset != nil`, BF16, `b * l <= 4`), stores the pregated output directly
        /// in W3 pair layout `[4, queryHeads * headDim]` for single-`uint4` zero-shuffle `oProj` loads.
        public var prepackOProj: Bool = false

        public init(
            products: MLXArray, queryScale: MLXArray, relativeScale: MLXArray,
            keyStatic: MLXArray, valueStatic: MLXArray, convPrev: MLXArray, params: MLXArray,
            ntot: Int, ro: Int, so: Int, ko: Int, vo: Int, kdo: Int, vdo: Int,
            isFull: Bool, referenceRounding: Bool, capture: Bool
        ) {
            self.products = products
            self.queryScale = queryScale
            self.relativeScale = relativeScale
            self.keyStatic = keyStatic
            self.valueStatic = valueStatic
            self.convPrev = convPrev
            self.params = params
            self.ntot = ntot
            self.ro = ro
            self.so = so
            self.ko = ko
            self.vo = vo
            self.kdo = kdo
            self.vdo = vdo
            self.isFull = isFull
            self.referenceRounding = referenceRounding
            self.capture = capture
        }
    }

    public struct FusedPrepOutput {
        public let output: MLXArray
        public let convState: MLXArray
        public let writeFence: MLXArray
        /// True when `output` already holds the output-gated values (`prep.gateOffset`).
        public var outputGateApplied: Bool = false
        /// True when `output` is prepacked in W3 pair layout `[4, queryHeads * headDim]` for `oProj`.
        public var oProjPrepacked: Bool = false
    }

    /// One layer group's paged K/V in either engine layout. Pages are written
    /// in place; reads and writes order through the group's write fence.
    public struct PagedKV {
        public enum Storage {
            /// Fixed slabs: keys and values `[pages, kvHeads, 16, headDim]`.
            /// Table entries are page ids.
            case slab(keys: MLXArray, values: MLXArray)
            /// Segments `[2, pages, kvHeads, 16, headDim]` (keys, then values),
            /// as `PagedKVBackend.segmented` stores them. Table entries are
            /// `binding << 24 | local page`, `binding` indexing `segments`.
            case segments([MLXArray])
            /// More segments than one dispatch binds, split into buckets of at
            /// most `maximumBucketSegments` (one split dispatch each, then one
            /// merge). Table entries are page ids. Decode and verification calls
            /// (`L <= splitMaximumQueries`) only.
            case segmentBuckets([SegmentBucket])
        }

        /// One dispatch's share of a bucketed call.
        public struct SegmentBucket {
            /// The bucket's segments `[2, pages, kvHeads, 16, headDim]`, at most
            /// `maximumBucketSegments`.
            public var segments: [MLXArray]
            /// int32, at least `2 * maximumBucketSegments`: each segment's first
            /// page id and page count, zero past `segments`.
            public var ranges: MLXArray
            /// int32 `[2 * itemCount]`: (row, partition) work items, the
            /// partition counted from the one holding the row's lowest key.
            /// Every page an item reads, and for partition 0 every page the
            /// row's tokens are written to, lies in `segments`.
            public var items: MLXArray
            public var itemCount: Int

            public init(segments: [MLXArray], ranges: MLXArray, items: MLXArray, itemCount: Int) {
                self.segments = segments
                self.ranges = ranges
                self.items = items
                self.itemCount = itemCount
            }
        }

        public var storage: Storage
        /// `[B, maxPages]` int32 table entries, at least 8 columns.
        public var tables: MLXArray
        /// `[1]` int32 latest fence of the group's write chain.
        public var writeFence: MLXArray

        public init(keys: MLXArray, values: MLXArray, tables: MLXArray, writeFence: MLXArray) {
            storage = .slab(keys: keys, values: values)
            self.tables = tables
            self.writeFence = writeFence
        }

        public init(segments: [MLXArray], tables: MLXArray, writeFence: MLXArray) {
            precondition(
                (1 ... Inkling2PagedAttention.maximumSegments).contains(segments.count),
                "bind 1 ... \(Inkling2PagedAttention.maximumSegments) segments per call")
            storage = .segments(segments)
            self.tables = tables
            self.writeFence = writeFence
        }

        /// Page-id tables over more segments than one dispatch binds, split
        /// into buckets (decode and verification calls).
        public init(buckets: [SegmentBucket], tables: MLXArray, writeFence: MLXArray) {
            precondition(
                !buckets.isEmpty
                    && buckets.allSatisfy {
                        (1 ... Inkling2PagedAttention.maximumBucketSegments).contains(
                            $0.segments.count)
                    },
                "bind 1 ... \(Inkling2PagedAttention.maximumBucketSegments) segments per bucket")
            storage = .segmentBuckets(buckets)
            self.tables = tables
            self.writeFence = writeFence
        }

        var dtype: DType {
            switch storage {
            case .slab(let keys, _): keys.dtype
            case .segments(let segments): segments[0].dtype
            case .segmentBuckets(let buckets): buckets[0].segments[0].dtype
            }
        }
    }

    /// Host description of one row of a call.
    public struct Row: Sendable, Equatable {
        /// Absolute position of the call's first query (and first new token).
        public var queryStart: Int
        /// Oldest position the row may attend (non-zero after prefix adoption).
        public var base: Int
        /// Length the logical page index wraps at: the ring length for a
        /// sliding row, the table capacity for a full row.
        public var tableLength: Int

        public init(queryStart: Int, base: Int = 0, tableLength: Int) {
            self.queryStart = queryStart
            self.base = base
            self.tableLength = tableLength
        }
    }

    /// Row metadata for every layer of one kind in one step. Build it once per
    /// step and reuse it across layers: the device copy is made here.
    public struct Plan {
        public let rows: [Row]
        public let queries: Int
        public let window: Int?
        public let scale: Float
        /// `[B, 8]` int32: query start, base, table length, window, scale bits,
        /// the plan's partitions per row and its row count.
        let rowInfo: MLXArray
        private let siblingFlagAnchor: MLXArray?
        var hasSiblingFlag: Bool { siblingFlagAnchor != nil }
        let maxPartitions: Int
        /// Arrival counters and partition states of the fused kernel, shared by
        /// the plan's calls (which run one after another on one stream).
        let workspace: FusedWorkspace

        init(
            rows: [Row], queries: Int, window: Int?, scale: Float,
            workspace: FusedWorkspace?, siblingFlag: MLXArray? = nil
        ) {
            precondition(!rows.isEmpty && queries > 0, "a plan needs rows and queries")
            precondition((window ?? 1) > 0, "window must be positive")
            for row in rows {
                precondition(row.queryStart >= row.base && row.base >= 0 && row.tableLength > 0)
            }
            let windowTokens = window ?? 0
            self.rows = rows
            self.queries = queries
            self.window = window
            self.scale = scale
            self.workspace = workspace ?? FusedWorkspace()
            // Column 4 carries `scale * log2(e)` as float bits.
            let scaleBits = Int32(bitPattern: (scale * Float(M_LOG2E)).bitPattern)
            if rows.count == 1 {
                let r0 = rows[0]
                let mp = Inkling2PagedAttention.partitionCount(
                    row: r0, queries: queries, window: windowTokens)
                self.maxPartitions = mp
                // info[7]: sibling flag; the last query row (2 of 3, or 3 of 4) is the sibling at
                // logical position qstart + flag (1: root fork d0_top2; 2, W=4 only: depth-1
                // fork d1_top2, sharing qstart + 2 with row 2).
                if queries == 3 || queries == 4, let sib = siblingFlag {
                    self.siblingFlagAnchor = sib
                    let baseInfo = MLXArray(
                        [
                            Int32(r0.queryStart), Int32(r0.base), Int32(r0.tableLength),
                            Int32(windowTokens), scaleBits, Int32(mp), 1,
                        ], [1, 7])
                    rowInfo = concatenated([baseInfo, sib.asType(.int32).reshaped(1, 1)], axis: 1)
                } else {
                    self.siblingFlagAnchor = nil
                    rowInfo = MLXArray(
                        [
                            Int32(r0.queryStart), Int32(r0.base), Int32(r0.tableLength),
                            Int32(windowTokens), scaleBits, Int32(mp), 1, 0,
                        ], [1, 8])
                }
            } else {
                self.siblingFlagAnchor = nil
                var mp = 0
                for row in rows {
                    let p = Inkling2PagedAttention.partitionCount(
                        row: row, queries: queries, window: windowTokens)
                    if p > mp { mp = p }
                }
                self.maxPartitions = mp
                var flat = [Int32]()
                flat.reserveCapacity(rows.count * 8)
                let rc = Int32(rows.count)
                let wt = Int32(windowTokens)
                let mpi = Int32(mp)
                for row in rows {
                    flat.append(Int32(row.queryStart))
                    flat.append(Int32(row.base))
                    flat.append(Int32(row.tableLength))
                    flat.append(wt)
                    flat.append(scaleBits)
                    flat.append(mpi)
                    flat.append(rc)
                    flat.append(0)
                }
                rowInfo = MLXArray(flat, [rows.count, 8])
            }
        }

        public init(
            rows: [Row], queries: Int, window: Int?, scale: Float, siblingFlag: MLXArray? = nil
        ) {
            self.init(
                rows: rows, queries: queries, window: window, scale: scale,
                workspace: nil, siblingFlag: siblingFlag)
        }
    }

    /// Axis order of the call's per-query and new-token tensors. Token-major
    /// is what the projections produce (`[B, L, heads, ...]`) and needs no
    /// transpose; head-major is `[B, heads, L, ...]`. Same bits either way.
    public enum Layout: Sendable {
        case headMajor
        case tokenMajor
    }

    /// Which kernel runs the call. All give the same bits.
    public enum Kernel: Sendable {
        /// Fused while `L <= splitMaximumQueries`, `B <= fusedMaximumBatch`, the
        /// plan has at most `fusedMaximumPartitions` partitions
        /// (`fusedMultiBlockMaximumPartitions` with two or more blocks) and its
        /// states fit `fusedWorkspaceLimit`; else split while its partials fit
        /// `splitPartialsLimit`; else sequential.
        case automatic
        /// Partitions in parallel and the merge in one dispatch: the last
        /// threadgroup of each (row, kv head, query group) merges its
        /// partitions. Up to `fusedMaximumPartitions` partitions.
        case fused
        /// Partitions in parallel, then a merge pass (decode, verification).
        case split
        /// Partitions in order inside one threadgroup (long calls; same bits).
        case sequential
        /// Prefill chunks on the M5 neural accelerators
        /// (`neuralAcceleratorsAvailable`): its own arithmetic, chunk- and
        /// batch-invariant, not bit-equal to the kernels above. Never picked by
        /// `.automatic`; prefill callers choose it so every prompt token takes
        /// the same arithmetic however the prompt is chunked.
        case prefill
    }

    /// The GPU has the neural accelerators the prefill kernel runs on: MLX's
    /// own NAX condition (OS, architecture generation, phone-class rule and
    /// build), read once per process. The kernel's fragment layout is MLX's
    /// NAX layout, so it runs exactly where MLX runs its NAX kernels; anywhere
    /// else prompt chunks take the decode arithmetic.
    public static let neuralAcceleratorsAvailable: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        // MLX exposes the device NAX probe only through this diagnostics record.
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    /// Most partitions a row's queries may span for the fused kernel.
    public static let fusedMaximumPartitions = 16
    /// Largest batch `.automatic` runs fused: one dispatch saves a launch and
    /// its encoding, which pays at small batches (measured on M5 Max: sliding
    /// B=1 27 vs 36 us GPU per call); larger batches keep the two passes.
    public static let fusedMaximumBatch = 8
    /// Largest fused workspace (float32 partition states) `.automatic` uses.
    public static let fusedWorkspaceLimit = 64 << 20
    /// Most segment buffers the fused kernel binds: with its workspace and the
    /// sinks it needs, 16 segments would pass Metal's 31 buffer slots.
    public static let fusedMaximumSegmentBindings = 8

    /// `DARKBLOOM_INKLING2_NEW_STRIDES_ONCE=0` restores the per-axis stride fetch
    /// (each `strides` read builds a fresh `[Int]`); default reads them once per array.
    static let stridesOnceEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_NEW_STRIDES_ONCE", default: true)

    /// Row-major contiguity check: strides are fetched at most once per array.
    private static func isRowContiguous(_ a: MLXArray) -> Bool {
        let nd = a.ndim
        var expected = 1
        guard stridesOnceEnabled else {
            for axis in stride(from: nd - 1, through: 0, by: -1) {
                let dim = a.dim(axis)
                if dim > 1 && a.strides[axis] != expected { return false }
                expected *= max(dim, 1)
            }
            return true
        }
        var strides: [Int]? = nil
        for axis in stride(from: nd - 1, through: 0, by: -1) {
            let dim = a.dim(axis)
            if dim > 1 {
                if strides == nil { strides = a.strides }
                if strides![axis] != expected { return false }
            }
            expected *= max(dim, 1)
        }
        return true
    }

    /// The fused kernel's per-plan device state: zeroed arrival counters (each
    /// launch's last threadgroups clear theirs) and partition states, sized
    /// for the largest launch so far.
    final class FusedWorkspace: @unchecked Sendable {
        private let lock = OSAllocatedUnfairLock()
        private var counters: MLXArray?
        private var states: MLXArray?

        func buffers(counters needCounters: Int, states needStates: Int) -> (MLXArray, MLXArray) {
            lock.withLockUnchecked {
                if let c = counters, c.size >= needCounters, let w = states, w.size >= needStates {
                    return (c, w)
                }
                let c = MLXArray([UInt32](repeating: 0, count: max(8, needCounters)))
                let w = MLXArray.zeros([max(8, needStates)], dtype: .float32)
                counters = c
                states = w
                return (c, w)
            }
        }
    }

    public struct Output {
        /// `[B, L, QH * headDim]` in the slab dtype.
        public let output: MLXArray
        /// Next fence of the write chain. Later writers and readers of the
        /// slabs must consume it.
        public let writeFence: MLXArray
        /// True when `outputGate` was fused into the attention epilogue.
        public let outputGateApplied: Bool

        public init(output: MLXArray, writeFence: MLXArray, outputGateApplied: Bool = false) {
            self.output = output
            self.writeFence = writeFence
            self.outputGateApplied = outputGateApplied
        }
    }

    /// Attend `L` queries per row over the row's paged history plus the call's
    /// own tokens.
    ///
    /// Shapes are given head-major; with `layout: .tokenMajor` swap the head
    /// and `L` axes of `queries`, `newKeys`, `newValues`, `relativeStates` and
    /// `sinks`.
    ///
    /// - Parameters:
    ///   - queries: `[B, QH, L, D]`, normalised, not scaled.
    ///   - newKeys: `[B, KVH, L, D]` keys of positions `queryStart ..< queryStart + L`,
    ///     in the slab dtype.
    ///   - newValues: `[B, KVH, L, D]`.
    ///   - relativeStates: `[B, QH, L, 16]` normalised (and, for full layers,
    ///     log-scaled) relative states; the kernel adds `relativeStates @ proj`
    ///     for distances below 1024.
    ///   - proj: `[16, 1024]` the layer's `rel_logits_proj.proj`.
    ///   - sinks: `[B, QH, L]` sink logits.
    ///   - cache: slabs, tables and write fence of this layer's group.
    ///   - plan: rows, query count, window and scale of the call.
    ///   - write: the kernel also writes the new K/V into their pages (single
    ///     writer per byte): position `queryStart + i` to slot `pos % 16` of the
    ///     page that table entry `(pos / 16) % tableLength` names, which the
    ///     caller must have reserved. A sliding row must satisfy
    ///     `L + window - 1 <= tableLength * 16` so no attended slot is overwritten.
    public static func attend(
        queries: MLXArray,
        newKeys: MLXArray,
        newValues: MLXArray,
        relativeStates: MLXArray,
        proj: MLXArray,
        sinks: MLXArray,
        cache: PagedKV,
        plan: Plan,
        write: Bool = false,
        layout: Layout = .headMajor,
        kernel: Kernel = .automatic,
        subPartitions: Int? = nil,
        liveRows: MLXArray? = nil,
        outputGate: MLXArray? = nil,
        stream: StreamOrDevice = .default
    ) -> Output {
        // Read dimensions directly without copying MLX shape vectors to Swift `[Int]`.
        precondition(queries.ndim == 4, "queries must be rank 4")
        let tokenMajor = layout == .tokenMajor
        let b = queries.dim(0)
        let queryHeads = queries.dim(tokenMajor ? 2 : 1)
        let l = queries.dim(tokenMajor ? 1 : 2)
        let headDim = queries.dim(3)
        let kvHeads = newKeys.ndim == 4 ? newKeys.dim(tokenMajor ? 2 : 1) : 0
        @inline(__always)
        func matches4(_ a: MLXArray, _ heads: Int, _ inner: Int) -> Bool {
            a.ndim == 4 && a.dim(0) == b
                && a.dim(1) == (tokenMajor ? l : heads)
                && a.dim(2) == (tokenMajor ? heads : l)
                && a.dim(3) == inner
        }
        @inline(__always)
        func matches3(_ a: MLXArray, _ heads: Int) -> Bool {
            a.ndim == 3 && a.dim(0) == b
                && a.dim(1) == (tokenMajor ? l : heads)
                && a.dim(2) == (tokenMajor ? heads : l)
        }
        let dtype = cache.dtype
        precondition(b == plan.rows.count && l == plan.queries, "queries do not match the plan")
        precondition(supportedHeadDims.contains(headDim), "unsupported head dim \(headDim)")
        precondition(kvHeads > 0 && queryHeads % kvHeads == 0, "GQA requires QH % KVH == 0")
        // Slabs, or the call's segments (bound after the pass is chosen).
        var slabInputs: [MLXArray] = []
        var segmentList: [MLXArray] = []
        switch cache.storage {
        case .slab(let keys, let values):
            precondition(
                keys.ndim == 4 && values.ndim == 4 && values.dtype == dtype
                    && keys.dim(0) == values.dim(0) && keys.dim(1) == kvHeads
                    && values.dim(1) == kvHeads && keys.dim(2) == pageSize
                    && values.dim(2) == pageSize && keys.dim(3) == headDim
                    && values.dim(3) == headDim, "slabs must be [pages, KVH, 16, D]")
            slabInputs = [keys, values]
        case .segments(let segments):
            segmentList = segments
        case .segmentBuckets:
            break
        }
        precondition(
            matches4(newKeys, kvHeads, headDim) && matches4(newValues, kvHeads, headDim),
            "new K/V must be [B, KVH, L, D] (head-major) or [B, L, KVH, D] (token-major)")
        precondition(
            newKeys.dtype == dtype && newValues.dtype == dtype, "new K/V must match the slabs")
        precondition(matches3(sinks, queryHeads), "sinks must match the layout")
        precondition(
            cache.tables.ndim == 2 && cache.tables.dim(0) == b && cache.tables.dim(1) >= 8
                && cache.tables.dtype == .int32, "tables must be int32 [B, >= 8]")
        if write, let window = plan.window {
            for row in plan.rows {
                let ringTokens = row.tableLength * pageSize
                precondition(
                    l + window - 1 <= ringTokens || row.queryStart + l <= ringTokens,
                    "a fused ring write of \(l) tokens would overwrite attended history")
            }
        }

        let gqa = queryHeads / kvHeads
        precondition(
            proj.ndim == 2 && (1 ... maximumRelativeDim).contains(proj.dim(0)) && proj.dim(1) > 0,
            "proj must be [dRel <= \(maximumRelativeDim), extent]")
        let relativeWidth = proj.dim(0)
        let extent = proj.dim(1)
        precondition(matches4(relativeStates, queryHeads, relativeWidth))

        // Simdgroups per partition of the split family (same bits either way),
        // then queries per threadgroup; each simdgroup holds 8 (query, head) pairs.
        var psub = subPartitionCount(
            requested: subPartitions, b: b, kvHeads: kvHeads, queries: l, gqa: gqa,
            maxPartitions: plan.maxPartitions, headDim: headDim, elementSize: dtype.size)
        var splitQPT = queriesPerThreadgroup(
            split: true, queries: l, gqa: gqa, headDim: headDim, elementSize: dtype.size,
            simdgroupsPerBlock: psub)
        if case .segmentBuckets(let buckets) = cache.storage {
            precondition(
                !plan.hasSiblingFlag,
                "Inkling2PagedAttention: sibling verification requires unbucketed paged storage (not .segmentBuckets)"
            )
            precondition(
                l <= splitMaximumQueries && kernel != .prefill && kernel != .sequential,
                "bucketed segments serve decode and verification calls")
            return attendBuckets(
                buckets, queries: queries, relativeStates: relativeStates, proj: proj,
                sinks: sinks, newKeys: newKeys, newValues: newValues, cache: cache, plan: plan,
                variant: Variant(
                    dtype: dtype, headDim: headDim, gqa: gqa, qpt: splitQPT, storageBindings: 0,
                    tokenMajor: tokenMajor, extent: extent, relativeWidth: relativeWidth,
                    write: write, psub: psub),
                kvHeads: kvHeads, queryHeads: queryHeads, b: b, l: l, stream: stream)
        }
        let canSplitPhase8 =
            Inkling2DecodeSwitches.paged8Active
            && headDim % 32 == 0 && gqa <= 8 && relativeWidth <= maximumRelativeDim
            && pageSize == 16 && partitionTokens == 128
            && Self.split8ThreadgroupBytes(headDim: headDim)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            && Self.sequential8ThreadgroupBytes(headDim: headDim)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        let splitPhase8QPT = (l >= 2 && 2 * gqa <= 8) ? 2 : 1
        let useFused8 = canSplitPhase8 && subPartitions == nil
        let fusedQPT = useFused8 ? splitPhase8QPT : splitQPT
        var fusedStates =
            b * kvHeads * ((l + fusedQPT - 1) / fusedQPT) * fusedQPT * gqa * plan.maxPartitions
            * (headDim + 2)
        let pass: Pass
        switch kernel {
        case .automatic:
            let partialsBytes = b * queryHeads * l * plan.maxPartitions * (headDim + 2) * 4
            if l > splitMaximumQueries {
                pass = .sequential
            } else if b <= fusedMaximumBatch && plan.maxPartitions <= fusedMaximumPartitions
                && fusedStates * 4 <= fusedWorkspaceLimit
                && segmentList.count <= fusedMaximumSegmentBindings
                && !((fusedQPT * gqa + 7) / 8 > 1
                    && fusedMultiBlockCap.map { plan.maxPartitions > $0 } ?? false)
            {
                pass = .fused
            } else {
                pass = partialsBytes <= splitPartialsLimit ? .split : .sequential
            }
        case .fused:
            precondition(
                plan.maxPartitions <= fusedMaximumPartitions,
                "the fused kernel takes up to \(fusedMaximumPartitions) partitions")
            precondition(
                segmentList.count <= fusedMaximumSegmentBindings,
                "the fused kernel binds up to \(fusedMaximumSegmentBindings) segments")
            pass = .fused
        case .split: pass = .split
        case .sequential: pass = .sequential
        case .prefill:
            precondition(
                neuralAcceleratorsAvailable, "the prefill kernel needs the M5 neural accelerators")
            precondition(
                dtype == .bfloat16 || dtype == .float16,
                "the prefill kernel takes bfloat16 or float16 K/V")
            precondition(headDim % 32 == 0 && relativeWidth <= 16)
            pass = .prefill
        }
        let storageInputs: [MLXArray]
        let storageBindings: Int
        if segmentList.isEmpty {
            (storageInputs, storageBindings) = (slabInputs, 0)
        } else {
            (storageInputs, storageBindings) = segmentInputs(
                segmentList,
                classes: [
                    fewSegmentBindings,
                    pass == .fused ? fusedMaximumSegmentBindings : maximumSegments,
                ],
                dtype: dtype, kvHeads: kvHeads, headDim: headDim)
        }
        // The one-dispatch kernel from `fusedOneSimdgroupRows` rows on runs one
        // simdgroup per block when falling back to classic `fusedBody`; same bits.
        if !useFused8 && subPartitions == nil && pass == .fused && b >= fusedOneSimdgroupRows
            && psub == 2
        {
            psub = 1
            splitQPT = queriesPerThreadgroup(
                split: true, queries: l, gqa: gqa, headDim: headDim, elementSize: dtype.size)
            fusedStates =
                b * kvHeads * ((l + splitQPT - 1) / splitQPT) * splitQPT * gqa * plan.maxPartitions
                * (headDim + 2)
        }
        let useSeq8 = pass == .sequential && canSplitPhase8
        let useSplit8 = pass == .split && canSplitPhase8 && subPartitions == nil
        let qpt: Int
        switch pass {
        case .sequential:
            qpt =
                useSeq8
                ? splitPhase8QPT
                : queriesPerThreadgroup(
                    split: false, queries: l, gqa: gqa, headDim: headDim, elementSize: dtype.size)
        case .prefill: qpt = min(l, prefillQueriesPerThreadgroup)
        case .fused: qpt = fusedQPT
        case .split: qpt = useSplit8 ? splitPhase8QPT : splitQPT
        default: qpt = splitQPT
        }
        let blocks = pass == .prefill ? (qpt * gqa + 15) / 16 : (qpt * gqa + 7) / 8
        let groups = (l + qpt - 1) / qpt
        // 8-simdgroup split-phase kernels (`fused8Body` / `split8Body` / `sequential8Body`)
        // use `psub = 8` (256 threads/TG, `blocks = 1`); classic split/fused use `psub`.
        let passPSUB: Int
        if (pass == .fused && useFused8) || useSplit8 || useSeq8 {
            passPSUB = 8
        } else if pass == .split || pass == .fused {
            passPSUB = psub
        } else {
            passPSUB = 1
        }
        precondition(
            !plan.hasSiblingFlag || passPSUB == 8,
            "Inkling2PagedAttention: sibling verification requires an 8-simdgroup paged8 pass (psub == 8), got pass=\(pass) psub=\(passPSUB)"
        )
        let threads = 32 * blocks * passPSUB
        // A fresh prompt contained in its window reads all keys and values from
        // the current chunk; full tiles also avoid missing query-head lanes.
        let densePrefill =
            pass == .prefill && densePrefillEnabled
            && l % 32 == 0 && l % qpt == 0 && (qpt * gqa) % 16 == 0
            && (plan.window ?? l) >= l
            && plan.rows.allSatisfy { $0.queryStart == 0 && $0.base == 0 }
        let fusedGate: MLXArray?
        if pass == .prefill || pass == .sequential,
            storageBindings <= Self.fusedMaximumSegmentBindings,
            let og = outputGate,
            og.ndim == 3, og.dim(0) == b, og.dim(1) == l, og.dim(2) == queryHeads * headDim,
            og.dtype == dtype, og.strides[2] == 1,
            Self.isRowContiguous(queries), Self.isRowContiguous(newKeys),
            Self.isRowContiguous(newValues), Self.isRowContiguous(relativeStates),
            Self.isRowContiguous(sinks), Self.isRowContiguous(proj),
            Self.isRowContiguous(cache.tables),
            storageInputs.allSatisfy(Self.isRowContiguous)
        {
            fusedGate = og
        } else {
            fusedGate = nil
        }
        let hasGateLut =
            fusedGate != nil && pass == .prefill && dtype == .bfloat16
            && Inkling2PrefillOpt.prefillAttnOgateLut && Inkling2StageFusion.sigmoidLutEnabled
        let prefillReg8 =
            pass == .prefill && densePrefill && headDim == 128 && gqa <= 3
            && Inkling2PrefillOpt.prefillAttnReg8
        let variant = Variant(
            dtype: dtype, headDim: headDim, gqa: gqa, qpt: qpt, storageBindings: storageBindings,
            tokenMajor: tokenMajor, extent: extent, relativeWidth: relativeWidth,
            write: write, psub: passPSUB, densePrefill: densePrefill,
            rowLimited: liveRows != nil && pass == .fused && useFused8 && b == 1 && l > 1,
            hasGate: fusedGate != nil,
            hasGateLut: hasGateLut,
            prefillReg8: prefillReg8,
            combinePrefillValueStages: densePrefill && tokenMajor && dtype == .bfloat16
                && headDim == 128 && gqa == 3 && densePrefillValueStagesEnabled,
            prefillGrid: densePrefill && prefillReg8 ? Self.prefillAttnGrid : 0,
            ringBias: Self.usesW21RingBias(
                prefillReg8: prefillReg8, b: b, tokenMajor: tokenMajor, dtype: dtype,
                qpt: qpt, gqa: gqa, relativeWidth: relativeWidth, extent: extent, l: l),
            u4Opt: (pass == .fused || pass == .split) && passPSUB == 8 ? (Self.fused8U4Opt & 1) : 0)
        if pass == .fused {
            let (counters, states) = plan.workspace.buffers(
                counters: b * kvHeads * groups, states: fusedStates)
            let launch = launches.launch(
                .init(
                    pass: .fused, variant: variant, b: b, l: l, heads: queryHeads,
                    parts: plan.maxPartitions)
            ) {
                $0.prepare(
                    template: variant.template(pass: .fused),
                    grid: (kvHeads * groups * threads, b, plan.maxPartitions),
                    threadGroup: (threads, 1, 1),
                    outputShapes: [[b, l, queryHeads * headDim], [1]],
                    outputDTypes: [dtype, .int32])
            }
            var args = [MLXArray]()
            args.reserveCapacity(12 + storageInputs.count)
            args.append(queries)
            args.append(relativeStates)
            args.append(proj)
            args.append(sinks)
            args.append(newKeys)
            args.append(newValues)
            args.append(contentsOf: storageInputs)
            args.append(cache.tables)
            args.append(plan.rowInfo)
            args.append(cache.writeFence)
            args.append(counters)
            args.append(states)
            if variant.rowLimited, let liveRows { args.append(liveRows) }
            let outputs = launch(args, stream: stream)
            return Output(output: outputs[0], writeFence: outputs[1])
        }
        if pass == .prefill {
            let launch = launches.launch(
                .init(pass: .prefill, variant: variant, b: b, l: l, heads: queryHeads, parts: 0)
            ) {
                $0.prepare(
                    template: variant.template(pass: .prefill),
                    grid: (kvHeads * groups * blocks * 32, b, 1), threadGroup: (32, 1, 1),
                    outputShapes: [[b, l, queryHeads * headDim], [1]],
                    outputDTypes: [dtype, .int32])
            }
            var args = [MLXArray]()
            args.reserveCapacity(12 + storageInputs.count)
            args.append(queries)
            args.append(relativeStates)
            args.append(proj)
            args.append(sinks)
            args.append(newKeys)
            args.append(newValues)
            args.append(contentsOf: storageInputs)
            args.append(cache.tables)
            args.append(plan.rowInfo)
            args.append(cache.writeFence)
            if let fusedGate {
                args.append(fusedGate)
                if variant.hasGateLut { args.append(Inkling2StageFusion.sigmoidTable) }
            }
            let outputs = launch(args, stream: stream)
            return Output(
                output: outputs[0], writeFence: outputs[1], outputGateApplied: fusedGate != nil)
        }
        if pass == .sequential {
            let launch = launches.launch(
                .init(pass: .sequential, variant: variant, b: b, l: l, heads: queryHeads, parts: 0)
            ) {
                $0.prepare(
                    template: variant.template(pass: .sequential),
                    grid: (kvHeads * groups * threads, b, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[b, l, queryHeads * headDim], [1]],
                    outputDTypes: [dtype, .int32])
            }
            var args = [MLXArray]()
            args.reserveCapacity(12 + storageInputs.count)
            args.append(queries)
            args.append(relativeStates)
            args.append(proj)
            args.append(sinks)
            args.append(newKeys)
            args.append(newValues)
            args.append(contentsOf: storageInputs)
            args.append(cache.tables)
            args.append(plan.rowInfo)
            args.append(cache.writeFence)
            if let fusedGate {
                args.append(fusedGate)
                if variant.hasGateLut { args.append(Inkling2StageFusion.sigmoidTable) }
            }
            let outputs = launch(args, stream: stream)
            return Output(
                output: outputs[0], writeFence: outputs[1], outputGateApplied: fusedGate != nil)
        }

        let maxParts = plan.maxPartitions
        let split = launches.launch(
            .init(pass: .split, variant: variant, b: b, l: l, heads: queryHeads, parts: maxParts)
        ) {
            $0.prepare(
                template: variant.template(pass: .split),
                grid: (kvHeads * groups * threads, b, maxParts), threadGroup: (threads, 1, 1),
                outputShapes: [[b, queryHeads, l, maxParts, headDim + 2], [1]],
                outputDTypes: [.float32, .int32])
        }
        let parts = split(
            [queries, relativeStates, proj, newKeys, newValues] + storageInputs + [
                cache.tables, plan.rowInfo, cache.writeFence,
            ], stream: stream)
        let merge = launches.launch(
            .init(
                pass: .merge, variant: variant.mergeVariant, b: b, l: l, heads: queryHeads, parts: 0
            )
        ) {
            $0.prepare(
                template: variant.template(pass: .merge),
                grid: (queryHeads * 32, l, b), threadGroup: (32, 1, 1),
                outputShapes: [[b, l, queryHeads * headDim]], outputDTypes: [dtype])
        }
        let output = merge([parts[0], plan.rowInfo, sinks], stream: stream)
        return Output(output: output[0], writeFence: parts[1])
    }

    /// A bucketed split dispatch also binds its items, segment ranges and the
    /// shared partials; with its shape buffers it fits Metal's 31 buffer slots
    /// with up to 15 segments, and always binds 15 (one kernel whatever the
    /// bucket's segment count).
    static let bucketBindingClasses = [15]
    /// Most segments one bucket of a bucketed call binds.
    public static let maximumBucketSegments = 15

    /// Validated, padded segment inputs (segments then value offsets).
    static func segmentInputs(
        _ segments: [MLXArray], classes: [Int], dtype: DType, kvHeads: Int, headDim: Int
    ) -> ([MLXArray], Int) {
        if segments.count == 1 {
            let seg = segments[0]
            precondition(
                seg.dtype == dtype && seg.ndim == 5 && seg.dim(0) == 2
                    && seg.dim(2) == kvHeads && seg.dim(3) == pageSize
                    && seg.dim(4) == headDim, "segments must be [2, pages, KVH, 16, D]")
            guard let bindings = classes.first(where: { $0 >= 1 }) else {
                preconditionFailure("1 segments exceed one dispatch")
            }
            let off = Int64(seg.dim(1) * kvHeads * pageSize * headDim)
            let offArr = segmentOffsets.singleArray(off, bindings: bindings)
            if bindings == 2 { return ([seg, seg, offArr], 2) }
            var padded = [MLXArray](repeating: seg, count: bindings + 1)
            padded[bindings] = offArr
            return (padded, bindings)
        }
        var offsets: [Int64] = []
        offsets.reserveCapacity(max(8, segments.count))
        for segment in segments {
            precondition(
                segment.dtype == dtype && segment.ndim == 5 && segment.dim(0) == 2
                    && segment.dim(2) == kvHeads && segment.dim(3) == pageSize
                    && segment.dim(4) == headDim, "segments must be [2, pages, KVH, 16, D]")
            offsets.append(Int64(segment.dim(1) * kvHeads * pageSize * headDim))
        }
        guard let bindings = classes.first(where: { $0 >= segments.count }) else {
            preconditionFailure("\(segments.count) segments exceed one dispatch")
        }
        let padded = segments + Array(repeating: segments[0], count: bindings - segments.count)
        offsets += Array(repeating: offsets[0], count: bindings - segments.count)
        offsets += Array(repeating: 0, count: max(0, 8 - offsets.count))
        return (padded + [segmentOffsets.array(offsets)], bindings)
    }

    /// A bucketed call: one split dispatch per bucket (each (row, partition)
    /// item computed exactly as the split pass computes it), chained through
    /// the write fence, then the merge pass. No fill: the first bucket
    /// allocates the partials and later buckets write their items' slots in
    /// place; the merge reads only the slots of the plan's (row, partition)
    /// items, and every item is in exactly one bucket.
    static func attendBuckets(
        _ buckets: [PagedKV.SegmentBucket], queries: MLXArray, relativeStates: MLXArray,
        proj: MLXArray, sinks: MLXArray, newKeys: MLXArray, newValues: MLXArray, cache: PagedKV,
        plan: Plan, variant base: Variant, kvHeads: Int, queryHeads: Int, b: Int, l: Int,
        stream: StreamOrDevice
    ) -> Output {
        let dtype = base.dtype
        let headDim = base.headDim
        let groups = (l + base.qpt - 1) / base.qpt
        let threads = 32 * base.blocks * base.psub
        let maxParts = plan.maxPartitions
        precondition(
            buckets.reduce(0) { $0 + $1.itemCount }
                == plan.rows.reduce(0) {
                    $0 + partitionCount(row: $1, queries: l, window: plan.window ?? 0)
                }, "a bucketed call runs each (row, partition) of the plan once")
        var fence = cache.writeFence
        var partials: MLXArray?
        for bucket in buckets where bucket.itemCount > 0 {
            let (inputs, bindings) = segmentInputs(
                bucket.segments, classes: bucketBindingClasses, dtype: dtype, kvHeads: kvHeads,
                headDim: headDim)
            precondition(bucket.ranges.size >= 2 * bindings, "bucket ranges are too short")
            let variant = Variant(
                dtype: dtype, headDim: headDim, gqa: base.gqa, qpt: base.qpt,
                storageBindings: bindings, tokenMajor: base.tokenMajor, extent: base.extent,
                relativeWidth: base.relativeWidth, write: base.write, psub: base.psub)
            let pass: Pass = partials == nil ? .splitItemsFirst : .splitItems
            let launch = launches.launch(
                .init(
                    pass: pass, variant: variant, b: b, l: l, heads: queryHeads,
                    parts: bucket.itemCount << 24 | maxParts)
            ) {
                $0.prepare(
                    template: variant.template(pass: pass),
                    grid: (kvHeads * groups * threads, bucket.itemCount, 1),
                    threadGroup: (threads, 1, 1),
                    outputShapes: pass == .splitItemsFirst
                        ? [[b, queryHeads, l, maxParts, headDim + 2], [1]] : [[1]],
                    outputDTypes: pass == .splitItemsFirst ? [.float32, .int32] : [.int32])
            }
            let common =
                [queries, relativeStates, proj, newKeys, newValues] + inputs + [
                    cache.tables, plan.rowInfo, fence, bucket.items, bucket.ranges,
                ]
            if let partials {
                fence = launch(common + [partials], stream: stream)[0]
            } else {
                let outputs = launch(common, stream: stream)
                partials = outputs[0]
                fence = outputs[1]
            }
        }
        let merge = launches.launch(
            .init(
                pass: .mergeAfter, variant: base.mergeVariant, b: b, l: l, heads: queryHeads,
                parts: 0)
        ) {
            $0.prepare(
                template: base.template(pass: .merge),
                grid: (queryHeads * 32, l, b), threadGroup: (32, 1, 1),
                outputShapes: [[b, l, queryHeads * headDim]], outputDTypes: [dtype])
        }
        let output = merge([partials!, plan.rowInfo, sinks, fence], stream: stream)
        return Output(output: output[0], writeFence: fence)
    }

    /// Fused `attentionPrep` + `fused8Body`: computes Q/K/V/rel/sinks in TG SRAM, writes new K/V
    /// directly to KV pages and updated conv state `cn` on `z == 0`, and executes 0-ULP `fused8Body`.
    /// Returns `nil` when any fused8 constraint is unmet so the caller falls back cleanly.
    public static func attendFusedPrep(
        prep: FusedPrepInputs,
        proj: MLXArray,
        queryHeads: Int,
        kvHeads: Int,
        headDim: Int,
        cache: PagedKV,
        plan: Plan,
        write: Bool = true,
        liveRows: MLXArray? = nil,
        stream: StreamOrDevice = .default
    ) -> FusedPrepOutput? {
        guard fusedAttnPrepActive else { return nil }
        let b = plan.rows.count
        let l = plan.queries
        let dtype = cache.dtype
        guard b >= 1, b <= fusedMaximumBatch, l >= 1, l <= 4,
            supportedHeadDims.contains(headDim), headDim % 32 == 0,
            kvHeads > 0, queryHeads % kvHeads == 0,
            plan.maxPartitions <= fusedMaximumPartitions,
            pageSize == 16, partitionTokens == 128,
            proj.ndim == 2, (1 ... maximumRelativeDim).contains(proj.dim(0)), proj.dim(1) > 0,
            prep.products.dtype == dtype, prep.products.ndim == 2,
            prep.products.dim(0) == b * l, prep.products.dim(1) == prep.ntot,
            prep.convPrev.dtype == dtype, prep.convPrev.ndim == 3,
            prep.convPrev.dim(0) == b, prep.convPrev.dim(1) == 3,
            prep.convPrev.dim(2) == 2 * kvHeads * headDim
        else { return nil }
        let gqa = queryHeads / kvHeads
        guard gqa <= 8,
            Self.fused8PrepThreadgroupBytes(
                headDim: headDim, relativeWidth: proj.dim(0), elementSize: dtype.size)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        else { return nil }
        let qpt = (l >= 2 && 2 * gqa <= 8) ? 2 : 1
        let groups = (l + qpt - 1) / qpt
        let fusedStates = b * kvHeads * groups * qpt * gqa * plan.maxPartitions * (headDim + 2)
        guard fusedStates * 4 <= fusedWorkspaceLimit else { return nil }
        if (qpt * gqa + 7) / 8 > 1, let cap = fusedMultiBlockCap, plan.maxPartitions > cap {
            return nil
        }

        let storageInputs: [MLXArray]
        let storageBindings: Int
        switch cache.storage {
        case .slab(let keys, let values):
            (storageInputs, storageBindings) = ([keys, values], 0)
        case .segments(let segments):
            guard segments.count <= fusedMaximumSegmentBindings else { return nil }
            (storageInputs, storageBindings) = segmentInputs(
                segments, classes: [fewSegmentBindings, fusedMaximumSegmentBindings],
                dtype: dtype, kvHeads: kvHeads, headDim: headDim)
        case .segmentBuckets:
            return nil
        }
        let rowLimited = liveRows != nil && b == 1 && l > 1
        let doPrepack =
            prep.prepackOProj && prep.gateOffset != nil && dtype == .bfloat16
            && b * l <= 4
        // All prior pages are visible and fit the table. At most one new page can follow them.
        let row = plan.rows[0]
        let end = row.queryStart + l
        let directPrefix =
            directPrefixEnabled && b == 1 && qpt == 2 && plan.maxPartitions > 1
            && row.base == 0 && end <= (plan.window ?? Int.max)
            && row.queryStart <= row.tableLength * pageSize
        let directSlidingTlen =
            (!directPrefix && directPrefixEnabled && b == 1 && qpt == 2 && plan.maxPartitions > 1
                && row.base == 0 && plan.window != nil && row.tableLength > 0) ? row.tableLength : 0
        let directSlidingWin = directSlidingTlen > 0 ? (plan.window ?? 0) : 0
        let prepVar = PrepVariant(
            kvHeads: kvHeads, ntot: prep.ntot, ro: prep.ro, so: prep.so, ko: prep.ko, vo: prep.vo,
            kdo: prep.isFull ? prep.kdo : 0, vdo: prep.isFull ? prep.vdo : 0,
            isFull: prep.isFull, referenceRounding: prep.referenceRounding, capture: prep.capture,
            qScaleDType: prep.queryScale.dtype, rScaleDType: prep.relativeScale.dtype,
            gateOffset: prep.gateOffset ?? -1, prepackOProj: doPrepack,
            directPrefixLength: (directPrefix || directSlidingTlen > 0) ? l : 0,
            directSlidingTlen: directSlidingTlen,
            directSlidingWindow: directSlidingWin,
            shortPrefix: shortPrefixEnabled && directPrefix && gqa == 3 && proj.dim(0) == 16
                && proj.dim(1) == 1024 && end <= 1024)
        let variant = Variant(
            dtype: dtype, headDim: headDim, gqa: gqa, qpt: qpt, storageBindings: storageBindings,
            tokenMajor: true, extent: proj.dim(1), relativeWidth: proj.dim(0),
            write: write, psub: 8, rowLimited: rowLimited,
            u4Opt: (Self.fused8U4Opt & 3) | ((Self.csRoll & 0xFF) << 8), prep: prepVar)
        let (counters, states) = plan.workspace.buffers(
            counters: b * kvHeads * groups, states: fusedStates)
        let threads = 256
        let launch = launches.launch(
            .init(
                pass: .fusedPrep, variant: variant, b: b, l: l, heads: queryHeads,
                parts: plan.maxPartitions)
        ) {
            $0.prepare(
                template: variant.template(pass: .fusedPrep),
                grid: (kvHeads * groups * threads, b, plan.maxPartitions),
                threadGroup: (threads, 1, 1),
                outputShapes: [
                    doPrepack ? [4, queryHeads * headDim] : [b, l, queryHeads * headDim], [1],
                    [prep.capture ? b * l : b, 3, 2 * kvHeads * headDim],
                ],
                outputDTypes: [dtype, .int32, dtype])
        }
        var args = [MLXArray]()
        args.reserveCapacity(14 + storageInputs.count)
        args.append(proj)
        args.append(prep.products)
        args.append(prep.queryScale)
        args.append(prep.relativeScale)
        args.append(prep.keyStatic)
        args.append(prep.valueStatic)
        args.append(prep.convPrev)
        args.append(prep.params)
        args.append(contentsOf: storageInputs)
        args.append(cache.tables)
        args.append(plan.rowInfo)
        args.append(cache.writeFence)
        args.append(counters)
        args.append(states)
        if rowLimited, let liveRows { args.append(liveRows) }
        let outputs = launch(args, stream: stream)
        return FusedPrepOutput(
            output: outputs[0], convState: outputs[2], writeFence: outputs[1],
            outputGateApplied: prepVar.gateOffset >= 0, oProjPrepacked: doPrepack)
    }

    /// Convenience form that builds the plan for this call only.
    public static func attend(
        queries: MLXArray,
        newKeys: MLXArray,
        newValues: MLXArray,
        relativeStates: MLXArray,
        proj: MLXArray,
        sinks: MLXArray,
        cache: PagedKV,
        rows: [Row],
        window: Int?,
        scale: Float,
        write: Bool = false,
        layout: Layout = .headMajor,
        kernel: Kernel = .automatic,
        subPartitions: Int? = nil,
        liveRows: MLXArray? = nil,
        outputGate: MLXArray? = nil,
        stream: StreamOrDevice = .default
    ) -> Output {
        attend(
            queries: queries, newKeys: newKeys, newValues: newValues,
            relativeStates: relativeStates, proj: proj, sinks: sinks,
            cache: cache,
            plan: Plan(
                rows: rows, queries: queries.dim(layout == .tokenMajor ? 1 : 2), window: window,
                scale: scale),
            write: write, layout: layout, kernel: kernel, subPartitions: subPartitions,
            liveRows: liveRows, outputGate: outputGate, stream: stream)
    }

    /// Metal's threadgroup memory limit, which every variant must fit.
    static let threadgroupMemoryLimit = 32 * 1024

    /// Threadgroup bytes of a variant, mirroring the kernels' allocations:
    /// a staged page per simdgroup (split: keys and values `[S][D + 4]`; one
    /// per half partition when several blocks share it) or per threadgroup
    /// (sequential: keys `[D][S + 2]`, values `[S][D + 4]`) in the slab dtype,
    /// 8 x 24 float bias scratch per simdgroup, and the sequential kernel's
    /// staged queries (8 x D per simdgroup, slab dtype).
    /// `simdgroupsPerBlock` (split only): 2 stage a page per simdgroup of each
    /// block; 1 also holds a block's first-half state (`(D / 4 + 2) x 32` floats).
    static func threadgroupBytes(
        split: Bool, blocks: Int, headDim: Int, elementSize: Int, simdgroupsPerBlock: Int = 1
    ) -> Int {
        if split {
            let simdgroups = blocks * simdgroupsPerBlock
            let hold = simdgroupsPerBlock == 1 ? blocks * (headDim / 4 + 2) * 32 * 4 : 0
            // Shared pages (several blocks): one per half, also holding every
            // block's hand-off between halves.
            let shared = blocks > 1
            var pages =
                (shared ? simdgroupsPerBlock : simdgroups) * 2 * pageSize
                * (headDim + 4) * elementSize
            if shared && simdgroupsPerBlock == 2 {
                pages = max(pages, blocks * (headDim / 4 + 2) * 32 * 4)
            }
            return pages + simdgroups * 8 * 24 * 4 + hold
        }
        let scratch = blocks * 8 * 24 * 4
        let stage = (headDim * (pageSize + 2) + pageSize * (headDim + 4)) * elementSize
        return stage + blocks * 8 * headDim * elementSize + scratch
    }

    /// Up to 8 (split) or 16 (sequential) queries per threadgroup, fewer when
    /// the budget needs it. How queries are grouped never changes a query's
    /// arithmetic.
    static func queriesPerThreadgroup(
        split: Bool, queries: Int, gqa: Int, headDim: Int, elementSize: Int,
        simdgroupsPerBlock: Int = 1
    ) -> Int {
        var qpt = min(queries, split ? 8 : 16)
        while qpt > 1 {
            let blocks = (qpt * gqa + 7) / 8
            if threadgroupBytes(
                split: split, blocks: blocks, headDim: headDim, elementSize: elementSize,
                simdgroupsPerBlock: simdgroupsPerBlock) <= threadgroupMemoryLimit
            {
                break
            }
            qpt -= 1
        }
        return qpt
    }

    /// Most partitions `.automatic` runs fused when the threadgroup holds more
    /// than one block (verification windows): past it the one-dispatch tail
    /// (each group's last threadgroup merging every partition) costs more
    /// than the split kernel's merge pass. 4 rows x 8 tokens, fused vs split
    /// us: M5 Ultra 123 vs 95 at 8 partitions, 132 vs 105 at 9, 263 vs 175 at
    /// 16; M5 Max 139 vs 121, 159 vs 132, 323 vs 222. Same bits either way.
    public static let fusedMultiBlockMaximumPartitions = 7
    /// The cap in effect: `DARKBLOOM_INKLING2_ATTN_FUSED_CAP=0` turns it off,
    /// another number sets it (A/B).
    static let fusedMultiBlockCap: Int? = {
        guard let value = Inkling2Env.int("DARKBLOOM_INKLING2_ATTN_FUSED_CAP") else {
            return fusedMultiBlockMaximumPartitions
        }
        return value > 0 ? value : nil
    }()

    /// Rows from which the one-dispatch kernel runs one simdgroup per block.
    public static let fusedOneSimdgroupRows = 3

    /// Simdgroups per block for a split-family call: `requested` (1 or 2), else
    /// 2 (one stream: sliding 8K 38.1 -> 28.1 us, full 99.9 -> 92.7 on the M5
    /// Max; split launches at 16-32 rows equal or faster), and 1 when two
    /// simdgroups' staging does not fit. Either count gives the same bits.
    static func subPartitionCount(
        requested: Int?, b: Int, kvHeads: Int, queries: Int, gqa: Int, maxPartitions: Int,
        headDim: Int, elementSize: Int
    ) -> Int {
        precondition(requested.map { $0 == 1 || $0 == 2 } ?? true, "1 or 2 sub-partitions")
        // One query per threadgroup is the smallest a launch can take.
        let fits =
            threadgroupBytes(
                split: true, blocks: (gqa + 7) / 8, headDim: headDim, elementSize: elementSize,
                simdgroupsPerBlock: 2) <= threadgroupMemoryLimit
        guard fits else { return 1 }
        return requested ?? 2
    }

    /// Partitions the split kernel launches for a row: from the first query's
    /// lowest key to the last query.
    static func partitionCount(row: Row, queries: Int, window: Int) -> Int {
        let lowest = window > 0 ? max(row.base, row.queryStart - window + 1) : row.base
        return (row.queryStart + queries - 1) / partitionTokens - lowest / partitionTokens + 1
    }

    static func dtypeName(_ dtype: DType) -> String {
        switch dtype {
        case .float16: "f16"
        case .bfloat16: "bf16"
        case .float32: "f32"
        default: "dt\(dtype.size)"
        }
    }

    enum Pass: Hashable {
        case split
        /// The split pass over a bucket's (row, partition) items: the first
        /// bucket allocates the call's partials, later ones write them in place.
        case splitItemsFirst
        case splitItems
        case fused
        case fusedPrep
        case merge
        /// The merge pass ordered behind a fence (bucketed calls).
        case mergeAfter
        case sequential
        case prefill
    }

    /// Queries per prefill threadgroup (16 x GQA rows, three simdgroups at GQA 3).
    static let prefillQueriesPerThreadgroup = 16

    /// `DARKBLOOM_INKLING2_DENSE_PREFILL=0` disables the dense fresh-prompt NAX prefill specialization.
    static let densePrefillEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DENSE_PREFILL", default: true)

    private static let densePrefillValueStagesEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_VALUE_STAGES", default: true)

    struct PrepVariant: Hashable {
        let kvHeads: Int
        let ntot: Int
        let ro: Int
        let so: Int
        let ko: Int
        let vo: Int
        let kdo: Int
        let vdo: Int
        let isFull: Bool
        let referenceRounding: Bool
        let capture: Bool
        let qScaleDType: DType
        let rScaleDType: DType
        /// Output-gate column offset in `prod` (`OGATE`/`OGO`), or -1 for the ungated store.
        var gateOffset: Int = -1
        /// Direct W3 pair-layout output store (`PPACK`) for zero-shuffle `oProj`.
        var prepackOProj: Bool = false
        /// Zero selects the general program. Direct prefix/sliding prep has one sequence,
        /// so products.dim(0) is exactly this query count (2...4).
        var directPrefixLength: Int = 0
        /// Compile-time ring table length for sliding-window decode (`end > window`), 0 when inactive.
        var directSlidingTlen: Int = 0
        /// Compile-time sliding window size (`plan.window`) when `directSlidingTlen > 0`, 0 otherwise.
        var directSlidingWindow: Int = 0
        /// All positions fit the relative projection. Part of the launch key.
        var shortPrefix: Bool = false
    }

    /// Everything a kernel's source and template depend on.
    struct Variant: Hashable {
        let dtype: DType
        let headDim: Int
        let gqa: Int
        let qpt: Int
        /// 0 for slabs, else the number of segment buffers bound.
        let storageBindings: Int
        let tokenMajor: Bool
        let extent: Int
        let relativeWidth: Int
        let write: Bool
        /// Simdgroups per block of the split family: 2 take a partition's two
        /// halves in parallel, 1 takes them in order. Same bits.
        var psub: Int = 1
        /// Prefill pass only: fresh prompt contained in its window with full 32-key tiles.
        var densePrefill: Bool = false
        /// The fused kernel takes a batch-1 verify window's row limit (`deadTile`).
        var rowLimited: Bool = false
        /// Fuse output-gate sigmoid into prefill/sequential epilogue.
        var hasGate: Bool = false
        /// Use vectorized `bfloat4` + `sigmoidTable` LUT for prefill fused output gate.
        var hasGateLut: Bool = false
        /// All-register `REG_NF=8, STAGE_NF=0` + pipelined `Q*K^T`/`P*V` prefill attention.
        var prefillReg8: Bool = false
        var combinePrefillValueStages: Bool = false
        /// Dense r8 prefill: the `prefillAttnGrid` bits applied to its source.
        var prefillGrid: Int = 0
        /// Dense r8 prefill: the W21 relative-bias ring (`prefillSource(ringBias:)`).
        var ringBias: Bool = false
        var u4Opt: Int = 0
        var prep: PrepVariant? = nil

        /// The merge pass also uses the split8 writer's sibling bounds.
        var mergeVariant: Variant {
            Variant(
                dtype: dtype, headDim: headDim, gqa: 1, qpt: 1, storageBindings: 0,
                tokenMajor: tokenMajor, extent: 0, relativeWidth: 0, write: false,
                psub: psub == 8 ? 8 : 1)
        }

        var blocks: Int { (qpt * gqa + 7) / 8 }
        /// Simdgroups of a prefill threadgroup: 1 SG/TG (32 threads) maximizes M5 Max TG-SRAM occupancy.
        var prefillSimdgroups: Int { 1 }

        func template(pass: Pass) -> [(String, any KernelTemplateArg)] {
            if pass == .merge || pass == .mergeAfter {
                return [
                    ("T", dtype), ("D", headDim), ("PTOK", partitionTokens), ("TM", tokenMajor),
                    ("SIBLING_TILE", psub == 8),
                ]
            }
            if pass == .prefill {
                return [
                    ("T", dtype), ("D", headDim), ("S", pageSize), ("GQA", gqa), ("QPT", qpt),
                    ("NS", prefillSimdgroups), ("REL", extent), ("DREL", relativeWidth),
                    ("BIAS", 1), ("HAS_WRITE", write), ("TM", tokenMajor),
                    ("DENSE_PREFILL", densePrefill), ("PREFILL_REG8", prefillReg8),
                ]
            }
            if pass == .fusedPrep, let p = prep {
                var tmpl: [(String, any KernelTemplateArg)] = [
                    ("T", dtype), ("D", headDim), ("S", pageSize), ("GQA", gqa), ("KVH", p.kvHeads),
                    ("QPT", qpt), ("PTOK", partitionTokens), ("REL", extent),
                    ("DREL", relativeWidth),
                    ("BIAS", 1), ("HAS_WRITE", write), ("FUSED_PARTS", fusedMaximumPartitions),
                    ("NTOT", p.ntot), ("QO", 0), ("RO", p.ro), ("SO", p.so), ("KO", p.ko),
                    ("VO", p.vo),
                    ("KDO", p.kdo), ("VDO", p.vdo), ("FULL", p.isFull), ("RR", p.referenceRounding),
                    ("CAP", p.capture), ("OGATE", p.gateOffset >= 0), ("OGO", max(0, p.gateOffset)),
                    ("PPACK", p.prepackOProj), ("U4_OPT", u4Opt),
                ]
                if p.directSlidingTlen > 0 {
                    tmpl.append(("TLEN", p.directSlidingTlen))
                    tmpl.append(("WIN", p.directSlidingWindow))
                }
                return tmpl
            }
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("D", headDim), ("S", pageSize), ("GQA", gqa), ("QPT", qpt),
                ("NB", blocks), ("PTOK", partitionTokens), ("REL", extent),
                ("DREL", relativeWidth), ("BIAS", 1), ("HAS_WRITE", write), ("TM", tokenMajor),
            ]
            if pass == .fused { template.append(("FUSED_PARTS", fusedMaximumPartitions)) }
            if pass != .sequential { template.append(("PSUB", psub)) }
            if psub == 8
                && (pass == .fused || pass == .split || pass == .splitItemsFirst
                    || pass == .splitItems)
            {
                template.append(("U4_OPT", u4Opt))
            }
            return template
        }

        /// Kernel name; the template arguments make each instantiation unique.
        func name(pass: Pass) -> String {
            let storage = storageBindings == 0 ? "slab" : "seg\(storageBindings)"
            switch pass {
            case .merge, .mergeAfter:
                return "inkling2_paged_\(pass)_\(dtypeName(dtype))_d\(headDim)_"
                    + (tokenMajor ? "tm" : "hm") + (psub == 8 ? "_sib" : "")
            case .fusedPrep:
                let p = prep!
                let prefix =
                    (p.directSlidingTlen > 0
                        ? "_slide\(p.directSlidingTlen)_w\(p.directSlidingWindow)_L\(p.directPrefixLength)"
                        : (p.directPrefixLength > 0 ? "_prefixL\(p.directPrefixLength)" : ""))
                    + (p.shortPrefix ? "_mask" : "")
                return
                    "inkling2_paged_fusedprep_\(dtypeName(dtype))_d\(headDim)_g\(gqa)_k\(p.kvHeads)_q\(qpt)_"
                    + "\(storage)_\(p.isFull ? "full" : "swa")_n\(p.ntot)"
                    + (write ? "_w" : "") + (p.capture ? "_cap" : "")
                    + (p.referenceRounding ? "_rr" : "")
                    + (rowLimited ? "_lr" : "")
                    + "_\(dtypeName(p.qScaleDType))_\(dtypeName(p.rScaleDType))"
                    + (p.gateOffset >= 0 ? "_og\(p.gateOffset)" : "")
                    + (p.prepackOProj ? "_pp" : "")
                    + (u4Opt != 0 ? "_u\(u4Opt)" : "")
                    + prefix
            case .split, .splitItemsFirst, .splitItems, .fused, .sequential, .prefill:
                return "inkling2_paged_\(pass)_\(dtypeName(dtype))_d\(headDim)_g\(gqa)_q\(qpt)_"
                    + "\(storage)_\(tokenMajor ? "tm" : "hm")" + (write ? "_write" : "")
                    + (psub > 1 ? "_p\(psub)" : "")
                    + (densePrefill ? "_dense" : "") + (rowLimited ? "_lr" : "")
                    + (hasGate ? (hasGateLut ? "_oglut" : "_og") : "")
                    + (prefillReg8 ? (ringBias ? "_r8_rb40" : "_r8") : "")
                    + (combinePrefillValueStages ? "_pv_stage" : "")
                    + (prefillGrid & 1 != 0 ? "_qb" : "") + (prefillGrid & 2 != 0 ? "_ve" : "")
                    + (u4Opt != 0 ? "_u\(u4Opt)" : "")
            }
        }
    }

    /// Input names and page accessor of a storage binding count (0: slabs);
    /// `mapped`: entries are page ids, located through the bindings' `segrange`.
    static func storageBinding(_ count: Int, mapped: Bool = false)
        -> (names: [String], declaration: String)
    {
        guard count > 0 else {
            return (
                ["kcache", "vcache"],
                "const ink2::SlabPages<T> pages{kcache, vcache, (size_t)KVH * S * D};"
            )
        }
        let names = (0 ..< count).map { "seg\($0)" }
        if mapped {
            return (
                names + ["segoff"],
                "const ink2::RangedSegmentPages<T, \(count)> pages{{"
                    + "\(names.joined(separator: ", "))}, segoff, segrange, (size_t)KVH * S * D};"
            )
        }
        return (
            names + ["segoff"],
            "const ink2::SegmentPages<T, \(count)> pages{{\(names.joined(separator: ", "))}, "
                + "segoff, (size_t)KVH * S * D};"
        )
    }

    /// The split core's row, partition and row count: from the grid, or from
    /// a bucket's (row, partition) items.
    static let gridItems = """
        const int b = threadgroup_position_in_grid.y;
        const int z = threadgroup_position_in_grid.z;
        const int maxparts = threadgroups_per_grid.z;
        const int nrows = threadgroups_per_grid.y;
        """
    static let bucketItems = """
        const int b = items[2 * threadgroup_position_in_grid.y];
        const int z = items[2 * threadgroup_position_in_grid.y + 1];
        const int maxparts = rowinfo[5];
        const int nrows = rowinfo[6];
        """

    /// Compiled kernels by name.
    final class KernelCache: @unchecked Sendable {
        private let lock = OSAllocatedUnfairLock()
        private var kernels: [String: MLXFast.MLXFastKernel] = [:]

        /// Kernels built so far (one Metal library each): tests check that a
        /// workload compiles nothing new after its warm-up.
        var count: Int { lock.withLock { kernels.count } }

        func kernel(_ pass: Pass, _ variant: Variant) -> MLXFast.MLXFastKernel {
            let name = variant.name(pass: pass)
            return lock.withLock {
                if let made = kernels[name] { return made }
                let made: MLXFast.MLXFastKernel
                switch pass {
                case .fusedPrep:
                    let binding = storageBinding(variant.storageBindings, mapped: false)
                    let pageInputs = binding.names.filter { $0 != "segoff" }
                    let extra = ["counters", "work"] + (variant.rowLimited ? ["liveRows"] : [])
                    made = MLXFast.metalKernel(
                        name: name,
                        inputNames: ["proj", "prod", "qs", "rsc", "kw", "vw", "convPrev", "prm"]
                            + binding.names + ["tables", "rowinfo", "wfence"] + extra,
                        outputNames: ["out", "fence", "cn"],
                        source: Inkling2PagedAttentionMetal.fusedPrepBodyCS(
                            bits: variant.u4Opt >> 8,
                            directPrefixLength: variant.prep?.directPrefixLength ?? 0,
                            directSliding: (variant.prep?.directSlidingTlen ?? 0) > 0,
                            shortPrefix: variant.prep?.shortPrefix == true
                        )
                        .replacingOccurrences(of: "PAGES_DECL", with: binding.declaration)
                        .replacingOccurrences(
                            of: "LIVE_CAP_EXPR",
                            with: variant.rowLimited ? "max(1, int(liveRows[0]))" : "(1 << 20)"),
                        header: Inkling2PagedAttentionMetal.header
                            + (variant.prep?.shortPrefix == true
                                ? Inkling2PagedAttentionMetal.shortPrefixHeader
                                : Inkling2PagedAttentionMetal.fusedPrepHeader),
                        mutableInputs: (variant.write ? pageInputs : []) + ["counters", "work"])
                case .split, .splitItemsFirst, .splitItems, .fused, .sequential, .prefill:
                    let items = pass == .splitItemsFirst || pass == .splitItems
                    let binding = storageBinding(variant.storageBindings, mapped: items)
                    let body: String
                    switch pass {
                    case .split, .splitItemsFirst, .splitItems:
                        body =
                            variant.psub == 8
                            ? Inkling2PagedAttentionMetal.split8Body
                            : Inkling2PagedAttentionMetal.splitBody
                    case .fused:
                        body =
                            variant.psub == 8
                            ? Inkling2PagedAttentionMetal.fused8Body
                            : Inkling2PagedAttentionMetal.fusedBody
                    case .prefill:
                        let record = Inkling2PagedAttentionMetal.prefillSource(
                            combineValueStages: variant.combinePrefillValueStages,
                            ringBias: variant.ringBias)
                        body =
                            Inkling2PagedAttentionMetal.prefillGridSource(
                                record, bits: variant.prefillGrid) ?? record
                    default:
                        body =
                            variant.psub == 8
                            ? Inkling2PagedAttentionMetal.sequential8Body
                            : Inkling2PagedAttentionMetal.sequentialBody
                    }
                    let pageInputs = binding.names.filter { $0 != "segoff" }
                    // Inputs after the tables, those the kernel writes in place,
                    // and the outputs.
                    let extra: [String]
                    let workspace: [String]
                    let outputs: [String]
                    switch pass {
                    case .fused:
                        (extra, workspace, outputs) = (
                            ["counters", "work"] + (variant.rowLimited ? ["liveRows"] : []),
                            ["counters", "work"], ["out", "fence"]
                        )
                    case .split: (extra, workspace, outputs) = ([], [], ["partials", "fence"])
                    case .splitItemsFirst:
                        (extra, workspace, outputs) = (
                            ["items", "segrange"], [], ["partials", "fence"]
                        )
                    case .splitItems:
                        (extra, workspace, outputs) = (
                            ["items", "segrange", "partials"], ["partials"], ["fence"]
                        )
                    default: (extra, workspace, outputs) = ([], [], ["out", "fence"])
                    }
                    // The split pass never reads the sinks (the merge applies them).
                    let perQuery =
                        pass == .split || items
                        ? ["q", "rel", "proj", "knew", "vnew"]
                        : ["q", "rel", "proj", "sinks", "knew", "vnew"]
                    let extraGate: [String]
                    if variant.hasGate && (pass == .prefill || pass == .sequential) {
                        extraGate = variant.hasGateLut ? ["ogate", "sigLut"] : ["ogate"]
                    } else {
                        extraGate = []
                    }
                    let prefillGateCode: String
                    let seqGateCode: String
                    let seq8GateCode: String
                    if variant.hasGate {
                        if variant.hasGateLut {
                            prefillGateCode = """
                                const device T* gptr = ogate + int64_t(b) * ogate_strides[0] + int64_t(ir) * ogate_strides[1] + hr * D + c * 16 + fc.x;
                                const vec<T, 4> gv = ((reinterpret_cast<ulong>(gptr) & 7ul) == 0ul)
                                    ? *reinterpret_cast<const device vec<T, 4>*>(gptr)
                                    : vec<T, 4>(gptr[0], gptr[1], gptr[2], gptr[3]);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) {
                                    ov[e] = static_cast<T>(static_cast<float>(ov[e]) * sigLut[as_type<ushort>(gv[e])]);
                                }
                                """
                        } else {
                            prefillGateCode = """
                                const device T* gptr = ogate + int64_t(b) * ogate_strides[0] + int64_t(ir) * ogate_strides[1] + hr * D + c * 16 + fc.x;
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) {
                                    const float gv = static_cast<float>(gptr[e]);
                                    const float sg = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
                                    ov[e] = static_cast<T>(static_cast<float>(ov[e]) * (gv < 0.0f ? sg : 1.0f - sg));
                                }
                                """
                        }
                        seqGateCode = """
                            const device T* gptr = ogate + int64_t(b) * ogate_strides[0] + int64_t(i) * ogate_strides[1] + h * D + c * 8 + fc.x;
                            const float g0 = static_cast<float>(gptr[0]), s0 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g0)));
                            const float g1 = static_cast<float>(gptr[1]), s1 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g1)));
                            orow[c * 8 + fc.x] = static_cast<T>(static_cast<float>(static_cast<T>(ink2::finish_value(ro[c * 2], f))) * (g0 < 0.0f ? s0 : 1.0f - s0));
                            orow[c * 8 + fc.x + 1] = static_cast<T>(static_cast<float>(static_cast<T>(ink2::finish_value(ro[c * 2 + 1], f))) * (g1 < 0.0f ? s1 : 1.0f - s1));
                            """
                        seq8GateCode = """
                            const device T* gptr = ogate + int64_t(b) * ogate_strides[0] + int64_t(qi_row) * ogate_strides[1] + qh_row * D + (c_base + ci) * 8 + fc.x;
                            const float g0 = static_cast<float>(gptr[0]), s0 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g0)));
                            const float g1 = static_cast<float>(gptr[1]), s1 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g1)));
                            *reinterpret_cast<device vec<T, 2>*>(orow + (c_base + ci) * 8 + fc.x) = vec<T, 2>(
                                static_cast<T>(static_cast<float>(static_cast<T>(ink2::finish_value(rv.x, f))) * (g0 < 0.0f ? s0 : 1.0f - s0)),
                                static_cast<T>(static_cast<float>(static_cast<T>(ink2::finish_value(rv.y, f))) * (g1 < 0.0f ? s1 : 1.0f - s1)));
                            """
                    } else {
                        prefillGateCode = ""
                        seqGateCode = """
                            orow[c * 8 + fc.x] = T(ink2::finish_value(ro[c * 2], f));
                            orow[c * 8 + fc.x + 1] = T(ink2::finish_value(ro[c * 2 + 1], f));
                            """
                        seq8GateCode = """
                            *reinterpret_cast<device vec<T, 2>*>(orow + (c_base + ci) * 8 + fc.x) =
                                vec<T, 2>(T(ink2::finish_value(rv.x, f)), T(ink2::finish_value(rv.y, f)));
                            """
                    }
                    let kernelSource =
                        body
                        .replacingOccurrences(of: "PAGES_DECL", with: binding.declaration)
                        .replacingOccurrences(
                            of: "ITEM_DECL", with: items ? bucketItems : gridItems
                        )
                        .replacingOccurrences(
                            of: "DEAD_TILE",
                            with: (pass == .fused && variant.rowLimited)
                                ? Inkling2PagedAttentionMetal.deadTile : ""
                        )
                        .replacingOccurrences(of: "PREFILL_OGATE_EPILOGUE", with: prefillGateCode)
                        .replacingOccurrences(of: "SEQ8_OGATE_EPILOGUE", with: seq8GateCode)
                        .replacingOccurrences(of: "SEQ_OGATE_EPILOGUE", with: seqGateCode)
                    made = MLXFast.metalKernel(
                        name: name,
                        inputNames: perQuery + binding.names
                            + ["tables", "rowinfo", "wfence"] + extra + extraGate,
                        outputNames: outputs,
                        source: kernelSource,
                        header: Inkling2PagedAttentionMetal.header
                            + (pass == .prefill ? Inkling2PagedAttentionMetal.prefillHeader : ""),
                        mutableInputs: (variant.write ? pageInputs : []) + workspace)
                case .merge, .mergeAfter:
                    // `wfence` only orders the merge behind a bucketed call's
                    // split dispatches, which write the partials in place.
                    made = MLXFast.metalKernel(
                        name: name,
                        inputNames: ["partials", "rowinfo", "sinks"]
                            + (pass == .mergeAfter ? ["wfence"] : []),
                        outputNames: ["out"], source: Inkling2PagedAttentionMetal.mergeBody,
                        header: Inkling2PagedAttentionMetal.header)
                }
                kernels[name] = made
                return made
            }
        }
    }

    static let kernels = KernelCache()

    /// A launch's kernel, template, grid and output shapes.
    struct LaunchKey: Hashable {
        let pass: Pass
        let variant: Variant
        let b: Int
        let l: Int
        let heads: Int
        let parts: Int
    }

    /// Prepared launches: the template, grid and outputs of a call shape are
    /// bound once, so a call only passes its inputs.
    final class LaunchCache: @unchecked Sendable {
        private let lock = OSAllocatedUnfairLock()
        private var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        /// Shapes grow with batch composition and context; start over rather
        /// than keep every one.
        static let capacity = 4096
        /// `DARKBLOOM_INKLING2_NEW_LAUNCH_MRU=0` disables the most-recent-launch
        /// ring: decode alternates a few keys per layer kind, so a field-wise `==`
        /// against them skips SipHash over the whole `Variant` on almost every call.
        static let mruEnabled = Inkling2Env.bool(
            "DARKBLOOM_INKLING2_NEW_LAUNCH_MRU", default: true)
        static let mruSlots = 8
        private var mruKeys: [LaunchKey] = []
        private var mruLaunches: [MLXFast.MLXFastKernel.Launch] = []
        private var mruNext = 0

        /// Caller holds `lock`. Returns the ring hit for `key`, if any.
        private func mruLookup(_ key: LaunchKey) -> MLXFast.MLXFastKernel.Launch? {
            // Reject other query shapes and layer types before comparing the full variant.
            // These fields are a filter only. A hit always requires the complete launch key.
            let full = key.variant.prep?.isFull
            let capture = key.variant.prep?.capture
            for i in mruKeys.indices {
                if mruKeys[i].l == key.l && mruKeys[i].parts == key.parts
                    && mruKeys[i].variant.prep?.isFull == full
                    && mruKeys[i].variant.prep?.capture == capture
                    && mruKeys[i] == key
                {
                    return mruLaunches[i]
                }
            }
            return nil
        }

        /// Caller holds `lock`. Records `key -> made`, replacing the oldest slot when full.
        private func mruInsert(_ key: LaunchKey, _ made: MLXFast.MLXFastKernel.Launch) {
            if mruKeys.count < Self.mruSlots {
                mruKeys.append(key)
                mruLaunches.append(made)
            } else {
                mruKeys[mruNext] = key
                mruLaunches[mruNext] = made
                mruNext = (mruNext + 1) % Self.mruSlots
            }
        }

        func launch(
            _ key: LaunchKey,
            _ prepare: (MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch
        ) -> MLXFast.MLXFastKernel.Launch {
            let mru = Self.mruEnabled
            if let made = lock.withLock({ () -> MLXFast.MLXFastKernel.Launch? in
                if mru, let hit = mruLookup(key) { return hit }
                guard let made = launches[key] else { return nil }
                if mru { mruInsert(key, made) }
                return made
            }) {
                return made
            }
            let made = prepare(kernels.kernel(key.pass, key.variant))
            lock.withLock {
                if launches.count >= Self.capacity {
                    launches.removeAll(keepingCapacity: true)
                    mruKeys.removeAll(keepingCapacity: true)
                    mruLaunches.removeAll(keepingCapacity: true)
                    mruNext = 0
                }
                launches[key] = made
                if mru { mruInsert(key, made) }
            }
            return made
        }
    }

    static let launches = LaunchCache()

    /// Device copies of segment value offsets: a pool's segments keep their
    /// sizes, so calls reuse a handful of these.
    final class SegmentOffsets: @unchecked Sendable {
        private struct SingleKey: Hashable {
            let offset: Int64
            let bindings: Int
        }
        private let lock = OSAllocatedUnfairLock()
        private var arrays: [[Int64]: MLXArray] = [:]
        private var singles: [SingleKey: MLXArray] = [:]

        func singleArray(_ offset: Int64, bindings: Int) -> MLXArray {
            let key = SingleKey(offset: offset, bindings: bindings)
            return lock.withLockUnchecked {
                if let made = singles[key] { return made }
                if singles.count >= 64 { singles.removeAll(keepingCapacity: true) }
                var flat = [Int64](repeating: 0, count: max(8, bindings))
                for i in 0 ..< bindings { flat[i] = offset }
                let made = MLXArray(flat)
                singles[key] = made
                return made
            }
        }

        func array(_ offsets: [Int64]) -> MLXArray {
            lock.withLockUnchecked {
                if let made = arrays[offsets] { return made }
                if arrays.count >= 64 { arrays.removeAll(keepingCapacity: true) }
                let made = MLXArray(offsets)
                arrays[offsets] = made
                return made
            }
        }
    }

    static let segmentOffsets = SegmentOffsets()
}
