// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXLMCommon
#if canImport(os)
import os
#else
private typealias OSAllocatedUnfairLock = LinuxMutex
#endif

/// The CBv2 attention core on `Inkling2PagedAttention`: the step's tokens and
/// the slot's pages go to the paged kernel, which also writes decode and
/// verification tokens into their pages. Every query runs the kernel's one
/// arithmetic, so decode, verification and prefill rows agree bit for bit and
/// no row depends on its batch.
///
/// One core serves every engine on a loaded model, and engines build their
/// steps on their own threads: the core's mutable state (plans, bucketing) is
/// behind `lock`. The kernel, launch and segment-offset caches it calls into
/// have their own locks.
public final class Inkling2KernelAttentionCore: Inkling2PagedAttentionCore, @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock()
    /// Plans of the current step, keyed by engine (the layer caches' pool) and
    /// row geometry: one engine's 48 slot calls of a step share two (sliding
    /// and full). A plan is immutable once stored, but its fused workspace is
    /// device scratch its calls reuse one after another; that order holds
    /// within one engine (each call depends on the one before) and not across
    /// engines, so engines never share a plan. Guarded by `lock`.
    private var plans: [PlanKey: Inkling2PagedAttention.Plan] = [:]
    private var lastSingleSliding: (SinglePlanKey, Inkling2PagedAttention.Plan)?
    private var lastSingleFull: (SinglePlanKey, Inkling2PagedAttention.Plan)?
    /// Persistent per-(engine, windowKind) fused workspaces so incrementing
    /// `queryStart` across decode steps never reallocates or re-zeros buffers.
    private struct WorkspaceKey: Hashable {
        let engine: ObjectIdentifier
        let isFull: Bool
    }
    private var workspaces: [WorkspaceKey: Inkling2PagedAttention.FusedWorkspace] = [:]
    /// Live plans kept: two per engine per step, so a few engines fit.
    static let planCapacity = 16

    private struct SinglePlanKey: Equatable {
        let engine: ObjectIdentifier
        let queryStart: Int
        let base: Int
        let tableLength: Int
        let queries: Int
        let window: Int?
        let scale: Float
        let siblingFlag: ObjectIdentifier?
    }

    private struct PlanKey: Hashable {
        let engine: ObjectIdentifier
        let rows: [CBv2ModelAttentionPages.Row]
        let queries: Int
        let window: Int?
        let scale: Float
    }

    /// Guarded by `lock`.
    private var bucketingSetting: CBv2ModelAttentionBucketing? =
        Inkling2KernelAttentionCore.defaultBucketing
    /// Segment bucketing of decode and verification calls; nil reads a
    /// gathered copy instead (tests and benchmarks compare the two).
    var bucketing: CBv2ModelAttentionBucketing? {
        get { lock.withLock { bucketingSetting } }
        set { lock.withLock { bucketingSetting = newValue } }
    }

    public init() {}

    public func attend(
        slot: Int, cache: any CBv2AttendingLayerCache, rowOffsets: [Int],
        _ inputs: Inkling2AttentionInputs
    ) -> MLXArray {
        guard let paged = cache as? PagedLayerCache else {
            preconditionFailure("Inkling2 slot \(slot): the paged kernel needs a PagedLayerCache")
        }
        let (b, l) = (inputs.queries.dim(0), inputs.queries.dim(2))
        let kvL = inputs.keys.dim(2)
        let tailOnly = l < kvL
        let width = inputs.queries.dim(1) * inputs.queries.dim(3)
        let attendKeysHead: MLXArray
        let attendValuesHead: MLXArray
        if tailOnly {
            let prefixL = kvL - l
            let kPrefix = inputs.keys[0..., 0..., 0 ..< prefixL, 0...]
            let vPrefix = inputs.values[0..., 0..., 0 ..< prefixL, 0...]
            guard
                paged.attendWithModelKernel(
                    keys: kPrefix, values: vPrefix, fusedWriteTokens: 0, bucketing: nil
                ) { pages in
                    (MLXArray(Int32(0)), pages.writeFence)
                } != nil
            else {
                return MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
            }
            attendKeysHead = inputs.keys[0..., 0..., prefixL..., 0...]
            attendValuesHead = inputs.values[0..., 0..., prefixL..., 0...]
        } else {
            attendKeysHead = inputs.keys
            attendValuesHead = inputs.values
        }
        // The call site builds head-major views of token-major tensors;
        // transposing back gives the original buffers, with no copy.
        let queries = inputs.queries.transposed(0, 2, 1, 3)
        let keys = attendKeysHead.transposed(0, 2, 1, 3)
        let values = attendValuesHead.transposed(0, 2, 1, 3)
        let sinks = inputs.sinks.transposed(0, 2, 1)
        let effectivePrefill = inputs.isPrefill && !tailOnly
        // A prompt chunk writes through the cache, so its kernel is known here.
        let prefillKernel =
            Self.kernel(
                queries: l, prefill: effectivePrefill, writes: false, dtype: keys.dtype,
                headDim: keys.dim(3), relativeWidth: inputs.relativeProjection.dim(0),
                window: inputs.window) == .prefill
        let bucketing = bucketing
        let engine = paged.poolIdentity
        let output = paged.attendWithModelKernel(
            keys: attendKeysHead, values: attendValuesHead,
            // Prompt chunks with the M5 NAX prefill kernel fuse the KV write (the
            // NAX prefill kernel reads new tokens directly from `knew`/`vnew`).
            // On M1-M4 (`!prefillKernel`), prefill runs `.sequential`, which reads
            // all positions from the paged cache, so `PagedLayerCache` must scatter
            // the prompt chunk before attention runs (`fusedWriteTokens: 0`).
            fusedWriteTokens: effectivePrefill
                ? (prefillKernel ? l : 0)
                : Inkling2PagedAttention.splitMaximumQueries,
            bucketing: prefillKernel ? nil : bucketing
        ) { pages in
            precondition(pages.window == inputs.window, "Inkling2 slot \(slot): window mismatch")
            let plan = self.plan(
                engine: engine, pages.rows, queries: l, window: pages.window,
                scale: inputs.scale)
            let cache: Inkling2PagedAttention.PagedKV
            switch pages.storage {
            case .slab(let k, let v):
                cache = .init(
                    keys: k, values: v, tables: pages.tables, writeFence: pages.writeFence)
            case .segments(let segments):
                cache = .init(
                    segments: segments, tables: pages.tables, writeFence: pages.writeFence)
            case .segmentBuckets(let buckets):
                cache = .init(
                    buckets: buckets.map {
                        .init(
                            segments: $0.segments, ranges: $0.ranges, items: $0.items,
                            itemCount: $0.itemCount)
                    }, tables: pages.tables, writeFence: pages.writeFence)
            }
            let result = Inkling2PagedAttention.attend(
                queries: queries, newKeys: keys, newValues: values,
                relativeStates: inputs.relativeStates, proj: inputs.relativeProjection,
                sinks: sinks, cache: cache, plan: plan, write: pages.writesTokens,
                layout: .tokenMajor,
                kernel: Self.kernel(
                    queries: l, prefill: effectivePrefill, writes: pages.writesTokens,
                    dtype: keys.dtype, headDim: keys.dim(3),
                    relativeWidth: inputs.relativeProjection.dim(0), window: pages.window),
                // Bound (unlimited outside row-limited rounds) for every batch-1 window, so
                // one pipeline serves both.
                liveRows: b == 1 && l > 1 ? Inkling2RowSkip.current : nil,
                outputGate: tailOnly ? nil : inputs.outputGate)
            inputs.outputGateApplied?.value = result.outputGateApplied
            return (result.output, result.writeFence)
        }
        return output ?? MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
    }

    /// Fused `attentionPrep` + `fused8Body` path for decode/verify steps (`L <= 4`, `KS == 4`).
    /// Falls back transparently to `fallback()` if any cache/segment/partition constraint applies.
    func attendFusedPrep(
        slot: Int, cache: any CBv2AttendingLayerCache,
        batch b: Int, queries l: Int, queryHeads: Int, kvHeads: Int, headDim: Int, dtype: DType,
        window: Int?, scale: Float, relativeProjection: MLXArray,
        prep: Inkling2PagedAttention.FusedPrepInputs,
        fallback: () -> (inputs: Inkling2AttentionInputs, convState: MLXArray)
    ) -> (output: MLXArray, convState: MLXArray, gated: Bool, prepacked: Bool) {
        guard let paged = cache as? PagedLayerCache else {
            preconditionFailure("Inkling2 slot \(slot): the paged kernel needs a PagedLayerCache")
        }
        let width = queryHeads * headDim
        let engine = paged.poolIdentity
        let bucketing = bucketing
        var fallbackCache: (inputs: Inkling2AttentionInputs, convState: MLXArray)?
        var convResult: MLXArray?
        var gated = false
        var prepacked = false
        func materializedFallback() -> (inputs: Inkling2AttentionInputs, convState: MLXArray) {
            if let cached = fallbackCache { return cached }
            let made = fallback()
            fallbackCache = made
            return made
        }
        let fallbackKV: () -> (keys: MLXArray, values: MLXArray) = {
            let fb = materializedFallback()
            return (fb.inputs.keys, fb.inputs.values)
        }
        let output = paged.attendWithModelKernel(
            queries: l, batch: b, kvHeads: kvHeads, headDim: headDim, dtype: dtype,
            boundaryArrays: [prep.products, prep.convPrev],
            fusedWriteTokens: Inkling2PagedAttention.splitMaximumQueries,
            bucketing: bucketing,
            fallbackKV: fallbackKV
        ) { pages in
            precondition(pages.window == window, "Inkling2 slot \(slot): window mismatch")
            let plan = self.plan(
                engine: engine, pages.rows, queries: l, window: pages.window, scale: scale)
            let pagedKV: Inkling2PagedAttention.PagedKV
            switch pages.storage {
            case .slab(let k, let v):
                pagedKV = .init(
                    keys: k, values: v, tables: pages.tables, writeFence: pages.writeFence)
            case .segments(let segments):
                pagedKV = .init(
                    segments: segments, tables: pages.tables, writeFence: pages.writeFence)
            case .segmentBuckets(let buckets):
                pagedKV = .init(
                    buckets: buckets.map {
                        .init(
                            segments: $0.segments, ranges: $0.ranges, items: $0.items,
                            itemCount: $0.itemCount)
                    }, tables: pages.tables, writeFence: pages.writeFence)
            }
            let lr: MLXArray? = b == 1 && l > 1 ? Inkling2RowSkip.current : nil
            if pages.writesTokens,
                let fused = Inkling2PagedAttention.attendFusedPrep(
                    prep: prep, proj: relativeProjection, queryHeads: queryHeads, kvHeads: kvHeads,
                    headDim: headDim, cache: pagedKV, plan: plan, write: true, liveRows: lr)
            {
                convResult = fused.convState
                gated = fused.outputGateApplied
                prepacked = fused.oProjPrepacked
                return (fused.output, fused.writeFence)
            }
            let fb = materializedFallback()
            convResult = fb.convState
            let queries = fb.inputs.queries.transposed(0, 2, 1, 3)
            let keys = fb.inputs.keys.transposed(0, 2, 1, 3)
            let values = fb.inputs.values.transposed(0, 2, 1, 3)
            let sinks = fb.inputs.sinks.transposed(0, 2, 1)
            let result = Inkling2PagedAttention.attend(
                queries: queries, newKeys: keys, newValues: values,
                relativeStates: fb.inputs.relativeStates, proj: relativeProjection,
                sinks: sinks, cache: pagedKV, plan: plan, write: pages.writesTokens,
                layout: .tokenMajor,
                kernel: Self.kernel(
                    queries: l, prefill: false, writes: pages.writesTokens,
                    dtype: dtype, headDim: headDim,
                    relativeWidth: relativeProjection.dim(0), window: pages.window),
                liveRows: lr)
            return (result.output, result.writeFence)
        }
        let finalOut = output ?? MLXArray.zeros([b, l, width], dtype: dtype)
        let finalConv = convResult ?? materializedFallback().convState
        return (finalOut, finalConv, gated && output != nil, prepacked && output != nil)
    }

    /// Prefill chunks run on the neural accelerators when the GPU has them:
    /// every prompt chunk (`isPrefill`, any length), and, for callers that do
    /// not set the flag, any call longer than a verification window
    /// (`splitMaximumQueries`). Decode steps and verify windows keep the
    /// decode arithmetic. Other K/V dtypes and shapes (FP32 test models) keep
    /// the decode kernels.
    static func kernel(
        queries: Int, prefill: Bool = false, writes: Bool, dtype: DType, headDim: Int,
        relativeWidth: Int, window: Int?
    ) -> Inkling2PagedAttention.Kernel {
        let accelerated =
            Inkling2PagedAttention.neuralAcceleratorsAvailable
            && (dtype == .bfloat16 || dtype == .float16) && headDim % 32 == 0
            && relativeWidth <= 16 && (window == nil || slidingPrefillOnAccelerators)
        return accelerated && (prefill || queries > Inkling2PagedAttention.splitMaximumQueries)
            ? .prefill : .automatic
    }

    /// Calls over more segments than one dispatch binds run one split
    /// dispatch per bucket of at most `maximumBucketSegments` segments (same
    /// partitions, same bits) instead of reading a gathered copy.
    static let defaultBucketing = CBv2ModelAttentionBucketing(
        partitionTokens: Inkling2PagedAttention.partitionTokens,
        maximumQueries: Inkling2PagedAttention.splitMaximumQueries,
        maximumSegments: Inkling2PagedAttention.maximumBucketSegments)

    /// Sliding layers' prefill on the accelerators too (their 1,024-key window
    /// needs the relative bias on every tile).
    static let slidingPrefillOnAccelerators = true

    private func plan(
        engine: ObjectIdentifier, _ rows: [CBv2ModelAttentionPages.Row], queries: Int,
        window: Int?, scale: Float
    ) -> Inkling2PagedAttention.Plan {
        let isFull = window == nil
        let wsKey = WorkspaceKey(engine: engine, isFull: isFull)
        if rows.count == 1 {
            let r0 = rows[0]
            let sib: MLXArray? =
                (queries == 3 || queries == 4) ? Inkling2SiblingVerify.current : nil
            let sKey = SinglePlanKey(
                engine: engine, queryStart: r0.queryStart, base: r0.base,
                tableLength: r0.tableLength, queries: queries, window: window, scale: scale,
                siblingFlag: sib.map(ObjectIdentifier.init))
            let (hit, ws): (Inkling2PagedAttention.Plan?, Inkling2PagedAttention.FusedWorkspace) =
                lock.withLockUnchecked {
                    if isFull, let last = lastSingleFull, last.0 == sKey {
                        return (last.1, last.1.workspace)
                    }
                    if !isFull, let last = lastSingleSliding, last.0 == sKey {
                        return (last.1, last.1.workspace)
                    }
                    if let existing = workspaces[wsKey] { return (nil, existing) }
                    if workspaces.count >= Self.planCapacity {
                        workspaces.removeAll(keepingCapacity: true)
                    }
                    let created = Inkling2PagedAttention.FusedWorkspace()
                    workspaces[wsKey] = created
                    return (nil, created)
                }
            if let hit { return hit }
            let made = Inkling2PagedAttention.Plan(
                rows: [
                    .init(queryStart: r0.queryStart, base: r0.base, tableLength: r0.tableLength)
                ],
                queries: queries, window: window, scale: scale, workspace: ws, siblingFlag: sib)
            return lock.withLockUnchecked {
                if isFull {
                    if let last = lastSingleFull, last.0 == sKey { return last.1 }
                    lastSingleFull = (sKey, made)
                } else {
                    if let last = lastSingleSliding, last.0 == sKey { return last.1 }
                    lastSingleSliding = (sKey, made)
                }
                return made
            }
        }
        let key = PlanKey(
            engine: engine, rows: rows, queries: queries, window: window, scale: scale)
        let (cached, ws): (Inkling2PagedAttention.Plan?, Inkling2PagedAttention.FusedWorkspace) =
            lock.withLockUnchecked {
                if let hit = plans[key] { return (hit, hit.workspace) }
                if let existing = workspaces[wsKey] { return (nil, existing) }
                if workspaces.count >= Self.planCapacity {
                    workspaces.removeAll(keepingCapacity: true)
                }
                let created = Inkling2PagedAttention.FusedWorkspace()
                workspaces[wsKey] = created
                return (nil, created)
            }
        if let cached { return cached }
        // Built outside the lock (it makes the row metadata's device copy); the
        // first plan stored for a key wins, so every call of one key gets that
        // plan and its workspace.
        let made = Inkling2PagedAttention.Plan(
            rows: rows.map {
                .init(queryStart: $0.queryStart, base: $0.base, tableLength: $0.tableLength)
            }, queries: queries, window: window, scale: scale, workspace: ws)
        return lock.withLockUnchecked {
            if let cached = plans[key] { return cached }
            if plans.count >= Self.planCapacity { plans.removeAll(keepingCapacity: true) }
            plans[key] = made
            return made
        }
    }
}
