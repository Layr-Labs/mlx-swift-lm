// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Zero-copy fused write + direct paged exact-vector SDPA + fused output gate
// for single-stream dense Qwen4 full-attention decode and MTP verify windows.
//
// Replaces the 6-launch chain (contiguous values copy, segment KV write,
// covering range gather, segment completion witness, contiguous sdpa_vector,
// and transpose + sigmoidGate) with ONE Metal launch that:
//   1. Performs the single-writer in-place K/V write of the window's L tokens
//      into the single KV segment (race-free: all threadgroups read the newest
//      L tokens from the input K/V tensors directly, never from the freshly
//      written segment slots, and chain `group.writeFence`).
//   2. Reads historical K/V directly from the paged segment using 128-bit
//      `uint4` loads and shift/mask page addressing (`i >> 4`, `i & 15`,
//      `page - bound0`), eliminating the whole-history gather copy and
//      temporary buffer allocation.
//   3. Preserves MLX's `sdpa_vector` one-pass arithmetic expression for
//      expression (`BN = 32` strided key striping, `fast::exp`, `simd_max`,
//      `simd_sum`, `precise::divide`, exact causal bound), while amortizing
//      K/V loads across `HPT = 2` query heads per threadgroup for `L >= 3`
//      and using a 4-bank reduction buffer to cut threadgroup barriers 4x.
//   4. Applies exact `Sigmoid` gating (`out * sigmoid(gate)`) directly in the
//      store epilogue, writing contiguous `[1, L, HQ * D]` output ready for
//      `o_proj`.
//
// Kill switch: `DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA=0` (also `false/no/off`)
// restores the existing `qwen4AttendDense` + `sigmoidGate` path.
//
// Verify windows (2 to 4 rows) take `fastVerifyKernel` once a load-time
// self-check has matched it bit for bit against `verifyKernel`. Every score,
// running max, exponential, sum and output element is the same expression on
// the same operands in the same order. It reads the page table, the gate and
// the newest key before the key loop, issues the key/value loads of `UNR`
// keys before their scores, transposes the partial outputs through a padded
// threadgroup buffer (no bank conflicts) six values per barrier, and sums each
// output dimension over the 32 simdgroups with the butterfly `simd_sum`
// performs (xor 1, 2, 4, 8, 16), exchanged so that lane j < 8 finishes
// dimension j (one divide and gate per lane). Kill switch:
// `DARKBLOOM_QWEN4_QSA_SDPA_FAST=0`.
//
// Given the raw q/k projections (`Qwen4QKPrework`), the same launch also does
// the q/k norm and rope `qwen4_qsa_qk_norm_rope` would do for its own rows
// (that kernel's per-row code; a separate launch otherwise), and one
// threadgroup per kv head writes that head's window keys. Checked at load
// against `qwen4_qsa_qk_norm_rope` + `verifyKernel`. Kill switch:
// `DARKBLOOM_QWEN4_QSA_QK_PREWORK=0`.

import Foundation
import MLX
import MLXFast
import MLXRandom

enum PagedDirectVectorSDPA {
    static let environmentKey = "DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA"
    static let headDim = 256
    static let pageSize = 16
    static let maximumKeys = PagedCausalVectorVerify.maximumKeys

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    static let fastEnvironmentKey = "DARKBLOOM_QWEN4_QSA_SDPA_FAST"
    static let fastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[fastEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// The self-check's verdict per dtype (nil: not checked in this process,
    /// and serving never checks on first use).
    nonisolated(unsafe) private static var fastVerdicts: [DType: Bool] = [:]

    static func fastActive(_ dtype: DType) -> Bool {
        fastEnabled && cacheLock.withLock { fastVerdicts[dtype] == true }
    }

    static let fastMaximumPages: Int32 = 1 << 18

    static let pair8EnvironmentKey = "DARKBLOOM_QWEN4_QSA_PAIR8_SDPA"
    static let pair8Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[pair8EnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes", "force", "auto", "race"].contains(raw)
    }()
    nonisolated(unsafe) private static var pair8Verdicts: [DType: Bool] = [:]

    package static func pair8Active(_ dtype: DType) -> Bool {
        isEnabled && pair8Enabled && cacheLock.withLock { pair8Verdicts[dtype] == true }
    }

    static let preworkRaceEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_QK_PREWORK_RACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes", "force", "auto", "race"].contains(raw)
    }()
    static let preworkMode: String = {
        let raw = (ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_QK_PREWORK"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if preworkRaceEnabled { return raw.isEmpty ? "race" : raw }
        return ["1", "true", "on", "yes"].contains(raw) ? "force" : "0"
    }()
    static let preworkEnabled: Bool = !preworkMode.isEmpty && !["0", "false", "off", "no"].contains(preworkMode)
    nonisolated(unsafe) private static var preworkWidths: [DType: Set<Int>] = [:]

    static func preworkActive(_ dtype: DType, width: Int? = nil) -> Bool {
        guard preworkEnabled else { return false }
        return cacheLock.withLock {
            guard let ws = preworkWidths[dtype] else { return false }
            if let w = width { return ws.contains(w) }
            return !ws.isEmpty
        }
    }

    /// Whether `prework` describes this window's q/k projections in the
    /// layout the fused launch reads.
    static func preworkFits(
        _ prework: Qwen4QKPrework, queries: MLXArray, keys: MLXArray
    ) -> Bool {
        let q = prework.rawQueries
        let k = prework.rawKeys
        return prework.rotaryDim == 64 && q.ndim == 4 && k.ndim == 4
            && q.dim(0) == 1 && q.dim(1) == queries.dim(2) && q.dim(2) == queries.dim(1)
            && q.dim(3) == headDim && q.dtype == queries.dtype
            && k.dim(0) == 1 && k.dim(1) == keys.dim(2) && k.dim(2) == keys.dim(1)
            && k.dim(3) == headDim && k.dtype == queries.dtype
            && prework.queryNorm.ndim == 1 && prework.queryNorm.dim(0) == headDim
            && prework.keyNorm.ndim == 1 && prework.keyNorm.dim(0) == headDim
    }

    /// Query heads per threadgroup and keys per load batch of the fast launch.
    static func fastShape(width: Int) -> (hpt: Int, unr: Int) {
        width >= 3 ? (2, 2) : (1, 1)
    }

    /// Direct verify can use the current table for both reads and reserved
    /// writes, and publish the next RoPE offset alongside the write fence.
    private static let verifyPlanEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAGED_VERIFY_PLAN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let dtype: DType
        let kvH: Int
        let qH: Int
        let qL: Int
        let verifyPlan: Bool
        let fast: Bool
        let rotaryDim: Int
    }

    private static let launchCacheLimit = 64
    private static let scalarCacheLimit = 32
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var scaleCache: [UInt32: MLXArray] = [:]
    nonisolated(unsafe) private static var vbaseCache: [Int: MLXArray] = [:]
    // The allocator can alternate segments between layers. Keep the latest
    // immutable four integers per segment base, never a row, table or fence.
    nonisolated(unsafe) private static var windows:
        [Int32: (frontier: Int, width: Int, meta: MLXArray)] = [:]

    private static func windowMeta(frontier: Int, width: Int, bound: Int32) -> MLXArray {
        cacheLock.withLock {
            let last = windows[bound]
            if let last, last.frontier == frontier, last.width == width {
                return last.meta
            }
            let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), bound])
            if last != nil || windows.count < scalarCacheLimit {
                windows[bound] = (frontier, width, meta)
            }
            return meta
        }
    }

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        cacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    private static func cachedScale(_ scale: Float) -> MLXArray {
        let key = scale.bitPattern
        return cacheLock.withLock {
            if let cached = scaleCache[key] { return cached }
            let array = MLXArray([scale])
            if scaleCache.count < scalarCacheLimit {
                scaleCache[key] = array
            }
            return array
        }
    }

    private static func cachedVBase(_ valueOffset: Int) -> MLXArray {
        cacheLock.withLock {
            if let cached = vbaseCache[valueOffset] { return cached }
            let array = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
            if vbaseCache.count < scalarCacheLimit {
                vbaseCache[valueOffset] = array
            }
            return array
        }
    }

    /// Fused write + direct paged exact-vector SDPA + sigmoid output gate for
    /// a single-segment, unquantized, windowless, `baseOffset == 0` row.
    ///
    /// - Parameters:
    ///   - queries: `[1, HQ, L, 256]` rotated queries (`bfloat16` or `float16`).
    ///   - keys: `[1, KVH, L, 256]` rotated new keys (same dtype).
    ///   - values: `[1, KVH, L, 256]` new values (may be non-contiguous, same dtype).
    ///   - gate: `[1, L, HQ, 256]` output gate view (may be non-contiguous, same dtype).
    ///   - group: Owning segmented native `PagedKVGroup`.
    ///   - segment: The single `PagedKVSegment` holding every page in `plan.table`.
    ///   - plan: Cached page-table plan for `row` (already covering `0 ..< frontier + L`).
    ///   - pages: Host table of that same row after the reservation.
    ///   - offsets: The layer's pre-write device position snapshot.
    ///   - writeSlots: Physical slot indices `page * 16 + slot` reserved for `frontier ..< frontier + L`.
    ///   - frontier: Logical token count BEFORE writing these `L` tokens.
    ///   - scale: Attention scale (`headDim^-0.5`).
    /// - Returns: Gated output and, when fused, the advanced position. Nil
    ///   (without touching `group.writeFence`) if not eligible.
    static func writeAndAttendGated(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        group: PagedKVGroup,
        segment: PagedKVSegment,
        plan: PagedSelectedGather.Plan,
        pages: [Int32],
        offsets: MLXArray,
        writeSlots: [Int32],
        frontier: Int,
        scale: Float,
        prework: Qwen4QKPrework? = nil
    ) -> (output: MLXArray, nextOffsets: MLXArray?)? {
        guard isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil,
            !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim,
            group.key.valueHeadDim == headDim,
            queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            gate.dim(0) == 1,
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype
        else { return nil }

        let qH = queries.dim(1)
        let qL = queries.dim(2)
        let kvH = keys.dim(1)
        let totalKeys = frontier + qL
        guard (1 ... 8).contains(qL),
            writeSlots.count == qL,
            queries.dim(3) == headDim, keys.dim(2) == qL, keys.dim(3) == headDim,
            values.dim(1) == kvH, values.dim(2) == qL, values.dim(3) == headDim,
            gate.dim(1) == qL, gate.dim(2) == qH, gate.dim(3) == headDim,
            kvH > 0, qH % kvH == 0,
            frontier >= 0, totalKeys >= qL, totalKeys <= maximumKeys,
            plan.table.size * pageSize >= totalKeys
        else { return nil }

        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        let verifyPlan = verifyPlanEnabled && (2 ... 4).contains(qL) && qH == 16 && kvH == 2
            && offsets.dtype == .int32 && offsets.ndim == 1 && offsets.dim(0) == 1
            && pages.count == plan.table.size
        var packedWriteSlots = [Int32](repeating: 0, count: verifyPlan ? 0 : max(8, qL * 2))
        for t in 0 ..< qL {
            let physical = writeSlots[t]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            guard localPage > 0, localPage < segPageCount, slot >= 0, slot < Int32(pageSize)
            else { return nil }
            if verifyPlan {
                // The plan is keyed by this row's tableVersion. Check every
                // address against the slot granted by reserveNativeWriteSlots,
                // including a window crossing discontiguous physical pages.
                let position = frontier + t
                guard pages[position / pageSize] == physPage, position % pageSize == Int(slot)
                else { return nil }
            } else {
                packedWriteSlots[t * 2] = localPage
                packedWriteSlots[t * 2 + 1] = slot
            }
        }

        // The fast launch addresses a page's rows with 32-bit offsets.
        let fast = verifyPlan && fastActive(queries.dtype) && segPageCount <= fastMaximumPages
        let fused = fast ? prework.flatMap {
            preworkActive(queries.dtype, width: qL) && preworkFits($0, queries: queries, keys: keys)
                ? $0 : nil
        } : nil

        let meta = verifyPlan
            ? windowMeta(frontier: frontier, width: qL, bound: bound0)
            : MLXArray([Int32(totalKeys), Int32(frontier), Int32(qL), bound0, 0, 0, 0, 0])
        let vbase = cachedVBase(segment.valueOffset)
        let positionsOrSlots = verifyPlan ? offsets : MLXArray(packedWriteSlots)
        let scaleArray = cachedScale(scale)

        let launch = launch(
            dtype: queries.dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: fast,
            rotaryDim: fused?.rotaryDim ?? 0)
        // This only builds a lazy node. Decline before publishing the fence
        // if construction fails. Never retry a write after evaluation starts.
        guard let outputs = try? withError({
            launch(
                fused.map {
                    [
                        $0.rawQueries, $0.rawKeys, values, gate, segment.storage,
                        plan.table, positionsOrSlots, meta, vbase,
                        group.writeFence, scaleArray, $0.queryNorm, $0.keyNorm,
                        cachedScale($0.eps), cachedScale($0.logBase),
                    ]
                } ?? [
                    queries, keys, values, gate, segment.storage,
                    plan.table, positionsOrSlots, meta, vbase,
                    group.writeFence, scaleArray,
                ])
        }), outputs.count == (verifyPlan ? 3 : 2) else { return nil }

        group.writeFence = outputs[1]
        record(width: qL)
        return (outputs[0], verifyPlan ? outputs[2] : nil)
    }

    /// Paired 8-row (`qL = 8`) fused write + direct paged exact-vector causal SDPA +
    /// sigmoid output gate for two lockstep 4-token verify windows (Window A `t=0..3`
    /// attending `0..frontier+t` and writing `frontier..<frontier+4`; Window B `t=4..7`
    /// attending `0..frontier+t` and writing reserved-ahead `frontier+4..<frontier+8`).
    /// Preserves Window A rollback safety (B's slots are strictly ahead of A's frontier),
    /// cuts QSA SDPA launches & historical KV scans in half, and uses 13.4 KiB TGP (<16 KiB)
    /// with 0 B register spill on `applegpu_g17s`. Kill: `DARKBLOOM_QWEN4_QSA_PAIR8_SDPA=0`.
    package static func writeAndAttendGatedPair8(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        group: PagedKVGroup,
        segment: PagedKVSegment,
        plan: PagedSelectedGather.Plan,
        pages: [Int32],
        offsets: MLXArray,
        writeSlotsA: [Int32],
        writeSlotsB: [Int32],
        frontier: Int,
        scale: Float
    ) -> (output: MLXArray, nextOffsetsA: MLXArray, nextOffsetsB: MLXArray, sums: MLXArray)? {
        guard pair8Active(queries.dtype),
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil,
            !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim,
            group.key.valueHeadDim == headDim,
            queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.shape == [1, 16, 8, headDim],
            keys.shape == [1, 2, 8, headDim],
            values.shape == [1, 2, 8, headDim],
            gate.shape == [1, 8, 16, headDim],
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype,
            offsets.dtype == .int32, offsets.ndim == 1, offsets.dim(0) == 1,
            writeSlotsA.count == 4, writeSlotsB.count == 4,
            frontier >= 0, frontier + 8 <= maximumKeys,
            plan.table.size * pageSize >= frontier + 8,
            pages.count == plan.table.size
        else { return nil }

        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        guard segPageCount <= fastMaximumPages else { return nil }
        for t in 0 ..< 8 {
            let physical = t < 4 ? writeSlotsA[t] : writeSlotsB[t - 4]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            let position = frontier + t
            guard localPage > 0, localPage < segPageCount,
                slot >= 0, slot < Int32(pageSize),
                pages[position / pageSize] == physPage,
                position % pageSize == Int(slot)
            else { return nil }
        }

        let meta = windowMeta(frontier: frontier, width: 8, bound: bound0)
        let vbase = cachedVBase(segment.valueOffset)
        let scaleArray = cachedScale(scale)
        let pairLaunch = pair8Launch(dtype: queries.dtype)
        guard let outputs = try? withError({
            pairLaunch([
                queries, keys, values, gate, segment.storage,
                plan.table, offsets, meta, vbase, group.writeFence, scaleArray,
            ])
        }), outputs.count == 5 else { return nil }

        group.writeFence = outputs[1]
        record(width: 8)
        return (outputs[0], outputs[2], outputs[3], outputs[4])
    }

    private static func pair8Launch(dtype: DType) -> MLXFast.MLXFastKernel.Launch {
        cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: 8, verifyPlan: true, fast: true, rotaryDim: 0)
        ) {
            pair8VerifyKernel.prepare(
                template: [
                    ("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", 2),
                ],
                grid: (1024 * 8, 4, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, 16 * headDim], [1], [1], [1], [8 * 16 * (headDim / 8)],
                ],
                outputDTypes: [dtype, .int32, .int32, .int32, .float32])
        }
    }

    private static func launch(
        dtype: DType, kvH: Int, qH: Int, qL: Int, verifyPlan: Bool, fast: Bool,
        rotaryDim: Int = 0
    ) -> MLXFast.MLXFastKernel.Launch {
        cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: fast,
                rotaryDim: rotaryDim)
        ) {
            let gqa = qH / kvH
            let shape = fast ? fastShape(width: qL) : (hpt: (qL >= 3 && gqa % 2 == 0) ? 2 : 1, unr: 1)
            let outputShape = [1, qL, qH * headDim]
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype),
                ("KVH", kvH),
                ("HQ", qH),
                ("GQA", gqa),
                ("HPT", shape.hpt),
                ("DO_CAUSAL", qL > 1),
            ]
            if fast { template.append(("UNR", shape.unr)) }
            if fast && rotaryDim > 0 { template.append(("ROT", rotaryDim)) }
            let verifying =
                (tailVerified ? tailKernel : nil) ?? (lanesVerified ? lanesKernel : nil) ?? verifyKernel
            let fastKernel = rotaryDim > 0 ? preworkKernel : fastVerifyKernel
            return (fast ? fastKernel : verifyPlan ? verifying : kernel).prepare(
                template: template,
                grid: (1024 * (qH / shape.hpt), qL, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: verifyPlan ? [outputShape, [1], [1]] : [outputShape, [1]],
                outputDTypes: verifyPlan ? [dtype, .int32, .int32] : [dtype, .int32])
        }
    }

    private static let kernelHeader = """
        struct PagedDirectSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };

        template <typename T>
        inline void paged_direct_load8_aligned(const device T* ptr, thread float* out) {
          for (int i = 0; i < 8; ++i) {
            out[i] = float(ptr[i]);
          }
        }

        template <>
        inline void paged_direct_load8_aligned<half>(const device half* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<half>(a.x));
          out[1] = float(as_type<half>(a.y));
          out[2] = float(as_type<half>(b.x));
          out[3] = float(as_type<half>(b.y));
          out[4] = float(as_type<half>(c.x));
          out[5] = float(as_type<half>(c.y));
          out[6] = float(as_type<half>(d.x));
          out[7] = float(as_type<half>(d.y));
        }

        template <>
        inline void paged_direct_load8_aligned<bfloat16_t>(
            const device bfloat16_t* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<bfloat16_t>(a.x));
          out[1] = float(as_type<bfloat16_t>(a.y));
          out[2] = float(as_type<bfloat16_t>(b.x));
          out[3] = float(as_type<bfloat16_t>(b.y));
          out[4] = float(as_type<bfloat16_t>(c.x));
          out[5] = float(as_type<bfloat16_t>(c.y));
          out[6] = float(as_type<bfloat16_t>(d.x));
          out[7] = float(as_type<bfloat16_t>(d.y));
        }

        template <typename T>
        inline void paged_direct_copy8_to_seg(
            device T* dst,
            const device T* src_base,
            int64_t base_off,
            int64_t step) {
          for (int i = 0; i < 8; ++i) {
            dst[i] = src_base[base_off + int64_t(i) * step];
          }
        }

        template <>
        inline void paged_direct_copy8_to_seg<half>(
            device half* dst,
            const device half* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }

        template <>
        inline void paged_direct_copy8_to_seg<bfloat16_t>(
            device bfloat16_t* dst,
            const device bfloat16_t* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }
        """

    /// Whether MLX tracks the page buffer as an output of these launches. It is
    /// ONE buffer for every attention layer, so tracked, any later launch that
    /// touches a page waits for the LAST layer written before it, whichever
    /// layer it needs: a window computed beside the pass in flight then runs
    /// behind that pass. The real order is the `previous` -> `fence` chain, which
    /// every reader and writer of the pages consumes (`PagedKVGroup.writeFence`)
    /// and MLX tracks like any array.
    static let tracksPages: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAGES_TRACKED"] == "1"

    private static func pageKernel(
        name: String, inputNames: [String], outputNames: [String], source: String, header: String
    ) -> MLXFast.MLXFastKernel {
        guard !tracksPages else {
            return MLXFast.metalKernel(
                name: name, inputNames: inputNames, outputNames: outputNames, source: source,
                header: header, ensureRowContiguous: false, mutableInputs: ["segment"])
        }
        return MLXFast.metalKernel(
            name: name + "_chained",
            inputNames: inputNames.map { $0 == "segment" ? "pages_in" : $0 },
            outputNames: outputNames,
            source: "device T* segment = (device T*)(pages_in);\n" + source, header: header,
            ensureRowContiguous: false)
    }

    private static let kernel = pageKernel(
        name: "cbv2_paged_direct_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "write_slots", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence"],
        source: kernelSource,
        header: kernelHeader)

    private static let verifyKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: kernelSource,
        header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")

    /// `verifyKernel` with the end of every output tile spread over lanes: lane
    /// j < 8 divides, gates and writes value j, where lane 0 took all eight in
    /// turn. The same operations on the same values. Compared with
    /// `verifyKernel` at load (`preCheckLanes`); a difference or a failed
    /// launch keeps it. Kill: `DARKBLOOM_QWEN4_SDPA_GATE_LANES=0`.
    nonisolated(unsafe) private static var lanesVerified = false
    private static let lanesKernel: MLXFast.MLXFastKernel? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let quotient = "total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);"
        guard let first = replacing(kernelSource, "out_vals[j] = " + quotient, "out_vals[j] = acc;"),
            let both = replacing(first, "out_vals[4 + j] = " + quotient, "out_vals[4 + j] = acc;"),
            let end = both.range(of: "if (simd_lid == 0) {\n    const int qh"),
            both.components(separatedBy: "if (simd_lid == 0) {\n    const int qh").count == 2
        else { return nil }
        return pageKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_lanes",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: both[..<end.lowerBound] + """
                float mine = out_vals[0];
                  _Pragma("clang loop unroll(full)")
                  for (int j = 1; j < 8; ++j) mine = simd_lid == uint(j) ? out_vals[j] : mine;
                  if (simd_lid < 8) {
                    const int qh = q_head_base + h;
                    const size_t o_base =
                        (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                    const int64_t gb =
                        int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                    PagedDirectSigmoid sig;
                    const T attn_val = static_cast<T>(
                        total_sum == 0.0f ? mine : metal::precise::divide(mine, total_sum));
                    const T g_val = gate[gb + int64_t(simd_lid) * g_s3];
                    out[o_base + size_t(simd_lid)] = attn_val * sig(g_val);
                  }
                }
                \(KernelScratch.clear("outputs max_scores sum_exp_scores"))
                """,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")
    }()

    /// `verifyKernel` with a shorter end. The page index of a SIMD group's next
    /// key is read one key ahead. The cross-SIMD-group reduction moves up to
    /// six value chunks through threadgroup memory per barrier (the four-bank
    /// buffer took one barrier per four; two heads: five barriers, not seven),
    /// and lane 8h + j finishes value j of head h (division, gate, product),
    /// so both heads' tails run at once. Every value's operations and order
    /// are unchanged. Bench (us a launch, 580 / 790 keys): 2 rows 14.18 ->
    /// 13.90 / 17.41 -> 17.13; 3 rows 18.34 -> 17.50 / 21.67 -> 20.75; 4 rows
    /// 18.35 -> 17.58 / 21.77 -> 20.86, all bits equal. Compared with
    /// `verifyKernel` at load (`preCheckTail`); a difference or a failed launch
    /// keeps the lanes or stock kernel. Kill: `DARKBLOOM_QWEN4_SDPA_TAIL=0`.
    nonisolated(unsafe) private static var tailVerified = false
    private static let tailKernel: MLXFast.MLXFastKernel? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let marker = "// Cross-simdgroup"
        guard
            let declared = replacing(
                kernelSource,
                """
                alignas(16) threadgroup float outputs[4][BN * BD];
                alignas(16) threadgroup float max_scores[BN];
                alignas(16) threadgroup float sum_exp_scores[BN];
                """,
                """
                constexpr int CAP = 6;
                alignas(16) threadgroup float xch[CAP * BN * BD];
                alignas(16) threadgroup float xms[2 * HPT * BN];
                """),
            let paged = replacing(
                declared,
                """
                int i = int(simd_gid);
                for (; i < hist_limit; i += BN) {
                  const int page = table[i >> 4];
                """,
                """
                int i = int(simd_gid);
                int page_next = i < hist_limit ? table[i >> 4] : 0;
                for (; i < hist_limit; i += BN) {
                  const int page = page_next;
                  if (i + BN < hist_limit) page_next = table[(i + BN) >> 4];
                """),
            let end = paged.range(of: marker), paged.components(separatedBy: marker).count == 2
        else { return nil }
        return pageKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_tail",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: paged[..<end.lowerBound] + """
                // Cross-simdgroup reduction: every head's eight value chunks go through
                // threadgroup memory CAP chunks at a time (sdpa_vector's order per value).
                const int64_t g_s1 = gate_strides[1];
                const int64_t g_s2 = gate_strides[2];
                const int64_t g_s3 = gate_strides[3];
                const int out_d0 = int(simd_gid) * 8;
                constexpr int CH = 8 * HPT;
                if (simd_lid == 0) {
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    xms[h * BN + int(simd_gid)] = max_score[h];
                    xms[(HPT + h) * BN + int(simd_gid)] = sum_exp_score[h];
                  }
                }
                float factor[HPT];
                float total_sum[HPT];
                float out_vals[HPT][8];
                _Pragma("clang loop unroll(full)")
                for (int c0 = 0; c0 < CH; c0 += CAP) {
                  if (c0 > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      xch[c * BN * BD + simd_lid * BD + simd_gid] = o[(c0 + c) / 8][(c0 + c) % 8];
                    }
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  if (c0 == 0) {
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < HPT; ++h) {
                      float ms = xms[h * BN + int(simd_lid)];
                      float new_max = simd_max(ms);
                      factor[h] = metal::fast::exp(ms - new_max);
                      total_sum[h] = simd_sum(xms[(HPT + h) * BN + int(simd_lid)] * factor[h]);
                    }
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      out_vals[(c0 + c) / 8][(c0 + c) % 8] =
                          simd_sum(xch[c * BN * BD + simd_gid * BD + simd_lid] * factor[(c0 + c) / 8]);
                    }
                  }
                }
                // Lane 8h + j finishes value j of head h: its division, gate and product.
                float mine = out_vals[0][0];
                float mine_sum = total_sum[0];
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    if (h + j > 0 && simd_lid == uint(8 * h + j)) {
                      mine = out_vals[h][j];
                      mine_sum = total_sum[h];
                    }
                  }
                }
                if (simd_lid < uint(8 * HPT)) {
                  const int h = int(simd_lid) / 8;
                  const int j = int(simd_lid) % 8;
                  const int qh = q_head_base + h;
                  const size_t o_base =
                      (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                  const int64_t gb =
                      int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                  PagedDirectSigmoid sig;
                  const T attn_val = static_cast<T>(
                      mine_sum == 0.0f ? mine : metal::precise::divide(mine, mine_sum));
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }

                \(KernelScratch.clear("xch xms"))
                """,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")
    }()

    /// The tail kernel against `verifyKernel` (`preCheckLanes`' windows).
    static func preCheckTail() throws -> Int? {
        tailVerified = false
        guard let tail = tailKernel else { return nil }
        let differing = try differingFromVerify(tail)
        tailVerified = differing == 0
        return differing
    }

    /// Both kernels on random windows of two to four tokens at two history
    /// lengths, every output word. Returns the differing values; nil: not run.
    static func preCheckLanes() throws -> Int? {
        lanesVerified = false
        guard let lanes = lanesKernel else { return nil }
        let differing = try differingFromVerify(lanes)
        lanesVerified = differing == 0
        return differing
    }

    /// `candidate` against `verifyKernel`: differing output values.
    private static func differingFromVerify(_ lanes: MLXFast.MLXFastKernel) throws -> Int {
        let (heads, kvHeads, pages) = (16, 2, 48)
        let half = pages * kvHeads * pageSize * headDim
        func random(_ shape: [Int], _ seed: Int, _ scale: Float) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))) * scale).asType(.bfloat16)
        }
        var differing = 0
        for width in 2 ... 4 {
            for frontier in [509, 630] {
                let seed = 8_000 + width * 100 + frontier
                let queries = random([1, heads, width, headDim], seed, 1)
                let keys = random([1, kvHeads, width, headDim], seed + 1, 1)
                let values = random([1, kvHeads, width, headDim], seed + 2, 1)
                let gate = random([1, width, heads, headDim], seed + 3, 3)
                let table = MLXArray((0 ..< 41).map { Int32(1 + ($0 * 7) % 41) })
                let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), 0])
                let perTile = width >= 3 ? 2 : 1
                let shape = [1, width, heads * headDim]
                func run(_ kernel: MLXFast.MLXFastKernel) -> MLXArray {
                    let storage = random([2 * half], seed + 4, 1)
                    return kernel(
                        [
                            queries, keys, values, gate, storage, table, MLXArray([Int32(frontier)]),
                            meta, cachedVBase(half), MLXArray([Int32(0)]), cachedScale(0.0625),
                        ],
                        template: [
                            ("T", DType.bfloat16), ("KVH", kvHeads), ("HQ", heads),
                            ("GQA", heads / kvHeads), ("HPT", perTile), ("DO_CAUSAL", true),
                        ],
                        grid: (1024 * heads / perTile, width, 1), threadGroup: (1024, 1, 1),
                        outputShapes: [shape, [1], [1]], outputDTypes: [.bfloat16, .int32, .int32])[0]
                }
                let (stock, spread) = (run(verifyKernel), run(lanes))
                eval(stock, spread)
                differing += notEqual(stock.view(dtype: .uint16), spread.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
            }
        }
        return differing
    }

    private static let fastHeader = kernelHeader + """

        template <typename T>
        inline void paged_direct_unpack8(uint4 packed, thread float* out) {
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<T>(a.x));
          out[1] = float(as_type<T>(a.y));
          out[2] = float(as_type<T>(b.x));
          out[3] = float(as_type<T>(b.y));
          out[4] = float(as_type<T>(c.x));
          out[5] = float(as_type<T>(c.y));
          out[6] = float(as_type<T>(d.x));
          out[7] = float(as_type<T>(d.y));
        }

        inline void paged_direct_online_step(
            float score, const thread float* vv,
            thread float& ms, thread float& ses, thread float* acc) {
          float nm = max(ms, score);
          float fac = metal::fast::exp(ms - nm);
          float es = metal::fast::exp(score - nm);
          ms = nm;
          ses = ses * fac + es;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) acc[j] = acc[j] * fac + es * vv[j];
        }
        """

    private static let fastVerifyKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_fast",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource,
        header: fastHeader)

    private static let preworkKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_qk",
        inputNames: [
            "xq", "xk", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale", "wq", "wk", "eps", "log_base",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource,
        header: fastHeader + "\n#define CBV2_QK_PREWORK 1\n")

    static let pair8PipeEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_PAIR8_PIPE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes", "force", "auto", "race"].contains(raw)
    }()

    private static let pair8StockKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_pair8",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums"],
        source: pair8KernelSource,
        header: fastHeader)

    private static let pair8PipeKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_pair8_pipe",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums"],
        source: pair8PipeKernelSource,
        header: fastHeader)

    private static let pair8VerifyKernel = pair8PipeEnabled ? pair8PipeKernel : pair8StockKernel

    private static let pair8KernelSource = """
        constexpr int BN = 32, BD = 32, BDP = BD + 1, D = 256, S = 16, NQ = 2 * HPT, RB = 3;
        alignas(16) threadgroup float outputs[RB][BN * BDP];
        alignas(16) threadgroup float max_scores[NQ][BN];
        alignas(16) threadgroup float sum_exp_scores[NQ][BN];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int q_pair_idx = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0 && q_pair_idx == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < KVH * 8 * 32; vidx += 1024) {
            const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t >> 3, wt = row_t & 7;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + 4;
            next_offsets_b[0] = off0 + 8;
          }
        }
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        float qv[NQ][8], o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        {
          const int64_t q_s1 = q_strides[1], q_s2 = q_strides[2], q_s3 = q_strides[3];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            const int64_t qb = int64_t(qh) * q_s1 + int64_t(tok) * q_s2 + int64_t(d0) * q_s3;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              qv[qi][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
              o[qi][j] = 0.0f;
            }
            max_score[qi] = -metal::numeric_limits<float>::max();
            sum_exp_score[qi] = 0.0f;
          }
        }
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        for (; i < frontier; i += BN, ++it) {
          const int lp = simd_shuffle(my_page, ushort(it));
          const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          const uint4 kp = *((const device uint4*)(kbase + src));
          const uint4 vp = *((const device uint4*)(vbase_p + src));
          paged_direct_unpack8<T>(kp, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
            sc[qi] = simd_sum(s);
          }
          paged_direct_unpack8<T>(vp, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;
        if (i < limit_b) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const int lt = i - frontier;
          const int64_t kb = int64_t(kv_head_idx) * k_s1 + int64_t(lt) * k_s2 + int64_t(d0) * k_s3;
          const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= HPT || i < limit_a) {
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
              sc[qi] = simd_sum(s);
            } else { sc[qi] = 0.0f; }
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            if (qi >= HPT || i < limit_a)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            max_scores[qi][simd_gid] = max_score[qi];
            sum_exp_scores[qi][simd_gid] = sum_exp_score[qi];
          }
        }
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = max_scores[qi][simd_lid];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          const float total_sum = simd_sum(sum_exp_scores[qi][simd_lid] * fac);
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += RB) {
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < RB; ++b)
              if (c0 + b < 8) outputs[b][simd_lid * BDP + simd_gid] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < RB; ++b)
              if (c0 + b < 8) {
                const float total = simd_sum(outputs[b][simd_gid * BDP + simd_lid] * fac);
                acc = jl == (c0 + b) ? total : acc;
              }
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
          float my_y = 0.0f;
          if (simd_lid < 8u) {
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            const int64_t gb = int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3;
            PagedDirectSigmoid sig;
            const T y_val = static_cast<T>(val) * sig(gate[gb]);
            out[o_base + size_t(jl)] = y_val;
            my_y = static_cast<float>(y_val);
          }
          const float y1 = simd_shuffle(my_y, ushort(1));
          const float y2 = simd_shuffle(my_y, ushort(2));
          const float y3 = simd_shuffle(my_y, ushort(3));
          const float y4 = simd_shuffle(my_y, ushort(4));
          const float y5 = simd_shuffle(my_y, ushort(5));
          const float y6 = simd_shuffle(my_y, ushort(6));
          const float y7 = simd_shuffle(my_y, ushort(7));
          if (simd_lid == 0u) {
            float lane_sum = 0.0f;
            lane_sum += my_y; lane_sum += y1; lane_sum += y2; lane_sum += y3;
            lane_sum += y4; lane_sum += y5; lane_sum += y6; lane_sum += y7;
            out_sums[(size_t(tok) * size_t(HQ) + size_t(qh)) * (D / 8) + size_t(simd_gid)] = lane_sum;
          }
        }
        \(KernelScratch.clear("outputs max_scores sum_exp_scores"))
        """

    /// Software-pipelined depth-1 KV prefetch (+8 regs, 0 spill) + 128-bit unit-stride
    /// `q` loads + hoisted `g_pre[4]` gate loads + XOR-swizzled 4-bank `16.00 KiB` TGP
    /// (`outputs[4][32 * 32]`, aliasing `max_scores`/`sum_exp_scores` in `outputs[0]`
    /// to cut `24 -> 17` 1024-thread barriers with 0 bank conflicts and 0 ULP diff).
    /// Kill: `DARKBLOOM_QWEN4_QSA_PAIR8_PIPE=0`.
    private static let pair8PipeKernelSource = """
        constexpr int BN = 32, BD = 32, D = 256, S = 16, NQ = 2 * HPT;
        alignas(16) threadgroup float outputs[4][BN * BD];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int q_pair_idx = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0 && q_pair_idx == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < KVH * 8 * 32; vidx += 1024) {
            const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t >> 3, wt = row_t & 7;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + 4;
            next_offsets_b[0] = off0 + 8;
          }
        }
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        float qv[NQ][8], o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        {
          const int64_t q_s1 = q_strides[1], q_s2 = q_strides[2], q_s3 = q_strides[3];
          const bool q_vec = (q_s3 == 1);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            const int64_t qb = int64_t(qh) * q_s1 + int64_t(tok) * q_s2 + int64_t(d0) * q_s3;
            if (q_vec && (reinterpret_cast<ulong>(q + qb) & 15ul) == 0ul) {
              float tmp[8];
              paged_direct_unpack8<T>(*((const device uint4*)(q + qb)), tmp);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[qi][j] = q_scale * tmp[j];
                o[qi][j] = 0.0f;
              }
            } else {
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[qi][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[qi][j] = 0.0f;
              }
            }
            max_score[qi] = -metal::numeric_limits<float>::max();
            sum_exp_score[qi] = 0.0f;
          }
        }
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        uint4 kp_cur = uint4(0), vp_cur = uint4(0);
        if (i < frontier) {
          const int lp0 = simd_shuffle(my_page, ushort(0));
          const size_t src0 = size_t(uint(lp0) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          kp_cur = *((const device uint4*)(kbase + src0));
          vp_cur = *((const device uint4*)(vbase_p + src0));
        }
        for (; i < frontier; i += BN, ++it) {
          const int i_next = i + BN;
          const bool has_next = i_next < frontier;
          uint4 kp_next = uint4(0), vp_next = uint4(0);
          if (has_next) {
            const int lp_next = simd_shuffle(my_page, ushort(it + 1));
            const size_t src_next =
                size_t(uint(lp_next) * uint(KVH * S * D)) + size_t(uint(i_next & 15) * uint(D));
            kp_next = *((const device uint4*)(kbase + src_next));
            vp_next = *((const device uint4*)(vbase_p + src_next));
          }
          paged_direct_unpack8<T>(kp_cur, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
            sc[qi] = simd_sum(s);
          }
          paged_direct_unpack8<T>(vp_cur, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
          kp_cur = kp_next;
          vp_cur = vp_next;
        }
        const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;
        if (i < limit_b) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const int lt = i - frontier;
          const int64_t kb = int64_t(kv_head_idx) * k_s1 + int64_t(lt) * k_s2 + int64_t(d0) * k_s3;
          const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= HPT || i < limit_a) {
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
              sc[qi] = simd_sum(s);
            } else { sc[qi] = 0.0f; }
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            if (qi >= HPT || i < limit_a)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        T g_pre[NQ];
        if (simd_lid < 8u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            g_pre[qi] = gate[int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3];
          }
        }
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            outputs[0][qi * BN + int(simd_gid)] = max_score[qi];
            outputs[0][(NQ + qi) * BN + int(simd_gid)] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = outputs[0][qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(outputs[0][(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint xw = simd_lid * uint(BD) + (simd_gid ^ simd_lid);
        const uint xr = simd_gid * uint(BD) + (simd_gid ^ simd_lid);
        #pragma clang loop unroll(disable)
        for (int qi = 0; qi < NQ; ++qi) {
          const float fac = fac_all[qi];
          const float total_sum = sum_all[qi];
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += 4) {
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) outputs[b][xw] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) {
              const float total = simd_sum(outputs[b][xr] * fac);
              acc = jl == (c0 + b) ? total : acc;
            }
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
          float my_y = 0.0f;
          if (simd_lid < 8u) {
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            PagedDirectSigmoid sig;
            const T y_val = static_cast<T>(val) * sig(g_pre[qi]);
            out[o_base + size_t(jl)] = y_val;
            my_y = static_cast<float>(y_val);
          }
          const float y1 = simd_shuffle(my_y, ushort(1));
          const float y2 = simd_shuffle(my_y, ushort(2));
          const float y3 = simd_shuffle(my_y, ushort(3));
          const float y4 = simd_shuffle(my_y, ushort(4));
          const float y5 = simd_shuffle(my_y, ushort(5));
          const float y6 = simd_shuffle(my_y, ushort(6));
          const float y7 = simd_shuffle(my_y, ushort(7));
          if (simd_lid == 0u) {
            float lane_sum = 0.0f;
            lane_sum += my_y; lane_sum += y1; lane_sum += y2; lane_sum += y3;
            lane_sum += y4; lane_sum += y5; lane_sum += y6; lane_sum += y7;
            out_sums[(size_t(tok) * size_t(HQ) + size_t(qh)) * (D / 8) + size_t(simd_gid)] = lane_sum;
          }
        }
        \(KernelScratch.clear("outputs"))
        """

    private static let fastKernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            constexpr int BDP = BD + 1;
            constexpr int RB = 6;
            alignas(16) threadgroup float outputs[RB][BN * BDP];
            alignas(16) threadgroup float max_scores[HPT][BN];
            alignas(16) threadgroup float sum_exp_scores[HPT][BN];
            #ifdef CBV2_QK_PREWORK
            alignas(16) threadgroup T qrow[HPT][D];
            alignas(16) threadgroup T krow[4][D];
            #endif

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            // Lane l holds the page of this simdgroup's key iteration l (bounded by the
            // table's own length, so this read does not wait for meta).
            const int pk = int(simdgroup_index_in_threadgroup) + 32 * int(thread_index_in_simdgroup);
            const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write, as in the verify launch.
            #ifndef CBV2_QK_PREWORK
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
                next_offsets[0] = offsets[0] + qL;
              }
            }
            #endif

            const int q_head_base = hg_idx * HPT;
            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            const int my_page = page_raw - bound0;
            const int jl = int(simd_lid & 7u);
            T g_pre[HPT];
            {
              const int64_t g_s1 = gate_strides[1];
              const int64_t g_s2 = gate_strides[2];
              const int64_t g_s3 = gate_strides[3];
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                const int64_t gb = int64_t(q_seq_idx) * g_s1 + int64_t(q_head_base + h) * g_s2
                    + int64_t(int(simd_gid) * 8 + jl) * g_s3;
                g_pre[h] = gate[gb];
              }
            }
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            #ifdef CBV2_QK_PREWORK
            // q/k norm and rope of this threadgroup's rows (q_norm / k_norm, then the
            // rope of the first ROT values), each row with `qwen4_qsa_qk_norm_rope`'s
            // per-row code: simdgroup s < HPT takes the query row of head q_head_base + s,
            // HPT <= s < HPT + qL the key row of token s - HPT of this kv head.
            {
              constexpr int N_READS = 4;
              constexpr int BLOCKS = D / (32 * N_READS);
              constexpr int HALF = ROT / 2;
              static_assert(HALF == 8 * N_READS, "a rope partner sits 8 lanes up");
              const int sgp = int(simd_gid);
              const bool is_q = sgp < HPT;
              if (is_q || sgp < HPT + qL) {
                const uint lane = simd_lid;
                const int l = is_q ? q_seq_idx : sgp - HPT;
                const int64_t base = is_q
                    ? int64_t(l) * xq_strides[1] + int64_t(q_head_base + sgp) * xq_strides[2]
                    : int64_t(l) * xk_strides[1] + int64_t(kv_head_idx) * xk_strides[2];
                const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
                const int offset = int(offsets[0]);
                const float pos_l = static_cast<float>(int(l) + offset);
                float costheta[N_READS];
                float sintheta[N_READS];
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  const int d = int(lane) * N_READS + i2;
                  float dd = static_cast<float>(d) / static_cast<float>(HALF);
                  float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                  float L_ = 1.0f * pos_l;
                  float theta = L_ * inv_freq;
                  costheta[i2] = metal::fast::cos(theta);
                  sintheta[i2] = metal::fast::sin(theta);
                }
                float values[BLOCKS * N_READS];
                float wvs[BLOCKS * N_READS];
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i2 = 0; i2 < N_READS; ++i2) {
                    const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                    wvs[blk * N_READS + i2] =
                        static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
                  }
                }
                float total = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int blk = 0; blk < BLOCKS; ++blk) {
                    for (int i2 = 0; i2 < N_READS; ++i2) {
                      const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                      const float v0 = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
                      values[blk * N_READS + i2] = v0;
                      const float squared = v0 * v0;
                      total = squared + total;
                    }
                  }
                  total = 0.0f + total;
                }
                total = simd_sum(total);
                T nrm[BLOCKS * N_READS];
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  const float mean = total * (1.0f / float(D));
                  const float shifted = mean + eps[0];
                  const float inv = metal::precise::rsqrt(shifted);
                  for (int e = 0; e < BLOCKS * N_READS; ++e) {
                    const float n = values[e] * inv;
                    const float wscale = 1.0f + wvs[e];
                    nrm[e] = static_cast<T>(n * wscale);
                  }
                }
                threadgroup T* row = is_q ? qrow[sgp] : krow[sgp - HPT];
                T partner[N_READS];
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  partner[i2] = simd_shuffle_down(nrm[i2], ushort(HALF / N_READS));
                }
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i2 = 0; i2 < N_READS; ++i2) {
                    const int d = blk * 32 * N_READS + int(lane) * N_READS + i2;
                    if (d >= ROT) {
                      row[d] = nrm[blk * N_READS + i2];
                    } else if (d < HALF) {
                      float x1 = static_cast<float>(nrm[i2]);
                      float x2 = static_cast<float>(partner[i2]);
                      float rx1 = x1 * costheta[i2] - x2 * sintheta[i2];
                      float rx2 = x1 * sintheta[i2] + x2 * costheta[i2];
                      row[d] = static_cast<T>(rx1);
                      row[d + HALF] = static_cast<T>(rx2);
                    }
                  }
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The KV write of this kv head's window tokens: one threadgroup per kv head.
            if (q_seq_idx == 0 && q_head_base % GQA == 0) {
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < qL * 32; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int wt = vidx >> 5;
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(kv_head_idx)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t v_base =
                    int64_t(kv_head_idx) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                for (int e = 0; e < 8; ++e) {
                  segment[dst + size_t(e)] = krow[wt][vec_d * 8 + e];
                }
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (hg_idx == 0 && lin == 0) {
                fence[0] = previous[0] + 1;
                next_offsets[0] = offsets[0] + qL;
              }
            }
            #endif
            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            #ifndef CBV2_QK_PREWORK
            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }
            #else
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(qrow[h][d0 + j]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }
            #endif

            float kv[8];
            float vv[8];
            // This simdgroup's key among the newest tokens [frontier, limit), if any, read
            // before the history loop.
            const int i_new = frontier + ((int(simd_gid) - frontier) % BN + BN) % BN;
            float kn[8];
            float vn[8];
            if (i_new < limit) {
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              const int local_t = i_new - frontier;
              const int64_t vb =
                  int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
            #ifdef CBV2_QK_PREWORK
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                kn[j] = static_cast<float>(krow[local_t][d0 + j]);
                vn[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
              }
            #else
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t kb =
                  int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                kn[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                vn[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
              }
            #endif
            }
            // Page p, slot s of this kv head and lane: kbase + p * KVH * S * D + s * D.
            const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
            const device T* vbase_p = kbase + v_offset;

            // Pass 1: historical keys [0, hist_limit) from the paged segment, UNR keys'
            // loads issued before their scores and updates.
            int i = int(simd_gid);
            {
              int it = 0;
              for (; i + BN * (UNR - 1) < hist_limit; i += BN * UNR, it += UNR) {
                uint4 kp[UNR];
                uint4 vp[UNR];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  const int ii = i + BN * u;
                  const int lp = simd_shuffle(my_page, ushort(it + u));
                  const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(ii & 15) * uint(D));
                  kp[u] = *((const device uint4*)(kbase + src));
                  vp[u] = *((const device uint4*)(vbase_p + src));
                }
                float sc[UNR][HPT];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(kp[u], kv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    float score = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      score += qv[h][j] * kv[j];
                    }
                    sc[u][h] = simd_sum(score);
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(vp[u], vv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    const float score = sc[u][h];
                    float new_max = max(max_score[h], score);
                    float factor = metal::fast::exp(max_score[h] - new_max);
                    float exp_score = metal::fast::exp(score - new_max);
                    max_score[h] = new_max;
                    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      o[h][j] = o[h][j] * factor + exp_score * vv[j];
                    }
                  }
                }
              }
              for (; i < hist_limit; i += BN, ++it) {
                const int lp = simd_shuffle(my_page, ushort(it));
                const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
                paged_direct_unpack8<T>(*((const device uint4*)(kbase + src)), kv);
                paged_direct_unpack8<T>(*((const device uint4*)(vbase_p + src)), vv);
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Pass 2: the newest key, if this simdgroup has one (i == i_new here).
            if (i < limit) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kn[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vn[j];
                }
              }
            }

            // Cross-simdgroup reduction in the reference order. The 8 * HPT output values
            // of each simdgroup are transposed through a padded buffer RB at a time; each
            // dimension's sum over the 32 simdgroups is one simd_sum, and lane j keeps
            // dimension j.
            const int out_d0 = int(simd_gid) * 8;
            constexpr int NV = 8 * HPT;
            constexpr int ROUNDS = (NV + RB - 1) / RB;
            float x[HPT][8];
            float factor[HPT];
            float total_sum[HPT];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROUNDS; ++r) {
              if (r > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (r == 0 && simd_lid == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  max_scores[h][simd_gid] = max_score[h];
                  sum_exp_scores[h][simd_gid] = sum_exp_score[h];
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  outputs[b][simd_lid * BDP + simd_gid] = o[f / 8][f % 8];
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (r == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  const float ms = max_scores[h][simd_lid];
                  const float new_max = simd_max(ms);
                  factor[h] = metal::fast::exp(ms - new_max);
                  total_sum[h] = simd_sum(sum_exp_scores[h][simd_lid] * factor[h]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  x[f / 8][f % 8] = outputs[b][simd_gid * BDP + simd_lid] * factor[f / 8];
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                const float total = simd_sum(x[h][j]);
                acc = int(simd_lid & 7u) == j ? total : acc;
              }
              const float val = total_sum[h] == 0.0f ? acc : metal::precise::divide(acc, total_sum[h]);
              if (simd_lid < 8) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                PagedDirectSigmoid sig;
                const T attn_val = static_cast<T>(val);
                out[o_base + size_t(jl)] = attn_val * sig(g_pre[h]);
              }
            }
            \(KernelScratch.clear("outputs max_scores sum_exp_scores"))
            #ifdef CBV2_QK_PREWORK
            \(KernelScratch.clear("qrow krow", barrier: false))
            #endif
            """

    private static let kernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            alignas(16) threadgroup float outputs[4][BN * BD];
            alignas(16) threadgroup float max_scores[BN];
            alignas(16) threadgroup float sum_exp_scores[BN];

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write for the window's L tokens.
            // Every threadgroup reads tokens [frontier, N) directly from k/v,
            // never from the newly written segment slots, so this is race-free.
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
            #else
                const int wpage = write_slots[wt * 2];
                const int wslot = write_slots[wt * 2 + 1];
            #endif
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                next_offsets[0] = offsets[0] + qL;
            #endif
              }
            }

            const int q_head_base = hg_idx * HPT;
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }

            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            float kv[8];
            float vv[8];

            // Pass 1: historical keys [0, hist_limit) read directly from paged segment.
            int i = int(simd_gid);
            for (; i < hist_limit; i += BN) {
              const int page = table[i >> 4];
              const int local_page = page - bound0;
              const size_t src =
                  (((size_t)local_page * KVH + size_t(kv_head_idx)) * S + size_t(i & 15)) * D
                  + size_t(d0);
              paged_direct_load8_aligned<T>(segment + src, kv);
              paged_direct_load8_aligned<T>(segment + v_offset + src, vv);
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kv[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vv[j];
                }
              }
            }

            // Pass 2: newest keys [frontier, limit) read directly from input k/v.
            if (i < limit) {
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (; i < limit; i += BN) {
                const int local_t = i - frontier;
                const int64_t kb =
                    int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
                const int64_t vb =
                    int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  kv[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                  vv[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
                }
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Cross-simdgroup reduction (exact sdpa_vector order, 4-bank buffer)
            // + fused sigmoid output gate into contiguous [1, qL, HQ * D] layout.
            const int64_t g_s1 = gate_strides[1];
            const int64_t g_s2 = gate_strides[2];
            const int64_t g_s3 = gate_strides[3];
            const int out_d0 = int(simd_gid) * 8;

            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              if (h > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (simd_lid == 0) {
                max_scores[simd_gid] = max_score[h];
                sum_exp_scores[simd_gid] = sum_exp_score[h];
              }
            #ifdef CBV2_PAGED_VERIFY_PLAN
              // These stores are independent of max_scores and sum_exp_scores.
              // Publish all three arrays across the same barrier.
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
            #endif
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float ms = max_scores[simd_lid];
              float new_max = simd_max(ms);
              float factor = metal::fast::exp(ms - new_max);
              float total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

            #ifndef CBV2_PAGED_VERIFY_PLAN
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            #endif
              float out_vals[8];
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][4 + j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[4 + j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }

              if (simd_lid == 0) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                const int64_t gb =
                    int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                PagedDirectSigmoid sig;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  const T attn_val = static_cast<T>(out_vals[j]);
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }
              }
            }
            \(KernelScratch.clear("outputs max_scores sum_exp_scores"))
            """

    /// One verify window of the self-check: `fastVerifyKernel` against
    /// `verifyKernel` on the same inputs (separate segment copies), bit for
    /// bit: output, fence, next offsets and the written segment.
    private static func checkFast(
        dtype: DType, width qL: Int, keys n: Int, seed: UInt64, magnitude: Float
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let frontier = n - qL
        let rowPages = (n + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let pageElements = kvH * pageSize * headDim
        let valueOffset = segmentPages * pageElements
        // Local page 0 stays unused; the row's pages are a permutation of the rest.
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func segment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentA = segment()
        let segmentB = segment()
        let queries =
            (MLXRandom.normal([1, qH, qL, headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)
        let keys = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 3))
            .asType(dtype)
        let values = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype)
        // The model's gate is a strided view; this one is too.
        let gate =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentA, segmentB, table, queries, keys, values, gate)
        func run(_ fast: Bool, _ storage: MLXArray) -> [MLXArray] {
            launch(dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: fast)([
                queries, keys, values, gate, storage, table, offsets, meta, vbase,
                previous, scale,
            ])
        }
        let reference = run(false, segmentA)
        let candidate = run(true, segmentB)
        guard reference.count == 3, candidate.count == 3 else { return false }
        eval(reference + candidate)
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && bits(segmentA) == bits(segmentB)
    }

    /// One window of the fused q/k self-check: `prepare` (the q/k norm and
    /// rope launch) + `verifyKernel` against the fused launch on the raw
    /// projections (separate segment copies), bit for bit.
    private static func checkPrework(
        dtype: DType, width qL: Int, keys n: Int, seed: UInt64, magnitude: Float,
        queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float, rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let frontier = n - qL
        let rowPages = (n + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func segment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentA = segment()
        let segmentB = segment()
        // The model's q projection is the first half of each head's row.
        let rawQueries =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let rawKeys =
            (MLXRandom.normal([1, qL, kvH, headDim], key: MLXRandom.key(seed + 3)) * 3)
            .asType(dtype)
        let values = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype)
        let gate =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentA, segmentB, table, rawQueries, rawKeys, values, gate)
        guard let prepared = prepare(rawQueries, rawKeys, offsets) else { return false }
        let reference = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: false)([
                prepared.queries, prepared.keys, values, gate, segmentA, table, offsets, meta,
                vbase, previous, scale,
            ])
        let candidate = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true,
            rotaryDim: rotaryDim)([
                rawQueries, rawKeys, values, gate, segmentB, table, offsets, meta, vbase,
                previous, scale, queryNorm, keyNorm, cachedScale(eps), cachedScale(logBase),
            ])
        guard reference.count == 3, candidate.count == 3 else { return false }
        eval(reference + candidate)
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && bits(segmentA) == bits(segmentB)
    }

    /// Load-time self-check of the fused q/k launch (after `preCheckFast`
    /// passed for `dtype`): the widths and row lengths of `preCheckFast`, two
    /// magnitudes, the model's own norm weights. Returns whether it matched;
    /// a mismatch keeps the separate q/k launch.
    static func preCheckPrework(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        guard preworkEnabled, fastActive(dtype), rotaryDim == 64,
            queryNorm.ndim == 1, queryNorm.dim(0) == headDim,
            keyNorm.ndim == 1, keyNorm.dim(0) == headDim
        else { return nil }
        let cases: [(width: Int, keys: Int)] = [
            (4, 600), (4, 642), (4, maximumKeys), (4, 37), (4, 5),
            (3, 515), (3, 649), (3, 34), (2, 640), (2, 529), (2, 3),
        ]
        var same = true
        for (index, c) in cases.enumerated() where same {
            for (seed, magnitude) in [(UInt64(71), Float(1)), (UInt64(73), Float(6))] where same {
                same = checkPrework(
                    dtype: dtype, width: c.width, keys: c.keys,
                    seed: seed + UInt64(16 * index), magnitude: magnitude,
                    queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
                    rotaryDim: rotaryDim, prepare: prepare)
            }
        }
        guard same else {
            cacheLock.withLock { preworkWidths[dtype] = [] }
            FileHandle.standardError.write(Data("[qwen4-sdpa-prework] \(dtype): MISMATCH, disabled\n".utf8))
            return false
        }
        if ["1", "true", "on", "yes", "force"].contains(preworkMode) {
            cacheLock.withLock { preworkWidths[dtype] = [2, 3, 4] }
            FileHandle.standardError.write(Data("[qwen4-sdpa-prework] \(dtype): bit-exact, forced widths=[2,3,4]\n".utf8))
            return true
        }
        var winners: Set<Int> = []
        var report: [String] = []
        let epsA = cachedScale(eps), logA = cachedScale(logBase), sc = cachedScale(1.0 / 16.0)
        let fr = 512, bound0 = 5, rowPages = (fr + 4 + pageSize - 1) / pageSize, segPages = rowPages + 3
        let vo = segPages * 2 * pageSize * headDim
        var tv: [Int32] = []
        for p in 1 ... rowPages { tv.append(Int32(p + bound0)) }
        let table = MLXArray(tv), off = MLXArray([Int32(fr)]), prev = MLXArray([Int32(3)])
        let vbase = MLXArray([Int64(vo), 0, 0, 0, 0, 0, 0, 0])
        var segs: [MLXArray] = []
        for l in 0 ..< 16 {
            segs.append(MLXRandom.normal([2 * vo], key: MLXRandom.key(UInt64(1200 + l))).asType(dtype))
        }
        for width in 2 ... 4 {
            if let settled = Qwen4ExpKernelTable.settled("sdpa fused query and key W=\(width)") {
                if settled { winners.insert(width) }
                report.append("w\(width)=table\(settled ? "*" : "")")
                continue
            }
            let rawQ = MLXRandom.normal([1, width, 16, headDim], key: MLXRandom.key(1101)).asType(dtype)
            let rawK = MLXRandom.normal([1, width, 2, headDim], key: MLXRandom.key(1102)).asType(dtype)
            let vals = MLXRandom.normal([1, 2, width, headDim], key: MLXRandom.key(1103)).asType(dtype)
            let gate = (MLXRandom.normal([1, width, 16, 2 * headDim], key: MLXRandom.key(1104)) * 2)
                .asType(dtype)[0..., 0..., 0..., ..<headDim]
            let meta = MLXArray([Int32(fr + width), Int32(fr), Int32(width), Int32(bound0), 0])
            let sep = launch(dtype: dtype, kvH: 2, qH: 16, qL: width, verifyPlan: true, fast: true, rotaryDim: 0)
            let fus = launch(dtype: dtype, kvH: 2, qH: 16, qL: width, verifyPlan: true, fast: true, rotaryDim: rotaryDim)
            var ratios: [Double] = []
            let raced: Bool? = try? withError { err -> Bool in
                var initL = segs
                initL.append(contentsOf: [table, rawQ, rawK, vals, gate, off, meta, vbase, prev, sc, queryNorm, keyNorm, epsA, logA])
                try checkedEval(initL)
                func run(_ f: Bool) throws -> Double {
                    let t0 = Qwen4ExpKernelTrialClock.now()
                    var hold: [MLXArray] = [], cur = prev
                    for seg in segs {
                        let o: [MLXArray]
                        if f {
                            o = fus([rawQ, rawK, vals, gate, seg, table, off, meta, vbase, cur, sc, queryNorm, keyNorm, epsA, logA])
                        } else {
                            guard let qk = prepare(rawQ, rawK, off) else { return Double.infinity }
                            o = sep([qk.queries, qk.keys, vals, gate, seg, table, off, meta, vbase, cur, sc])
                        }
                        if o.count == 3 { cur = o[1]; hold.append(o[0]) }
                    }
                    try err.check(); try checkedEval(hold)
                    return Double(Qwen4ExpKernelTrialClock.now() - t0)
                }
                _ = try run(false); _ = try run(true)
                for t in 0 ..< 16 {
                    let b: Double, c: Double
                    if t % 2 == 0 { b = try run(false); c = try run(true) }
                    else { c = try run(true); b = try run(false) }
                    ratios.append(c / max(b, 1.0))
                }
                return true
            }
            if raced == true, ratios.count == 16 {
                let um = ratios.sorted()[9]
                if um < 0.985 { winners.insert(width) }
                report.append("w\(width)=\(String(format: "%.4f", um))\(um < 0.985 ? "*" : "")")
            }
        }
        cacheLock.withLock { preworkWidths[dtype] = winners }
        FileHandle.standardError.write(Data(
            "[qwen4-sdpa-prework] \(dtype): bit-exact race[\(report.joined(separator: ","))] active=\(winners.sorted())\n".utf8))
        return !winners.isEmpty
    }

    /// One paired-8 self-check case: ONE `pair8VerifyKernel` launch against TWO
    /// sequential 4-row `verifyKernel` launches on identical inputs (separate
    /// segment copies), verifying 0-ULP bit equality across all 8 output rows,
    /// both next offsets, and the entire written KV segment buffer.
    private static func checkPair8(
        dtype: DType, frontier: Int, seed: UInt64, magnitude: Float
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let totalKeys = frontier + 8
        let rowPages = (totalKeys + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func makeSegment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentRef = makeSegment()
        let segmentCand = makeSegment()
        let queries =
            (MLXRandom.normal([1, qH, 8, headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)
        let keys = MLXRandom.normal([1, kvH, 8, headDim], key: MLXRandom.key(seed + 3)).asType(dtype)
        let values = MLXRandom.normal([1, kvH, 8, headDim], key: MLXRandom.key(seed + 4)).asType(dtype)
        let gate =
            (MLXRandom.normal([1, 8, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsetsA = MLXArray([Int32(frontier)])
        let metaA = MLXArray([Int32(frontier + 4), Int32(frontier), Int32(4), Int32(bound0)])
        let metaB = MLXArray([Int32(frontier + 8), Int32(frontier + 4), Int32(4), Int32(bound0)])
        let meta8 = MLXArray([Int32(frontier + 8), Int32(frontier), Int32(8), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let prev = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentRef, segmentCand, table, queries, keys, values, gate)

        let refLaunch = launch(dtype: dtype, kvH: kvH, qH: qH, qL: 4, verifyPlan: true, fast: false)
        let refA = refLaunch([
            queries[0..., 0..., 0 ..< 4, 0...], keys[0..., 0..., 0 ..< 4, 0...],
            values[0..., 0..., 0 ..< 4, 0...], gate[0..., 0 ..< 4, 0..., 0...],
            segmentRef, table, offsetsA, metaA, vbase, prev, scale,
        ])
        guard refA.count == 3 else { return false }
        let refB = refLaunch([
            queries[0..., 0..., 4 ..< 8, 0...], keys[0..., 0..., 4 ..< 8, 0...],
            values[0..., 0..., 4 ..< 8, 0...], gate[0..., 4 ..< 8, 0..., 0...],
            segmentRef, table, refA[2], metaB, vbase, refA[1], scale,
        ])
        guard refB.count == 3 else { return false }
        let cand = pair8Launch(dtype: dtype)([
            queries, keys, values, gate, segmentCand, table, offsetsA, meta8, vbase, prev, scale,
        ])
        guard cand.count == 5 else { return false }
        let refOut = concatenated([refA[0], refB[0]], axis: 1)
        let refFloat = refOut.asType(.float32)
        eval(refOut, refFloat, refA[1], refA[2], refB[1], refB[2], cand[0], cand[1], cand[2], cand[3], cand[4])
        let refVals = refFloat.asArray(Float.self)
        let gotSums = cand[4].asArray(Float.self)
        guard refVals.count == gotSums.count * 8 else { return false }
        for idx in 0 ..< gotSums.count {
            var s: Float = 0.0
            let base = idx * 8
            for j in 0 ..< 8 { s += refVals[base + j] }
            if s.bitPattern != gotSums[idx].bitPattern { return false }
        }
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(refOut) == bits(cand[0])
            && refA[2].asArray(Int32.self) == cand[2].asArray(Int32.self)
            && refB[2].asArray(Int32.self) == cand[3].asArray(Int32.self)
            && bits(segmentRef) == bits(segmentCand)
    }

    /// Load-time 0-ULP bit self-check of the paired 8-row QSA SDPA launch against
    /// two sequential 4-row `verifyKernel` launches. Independent of `fastVerdicts`.
    static func preCheckPair8(dtypes: [DType]) -> (checked: Int, failed: Int) {
        guard isEnabled, pair8Enabled, Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        let frontiers = [0, 1, 13, 33, 509, 636, maximumKeys - 8]
        var checked = 0
        var failed = 0
        for dtype in Set(dtypes) where dtype == .bfloat16 || dtype == .float16 {
            var same = true
            for (index, frontier) in frontiers.enumerated() where same {
                for (seed, magnitude) in [(UInt64(91), Float(1)), (UInt64(93), Float(6))] where same {
                    same = checkPair8(
                        dtype: dtype, frontier: frontier,
                        seed: seed + UInt64(16 * index), magnitude: magnitude)
                }
            }
            cacheLock.withLock { pair8Verdicts[dtype] = same }
            FileHandle.standardError.write(Data(
                "[qwen4-sdpa-pair8] \(dtype) (pipe=\(pair8PipeEnabled)): \(same ? "bit-exact, enabled" : "MISMATCH, disabled")\n"
                    .utf8))
            checked += 1
            if !same { failed += 1 }
        }
        return (checked, failed)
    }

    /// Load-time self-check of the fast verify launch at every width it
    /// serves (2 to 4 rows) for each of `dtypes`: short and long rows, windows
    /// that cross a page, the longest row, two input magnitudes. Returns
    /// (dtypes checked, failed); a failed dtype keeps `verifyKernel`.
    static func preCheckFast(dtypes: [DType]) -> (checked: Int, failed: Int) {
        guard isEnabled, fastEnabled, Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        let cases: [(width: Int, keys: Int)] = [
            (4, 600), (4, 642), (4, maximumKeys), (4, 37), (4, 5),
            (3, 515), (3, 649), (3, 34), (2, 640), (2, 529), (2, 3),
        ]
        var checked = 0
        var failed = 0
        for dtype in Set(dtypes) where dtype == .bfloat16 || dtype == .float16 {
            var same = true
            for (index, c) in cases.enumerated() where same {
                for (seed, magnitude) in [(UInt64(41), Float(1)), (UInt64(43), Float(6))] where same {
                    same = checkFast(
                        dtype: dtype, width: c.width, keys: c.keys,
                        seed: seed + UInt64(16 * index), magnitude: magnitude)
                }
            }
            cacheLock.withLock { fastVerdicts[dtype] = same }
            checked += 1
            if !same { failed += 1 }
        }
        if pair8Enabled { _ = preCheckPair8(dtypes: dtypes) }
        return (checked, failed)
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (decode: 0, verify: 0)
    static func record(width: Int) {
        lock.withLock { if width == 1 { counts.decode += 1 } else { counts.verify += 1 } }
    }
    static func snapshot() -> (decode: Int, verify: Int) { lock.withLock { counts } }
}

/// Load-time entry of the gate lanes (`PagedDirectVectorSDPA.preCheckLanes`).
public enum CBv2SDPAGateLanes {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_GATE_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckLanes() }
}

/// Load-time entry of the shorter verify tail (`PagedDirectVectorSDPA.preCheckTail`).
public enum CBv2SDPATail {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckTail() }
}

/// Load-time entry of the dense window's one call from 1,024 keys on
/// (`PagedCausalVectorVerify.preCheckTwoPass`).
public enum Qwen4DenseWindow1K {
    @discardableResult
    public static func preCheck() throws -> Bool? { try PagedCausalVectorVerify.preCheckTwoPass() }
}

/// The fast verify launch's load-time self-check (`PagedDirectVectorSDPA`).
public enum Qwen4PagedVerifySDPA {
    public static func preCheck(dtypes: [DType]) -> (checked: Int, failed: Int) {
        PagedDirectVectorSDPA.preCheckFast(dtypes: dtypes)
    }

    public static func preCheckPair8(dtypes: [DType]) -> (checked: Int, failed: Int) {
        PagedDirectVectorSDPA.preCheckPair8(dtypes: dtypes)
    }

    /// The fused q/k launch's self-check; nil when it does not apply.
    /// `prepare(rawQueries, rawKeys, ropeOffsets)` is the separate q/k launch.
    public static func preCheckPrework(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        PagedDirectVectorSDPA.preCheckPrework(
            dtype: dtype, queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
            rotaryDim: rotaryDim, prepare: prepare)
    }
}

/// The raw q/k projections of a verify window, for a launch that does their
/// norm and rope itself (`PagedDirectVectorSDPA`): `rawQueries [1, L, HQ, D]`
/// and `rawKeys [1, L, KVH, D]` (projection views), the norm weights and eps,
/// `logBase = log2(rope base)` and the rotary width.
public struct Qwen4QKPrework {
    public let rawQueries: MLXArray
    public let rawKeys: MLXArray
    public let queryNorm: MLXArray
    public let keyNorm: MLXArray
    public let eps: Float
    public let logBase: Float
    public let rotaryDim: Int

    public init(
        rawQueries: MLXArray, rawKeys: MLXArray, queryNorm: MLXArray, keyNorm: MLXArray,
        eps: Float, logBase: Float, rotaryDim: Int
    ) {
        self.rawQueries = rawQueries
        self.rawKeys = rawKeys
        self.queryNorm = queryNorm
        self.keyNorm = keyNorm
        self.eps = eps
        self.logBase = logBase
        self.rotaryDim = rotaryDim
    }
}
