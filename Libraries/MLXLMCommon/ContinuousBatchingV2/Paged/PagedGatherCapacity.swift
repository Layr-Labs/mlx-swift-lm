// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation

/// The shared multirow K/V gather (`PagedLayerCache.sharedRowWriteAndGather`)
/// allocated at a capacity rounded up to a token step instead of the step's
/// exact key count.
///
/// A batched dense decode step of Qwen4 A3B rows gathers every row's visible
/// K/V into one `[2, 1, kvHeads, total, D]` array per QSA layer. `total`
/// grows by one key per row every step, and MLX's buffer cache reuses a
/// cached buffer only up to two pages above the requested size, so the
/// gather missed the cache on EVERY step: a fresh MTLBuffer per QSA layer
/// (about 24 MB at 8 rows x 1.5K keys), each added to a residency set.
/// sd2 qd_stall (diag timelines with commit/scheduled times): at c8 x 1.5K
/// the GPU idled 2.3 ms a step with every command buffer committed 15-20 ms
/// ahead and no event, fence-all or eval-loop wait; the buffers were
/// scheduled late by the driver. Rounding `total` up to `tokenStep` keeps
/// the allocation's size for `tokenStep / rows` steps.
///
/// Exact by construction: the gathered slots land in the first `total`
/// columns at the same positions (the read kernel indexes by the output's
/// column count); the padding is zero-filled and every consumer reads only
/// its rows' `(start, count)` ranges inside `total`: `PagedRowsVectorSDPA`
/// (one launch below 1,024 keys, bounds `start + count`), the per-row
/// fallback's column views and the MTP verify windows' per-row views.
///
/// Taken only inside `qwen4Scope` (Qwen4 A3B's exact multirow attention sets
/// it around its bank call); every other family keeps the exact size.
/// `DARKBLOOM_QWEN4_GATHER_CAPACITY=0` (also `false/no/off`, read once) keeps
/// it for Qwen4 too.
public enum PagedGatherCapacity {
    public static let environmentKey = "DARKBLOOM_QWEN4_GATHER_CAPACITY"

    /// Keys of capacity per step (all rows together). At 8 rows the size
    /// holds for 128 decode steps; the padding is at most 2 MB a gather.
    /// A diag lane built with `-DQWEN4_GATHER_CAPACITY_STEP_512` measures
    /// 512 (a compile-time variant, never a runtime knob).
    #if QWEN4_GATHER_CAPACITY_STEP_512
    static let tokenStep = 512
    #else
    static let tokenStep = 1024
    #endif

    static let enabledByEnvironment: Bool = enabled(
        environment: ProcessInfo.processInfo.environment)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var enabledOverride: Bool?
    /// Tests only (nil: `tokenStep`).
    @TaskLocal public static var stepOverride: Int?

    /// Set by the Qwen4 A3B exact multirow attention around its bank call.
    @TaskLocal public static var qwen4Scope = false

    /// The gather's capacity for `total` keys: `total` rounded up to the
    /// step inside the scope with the switch on, else nil (the exact size).
    static func capacity(forTotal total: Int) -> Int? {
        guard qwen4Scope, enabledOverride ?? enabledByEnvironment, total > 0 else { return nil }
        let step = max(1, stepOverride ?? tokenStep)
        return (total + step - 1) / step * step
    }
}
