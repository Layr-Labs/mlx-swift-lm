// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The `qwen4_moe` target head over a one-request window (an MTP or DFlash
/// verify window `[1, W, H]`, W = 2 ... `Qwen4ExpAffineQMV.maxMultiTokens`)
/// on the dequantize-once multi-token QMV instead of the token-grouped one.
///
/// The token-grouped kernel gives every window row its own two SIMD groups,
/// each of which unpacks the same 6-bit head packs again (ROWSLOPE §A: 0.206
/// ms per extra verify row on sd2). The multi-token kernel unpacks each pack
/// to float once per SIMD group and feeds every row. Batched decode rows
/// (`[B, 1, H]`) already take it by default (`multirowMultiTokenEnabled`:
/// 0.137 ms per extra row).
///
/// Both run it with `rowsPerSimdgroup` (2) output rows per SIMD group, not
/// the default 4 at head size: per launch on the served 6-bit head (sd2,
/// dflash/sd2/results/qb-p1.json) 2 rows per SIMD group took 458 / 609 /
/// 1180 µs at W = 2 / 4 / 8, 4 rows 580 / 717 / 1354 and the token-grouped
/// kernel 533 / 934 / 1806. Passed from here only, so no other caller's
/// launch changes (Flash-Next, Qwen 3.5/3.6).
///
/// Exact: every row keeps the one-token kernel's products and accumulation
/// order (`qmv_qdot_unpacked`); only where a weight's integer-to-float
/// conversion happens moves, and that converts to the same float. So each
/// window row has the bits of that token decoded alone, as with the
/// token-grouped kernel (`Qwen4ExpAffineQMVTests.multiTokenRowsKeepTheirOneTokenBits`,
/// `Qwen4ExpMultirowHeadTests`). One-token calls and calls wider than
/// `maxMultiTokens` are unchanged. The MTP draft head
/// (`Qwen4ExpMTP.headLogits`) does not come here.
///
/// Since #4, calls of 2 ... 8 rows take the exact tile QMV
/// (`Qwen4ExpTileQMV`, its head table: the whole call in one window chunk,
/// unrolled) ahead of the multi-token kernel: on a 413 MB bank every window
/// chunk is its own pass over the weights. Per launch on sd2
/// (dflash/sd2/results/qb-p5.json) 436 / 549 / 690 / 970 µs at W = 2 / 4 / 5
/// / 8 vs 460 / 605 / 838 / 1182 on the multi-token kernel; same bits. Its
/// kinds are self-checked at model load with the GDN and o_proj ones.
///
/// `DARKBLOOM_QWEN4_HEAD_TILE=0` (also `false/no/off`, read once per process)
/// keeps the multi-token head (two rows per SIMD group) without the tile and
/// skips the head's load-time tile self-checks; the GDN and o_proj tiles are
/// unaffected. `DARKBLOOM_QWEN4_HEAD_MULTIROW=0` keeps the token-grouped head
/// (no multi-token kernel, no tile). `DARKBLOOM_QWEN4_QMV_TILE=0` turns every
/// tile off, the head's included.
enum Qwen4ExpMultirowHead {
    static let environmentKey = "DARKBLOOM_QWEN4_HEAD_MULTIROW"

    /// `environmentKey` as this process started with it.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a target of `modelType` takes the multi-token window head.
    static func applies(modelType: String, enabled: Bool = enabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// Output rows per SIMD group of the head's multi-token launches.
    static let rowsPerSimdgroup = 2

    static let tileEnvironmentKey = "DARKBLOOM_QWEN4_HEAD_TILE"

    /// `tileEnvironmentKey` as this process started with it: the head's 2 ...
    /// 8-row calls on the tile QMV (`Qwen4ExpTileQMV`). On unless
    /// `0/false/no/off`.
    static let tileEnabledInProcess: Bool = tileEnabled(environment: Qwen4ExpEnvironment.snapshot)

    static func tileEnabled(environment: [String: String]) -> Bool {
        let raw = environment[tileEnvironmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// The unmasked head logits through the exact affine QMV: when
    /// `multiToken`, 2 ... 8 rows on the tile QMV if `tile`, windows on the
    /// multi-token kernel otherwise and every multi-token launch at
    /// `rowsPerSimdgroup`; else the environment's route.
    static func logits(
        _ lmHead: Linear, _ hidden: MLXArray, multiToken: Bool, tile: Bool = tileEnabledInProcess,
        packedHead: Qwen4ExpPackedHead? = nil
    ) -> MLXArray {
        Qwen4ExpAffineQMM.apply(
            lmHead, hidden, multiToken: multiToken ? true : nil,
            multiTokenRows: multiToken ? rowsPerSimdgroup : nil,
            tile: multiToken && tile ? true : nil, packedHead: packedHead)
    }
}
