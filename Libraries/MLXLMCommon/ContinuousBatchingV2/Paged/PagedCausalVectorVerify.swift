// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 QSA exact verify below the two-pass threshold: one causal SDPA call
// for a request's verify window instead of one mask-free call per column.
//
// MLX's one-pass vector kernel (`sdpa_vector`, chosen for fewer than 1,024
// keys on every Apple GPU class when the window times the GQA factor is at
// most 32) gives each query its own threadgroup, deals key i to simdgroup
// i mod 32, and with `do_causal` skips every key past the query's own
// position before it is read: column t of the window visits exactly the
// keys of its own prefix, in the same order, as a one-query call over that
// prefix, and the cross-simdgroup reduction reads only those simdgroups'
// running max, sum and output. So every column keeps its serial bits. At
// 1,024 keys and beyond MLX takes the two-pass kernel, whose block count and
// unrolled key groups depend on the key count; a causal rectangle there
// changed frozen 1K output (`c3040910…` vs `54e2a1f5…`), so those windows
// keep the per-column calls. Kill: DARKBLOOM_QWEN4_VERIFY_CAUSAL_SDPA=0.

import Foundation
import MLX

enum PagedCausalVectorVerify {
    /// The one-pass vector kernel's key bound (MLX routes 1,024+ keys to
    /// the two-pass kernel on Max/Ultra GPUs).
    static let maximumKeys = 1023
    /// MLX's vector kernel: query length × GQA factor ≤ 32.
    static let maximumQuerySimdgroups = 32

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_VERIFY_CAUSAL_SDPA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Whether one causal call reproduces the per-column calls: a Qwen4 QSA
    /// layer, 2...8 columns within the vector kernel's query bound, fewer
    /// than 1,024 keys, and column t of `width` attending exactly the first
    /// `keys - (width - 1 - t)` gathered keys from `keysStart` (unwindowed).
    static func applies(
        enabled layerEligible: Bool, width: Int, queryHeads: Int, kvHeads: Int,
        keysStart: Int, keys: Int, columnLengths: [(start: Int, length: Int)],
        override: Bool? = nil
    ) -> Bool {
        guard override ?? enabled, layerEligible, (2 ... 8).contains(width), kvHeads > 0,
            queryHeads % kvHeads == 0, width * (queryHeads / kvHeads) <= maximumQuerySimdgroups,
            keys >= width, keys <= maximumKeys, columnLengths.count == width
        else { return false }
        return columnLengths.enumerated().allSatisfy { t, column in
            column.start == keysStart && column.length == keys - (width - 1 - t)
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record() { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}
