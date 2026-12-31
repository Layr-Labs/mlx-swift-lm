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
//
// `DARKBLOOM_QWEN4_DENSE_WINDOW_1K=1` (M5 Ultra): from 1,024 keys on for the
// window's FIRST column, one causal call as well. Every column then takes the
// two-pass kernel by itself too, and on this chip with 128 blocks for any
// count below 16,384, so key i lies in block i mod 128 in both calls and is
// skipped where it comes after the column. A window that starts below 1,024
// mixes both kernels and keeps the per-column calls. Compared at load
// (`preCheckTwoPass`); without a passed check it stays off.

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
        override: Bool? = nil, twoPass: Bool = false
    ) -> Bool {
        guard override ?? enabled, layerEligible, (2 ... 8).contains(width), kvHeads > 0,
            queryHeads % kvHeads == 0, width * (queryHeads / kvHeads) <= maximumQuerySimdgroups,
            keys >= width,
            keys <= maximumKeys || (twoPass && twoPassCovers(width: width, keys: keys)),
            columnLengths.count == width
        else { return false }
        return columnLengths.enumerated().allSatisfy { t, column in
            column.start == keysStart && column.length == keys - (width - 1 - t)
        }
    }

    static let twoPassEnvironmentKey = "DARKBLOOM_QWEN4_DENSE_WINDOW_1K"
    static let twoPassEnabled =
        ProcessInfo.processInfo.environment[twoPassEnvironmentKey] == "1"
    /// Tests only (nil: the process's setting).
    nonisolated(unsafe) static var twoPassOverride: Bool?
    /// Qwen4 attends densely up to its 2,048-token budget.
    static let maximumTwoPassKeys = 2_048
    /// `preCheckTwoPass`'s verdict (nil: not checked in this process).
    nonisolated(unsafe) private static var twoPassVerdict: Bool?

    /// Whether every column of a window over `keys` keys takes the two-pass kernel by itself.
    static func twoPassCovers(width: Int, keys: Int) -> Bool {
        keys - (width - 1) > maximumKeys && keys <= maximumTwoPassKeys
            && (twoPassOverride ?? twoPassEnabled) && lock.withLock { twoPassVerdict == true }
    }

    /// Load-time check of the causal call from 1,024 keys on: every column against its own
    /// mask-free call, bf16 at Qwen4's geometry, keys and values as a view of a longer
    /// buffer, at the ends of the range and in it. Nil where it is off or not this chip.
    @discardableResult
    static func preCheckTwoPass() throws -> Bool? {
        guard twoPassOverride ?? twoPassEnabled,
            Device.defaultDevice().deviceType == .gpu,
            GPU.deviceInfo().architecture == "applegpu_g17d"
        else { return nil }
        if let known = lock.withLock({ twoPassVerdict }) { return known }
        let same = try twoPassDifferences().isEmpty
        lock.withLock { twoPassVerdict = same }
        let result = same ? "passed" : "FAILED, every column keeps its own call"
        FileHandle.standardError.write(
            Data("[qwen4-dense-window-1k] load-time check \(result)\n".utf8))
        return same
    }

    /// The columns whose bits differ, as `width/keys/column`.
    static func twoPassDifferences(
        firsts: [Int] = [1_024, 1_025, 1_151, 1_152, 1_400, 1_535, 1_536, 2_045]
    ) throws -> [String] {
        let (heads, kvHeads, dim) = (16, 2, 256)
        let scale = Float(1) / Float(dim).squareRoot()
        var found: [String] = []
        for width in 2 ... 4 {
            let parts = MLXRandom.split(key: MLXRandom.key(UInt64(4_100 + width)), into: 3)
            let raw = MLXRandom.normal([1, width, heads, dim], key: parts[0]).asType(.bfloat16)
            let store = [parts[1], parts[2]].map {
                MLXRandom.normal([1, kvHeads, 2_304, dim], key: $0).asType(.bfloat16)
            }
            eval([raw] + store)
            // The projection's own layout, and the one the rotary kernel writes.
            for queries in [raw.transposed(0, 2, 1, 3), contiguous(raw.transposed(0, 2, 1, 3))] {
                for first in firsts where first + width - 1 <= maximumTwoPassKeys {
                    let keys = first + width - 1
                    func attend(
                        _ q: MLXArray, _ n: Int, _ mask: MLXFast.ScaledDotProductAttentionMaskMode
                    ) -> MLXArray {
                        MLXFast.scaledDotProductAttention(
                            queries: q, keys: store[0][0..., 0..., 0 ..< n, 0...],
                            values: store[1][0..., 0..., 0 ..< n, 0...], scale: scale, mask: mask)
                    }
                    let window = attend(queries, keys, .causal)
                    let same = (0 ..< width).map { t in
                        let column = t ..< t + 1
                        return all(
                            window[0..., 0..., column, 0...].view(dtype: .uint16)
                                .== attend(queries[0..., 0..., column, 0...], first + t, .none)
                                .view(dtype: .uint16))
                    }
                    try withError { error in
                        eval(same)
                        try error.check()
                    }
                    for (t, equal) in same.enumerated() where !equal.item(Bool.self) {
                        found.append("\(width)/\(keys)/\(t)")
                    }
                }
            }
        }
        return found
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record() { lock.withLock { calls += 1 } }
    /// A window's call, whichever kernel it took.
    static func record(width: Int, keys: Int) {
        record()
        if keys > maximumKeys { CBv2WayCounts.took(.denseWindow1K, width) }
    }
    static func snapshot() -> Int { lock.withLock { calls } }
}
