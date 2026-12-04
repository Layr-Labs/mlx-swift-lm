// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// The paged backend's prefill mirror (`PagedLayerCache.prefillMirrorAllowed`)
// for Qwen4 QSA layers in prefill. Without it every prompt chunk gathers the
// row's whole history out of the pages per QSA layer before the sparse
// attention reads its selected blocks: O(context) bytes per chunk per layer,
// so prefill slowed with the prompt length (the profile's qsa.kv_write grew
// from 4 to 15 ms per 2048-token chunk between 2K and 64K of context). The
// mirror keeps the prefilling row's K/V contiguous, written chunk by chunk,
// and holds the very bytes the pages hold, so attention reads the same values
// (bit-identical, `PagedLayerCache`). It is transient memory the pool does
// not charge, dropped when the row leaves its prompt, so it is armed only
// while one layer's mirror (K and V for the row's maximum length) fits
// 1/80 of physical memory (the 10 QSA layers: 1/8).
// Prompt chunks only (more than 16 rows): decode and verification windows
// read the pages. DARKBLOOM_QWEN4_PREFILL_MIRROR=1 arms it for prompt chunks
// regardless of the memory budget, =0 never.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMirror {
    static let envFlag = "DARKBLOOM_QWEN4_PREFILL_MIRROR"
    static let budgetDivisor: UInt64 = 80
    /// Windows of at most this many rows (decode and MTP verification) read
    /// the pages as before the mirror: they interleave with the compact
    /// paths' page-only writes and rollbacks.
    static let maximumVerifyRows = 16

    /// Arms or disarms `cache`'s mirror for its current row before a prefill
    /// chunk's K/V write.
    static func arm(
        _ cache: any CBv2AttendingLayerCache, keys: MLXArray,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        guard let paged = cache as? PagedLayerCache else { return }
        paged.prefillMirrorAllowed = admits(
            paged, keys: keys, environment: environment, physicalMemory: physicalMemory)
    }

    static func admits(
        _ paged: PagedLayerCache, keys: MLXArray, environment: [String: String],
        physicalMemory: UInt64
    ) -> Bool {
        guard keys.ndim == 4, keys.dim(2) > maximumVerifyRows else { return false }
        switch environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased() {
        case "1", "true", "on", "yes": return true
        case "0", "false", "off", "no": return false
        default: break
        }
        guard paged.rows.count == 1, let row = paged.rows.first as? PagedSequenceKV
        else { return false }
        let bytes =
            UInt64(2) * UInt64(keys.dim(1)) * UInt64(max(row.maxLength, 0))
            * UInt64(keys.dim(3)) * UInt64(keys.dtype.size)
        return bytes <= physicalMemory / budgetDivisor
    }
}
