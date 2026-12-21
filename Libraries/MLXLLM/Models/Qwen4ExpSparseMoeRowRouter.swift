// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import os

/// Opt-in row-owned A3B MoE prefill router:
/// `DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER=1`.
///
/// Qwen4 prompt windows (`Qwen4ExpSparseMoePrefill`) take the existing
/// row-owned two-stage top-8 tournament kernel (`qwen35A3BRowOwnedRoute`)
/// instead of the stock `argPartition` route. One threadgroup owns one
/// 256-expert probability row; the ids, normalized route scores and bf16
/// denominator accumulation are the stock route's, bit for bit.
///
/// Exact-`1` opt-in, default off. With the switch off (or a shape/dtype the
/// kernel does not serve), `Qwen4ExpSparseMoePrefill` calls its parent
/// `qwen35A3BStockRoute` unchanged.
enum Qwen4ExpSparseMoeRowRouter {
    static let envFlag = "DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER"

    static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    static let enabledByEnvironment = isEnabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    private static let calls = OSAllocatedUnfairLock(initialState: 0)
    static func resetInvocationCount() { calls.withLock { $0 = 0 } }
    static func invocationCount() -> Int { calls.withLock { $0 } }

    static func applies(probabilities: MLXArray, rows: Int) -> Bool {
        rows > 0 && probabilities.dtype == .bfloat16 && probabilities.ndim == 3
            && probabilities.dim(0) == 1 && probabilities.dim(1) == rows
            && probabilities.dim(2) == 256
    }

    static func route(
        probabilities: MLXArray, rows: Int
    ) -> (expertIDs: MLXArray, routeScores: MLXArray) {
        calls.withLock { $0 += 1 }
        return qwen35A3BRowOwnedRoute(probabilities, rows: rows)
    }
}
