// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// `DARKBLOOM_CBV2_STEP_HOTPATH`: reads immutable paged-pool metadata from a
/// cache built once at pool construction instead of re-sorting group keys and
/// re-deriving the quantized flag on every decode step, and reuses the scalar
/// dimension arrays `CBv2ParallelArgMax` passes to its kernels. Unset or
/// anything other than `1`, `true`, `yes`, `on` keeps the parent per-step
/// derivation and fresh scalar arrays. No arithmetic or scheduling changes.
/// Read once per process.
enum CBv2StepHotpath {
    static let environmentKey = "DARKBLOOM_CBV2_STEP_HOTPATH"

    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static let enabledInProcess = enabled(environment: ProcessInfo.processInfo.environment)

    /// Tests only: replaces the environment's choice. Set it only while no
    /// engine runs, and do not run tests reading the environment in parallel.
    nonisolated(unsafe) static var overrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? enabledInProcess }

    static let scalarDims = CBv2ScalarDimsCache()
}

/// Immutable `[value]` int32 kernel inputs, bounded to a small vocabulary of
/// values (a model's vocabulary and chunk count). MLXArray reads are
/// thread-safe for already-built arrays.
final class CBv2ScalarDimsCache: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Int32: MLXArray] = [:]

    func array(_ value: Int32) -> MLXArray {
        lock.withLock {
            if let existing = values[value] { return existing }
            let created = MLXArray([value])
            if values.count >= 16 { values.removeAll(keepingCapacity: true) }
            values[value] = created
            return created
        }
    }
}
