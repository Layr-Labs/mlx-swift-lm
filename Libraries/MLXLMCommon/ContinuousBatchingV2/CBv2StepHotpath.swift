// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// `DARKBLOOM_CBV2_STEP_HOTPATH`: reads immutable paged-pool metadata from a
/// cache built once at pool construction instead of re-sorting group keys and
/// re-deriving the quantized flag on every decode step, reuses the scalar
/// dimension arrays `CBv2ParallelArgMax` passes to its kernels, and reuses the
/// zero sink array the segmented merge passes when a layer has no sinks. Unset
/// or anything other than `1`, `true`, `yes`, `on` keeps the parent
/// per-step derivation, fresh scalar arrays and fresh zero sinks. No arithmetic
/// or scheduling changes. Read once per process.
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

    /// Tests only: a task-scoped replacement for the environment's choice.
    @TaskLocal static var overrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? enabledInProcess }

    static let scalarDims = CBv2ScalarDimsCache()
    static let zeroSinks = CBv2ZeroSinksCache()

    static func zeroSinkArray(queryHeads: Int) -> MLXArray {
        zeroSinks.array(queryHeads)
    }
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

/// Immutable `[max(8, queryHeads)]` float32 zero sink arrays for padded merge
/// signatures. Frozen after creation; MLXArray reads are thread-safe.
final class CBv2ZeroSinksCache: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Int: MLXArray] = [:]

    func array(_ queryHeads: Int) -> MLXArray {
        let count = max(8, queryHeads)
        return lock.withLock {
            if let existing = values[count] { return existing }
            let created = MLXArray.zeros([count], dtype: .float32)
            if values.count >= 16 { values.removeAll(keepingCapacity: true) }
            values[count] = created
            return created
        }
    }
}
