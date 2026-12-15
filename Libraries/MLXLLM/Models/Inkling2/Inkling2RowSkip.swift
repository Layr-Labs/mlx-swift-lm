import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static func parseBoolEnv(
        _ name: String, default fallback: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[name] else { return fallback }
        return !["0", "false", "off", "no"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    private static let envEnabled: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_ROW_SKIP", default: true)

    private static let overrideLock = NSLock()
    private nonisolated(unsafe) static var _enabledOverrideForTesting: Bool? = nil

    /// Test-only scoped override for `DARKBLOOM_INKLING2_ROW_SKIP` (propagates across GCD queues).
    static func withEnabledOverrideForTesting<T>(_ value: Bool?, _ body: () throws -> T) rethrows
        -> T
    {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try body()
    }

    static func withEnabledOverrideForTesting<T>(
        _ value: Bool?, _ body: () async throws -> T
    ) async rethrows -> T {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try await body()
    }

    static var enabled: Bool {
        overrideLock.withLock { _enabledOverrideForTesting } ?? envEnabled
    }

    private static func parseThreshold(_ name: String) -> Float? {
        guard let raw = ProcessInfo.processInfo.environment[name],
            let parsed = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            parsed.isFinite
        else { return nil }
        return parsed
    }

    static let threshold1: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T1") ?? 0.25
    static let threshold2: Float =
        parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T2")
        ?? parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD") ?? 0.35
    static let threshold3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T3") ?? 0.30
    static let threshold4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T4") ?? 0.30
    static let marginal1: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M1") ?? 0.00
    static let marginal2: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M2") ?? 0.00
    static let marginal3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M3") ?? 0.00
    static let marginal4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M4") ?? 0.00
    static let tailAlpha: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_TAIL_ALPHA") ?? 0.0
    static let gateDeadSteps: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_ROW_SKIP_GATE_STEPS", default: true)
    static let markovProbGateEnabled: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT", default: true)
    static var threshold: Float { threshold2 }

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let five = MLXArray([Int32(5)])
        let unlimited = MLXArray([Int32(1 << 20)])
        // `[flag, candidate token, candidate p bits, candidate mode]`: no candidate, mode 0 (off).
        let emptySibling = MLXArray([Int32(0), Int32(-1), Int32(0), Int32(0)])
        init() { eval(one, oneRow, three, four, five, unlimited, emptySibling) }
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
    static var five: MLXArray { constants.five }
    static var unlimited: MLXArray { constants.unlimited }
    static var emptySibling: MLXArray { constants.emptySibling }
    static var current: MLXArray? { enabled ? CBv2MTPVerificationRowLimit.current?.array : nil }
    static var rows: MLXArray {
        enabled ? (CBv2MTPVerificationRowLimit.current?.array ?? unlimited) : unlimited
    }

    static func routingInputs(_ inputs: [MLXArray]) -> [MLXArray] {
        guard enabled else { return inputs }
        var result = inputs
        result.append(rows)
        return result
    }
}

struct Inkling2DSparkRowSelection {
    let ids: MLXArray
    let probability: MLXArray
    let rowCount: MLXArray
    let siblingState: MLXArray?
}
