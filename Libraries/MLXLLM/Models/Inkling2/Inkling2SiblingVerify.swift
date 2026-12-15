// Adaptive LoopSeer Root-Fork / Depth-1-Fork sibling verification carrier.
// Propagates a device-resident `[1]` int32 flag through target attention and
// short-convolution kernels with zero host sync and zero extra PSOs:
// - W=3 (k=2): `0` = linear [carry, d0, d1], `1` = sibling [carry, d0_top1, d0_top2].
// - W=4 (k=3): `0` = linear [carry, d0, d1, d2], `1` = sibling [carry, d0_top1, d1, d0_top2],
//   `2` = depth-1 fork [carry, d0, d1_top1, d1_top2].
// The sibling is always the last row. Flag `1`: logical position qstart + 1, attending the
// keys up to qstart and its own key; its short-conv state is the one after the carry row.
// Flag `2`: logical position qstart + 2 (second child of d0), attending the keys up to
// qstart + 1 and its own key; its short-conv state is the one after the d0 row.

import Foundation
import MLX
import MLXLMCommon

public enum Inkling2SiblingVerify {
    static func parseBoolEnv(
        _ name: String, default fallback: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[name] else { return fallback }
        return !["0", "false", "off", "no"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    private static func floatEnv(_ name: String, _ fallback: Float) -> Float {
        guard let raw = ProcessInfo.processInfo.environment[name],
            let v = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)), v.isFinite
        else { return fallback }
        return v
    }

    private static let envEnabled: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_SIBLING_VERIFY", default: true)

    private static let overrideLock = NSLock()
    private nonisolated(unsafe) static var _enabledOverrideForTesting: Bool? = nil

    /// Test-only scoped override for `DARKBLOOM_INKLING2_SIBLING_VERIFY` (propagates across GCD queues).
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

    public static var enabled: Bool {
        overrideLock.withLock { _enabledOverrideForTesting } ?? envEnabled
    }

    /// Minimum `p(d0_top2)` required to fork slot 2 to `d0_top2` when `p2 > p1 * p_step1`.
    public static let minSecondProb: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_MIN_P", 0.15)

    /// Minimum `p(d0_top2)` required to upgrade `rowCount = 2 -> 3` with `[t0, d0_top1, d0_top2]`
    /// when `RowSkip` would otherwise drop row 2 (`cumP < threshold2`).
    public static let upgradeThreshold: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_UPGRADE_T2", 0.28)

    /// Root fork for three-draft rounds (`DARKBLOOM_INKLING2_SIBLING_K3`, default on with
    /// `enabled`): the last draft slot takes `d0_top2` when that beats the linear `d2` row.
    private static let envK3Enabled: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3", default: true)
    public static var k3Enabled: Bool { enabled && envK3Enabled }

    /// Minimum `p(d0_top2)` for the three-draft fork (`DARKBLOOM_INKLING2_SIBLING_K3_MIN_P`).
    public static let k3MinSecondProb: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_MIN_P", 0.10)

    /// Minimum `p(d0_top2)` to upgrade `rowCount = 3 -> 4` with the fork when `RowSkip` would
    /// drop the `d2` row (`DARKBLOOM_INKLING2_SIBLING_K3_UPGRADE_T3`; capped at `threshold3`).
    public static let k3UpgradeThreshold: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_UPGRADE_T3", 2.0)

    /// Minimum `p(d0_top2)` to fork with `rowCount = 2 -> 4` (`[carry, d0, d1, d0_top2]`) when
    /// RowSkip dropped the `d1` row (`DARKBLOOM_INKLING2_SIBLING_K3_PREV2_T`; `2.0` = off).
    public static let k3Prev2Threshold: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_PREV2_T", 2.0)

    /// Minimum `p(d0_top2)` to fork with `rowCount = 1 -> 4` when RowSkip dropped the `d0` row
    /// (`DARKBLOOM_INKLING2_SIBLING_K3_PREV1_T`; `2.0` = off).
    public static let k3Prev1Threshold: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_PREV1_T", 2.0)

    /// Fork when `p(d0_top2) * ratio > p(d0) p(d1) p(d2)` (`DARKBLOOM_INKLING2_SIBLING_K3_RATIO`).
    public static let k3Ratio: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_RATIO", 1.0)

    /// Depth-1 fork for three-draft rounds (`DARKBLOOM_INKLING2_SIBLING_K3_D1`, default on with
    /// `k3Enabled`): the last draft slot takes `d1_top2` (`[carry, d0, d1_top1, d1_top2]`, flag `2`)
    /// when `p(d0) p(d1_top2)` beats both the linear `d2` row and the root fork's `p(d0_top2)`.
    private static let envK3Depth1Enabled: Bool = parseBoolEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_D1", default: true)
    public static var k3Depth1Enabled: Bool { k3Enabled && envK3Depth1Enabled }

    /// Minimum `p(d0) p(d1_top2)` for the depth-1 fork (`DARKBLOOM_INKLING2_SIBLING_K3_D1_MIN_P`).
    public static let k3Depth1MinProb: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_D1_MIN_P", 0.10)

    /// Minimum `p(d0) p(d1_top2)` to upgrade `rowCount = 3 -> 4` or `2 -> 4` with the depth-1 fork
    /// (`DARKBLOOM_INKLING2_SIBLING_K3_D1_UPGRADE_T3`; `2.0` = off).
    public static let k3Depth1UpgradeThreshold: Float = floatEnv(
        "DARKBLOOM_INKLING2_SIBLING_K3_D1_UPGRADE_T3", 2.0)

    /// Depth-1 fork when `p(d0) p(d1_top2) * ratio > p(d0) p(d1) p(d2)`
    /// (`DARKBLOOM_INKLING2_SIBLING_K3_D1_RATIO`).
    public static let k3Depth1Ratio: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_D1_RATIO", 1.0)

    /// Device-only `p1`-gated fork-vs-chain mode (`DARKBLOOM_INKLING2_P1_FORK=0..3`, default `0`).
    public static let p1ForkMode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_FORK"],
            let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), (0 ... 3).contains(v)
        else { return 0 }
        return v
    }()

    public static let p1ForkGateEnv: Float? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_FORK_GATE"],
            let v = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)), v.isFinite
        else { return nil }
        return v
    }()

    @TaskLocal public static var p1ForkOverride: Int? = nil
    public static var p1ForkActive: Int { p1ForkOverride ?? p1ForkMode }

    public static var p1ForkGate: Float {
        if p1ForkOverride == nil, let g = p1ForkGateEnv { return g }
        switch p1ForkActive {
        case 1: return 0.45
        case 2: return 0.55
        case 3: return 0.65
        default: return 0.0
        }
    }

    public static func withFlag<T>(_ f: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPSiblingVerifyFlag.$current.withValue(f.map { .init($0) }, operation: body)
    }

    static var current: MLXArray? {
        guard enabled else { return nil }
        return CBv2MTPSiblingVerifyFlag.current?.array
    }

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        init() { eval(zero) }
    }
    private static let constants = Constants()
    static var zero: MLXArray { constants.zero }
}
