// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Opt-in Qwen4 MTP depth policy (`DARKBLOOM_QWEN4_MTP_DEPTH_POLICY`, off by
/// default): one width cap per planned decode-row count, scoped to `qwen4_moe`
/// and `qwen4_moe_text` targets on M5-family chips.
///
/// Every qualified verify window fits the eight-row exact-multirow kernels and
/// the compact QSA verify kernels: one decode row may plan at most two drafts
/// (the default width gate still trims it to one or two), two through four
/// rows draft at most one token per row (two to four verify columns; at most
/// eight token rows), and five or more rows decode plain. With the switch off
/// no caller reads the table or the caps and every existing path is unchanged.
/// Policy only: drafts are proposals and every committed token remains the
/// target's own token at any depth.
enum Qwen4ExpMTPDepthPolicy: Sendable {
    static let environmentKey = "DARKBLOOM_QWEN4_MTP_DEPTH_POLICY"

    /// Provider-injected cohort row cap and the marker naming the SDK
    /// defaults the provider injected (operator values are never listed).
    static let cohortMaximumRowsKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
    static let injectedMarkerKey = "DARKBLOOM_SDK_DEFAULTS_INJECTED"

    /// Exact multirow plans of this many rows or more decode plain under the
    /// policy (the Qwen4 default; B1-B4 may draft).
    static let cohortMaximumRows = 5

    /// Draft-depth caps for 1 ... 8 planned decode rows; wider plans take the
    /// last entry (0). Chosen so `rows * (1 + depth) <= 8` for every layout:
    /// 1 row at depth 2 verifies 3 token rows, 2-4 rows at depth 1 verify
    /// 4-8, and 5-8 rows verify plain.
    static let depthCaps = [2, 1, 1, 1, 0, 0, 0, 0]

    /// Whether the switch carries an on word (`1`, `true`, `yes`, `on`, trimmed
    /// and case-insensitive). Every other value, unset included, is off.
    static func isEnabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    /// The switch is on and the target/chip pair is qualified
    /// (`Qwen4ExpInexactOptIn.qualified`: `qwen4_moe` or `qwen4_moe_text` on
    /// Apple M5, M5 Pro, M5 Max or M5 Ultra). Unknown chips never apply.
    static func applies(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String]
    ) -> Bool {
        isEnabled(environment: environment)
            && Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
    }

    /// The policy's depth cap for a plan of `decodeRows` decode rows.
    static func depthCap(decodeRows: Int) -> Int {
        guard decodeRows > 0 else { return 0 }
        return depthCaps[min(decodeRows, depthCaps.count) - 1]
    }

    /// The drafter's cap: the existing environment cap unchanged with the
    /// policy off, and the tighter of it and the policy cap with the policy on.
    static func resolvedDepthCap(
        decodeRows: Int, environmentCap: Int?, policyActive: Bool
    ) -> Int? {
        guard policyActive else { return environmentCap }
        let cap = depthCap(decodeRows: decodeRows)
        return environmentCap.map { min($0, cap) } ?? cap
    }

    /// Whether `COHORT_MAX_ROWS` carries the provider's injected release
    /// default (`2`) and the injection marker names it. An operator-set value
    /// is not in the marker and is never treated as injected.
    static func injectedCohortMaximumRows(environment: [String: String]) -> Bool {
        let raw = environment[cohortMaximumRowsKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard raw == "2" else { return false }
        let marker = environment[injectedMarkerKey] ?? ""
        return marker.split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines)
        }.contains(cohortMaximumRowsKey)
    }

    /// The cohort row cap: the existing/base value unchanged with the policy
    /// off or for unqualified targets; with it on, an unset cap or the marked
    /// provider-injected default `COHORT_MAX_ROWS=2` resolves to the policy's
    /// `cohortMaximumRows`, while an explicit operator value is respected
    /// (the injected marker is what tells the two apart).
    static func resolvedCohortMaximumRows(
        base: Int?, modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String]
    ) -> Int? {
        guard applies(modelType: modelType, gpu: gpu, environment: environment) else {
            return base
        }
        let raw = environment[cohortMaximumRowsKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if raw == nil || raw == "" { return cohortMaximumRows }
        if injectedCohortMaximumRows(environment: environment) { return cohortMaximumRows }
        return base
    }
}
