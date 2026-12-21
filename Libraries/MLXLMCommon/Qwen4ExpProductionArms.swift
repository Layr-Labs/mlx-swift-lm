// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation

/// Explicit default-OFF production-gated switches for the goal-critical Qwen4
/// arms measured by W15-23 DELTA1c/DELTA2, W15-26 and W12E, plus the W17-15
/// SB20 lossless decode bank arm and the W23-01 GQA 8 QSA de-padding arm.
///
/// Each arm is a set of exact reviewed environment values, scoped to the
/// qualified Qwen4-35B-A3B model types on Apple M5 Ultra. The parent path is
/// unchanged for every other model, every other chip, every unset value and
/// every value outside the reviewed set (unset, restoring and unreviewed
/// values run the parent path byte for byte):
///
/// - `cohortDepthOne`: `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH=1` with
///   `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=5` (policy-only depth cap; E arm).
/// - `sparseVerifyBatch`: `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH=1` (E arm).
/// - `sparseSelectWide`: `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE=1` (E+wide arm;
///   drops the reviewed serving profile when on).
/// - `w12eOverlay`: `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32` with
///   `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY=1` (W12E plain B1 overlay arm; drops
///   the reviewed serving profile when on).
/// - `sb20Decode`: `DARKBLOOM_QWEN4_DECODE_MOE_SB20=1` (single-window decode
///   routed front/tail lossless 20-bit scale+bias banks; drops the reviewed
///   serving profile when on).
/// - `qsaGQA8Depad`: `DARKBLOOM_QWEN4_QSA_GQA8_DEPAD=1` (GQA 8 QSA half-warp
///   and score-bank de-padding; `applegpu_g17d` Apple M5 Ultra only; drops
///   the reviewed serving profile when on).
///
/// The provider's LaunchAgent forwards only the canonical reviewed value (or
/// `0` for a recognized restoring value) of each managed key; unreviewed
/// values are left out. The cache/checkpoint identity hashes the canonical
/// reviewed on token and treats every parent-path value as absent, so an
/// explicit restoring value restores the parent identity byte for byte.
public enum Qwen4ExpProductionArms: Sendable {
    public enum Arm: String, CaseIterable, Sendable {
        case cohortDepthOne
        case sparseVerifyBatch
        case sparseSelectWide
        case w12eOverlay
        case sb20Decode
        case qsaGQA8Depad
    }

    public static let cohortDepthKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
    public static let cohortRowsKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
    public static let sparseVerifyKey = "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"
    public static let sparseSelectWideKey = "DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE"
    public static let headpackScoreKey = "DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE"
    public static let pooledOverlayKey = "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY"
    public static let sb20DecodeKey = "DARKBLOOM_QWEN4_DECODE_MOE_SB20"
    public static let qsaGQA8DepadKey = "DARKBLOOM_QWEN4_QSA_GQA8_DEPAD"

    public static let reviewedCohortRows = "5"
    public static let qualifiedModelTypes: Set<String> = ["qwen4_moe", "qwen4_moe_text"]
    public static let qualifiedGPU = "Apple M5 Ultra"
    public static let qualifiedArchitecture = "applegpu_g17d"

    /// Every key whose forwarding and cache identity the production policy owns.
    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS` is not owned here: the reviewed
    /// restore registry already forwards its exact values (`4`, `5`).
    public static let managedKeys: Set<String> = [
        cohortDepthKey, sparseVerifyKey, sparseSelectWideKey,
        headpackScoreKey, pooledOverlayKey, sb20DecodeKey, qsaGQA8DepadKey,
    ]

    static func normalized(_ raw: String?) -> String? {
        guard let raw else { return nil }
        return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// The canonical reviewed on token for `key`, or nil when `raw` is unset,
    /// restoring or unreviewed.
    public static func reviewedOnValue(key: String, raw: String?) -> String? {
        guard managedKeys.contains(key), let norm = normalized(raw) else { return nil }
        switch key {
        case cohortDepthKey, sparseVerifyKey, sparseSelectWideKey, pooledOverlayKey,
            sb20DecodeKey, qsaGQA8DepadKey:
            return norm == "1" ? "1" : nil
        case headpackScoreKey:
            return norm == "32" ? "32" : (norm == "64" ? "64" : nil)
        default:
            return nil
        }
    }

    /// Whether `raw` is a recognized restoring off spelling for a managed key.
    public static func isRestoringValue(key: String, raw: String?) -> Bool {
        guard managedKeys.contains(key), let norm = normalized(raw) else { return false }
        return ["0", "false", "no", "off"].contains(norm)
    }

    /// The installed-service forwarding map for managed keys. A reviewed on
    /// token is written in canonical form (`1`, `32` or `64`), a recognized
    /// restoring value as `0`, and every unreviewed value is omitted.
    public static func forwarding(from environment: [String: String]) -> [String: String] {
        var out: [String: String] = [:]
        for key in managedKeys {
            guard let raw = environment[key] else { continue }
            if let on = reviewedOnValue(key: key, raw: raw) {
                out[key] = on
            } else if isRestoringValue(key: key, raw: raw) {
                out[key] = "0"
            }
        }
        return out
    }

    /// The value a managed key contributes to the checkpoint identity: the
    /// canonical reviewed on token when on, and nil (absent, parent identity)
    /// for every parent-path value.
    public static func cacheIdentityValue(key: String, raw: String?) -> String? {
        guard managedKeys.contains(key) else { return raw }
        return reviewedOnValue(key: key, raw: raw)
    }

    /// Whether a managed key leaves the reviewed serving profile valid:
    /// true for every parent-path value (unset, restoring, unreviewed), false
    /// for a reviewed on token. Nil for keys outside the policy.
    public static func keepsServingProfile(key: String, raw: String?) -> Bool? {
        guard managedKeys.contains(key) else { return nil }
        return reviewedOnValue(key: key, raw: raw) == nil
    }

    /// Exact model-type and chip scope for the production arms.
    public static func qualifies(modelType: String?, gpu: String) -> Bool {
        guard let modelType, qualifiedModelTypes.contains(modelType) else { return false }
        return gpu == qualifiedGPU
    }

    public static func cohortDepthOneActive(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu) else { return false }
        guard reviewedOnValue(key: cohortDepthKey, raw: environment[cohortDepthKey]) == "1"
        else { return false }
        return environment[cohortRowsKey] == reviewedCohortRows
    }

    public static func sparseVerifyBatchActive(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu) else { return false }
        return reviewedOnValue(key: sparseVerifyKey, raw: environment[sparseVerifyKey]) != nil
    }

    public static func sparseSelectWideActive(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu) else { return false }
        return reviewedOnValue(key: sparseSelectWideKey, raw: environment[sparseSelectWideKey]) != nil
    }

    public static func headpackVariant(environment: [String: String], gpu: String) -> Int? {
        guard gpu == qualifiedGPU,
            let on = reviewedOnValue(key: headpackScoreKey, raw: environment[headpackScoreKey])
        else { return nil }
        return Int(on)
    }

    /// Model-scoped headpack variant for callers that carry the target's model
    /// type; exact `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra only.
    public static func headpackVariant(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Int? {
        guard qualifies(modelType: modelType, gpu: gpu) else { return nil }
        return headpackVariant(environment: environment, gpu: gpu)
    }

    public static func w12eOverlayActive(environment: [String: String], gpu: String) -> Bool {
        guard gpu == qualifiedGPU else { return false }
        return reviewedOnValue(key: headpackScoreKey, raw: environment[headpackScoreKey]) == "32"
            && reviewedOnValue(key: pooledOverlayKey, raw: environment[pooledOverlayKey]) == "1"
    }

    public static func w12eOverlayActive(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu) else { return false }
        return w12eOverlayActive(environment: environment, gpu: gpu)
    }

    /// Single-window decode SB20 lossless routed scale+bias banks: reviewed
    /// exact `1`, `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra only.
    public static func sb20DecodeActive(
        environment: [String: String], modelType: String?, gpu: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu) else { return false }
        return reviewedOnValue(key: sb20DecodeKey, raw: environment[sb20DecodeKey]) == "1"
    }

    /// Exact model-type, GPU-name and architecture scope for the GQA 8 QSA
    /// de-padding arm. Apple M5 Ultra (`applegpu_g17d`) only; unknown or other
    /// chips run the parent `H_PAD=16`/`WM=2` kernels.
    public static func qsaGQA8DepadActive(
        environment: [String: String], modelType: String?, gpu: String, architecture: String
    ) -> Bool {
        guard qualifies(modelType: modelType, gpu: gpu),
            architecture == qualifiedArchitecture
        else { return false }
        return reviewedOnValue(key: qsaGQA8DepadKey, raw: environment[qsaGQA8DepadKey]) == "1"
    }
}
