// Copyright © 2026 Eigen Labs.

import Foundation

/// Default-off, environment-selected tuning shared by the Inkling 2, GLM5 Next,
/// Muse Glimmer, MiMo V2.6 and DeepSeek V4 families.
///
/// Every switch is unset by default: unset, unparseable, zero or negative
/// values keep the parent value, so reverting the change or removing the
/// variables restores the parent path. Command-buffer limits only partition
/// Metal operations into command buffers; results do not depend on the
/// partitioning. Large operation counts increase peak GPU memory; measure
/// memory before raising them. The DeepSeek V4 attention-sink flag cache keeps
/// the parent branch and arithmetic, and the Inkling 2 draft cap keeps exact
/// verification.
public enum FamilyInferenceTuning {
    /// Input bound for the command-buffer switches: 1 TiB, effectively
    /// unbounded, so only the operation count commits a buffer (as in Inkling 2
    /// and Gemma 4).
    public static let commandBufferInputMegabytes = 1 << 20

    /// Per-family command-buffer operation limit. `raw` unset, unparseable,
    /// zero or negative keeps `parent`; a positive integer sets the limit.
    public static func commandBufferOperations(_ raw: String?, parent: Int?) -> Int? {
        guard let raw,
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value > 0
        else { return parent }
        return value
    }

    /// Per-family positive integer switch: unset, unparseable or non-positive
    /// is nil (the parent value).
    public static func positiveInteger(_ raw: String?) -> Int? {
        guard let raw,
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value > 0
        else { return nil }
        return value
    }

    /// Only the on words enable a boolean tuning switch; unset and anything
    /// else keep the parent path.
    public static func isEnabled(_ raw: String?) -> Bool {
        guard let raw else { return false }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }
}
