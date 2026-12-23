// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// A request's recurrence step (two to four tokens) with the distances of its data in the text.
///
/// The step reads four slices of the input projection's output, so today it takes every distance
/// from a small buffer of its own, ten a launch. Here it takes the projection's whole dense row
/// (MLX copies one that isn't dense). Same values, same operations, same order; compared at load
/// with the step it replaces. After `GDN_STEP_ROW` of the mlx.fast challenge for Qwen4
/// (Meganpark980320, iwantaname21), here for several requests too.
///
/// Off unless `DARKBLOOM_QWEN4_SPACING_IN_TEXT` is `1`.
enum Qwen4ExpSpacing {
    static let environmentKey = "DARKBLOOM_QWEN4_SPACING_IN_TEXT"
    private static let raw = Qwen4ExpEnvironment.processSnapshot[environmentKey]?
        .trimmingCharacters(in: .whitespaces)
    static let stepAsked = raw == "1"
    /// The load checks only: takes the new launch before it has passed.
    @TaskLocal static var checking = false

    private static let lock = NSLock()
    nonisolated(unsafe) private static var step: Bool?
    static var stepServes: Bool { stepAsked && (checking || lock.withLock { step == true }) }
    /// One difference anywhere keeps the present step.
    static func noteStep(_ same: Bool) { lock.withLock { step = same && step != false } }

    /// `text` with numbers for the strides it reads, nil where one is not listed.
    static func dense(_ text: String, _ strides: [(name: String, values: [Int])]) -> String? {
        var out = text
        for (name, values) in strides {
            for (axis, value) in values.enumerated() {
                out = out.replacingOccurrences(of: "\(name)_strides[\(axis)]", with: "\(value)")
            }
        }
        return out.contains("_strides") || out.contains("_shape") ? nil : out
    }

    /// The packed recurrence step on the input projection's rows `[1, S, 12352]`: q, k, v, then
    /// z, b and a.
    static func stepSource(_ packed: String) -> String? {
        dense(
            packed,
            [
                ("qkv", [0, 12_352, 1]), ("zg", [0, 12_352, 128, 1]), ("ga", [0, 12_352, 1]),
                ("gb", [0, 12_352, 1]), ("st", [0, 8_192, 1]), ("cw", [4, 1]), ("alog", [1]),
                ("dtb", [1]), ("nw", [1]), ("state_in", [0, 16_384, 128, 1]),
            ]
        ).map {
            """
            const device T* const qkv = fused;
            const device T* const zg = fused + 8192;
            const device T* const gb = fused + 12288;
            const device T* const ga = fused + 12320;

            """ + $0
        }
    }

    static func takesStep(
        _ row: MLXArray?, steps: Int, keyHeads: Int, valueHeads: Int, channels: Int
    ) -> Bool {
        guard stepServes, let row else { return false }
        return keyHeads == 16 && valueHeads == 32 && channels == 8_192
            && row.shape == [1, steps, 12_352] && row.dtype == .bfloat16
    }
}
