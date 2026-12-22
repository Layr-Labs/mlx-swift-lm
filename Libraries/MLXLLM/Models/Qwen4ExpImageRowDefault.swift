// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// The default of the two switches that let Qwen4 requests with images draft in
/// groups (`DARKBLOOM_QWEN4_MTP_IMAGE_REQUESTS`, `DARKBLOOM_QWEN4_MULTIROW_POSITIONS`):
/// on for the GPU they were measured on, an M5 Ultra, and off for every other
/// one. A set value decides anywhere.
enum Qwen4ExpImageRowDefault {
    static let measuredGPU = "applegpu_g17d"
    static let gpu = GPU.deviceInfo().architecture

    /// `0`, `false`, `no` or `off` is off, `1`, `true`, `yes` or `on` is on,
    /// trimmed and in any case. Anything else keeps the default.
    static func isOn(_ value: String?, gpu: String = Self.gpu) -> Bool {
        switch word(value) {
        case "0", "false", "no", "off": false
        case "1", "true", "yes", "on": true
        default: gpu == measuredGPU
        }
    }

    /// Only `1`, `true`, `yes` or `on`, trimmed and in any case.
    static func isAsked(_ value: String?) -> Bool {
        ["1", "true", "yes", "on"].contains(word(value))
    }

    private static func word(_ value: String?) -> String {
        value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    }
}
