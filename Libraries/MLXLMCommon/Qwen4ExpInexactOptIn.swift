// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 prefill NAX and pipelined GDN switches (A3B on M5 only,
// killable with `0`/`false`/`no`/`off`).

import Foundation

#if canImport(Metal)
import Metal
#endif

/// Qwen4 prefill switches whose fp32 reduction order differs from the legacy
/// 8x8 MMA / Kahan path: `DARKBLOOM_QWEN4_QSA_NAX`,
/// `DARKBLOOM_QWEN4_QSA_INDEXER_NAX` and `DARKBLOOM_QWEN4_GDN_PIPELINED`.
/// Enabled by default for A3B prefill on M5 (decode and MTP verification keep
/// their bit-exact kernels) in both Debug and Release builds; set any flag to
/// `0`, `false`, `no`, or `off` to restore the legacy prefill kernel.
package enum Qwen4ExpInexactOptIn: Sendable {
    package static let gpuName: String = {
        #if canImport(Metal)
        MTLCreateSystemDefaultDevice()?.name ?? ""
        #else
        ""
        #endif
    }()

    package static func qualified(modelType: String, gpu: String = gpuName) -> Bool {
        (modelType == "qwen4_moe" || modelType == "qwen4_moe_text")
            && ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"].contains(gpu)
    }

    /// Whether `flag` is enabled (default on; disabled by `0`, `false`, `no`,
    /// or `off`, trimmed and case-insensitive).
    package static func isEnabled(_ flag: String, environment: [String: String]) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// A launch timed on an M5 Ultra only: on there unless `flag` is an off
    /// word, on another M5 only when `flag` is `1`, `true`, `yes` or `on`.
    package static func onM5Ultra(
        _ flag: String, modelType: String, gpu: String = gpuName, environment: [String: String]
    ) -> Bool {
        guard qualified(modelType: modelType, gpu: gpu) else { return false }
        if gpu == "Apple M5 Ultra" { return isEnabled(flag, environment: environment) }
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }
}
