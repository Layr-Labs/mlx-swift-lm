// Copyright © 2026 Eigen Labs / Darkbloom.

import MLX
import MLXLMCommon

enum Qwen4ExpKernelProfile {
    static let key = "DARKBLOOM_QWEN4_KERNEL_PROFILE"
    static let disableKey = "DARKBLOOM_QWEN4_KERNEL_DISABLE"

    static func matches(_ config: Qwen4ExpTextConfiguration) -> Bool {
        config.isQwen4A3B && Qwen4ExpLongTopK.native(config) && config.layerTypes.count == 40
            && config.layerTypes.enumerated().allSatisfy {
                $0.element == ($0.offset % 4 == 3 ? "qwen_sparse_attention" : "linear_attention")
            }
    }

    static func resolve(_ config: Qwen4ExpTextConfiguration) -> [String: String]? {
        let e = Qwen4ExpEnvironment.processSnapshot
        guard e[key] == "P3:gdn" || e[key] == "P3:gdn-parent",
            matches(config), Device.defaultDevice().deviceType == .gpu else { return nil }
        return defaults(e, gpu: Qwen4ExpInexactOptIn.gpuName, architecture: GPU.deviceInfo().architecture)
    }

    // This composite has no experimental P1/P2/P3 defaults. Only request GDN replay.
    static func defaults(_ e: [String: String], gpu: String, architecture: String) -> [String: String]? {
        if e[key] == "P3:gdn-off" { return Qwen4ExpEnvironment.applyingGDNKill(e) }
        guard gpu == "Apple M5 Ultra", architecture == "applegpu_g17d",
            e[key] == "P3:gdn" || e[key] == "P3:gdn-parent" else { return nil }
        let prefix = "DARKBLOOM_QWEN4_"
        let conflicts = [
            "QSA_BLOCK_BITMAP", "QSA_B3_K_FIRST", "B3_LONG_TOPK", "B3_ADAPTIVE_TOPK",
            "B3_BLOCK_GATHER", "QSA_BATCHED_HEADPACK", "QSA_SCORE_STREAM", "QSA_SELECT_REFRESH",
            "B3_GATEUP_REUSE", "HC_FOLD3_WIDTH", "KERNEL_CHOICE_PINS",
        ]
        guard !conflicts.contains(where: { e[prefix + $0] != nil }) else { return nil }
        let disabled = Set((e[disableKey] ?? "").split(separator: ",").map(String.init))
        let state = prefix + "GDN_DEFERRED_STATE"
        let multi = prefix + "GDN_MULTIROW_DEFERRED"
        var result = e
        if e[state] == nil { result[state] = disabled.contains("GDN_DEFERRED_STATE") ? "0" : "1" }
        if e[key] == "P3:gdn", result[state] == "1", e[multi] == nil,
            !disabled.contains("GDN_DEFERRED_STATE"), !disabled.contains("GDN_MULTIROW_DEFERRED")
        {
            result[multi] = "1"
        }
        return result
    }
}
