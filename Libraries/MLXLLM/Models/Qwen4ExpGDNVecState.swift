// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// The fused GDN window step (`Qwen4ExpGDNFusedStep`, decode and verify
/// windows) reads each value row's FP32 recurrent state as one `float4` per
/// lane (where the row is contiguous and 16-byte aligned; the strided scalar
/// read otherwise) and writes the state stack as one `float4` per lane,
/// instead of four strided scalar loads and four scalar stores. The same
/// four values move: output, conv stack and state stack are BIT-IDENTICAL
/// (the recurrence, its Kahan `kv_mem` and every `simd_sum` are unchanged).
/// REF KI1b (interleaved, 200-link dependent chains on captured layer-2
/// inputs): 15.03 -> 13.09 us a launch at S = 1, 20.16 -> 18.16 at S = 3, at
/// today's 1,024 threads. Set per decoder layer as a task-local scope (Qwen4
/// call sites only). `qwen4_moe` by default; an on word extends it to
/// Flash-Next; `DARKBLOOM_QWEN4_GDN_VEC_STATE=0` (also `false/no/off`, read
/// once) keeps today's kernels.
enum Qwen4ExpGDNVecState {
    static let environmentKey = "DARKBLOOM_QWEN4_GDN_VEC_STATE"

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    /// The calling Qwen4 decoder layer's choice (`Qwen4ExpDecoderLayer.vecGDNState`);
    /// false outside one.
    @TaskLocal static var scope = false

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}
