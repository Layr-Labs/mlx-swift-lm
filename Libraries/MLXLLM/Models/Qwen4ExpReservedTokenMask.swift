// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// Qwen4-35B-A3B's reserved special-token slots, kept out of its head logits.
///
/// The `qwen4_moe` vocabulary has 248,320 rows: 248,044 byte-level tokens and
/// 276 special slots (248044–248319). The 33 named slots are 248044–248076;
/// the reference tokenizer calls the other 243 `<|reserved_token_N|>`. The
/// served `tokenizer.json` does not list them, so they decode to nothing and
/// no text encodes to them: a sampled one would be an invisible token.
///
/// The model's head sets their logits to `-inf` (`apply`), in the target head
/// and in the embedded MTP draft head, so every sampler (CBv2, MTP draft and
/// verify, the scalar iterator) sees the same masked row. Every other logit is
/// returned bit for bit, so greedy outputs and MTP acceptance are unchanged
/// unless a reserved slot would have been the argmax. Only `qwen4_moe` /
/// `qwen4_moe_text` with exactly that vocabulary are masked; Flash-Next
/// (`qwen4_exp*`) is untouched. `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=0`
/// (read once per process) turns the mask off.
public enum Qwen4ExpReservedTokenMask {
    public static let reservedIDs: ClosedRange<Int> = 248_077 ... 248_319
    public static let vocabularySize = 248_320
    public static let modelTypes: Set<String> = ["qwen4_moe", "qwen4_moe_text"]
    public static let environmentKey = "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"

    /// `environmentKey` as this process started with it: off for `0`,
    /// `false`, `no` or `off`.
    public static let enabledInProcess: Bool = enabled(
        environment: ProcessInfo.processInfo.environment)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a model of `modelType` with `vocabularySize` head rows masks.
    public static func applies(
        modelType: String, vocabularySize: Int, enabled: Bool = enabledInProcess
    ) -> Bool {
        enabled && vocabularySize == Self.vocabularySize && modelTypes.contains(modelType)
    }

    /// `makeMask()`, built once per process (immutable; shared by every
    /// masking model, outside its parameters).
    nonisolated(unsafe) public static let sharedMask: MLXArray = makeMask()

    /// `[vocabularySize]` booleans, true at the reserved IDs.
    public static func makeMask() -> MLXArray {
        var flags = [Bool](repeating: false, count: vocabularySize)
        for id in reservedIDs { flags[id] = true }
        return MLXArray(flags)
    }

    /// `logits` with the reserved IDs at `-inf` along the last axis; any other
    /// width is returned unchanged.
    public static func apply(_ logits: MLXArray, mask: MLXArray) -> MLXArray {
        guard logits.ndim > 0, logits.dim(-1) == vocabularySize else { return logits }
        return MLX.where(mask, MLXArray(-Float.infinity).asType(logits.dtype), logits)
    }
}
