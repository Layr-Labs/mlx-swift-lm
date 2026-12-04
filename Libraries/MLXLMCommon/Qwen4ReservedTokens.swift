// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// Qwen4's reserved special-token slots.
///
/// The model's vocabulary is 248,044 byte-level tokens plus 276 special slots
/// (248044–248319). The 33 named ones are 248044–248076; the reference
/// tokenizer names the other 243 `<|reserved_token_N|>`. The compat
/// `tokenizer.json` does not list them, so they decode to nothing and no text
/// encodes to them. They carry no meaning and must never be sampled.
public enum Qwen4ReservedTokens {
    /// First special slot (`<|endoftext|>`).
    public static let firstSpecialID = 248_044
    /// Reserved, unnamed slots.
    public static let reservedIDs: ClosedRange<Int> = 248_077 ... 248_319
    /// `config.json` `vocab_size`.
    public static let vocabularySize = 248_320

    public static func isReserved(_ id: Int) -> Bool { reservedIDs.contains(id) }

    /// An additive logit mask over `vocabularySize` entries (the logits' last
    /// axis): 0 for every token, -inf for reserved IDs below `vocabularySize`.
    public static func additiveMask(vocabularySize: Int, dtype: DType = .float32) -> MLXArray {
        var values = [Float](repeating: 0, count: vocabularySize)
        for id in reservedIDs where id < vocabularySize { values[id] = -Float.infinity }
        return MLXArray(values).asType(dtype)
    }
}

/// A `LogitProcessor` that keeps Qwen4's reserved IDs (248077–248319) from
/// being sampled. Compose it with the sampling processors (it is stateless).
public struct Qwen4ReservedTokenLogitProcessor: LogitProcessor {
    private let mask: MLXArray
    private let vocabularySize: Int

    public init(vocabularySize: Int = Qwen4ReservedTokens.vocabularySize, dtype: DType = .float32) {
        self.vocabularySize = vocabularySize
        self.mask = Qwen4ReservedTokens.additiveMask(vocabularySize: vocabularySize, dtype: dtype)
    }

    public mutating func prompt(_ prompt: MLXArray) {}

    public func process(logits: MLXArray) -> MLXArray {
        // Logits padded beyond the mask (or a smaller head) are left alone.
        guard logits.dim(-1) == vocabularySize else { return logits }
        return logits + mask.asType(logits.dtype)
    }

    public mutating func didSample(token: MLXArray) {}
}
