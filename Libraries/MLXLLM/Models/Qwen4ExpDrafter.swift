// Copyright © 2026 Eigen Labs Inc.

import CryptoKit
import Foundation
import MLX

/// Which of Qwen's MTP heads for the 35B-A3B a checkpoint carries, and the draft
/// settings measured with it.
///
/// The revised head drafts its second token better from its own next state than
/// from the estimate the first head needs (`Qwen4ExpMTPNextState`), and a second
/// draft pays for three requests too. A Mac can change its model version while it
/// serves, and some keep the first head, so the choice belongs to the loaded head
/// and not to the process. Drafts only: the target verifies every token with any
/// setting.
enum Qwen4ExpDrafter: String, Sendable {
    /// The head of the model's release (Hugging Face `1818a053`).
    case first
    /// The head Qwen replaced it with (Hugging Face `b2ba2a33`).
    case revised
    /// Any other head: the process's settings, as before.
    case unknown

    /// `DARKBLOOM_QWEN4_MTP_BY_DRAFTER=1`: the revised head takes its own settings
    /// instead of the shipped ones. An operator's own value for a setting wins.
    static let environmentKey = "DARKBLOOM_QWEN4_MTP_BY_DRAFTER"
    static let nextStateKey = Qwen4ExpMTPNextState.envFlag
    static let secondDraftKey = "DARKBLOOM_QWEN4_MTP_COHORT_SECOND_DRAFT"

    /// Norm weights no quantization changes, about 5 KB together.
    static let fingerprintKeys = [
        "pre_fc_norm_embedding.weight",
        "layers.0.self_attn.k_norm.weight",
        "layers.0.self_attn.indexer.k_layernorm.weight",
    ]

    private static let known: [String: Self] = [
        "4491efe52044d59d80ef211496f4710e9a700ebb64916997367b8331156ae784": .first,
        "b5c3f2e6d8742907bee83336c4a7339af8e41305bd71e225884a9780028b6eed": .revised,
    ]

    /// SHA-256 over the bytes of `fingerprintKeys` in that order; nil where one is
    /// missing or stored in another type.
    static func fingerprint(_ weights: [String: MLXArray]) -> String? {
        var hash = SHA256()
        for key in fingerprintKeys {
            guard let weight = weights[key], weight.dtype == .bfloat16 else { return nil }
            hash.update(data: weight.asData(access: .copy).data)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// The head whose `mtp.` tensors, prefix removed, these are.
    static func identify(_ weights: [String: MLXArray]) -> Self {
        fingerprint(weights).flatMap { known[$0] } ?? .unknown
    }

    struct Settings: Sendable, Equatable {
        /// Whether the second draft reads the estimate of the target's next state.
        var estimatesNextState: Bool
        /// The least mean probability of the first drafts for a second one, with two
        /// and with three requests; nil keeps one draft each.
        var secondDraftFloors: [Float?]?
        var thirdDraftFloors: [Float?]?

        func secondDraftFloor(requests: Int) -> Float? {
            Self.floor(secondDraftFloors, requests)
        }

        func thirdDraftFloor(requests: Int) -> Float? {
            secondDraftFloor(requests: requests) == nil
                ? nil : Self.floor(thirdDraftFloors, requests)
        }

        private static func floor(_ floors: [Float?]?, _ requests: Int) -> Float? {
            guard let floors, requests == 2 || requests == 3 else { return nil }
            return floors[min(requests - 2, floors.count - 1)]
        }
    }

    /// The revised head's floors for two and three requests, measured on an M5 Ultra
    /// with production's image jobs.
    static let revisedSecondDraftFloors: [Float?] = [0.65, 0.75]

    /// `process` with the parts this head has its own values for.
    /// - Parameter readsCohortDepth: whether several requests can draft twice at all.
    func settings(
        process: Settings, environment: [String: String], readsCohortDepth: Bool
    ) -> Settings {
        guard self == .revised, environment[Self.environmentKey] == "1" else { return process }
        var own = process
        if !Self.setByOperator(Self.nextStateKey, environment) { own.estimatesNextState = false }
        if readsCohortDepth, !Self.setByOperator(Self.secondDraftKey, environment) {
            own.secondDraftFloors = Self.revisedSecondDraftFloors
        }
        return own
    }

    /// Whether the key carries a value the provider did not inject as its default.
    static func setByOperator(_ key: String, _ environment: [String: String]) -> Bool {
        guard let value = environment[key], !value.isEmpty else { return false }
        let injected = (environment[Qwen4ExpMTPDepthPolicy.injectedMarkerKey] ?? "")
            .split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        return !injected.contains(key)
    }
}
