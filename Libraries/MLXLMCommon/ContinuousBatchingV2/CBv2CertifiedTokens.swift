// CBv2CertifiedTokens.swift
//
// Opt-in seam for models that choose decode tokens from their final hidden
// states with a proof that each token equals the one the full vocabulary
// product and the default sampler would give, while reading only part of the
// unembedding.

import Foundation
import MLX

/// A model that can fulfill a `CBv2CertifiedTokenRequest`. Models that do not
/// conform are never asked, so their steps are unchanged.
public protocol CBv2CertifiedTokenModel: AnyObject {
    /// False keeps every step on the full product (the model's own switch).
    var cbv2SupportsCertifiedTokens: Bool { get }
    /// True when the model can also fulfill a single-row greedy certified-token
    /// offer on a sampling prefill chunk. Defaults to `false` so decode-only
    /// conformers never receive unfulfillable prefill offers.
    var cbv2SupportsPrefillCertifiedTokens: Bool { get }
    /// The vocabulary size of the model's logits (the sampler is configured for it before the
    /// forward).
    var cbv2CertifiedVocabularySize: Int { get }
    /// A `logit_bias` below this value takes its token out of any greedy choice (no two finite
    /// logits of the model are that far apart), and the model fulfills a verify offer that names
    /// such tokens (`CBv2CertifiedTokenRequest.bans`). nil, the default: the model takes no bans,
    /// and every row with a bias keeps the full product.
    var cbv2CertifiedBanCeiling: Float? { get }
    /// Builds whatever the certified path needs and compiles its kernels, so no request pays for
    /// it. EngineV2 calls it once at construction when the seam is on.
    func cbv2WarmCertifiedTokens()
}

extension CBv2CertifiedTokenModel {
    public var cbv2SupportsPrefillCertifiedTokens: Bool { false }
    public var cbv2CertifiedBanCeiling: Float? { nil }

    /// Per row the one token its bias bans, -1 for a row without a bias. nil when no row has a
    /// bias, the model takes no bans, a row's bias is anything else than one banned token, or two
    /// rows ban different tokens.
    func certifiedBans(_ biases: [[Int: Float]]) -> [Int32]? {
        guard biases.contains(where: { !$0.isEmpty }), let ceiling = cbv2CertifiedBanCeiling
        else { return nil }
        var banned: Int32?
        var rows: [Int32] = []
        for bias in biases {
            guard let (token, weight) = bias.first else {
                rows.append(-1)
                continue
            }
            guard bias.count == 1, weight.isFinite, weight < ceiling, token >= 0,
                token < cbv2CertifiedVocabularySize, banned ?? Int32(token) == Int32(token)
            else { return nil }
            banned = Int32(token)
            rows.append(Int32(token))
        }
        return rows
    }

    public func cbv2WarmCertifiedTokens() {}
}

/// Optional, request-owned `[k]` int32 device draft tokens for the current
/// single-request (`B == 1`) rectangular MTP verification forward.
/// Position `r` (`0 ..< k`) verifies `draftTokens[r]`; position `k` is the bonus row.
public enum CBv2MTPVerificationDraftTokens {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// One decode forward's offer, set as `current` around the forward. The default sampler makes
/// it (`CBv2DefaultSampler.planCertifiedTokens`) only when its configured draw for these rows
/// is `argmax(logits)` (greedy rows) or `argmax(softmax(logits / T) / noise)` (temperature-only
/// rows) with nothing else applied, and the engine only when no other reader needs the step's
/// logits (diagnostics, prompt-frontier capture, MTP history). A model may fulfill it and
/// return placeholder logits; if it does not, it returns real logits and the engine samples them
/// as before. `DARKBLOOM_CERTIFIED_TOKENS=0` disables the seam.
public final class CBv2CertifiedTokenRequest: @unchecked Sendable {
    @TaskLocal public static var current: CBv2CertifiedTokenRequest?
    @TaskLocal static var enabledOverride: Bool? = nil

    static func parseEnabled(_ raw: String?) -> Bool {
        guard let raw else { return true }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return true }
        return !["0", "false", "off", "no"].contains(trimmed)
    }

    private static let enabledFromEnvironment: Bool = parseEnabled(
        ProcessInfo.processInfo.environment["DARKBLOOM_CERTIFIED_TOKENS"])

    public static var enabled: Bool { enabledOverride ?? enabledFromEnvironment }

    /// Rows of the step, in batch order.
    public var rows: Int { greedy.count }
    public let vocabularySize: Int
    /// Per row: argmax of the logits (true) or the temperature-only Gumbel race (false).
    public let greedy: [Bool]
    /// The sampler pipeline's `[B, 1]` temperature divisor (greedy rows 1), nil when no row
    /// divides. A certified race must divide by exactly this tensor.
    public let temperature: MLXArray?
    /// The `[B, vocab]` Exp(1) noise the sampler would draw this step (greedy rows 1), nil when
    /// every row is greedy. The sampler's token is `argmax(softmax(logits / T) / noise)`.
    public let noise: MLXArray?
    /// Per row a token the greedy choice must leave out, -1 for none; nil when no row bans one.
    /// Only a model with a `cbv2CertifiedBanCeiling` gets such an offer.
    public let bans: [Int32]?
    /// False when the step still computes prompt tokens (a one-token prompt or a one-token final
    /// prompt chunk is decode-shaped but prefill phase). The engine never offers then; models
    /// that require decode phase check this too.
    public let decodePhase: Bool

    public private(set) var tokens: MLXArray?
    public private(set) var nonFinite: MLXArray?
    public private(set) var candidateCounts: MLXArray?

    init(
        vocabularySize: Int, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?,
        bans: [Int32]? = nil, decodePhase: Bool = true
    ) {
        precondition(bans.map { $0.count == greedy.count } ?? true, "one ban entry per row")
        self.vocabularySize = vocabularySize
        self.greedy = greedy
        self.temperature = temperature
        self.noise = noise
        self.bans = bans
        self.decodePhase = decodePhase
    }

    public var isFulfilled: Bool { tokens != nil }

    /// `tokens` and `nonFinite`: `[rows]` int32, the step's tokens and the engine's non-finite
    /// flags (`CBv2NonFiniteLogits.flags`) of the full logits. `candidateCounts`: model-defined
    /// telemetry, never read on the step path.
    public func fulfill(tokens: MLXArray, nonFinite: MLXArray, candidateCounts: MLXArray) {
        precondition(!isFulfilled, "certified token request fulfilled twice")
        precondition(
            tokens.shape == [rows] && nonFinite.shape == [rows],
            "certified tokens must be [rows]")
        self.tokens = tokens.asType(.int32)
        self.nonFinite = nonFinite.asType(.int32)
        self.candidateCounts = candidateCounts
    }
}

extension EngineLoopV2 {
    /// The sampler's offer for a decode step over `ids`, or nil when the model does not take
    /// offers, the step is not entirely in the decode phase (a one-token prompt or final prompt
    /// chunk is decode-shaped but still computes prompt tokens), or another consumer of the
    /// step's logits needs the full product. Configures the sampler for these rows (as
    /// `sample` would).
    func certifiedTokenRequest(
        ids: [CBv2RequestID], pendingSampledTokens: MLXArray?, allDecodePhase: Bool,
        otherLogitReaders: Bool
    ) -> CBv2CertifiedTokenRequest? {
        guard allDecodePhase, CBv2CertifiedTokenRequest.enabled, !otherLogitReaders,
            logitDiagnostic == nil,
            let sampler = sampler as? CBv2DefaultSampler,
            let certifying = model as? any CBv2CertifiedTokenModel,
            certifying.cbv2SupportsCertifiedTokens
        else { return nil }
        return sampler.planCertifiedTokens(
            vocab: certifying.cbv2CertifiedVocabularySize, requestIDs: ids,
            pendingSampledTokens: pendingSampledTokens, decodePhase: allDecodePhase,
            rowContext: { [scheduler] in ids.map { Self.samplerRow(scheduler.record(for: $0)!) } })
    }

    func noteCertifiedStep(_ request: CBv2CertifiedTokenRequest) {
        certifiedTokenSteps += 1
        certifiedTokenRows += request.rows
    }
}
