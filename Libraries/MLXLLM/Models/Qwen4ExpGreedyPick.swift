// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The greedy token and the non-finite flag of each `qwen4_moe` decode row
/// across many threadgroups, through the engine's certified-token seam
/// (`CBv2CertifiedTokenModel`).
///
/// With every row greedy and nothing but the identity between the logits
/// and the draw (the seam's own offer conditions), the default sampler's
/// token is MLX's `argMax(logits.asType(.float32))` and the engine's flag is
/// `CBv2NonFiniteLogits.flags(logits)`. Both are single-threadgroup
/// reductions over the 248,320-wide vocabulary: about 54 us and 18 us per
/// decode step on sd2 (qd_gpu2), on the step's critical path.
///
/// `pick` computes the same two values on 31 threadgroups per row and one
/// SIMD group to combine them (`CBv2ParallelArgMax`, the shared
/// implementation; its comparator and flag are MLX's).
/// `DARKBLOOM_QWEN4_GREEDY_PICK=0` keeps the model off the seam, so the
/// engine samples the logits as before.
enum Qwen4ExpGreedyPick {
    static let environmentKey = "DARKBLOOM_QWEN4_GREEDY_PICK"

    /// `environmentKey` as this process started with it. On unless
    /// `0/false/no/off`.
    static let enabledInProcess = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only: true takes offers for any model type, false never.
    @TaskLocal static var gateOverride: Bool?

    /// Whether a model of `modelType` takes certified-token offers
    /// (`qwen4_moe`, the switch on).
    static func applies(modelType: String?, enabled: Bool = enabledInProcess) -> Bool {
        if let gateOverride { return gateOverride }
        guard enabled, let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    static let threads = CBv2ParallelArgMax.threads
    /// Values per threadgroup of the first pass (32 per thread).
    static let chunk = CBv2ParallelArgMax.chunk
    static let maxRows = CBv2ParallelArgMax.maxRows

    /// `(argMax(logits.asType(.float32), axis: -1).asType(.int32),
    /// CBv2NonFiniteLogits.flags(logits))` for `logits [rows, vocab]`, or nil
    /// where not covered (`CBv2ParallelArgMax.pick`).
    static func pick(_ logits: MLXArray) -> (tokens: MLXArray, nonFinite: MLXArray)? {
        CBv2ParallelArgMax.pick(logits)
    }

    /// Fulfills `request` (this forward's certified-token offer) from
    /// `logits [B, 1, vocab]` when every row is greedy, and returns the
    /// placeholder logits the engine then ignores; nil (nothing fulfilled)
    /// otherwise.
    static func fulfill(_ request: CBv2CertifiedTokenRequest?, logits: MLXArray) -> MLXArray? {
        guard let request, !request.isFulfilled, request.temperature == nil,
            request.noise == nil, !request.greedy.contains(false), request.rows >= 1,
            logits.ndim == 3, logits.dim(0) == request.rows, logits.dim(1) == 1,
            logits.dim(2) == request.vocabularySize,
            let picked = pick(logits.reshaped([request.rows, request.vocabularySize]))
        else { return nil }
        request.fulfill(
            tokens: picked.tokens, nonFinite: picked.nonFinite,
            candidateCounts: MLXArray.zeros([request.rows], dtype: .int32))
        return MLXArray.zeros([request.rows, 1, 1], dtype: .float32)
    }
}

/// `DARKBLOOM_QWEN4_SAMPLER_FUSED`: the engine's sampled decode for this
/// model takes its argmaxes (the sampled draw, greedy rows beside sampled
/// ones, MTP verify windows) and its decode / verify non-finite flags through
/// `CBv2ParallelArgMax` (`CBv2ModelCapabilities.parallelArgMaxSampling`), and
/// skips the greedy argmax and mask when no row is greedy: the same tokens
/// and flags, without MLX's one-threadgroup reductions over the 248,320-wide
/// vocabulary. Unset: `qwen4_moe`; `1/true/yes/on` any Qwen4 target;
/// `0/false/no/off` MLX's ops. Read once.
enum Qwen4ExpSamplerFused {
    static let environmentKey = "DARKBLOOM_QWEN4_SAMPLER_FUSED"

    static let overrideInProcess = parse(Qwen4ExpEnvironment.snapshot[environmentKey])

    static func parse(_ raw: String?) -> Bool? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(value) { return true }
        if ["0", "false", "no", "off"].contains(value) { return false }
        return nil
    }

    /// Whether a model of `modelType` declares the capability.
    static func applies(modelType: String?, override: Bool? = overrideInProcess) -> Bool {
        if let override { return override }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }
}

/// `DARKBLOOM_QWEN4_TOPK_FIRST_DRAW`: when every sampled row of a batch takes
/// the top-k-first path (`DARKBLOOM_CBV2_TOPK_FIRST`, on in the provider), this
/// model's sampled rows draw from that path's candidates
/// (`CBv2ModelCapabilities.topKFirstDrawVocabulary`, `CBv2TopKFirstDraw`: the
/// kept tokens, then MLX's own ops on them), the step draw and MTP
/// verification together: the same tokens. Unset: `qwen4_moe`;
/// `1/true/yes/on` any Qwen4 target; `0/false/no/off` the masked row as
/// before. Read once.
enum Qwen4ExpTopKFirstDraw {
    static let environmentKey = "DARKBLOOM_QWEN4_TOPK_FIRST_DRAW"

    static let overrideInProcess = Qwen4ExpSamplerFused.parse(
        Qwen4ExpEnvironment.snapshot[environmentKey])

    static func applies(modelType: String?, override: Bool? = overrideInProcess) -> Bool {
        if let override { return override }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }
}

extension Qwen4ExpTextModel: CBv2CertifiedTokenModel {
    public var cbv2SupportsCertifiedTokens: Bool { greedyPick }
    public var cbv2CertifiedVocabularySize: Int { vocabularySize }

    /// Compiles both launches at load.
    public func cbv2WarmCertifiedTokens() {
        guard greedyPick,
            let picked = Qwen4ExpGreedyPick.pick(
                MLXArray.zeros([1, vocabularySize], dtype: .bfloat16))
        else { return }
        eval(picked.tokens, picked.nonFinite)
    }
}

extension Qwen4ExpModel: CBv2CertifiedTokenModel {
    public var cbv2SupportsCertifiedTokens: Bool { languageModel.cbv2SupportsCertifiedTokens }
    public var cbv2CertifiedVocabularySize: Int { languageModel.cbv2CertifiedVocabularySize }
    public func cbv2WarmCertifiedTokens() { languageModel.cbv2WarmCertifiedTokens() }
}
