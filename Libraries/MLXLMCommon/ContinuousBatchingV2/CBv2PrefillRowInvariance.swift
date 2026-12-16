// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// Prompt chunks built in MLX's prefill-row scope (`GPU.withPrefillRowInvariance`).
///
/// In the scope a quantized product of two or more rows splits K as a product of
/// `referenceRows` rows would, and head-dim 256 attention on NAX takes the fused kernel
/// from 16 queries. Paged prompt attention already blocks queries in 128s from the
/// chunk start, so a prompt then has the same bits however it is cut on multiples of
/// 128, and a prefix restored at such a position continues a cold run bit for bit.
/// Decode rows, mixed decode and prompt steps, MTP verification and drafts stay outside
/// the scope. Prompt chunks built by MTP prompt forwards are `.prefill` forwards and are
/// inside the scope.
///
/// Not covered by the scope (see Layr-Labs/mlx#71):
/// - one-row products keep `qmv` and attention with eight or fewer queries keeps the
///   vector kernels, so a final prompt tail of one token is not chunk-invariant; on NAX
///   a tail of 9-15 queries stays composed. A restored prefix should leave at least 16
///   tokens when the suffix is computed on a NAX GPU (at least 2 rows on other GPUs), or
///   end on the checkpoint;
/// - cuts off the 128-token grid differ on GPUs without neural accelerators;
/// - MoE families (Qwen 3.5/3.6 MoE, Gemma 4, Qwen 4) are not qualified.
public enum CBv2PrefillRowInvariance {

    /// A model family with its own gate.
    public enum Family: String, Sendable, CaseIterable {
        /// Dense Qwen 3.5 text models (`Qwen35Model` or `Qwen35TextModel` without
        /// experts): Qwen 3.5 9B, Qwen 3.8 27B.
        case qwen35Dense = "qwen3_5_dense"
    }

    /// Families whose chunk census and reuse proof passed. Only these can be on.
    public static let qualified: Set<Family> = [.qwen35Dense]

    /// Families on without the environment switch. Add a qualified family here to
    /// turn it on by default.
    public static let defaultOn: Set<Family> = []

    /// `1` (`on`, `true`, `yes`) turns the scope on for every qualified family, `0`
    /// (`off`, `false`, `no`) off for all; anything else keeps `defaultOn`. Read once.
    ///
    /// The key deliberately starts with `DARKBLOOM_CBV2_`: the provider's
    /// complete-checkpoint identity filters `processEnvironment`/slot `environment` by
    /// these prefixes, so the switch enters `numericsFingerprint` and state computed
    /// under one setting is never restored under the other. The upstream draft
    /// (`DARKBLOOM_PREFILL_ROW_INVARIANCE`) did not match any identity prefix.
    public static let environmentKey = "DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE"

    static let environmentValue = ProcessInfo.processInfo.environment[environmentKey]

    private static let testingRowsLock = NSLock()
    nonisolated(unsafe) private static var testingRows: Int?

    /// Test-only: force the engine's reference rows without the process
    /// environment switch. Reset to nil with `defer` when the test ends.
    public static func setTestingRowsForTesting(_ rows: Int?) {
        testingRowsLock.lock()
        testingRows = rows
        testingRowsLock.unlock()
    }

    private static func testingRowsOverride() -> Int? {
        testingRowsLock.lock()
        defer { testingRowsLock.unlock() }
        return testingRows
    }

    /// The smallest reference row count: today's solo stripe.
    public static let minimumReferenceRows = 4096

    /// Cuts must sit on multiples of this grid for the invariance proof (paged
    /// prompt attention blocks queries in 128s from the chunk start on GPUs
    /// without neural accelerators). Configured chunk/stripe sizes that are not
    /// multiples keep the scope off.
    public static let promptCutAlignment = 128

    /// The query count from which MLX's head-dim 256 NAX attention takes the fused
    /// kernel inside the scope (MLX's own unscoped threshold is 16 * 64).
    public static let scopedHeadDim256MinimumQueries = 16

    /// MLX's unscoped head-dim 256 NAX attention threshold.
    public static let unscopedHeadDim256MinimumQueries = 1024

    public static func enabled(_ family: Family?, environment raw: String?) -> Bool {
        guard let family, qualified.contains(family) else { return false }
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch value {
        case "1", "on", "true", "yes": return true
        case "0", "off", "false", "no": return false
        default: return defaultOn.contains(family)
        }
    }

    /// The longest chunk the scheduler can cut keeps today's bits.
    public static func referenceRows(prefillChunkSize: Int, soloPrefillStripeTokens: Int?)
        -> Int
    {
        max(minimumReferenceRows, prefillChunkSize, soloPrefillStripeTokens ?? 0)
    }

    /// Only `.prefill` forwards are built in the scope. Decode rows, mixed
    /// decode/prompt steps, MTP verification and drafts keep today's routes.
    public static func scopesForward(phase: CBv2ForwardPhase) -> Bool {
        phase == .prefill
    }

    /// Conservative step-budget reserve per concurrently running decode row
    /// (one token plus the largest accepted MTP draft window of five, rounded up)
    /// so a prompt row can always reach the next aligned cut beside decodes.
    static let decodeBudgetReservePerRow = 8

    /// Configured prompt chunk, solo stripe, media ceilings, step budget and
    /// mixed-step quota must all permit positive cuts on `promptCutAlignment`:
    /// the scope fails closed (stays off) when the scheduler could only take
    /// an off-grid non-final cut or starve a prompt row below one grid step.
    public static func validChunkConfiguration(
        prefillChunkSize: Int,
        soloPrefillStripeTokens: Int?,
        maxBatchedTokensPerStep: Int? = nil,
        mixedStepPrefillTokenCap: Int? = nil,
        maxConcurrentRequests: Int? = nil,
        soloPrefillStripeMediaCeiling: Int? = nil,
        bidirectionalMediaPrefillChunkCeiling: Int? = nil
    ) -> Bool {
        let grid = promptCutAlignment
        guard prefillChunkSize > 0, prefillChunkSize % grid == 0 else {
            return false
        }
        if let stripe = soloPrefillStripeTokens, stripe > 0, stripe % grid != 0 {
            return false
        }
        if let cap = mixedStepPrefillTokenCap, cap < grid { return false }
        if let budget = maxBatchedTokensPerStep {
            let decodeReserve =
                max(0, maxConcurrentRequests ?? 1) * decodeBudgetReservePerRow
            guard budget >= grid + decodeReserve else { return false }
        }
        if let ceiling = soloPrefillStripeMediaCeiling, ceiling > 0,
            ceiling % grid != 0
        {
            return false
        }
        if let ceiling = bidirectionalMediaPrefillChunkCeiling, ceiling > 0,
            ceiling % grid != 0
        {
            return false
        }
        return true
    }

    /// T4 prompt-end sub-block capture is safe with the scope only when the
    /// captured prompt end sits on the 128-token grid; an unaligned prompt end
    /// can have a one-row or 9-15 query NAX tail, which the scope does not make
    /// chunk-invariant. With the scope off (rows == 0) the caller's own gate is
    /// unchanged.
    public static func allowsPromptEndSubBlock(rows: Int, promptEnd: Int) -> Bool {
        rows == 0 || (promptEnd > 0 && promptEnd % promptCutAlignment == 0)
    }

    /// Stable identity fragment for a provider's prefix-cache/checkpoint build
    /// identity: differs when the scope is off, on, or uses other reference rows.
    /// Complete-checkpoint identity must carry the resulting rows, not only the
    /// environment switch, because `rows` also depends on the scheduler config.
    public static func cacheIdentityToken(rows: Int) -> String {
        rows > 0 ? "prefill-row-invariance=v1:rows=\(rows)" : "prefill-row-invariance=off"
    }

    /// Provider `additionalNumerics` fragment for the complete-checkpoint cache
    /// identity (d-inference `EngineV2SlotFactory+CompletePrefixCache`). The
    /// provider must pass this alongside its other numeric gates so a checkpoint
    /// written with the scope off, on, or at other rows is never restored across
    /// settings.
    public static func identityAdditionalNumerics(rows: Int) -> [String: String] {
        ["prefillRowInvariance": cacheIdentityToken(rows: rows)]
    }

    /// The in-memory hybrid prefix cache's `buildID` with the scope identity
    /// appended when `rows > 0`; `config` unchanged when the scope is off or the
    /// exact token segment is already present. The engine applies this before
    /// constructing the cache so entries identified under one setting never
    /// serve another. `buildID` is metadata only: `CBv2HybridPrefixCache` does
    /// not key lookups by it (complete-checkpoint identity is the provider's).
    public static func scopedHybridConfig(
        _ config: CBv2HybridPrefixCacheConfig, rows: Int
    ) -> CBv2HybridPrefixCacheConfig {
        let token = cacheIdentityToken(rows: rows)
        guard rows > 0 else { return config }
        let suffix = ":" + token
        let present =
            config.buildID == token || config.buildID.hasSuffix(suffix)
            || config.buildID.contains(suffix + ":")
        guard !present else { return config }
        var copy = config
        copy.buildID += suffix
        return copy
    }

    /// The engine's reference rows for `model`, or 0 when the scope is off.
    static func engineRows(
        model: CBv2SteppableModel, config: CBv2SchedulerConfig,
        environment: String? = environmentValue
    ) -> Int {
        let family = (model as? CBv2PrefillRowInvarianceProviding)?.prefillRowInvarianceFamily
        let override = testingRowsOverride()
        if override == nil {
            guard enabled(family, environment: environment) else { return 0 }
        } else {
            guard let family, qualified.contains(family) else { return 0 }
        }
        let effectiveMixedCap: Int?
        if let configured = config.mixedStepPrefillTokenCap {
            effectiveMixedCap = configured
        } else if let raw = ProcessInfo.processInfo.environment[
            "DARKBLOOM_CBV2_MIXED_PREFILL_CAP"],
            let cap = Int(raw), cap >= 0
        {
            effectiveMixedCap = cap
        } else {
            effectiveMixedCap = nil
        }
        guard
            validChunkConfiguration(
                prefillChunkSize: config.prefillChunkSize,
                soloPrefillStripeTokens: config.soloPrefillStripeTokens,
                maxBatchedTokensPerStep: config.maxBatchedTokensPerStep,
                mixedStepPrefillTokenCap: effectiveMixedCap,
                maxConcurrentRequests: config.maxConcurrentRequests,
                soloPrefillStripeMediaCeiling: config.soloPrefillStripeMediaCeiling,
                bidirectionalMediaPrefillChunkCeiling:
                    config.bidirectionalMediaPrefillChunkCeiling)
        else { return 0 }
        let rows = referenceRows(
            prefillChunkSize: config.prefillChunkSize,
            soloPrefillStripeTokens: config.soloPrefillStripeTokens)
        if let override {
            return override >= rows ? override : 0
        }
        return rows
    }
}

/// A model that names its prefill-row invariance family (nil: none).
public protocol CBv2PrefillRowInvarianceProviding: AnyObject {
    var prefillRowInvarianceFamily: CBv2PrefillRowInvariance.Family? { get }
}

extension EngineLoopV2 {
    /// Builds a `.prefill` forward in the prefill-row scope when the model's family is on.
    func withPrefillRowInvariance<R>(phase: CBv2ForwardPhase, _ body: () -> R) -> R {
        guard CBv2PrefillRowInvariance.scopesForward(phase: phase),
            prefillRowInvarianceRows > 0
        else { return body() }
        return GPU.withPrefillRowInvariance(rows: prefillRowInvarianceRows, body)
    }
}
