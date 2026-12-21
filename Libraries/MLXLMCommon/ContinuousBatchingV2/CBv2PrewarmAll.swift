import Foundation
import MLX

/// Compile-only prewarm policy for ContinuousBatchingV2 and
/// model-specific MTP pipelines that would otherwise JIT-compile on the first
/// timed request.
///
/// Enabled for eligible DSpark loads. Prompt buckets require explicit configuration.
///
/// Environment switches (strict boolean parsing: `1`/`true`/`on`/`yes` enable;
/// `0`/`false`/`off`/`no`, empty, or unrecognized strings stay `false`):
/// - `DARKBLOOM_PREWARM_ALL=1`: enables `CBv2PrewarmAll`-gated compile-only
///   prewarm hooks (`contextKV` `[8, 32]`, `fusedSpecPreambleAndContextKV`
///   sibling/`earlyContext` at `k = 2, 3`, `prewarmShortlistTouch`,
///   `prewarmFeaturesOneCopy`, and `prewarmMTPSeedDraftJoin`). Base PR 4
///   `Inkling2DSparkDrafter.init` warmups remain governed by their own switches
///   (e.g., `DARKBLOOM_INKLING2_WARM_CTXKV=0`).
/// - `DARKBLOOM_TTFT_SHAPE_WARMUP=0`: unidirectional provider kill switch; when
///   explicitly set to an off word (`0`/`false`/`off`/`no`), disables
///   `CBv2PrewarmAll` even if `DARKBLOOM_PREWARM_ALL=1` is set.
/// - `DARKBLOOM_PREWARM_PROMPT_ROWS`: comma-separated positive serving row
///   buckets (`1...2048`, first four unique) warmed via
///   `prewarmFeaturesOneCopy(rows:width:)`.
public enum CBv2PrewarmAll {
    public static let enabledKey = "DARKBLOOM_PREWARM_ALL"
    public static let shapeWarmupKey = "DARKBLOOM_TTFT_SHAPE_WARMUP"
    public static let promptRowsKey = "DARKBLOOM_PREWARM_PROMPT_ROWS"

    /// Default prompt-row buckets when `DARKBLOOM_PREWARM_PROMPT_ROWS` is unset.
    /// Deliberately empty so standalone loads never compile a hardcoded
    /// challenge-specific `[512]` shape.
    public static let defaultPromptRows: [Int] = []

    /// Upper bound for any single prewarm prompt-row bucket to prevent OOM from
    /// a misconfigured environment variable.
    public static let maxPromptRowsBucket = 2048
    public static let maxBuckets = 4

    // One BF16 plane plus the four-plane packed output; avoid overflow on bad geometry.
    public static func fitsFeatureBudget(rows: Int, width: Int) -> Bool {
        (1...maxPromptRowsBucket).contains(rows) && width > 0 && width <= (48 << 20) / 10 / rows
    }

    /// Upper bound for MTP seed/draft join widths warmed by
    /// `prewarmMTPSeedDraftJoin(widths:)`.
    public static let maxJoinWidth = 64

    /// Task-local overrides for deterministic unit/GPU tests without mutating
    /// process-global environment variables.
    @TaskLocal static var enabledOverride: Bool?
    @TaskLocal static var promptRowsOverride: [Int]?

    private static let onWords: Set<String> = ["1", "true", "on", "yes"]
    private static let offWords: Set<String> = ["0", "false", "off", "no"]

    /// Parses whether compile-only prewarm is enabled from an environment map.
    /// Defaults to `true` when absent. Only explicit `onWords`
    /// (`1`/`true`/`on`/`yes`, trimmed and case-insensitive) on
    /// `DARKBLOOM_PREWARM_ALL` enable prewarm; unrecognized strings stay
    /// `false`. An explicit `offWords` value on `DARKBLOOM_TTFT_SHAPE_WARMUP`
    /// acts as a hard kill switch overriding `DARKBLOOM_PREWARM_ALL=1`.
    public static func parseEnabled(environment: [String: String]) -> Bool {
        if let rawKill = environment[shapeWarmupKey]?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).lowercased(),
            offWords.contains(rawKill)
        {
            return false
        }
        guard
            let raw = environment[enabledKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
        else {
            return true
        }
        return onWords.contains(raw)
    }

    /// Filters and deduplicates caller- or env-supplied prompt-row buckets,
    /// preserving order and dropping non-positive or oversized (`> maxPromptRowsBucket`)
    /// values.
    public static func sanitizePromptRows(_ rows: [Int]) -> [Int] {
        var seen = Set<Int>()
        var result: [Int] = []
        result.reserveCapacity(maxBuckets)
        for row in rows where row > 0 && row <= maxPromptRowsBucket {
            if seen.insert(row).inserted {
                result.append(row)
                if result.count == maxBuckets { break }
            }
        }
        return result
    }

    /// Parses comma-separated prompt-row buckets from `DARKBLOOM_PREWARM_PROMPT_ROWS`,
    /// returning both valid deduplicated buckets and any rejected tokens
    /// (non-integer, non-positive, or `> maxPromptRowsBucket`).
    public static func parsePromptRowsDetailed(
        environment: [String: String]
    ) -> (rows: [Int], rejectedTokens: [String]) {
        guard
            let raw = environment[promptRowsKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else {
            return (defaultPromptRows, [])
        }
        var valid: [Int] = []
        var rejected: [String] = []
        for piece in raw.split(separator: ",", omittingEmptySubsequences: false) {
            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let value = Int(trimmed),
                value > 0 && value <= maxPromptRowsBucket
            else {
                rejected.append(trimmed)
                continue
            }
            if valid.contains(value) { continue }
            if valid.count == maxBuckets { rejected.append(trimmed); continue }
            valid.append(value)
        }
        return (sanitizePromptRows(valid), rejected)
    }

    /// Parses comma-separated prompt-row buckets from `DARKBLOOM_PREWARM_PROMPT_ROWS`.
    /// Returns `defaultPromptRows` (`[]`) when unset or blank. Emits a stderr
    /// warning when malformed or out-of-range tokens are ignored.
    public static func parsePromptRows(environment: [String: String]) -> [Int] {
        let parsed = parsePromptRowsDetailed(environment: environment)
        if !parsed.rejectedTokens.isEmpty {
            let list = parsed.rejectedTokens.map { "'\($0)'" }.joined(separator: ", ")
            fputs(
                "Warning: \(promptRowsKey) ignored invalid bucket token(s): \(list) (expected integers in 1...\(maxPromptRowsBucket)).\n",
                stderr)
        }
        return parsed.rows
    }

    private static let enabledFromEnvironment: Bool = parseEnabled(
        environment: ProcessInfo.processInfo.environment)

    private static let promptRowsFromEnvironment: [Int] = parsePromptRows(
        environment: ProcessInfo.processInfo.environment)

    /// Whether compile-only prewarm hooks are active.
    public static var enabled: Bool {
        enabledOverride ?? enabledFromEnvironment
    }

    /// Configured prompt-row buckets for feature-pack prewarm (`[]` by default).
    public static var promptRows: [Int] {
        if let override = promptRowsOverride {
            return sanitizePromptRows(override)
        }
        return promptRowsFromEnvironment
    }

    /// Compile-only prewarm of `cbv2MTPJoinSeedDraftKernel` for the given verify
    /// widths (`depth + 1`). Leave process-wide cache management to the engine.
    @discardableResult
    public static func prewarmMTPSeedDraftJoin(widths: [Int] = [3, 4, 8]) -> Int {
        guard enabled else { return 0 }
        var seen = Set<Int>()
        var outputs: [MLXArray] = []
        for width in widths where width >= 2 && width <= maxJoinWidth {
            guard seen.insert(width).inserted else { continue }
            let depth = width - 1
            let seed = MLXArray.zeros([1, 1], dtype: .int32)
            let draft = MLXArray.zeros([1, depth], dtype: .int32)
            let joined = cbv2MTPJoinSeedDraftKernel(
                [seed, draft],
                grid: (width, 1, 1),
                threadGroup: (min(width, 32), 1, 1),
                outputShapes: [[1, width]],
                outputDTypes: [.int32])[0]
            outputs.append(joined)
        }
        if !outputs.isEmpty {
            eval(outputs)
            outputs.removeAll()
            return seen.count
        }
        return 0
    }
}
