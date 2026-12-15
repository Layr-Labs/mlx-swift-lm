import Foundation
import MLX

/// Compile-only prewarm policy for ContinuousBatchingV2 and model-specific MTP
/// pipelines that would otherwise JIT-compile on the first timed request.
///
/// Unlike the challenge prototype, `defaultPromptRows` is empty (`[]`) rather
/// than hardcoding a benchmark prompt length (`[512]`). Serving callers (such
/// as `d-inference`'s `EngineV2Factory+Inkling2Warmup` / `Inkling2DepthWarmup`)
/// pass explicit serving chunk buckets via `prewarm(promptRows:)` or configure
/// `DARKBLOOM_PREWARM_PROMPT_ROWS`.
///
/// Rollback switches (both default ON; disable with `0`, `false`, `off`, or `no`):
/// - `DARKBLOOM_PREWARM_ALL=0`: disables all `CBv2PrewarmAll`-gated compile-only
///   prewarm hooks (`contextKV` `[8, 32]`, `fusedSpecPreambleAndContextKV`
///   sibling/`earlyContext` at `k = 2, 3`, `prewarmShortlistTouch`,
///   `prewarmFeaturesOneCopy`, and `prewarmMTPSeedDraftJoin`). Base PR 4
///   `Inkling2DSparkDrafter.init` warmups remain governed by their own switches
///   (e.g., `DARKBLOOM_INKLING2_WARM_CTXKV=0`).
/// - `DARKBLOOM_TTFT_SHAPE_WARMUP=0`: provider shape-warmup kill switch; also
///   disables all `CBv2PrewarmAll`-gated hooks above.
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
    public static let maxPromptRowsBucket = 16_384

    /// Upper bound for MTP seed/draft join widths warmed by
    /// `prewarmMTPSeedDraftJoin(widths:)`.
    public static let maxJoinWidth = 64

    /// Task-local overrides for deterministic unit/GPU tests without mutating
    /// process-global environment variables.
    @TaskLocal static var enabledOverride: Bool?
    @TaskLocal static var promptRowsOverride: [Int]?

    private static let offWords: Set<String> = ["0", "false", "off", "no"]

    /// Parses whether compile-only prewarm is enabled from an environment map.
    /// Disables prewarm if either `DARKBLOOM_PREWARM_ALL` or
    /// `DARKBLOOM_TTFT_SHAPE_WARMUP` is set to an off word (`0`/`false`/`off`/`no`,
    /// whitespace-trimmed and case-insensitive).
    public static func parseEnabled(environment: [String: String]) -> Bool {
        if let raw = environment[enabledKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            offWords.contains(raw)
        {
            return false
        }
        if let raw = environment[shapeWarmupKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            offWords.contains(raw)
        {
            return false
        }
        return true
    }

    /// Filters and deduplicates caller- or env-supplied prompt-row buckets,
    /// preserving order and dropping non-positive or oversized (`> maxPromptRowsBucket`)
    /// values.
    public static func sanitizePromptRows(_ rows: [Int]) -> [Int] {
        var seen = Set<Int>()
        var result: [Int] = []
        result.reserveCapacity(rows.count)
        for row in rows where row > 0 && row <= maxPromptRowsBucket {
            if seen.insert(row).inserted {
                result.append(row)
            }
        }
        return result
    }

    /// Parses comma-separated prompt-row buckets from `DARKBLOOM_PREWARM_PROMPT_ROWS`.
    /// Returns `defaultPromptRows` (`[]`) when unset or blank.
    public static func parsePromptRows(environment: [String: String]) -> [Int] {
        guard
            let raw = environment[promptRowsKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else {
            return defaultPromptRows
        }
        let parsed = raw.split(separator: ",").compactMap {
            Int($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return sanitizePromptRows(parsed)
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
    /// widths (`depth + 1`). Produces no persistent state and discards outputs.
    public static func prewarmMTPSeedDraftJoin(widths: [Int] = [3, 4, 8]) {
        guard enabled else { return }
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
        }
    }
}
