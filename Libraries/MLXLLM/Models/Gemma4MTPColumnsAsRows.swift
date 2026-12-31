// Copyright © 2026 Eigen Labs.

import Foundation

/// `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS`: during a Gemma 4 CBv2 MTP
/// rectangular verification round, paged KV-owning layers attend every
/// `(row, column)` pair as a row of one segmented decode dispatch
/// (`PagedLayerCache.attendColumnsAsDecodeRows`) instead of one serial decode
/// dispatch per column. Each column attends the same range, partition grid and
/// arithmetic as its standalone step; every row still commits only its
/// accepted prefix, and grammar-constrained rows still compose their per-column
/// constraints through the ordinary sampler on those logits. Layers that
/// borrow KV or geometry the guard declines keep the parent per-column loop.
/// `lone` does so only for rounds of a single row, which are the only ones the
/// chips' draft tables plan by default; several rows then keep the parent loop.
/// Unset or anything other than `1`, `true`, `yes`, `on`, `lone` keeps the
/// parent loop everywhere. Read once per process.
enum Gemma4MTPColumnsAsRows {
    static let environmentKey = "DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS"

    private static func word(_ environment: [String: String]) -> String? {
        environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    static func enabled(environment: [String: String]) -> Bool {
        word(environment).map { ["1", "true", "yes", "on"].contains($0) } ?? false
    }

    static func enabledForLoneRow(environment: [String: String]) -> Bool {
        enabled(environment: environment) || word(environment) == "lone"
    }

    static let enabledInProcess = enabled(environment: ProcessInfo.processInfo.environment)
    static let enabledForLoneRowInProcess = enabledForLoneRow(
        environment: ProcessInfo.processInfo.environment)
    static let wave4Selected =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_MTP_RECT_VERIFY"] != nil

    /// Tests only: a task-scoped replacement for the environment's choice.
    @TaskLocal static var overrideForTesting: Bool?

    static var enabled: Bool { overrideForTesting ?? enabledInProcess }

    /// Tests only: `lone` in place of the environment's choice.
    @TaskLocal static var loneRowOverrideForTesting: Bool?

    static var enabledForLoneRow: Bool {
        loneRowOverrideForTesting ?? overrideForTesting ?? enabledForLoneRowInProcess
    }
}
