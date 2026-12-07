// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// The output item the token limit cut is `incomplete`.
///
/// In a Responses response that ends `incomplete`, the item that was being
/// written when the output budget ran out was itself cut. Open Responses
/// (2026-04-24, "Items are state machines") makes it `incomplete`: a terminal
/// state, the last item emitted, in an `incomplete` response. Streamed, that
/// item's `response.output_item.done` and the terminal response carry it
/// `incomplete` (`ResponsesStreamWriter`). Collected (`createResponse`), the
/// item holding the final text does the same, when the output did not end on a
/// call. Whole calls and earlier items stay `completed`.
///
/// `DARKBLOOM_RESPONSES_INCOMPLETE_ITEM=0` (or `false`, `no`, `off`; read once
/// per process) closes every item `completed`, as before.
public enum ResponsesIncompleteItem {
    public static let environmentKey = "DARKBLOOM_RESPONSES_INCOMPLETE_ITEM"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal package static var override: Bool?

    package static var isEnabled: Bool { override ?? enabledInProcess }
}

/// What the generated output ended on, as the stream's parser splits it (`CollectedSegments.last`).
enum CollectedLastSegment: Sendable, Equatable {
    case none, reasoning, content, call
}
