// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// A collected Responses response lists its output items in generation order,
/// as the stream does and as OpenAI's non-streamed Responses output does.
///
/// The stream opens a new item whenever the output moves between reasoning,
/// answer text and a call (`ResponsesStreamWriter`). The collected response
/// (`createResponse`) used to regroup everything into one reasoning item, one
/// message and then the calls, which changed the order the output was
/// generated in. It now builds the same items from the same split: the
/// stream's reasoning parser over raw content, native channels as they come,
/// and the parser flushed before each call, as the stream does.
///
/// `DARKBLOOM_RESPONSES_GENERATION_ORDER=0` (or `false`, `no`, `off`; read once
/// per process) restores the regrouped items.
public enum ResponsesGenerationOrder {
    public static let environmentKey = "DARKBLOOM_RESPONSES_GENERATION_ORDER"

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

/// The output as the Responses stream splits it into items: runs of reasoning,
/// runs of answer text, and calls (by their index among the collected calls).
struct CollectedSegments: Sendable, Equatable {
    enum Segment: Sendable, Equatable {
        case reasoning(String)
        case content(String)
        case call(Int)
    }

    private(set) var segments: [Segment] = []

    /// Reasoning first, then answer text, as `ResponsesStreamWriter.append(_:)` writes one parsed piece.
    mutating func note(_ parsed: ParsedReasoning) {
        if let reasoning = parsed.reasoningContent, !reasoning.isEmpty {
            append(.reasoning(reasoning))
        }
        if !parsed.content.isEmpty { append(.content(parsed.content)) }
    }

    mutating func noteCall(_ index: Int) { segments.append(.call(index)) }

    /// What the output ended on.
    var last: CollectedLastSegment {
        switch segments.last {
        case .reasoning?: .reasoning
        case .content?: .content
        case .call?: .call
        case nil: .none
        }
    }

    private mutating func append(_ segment: Segment) {
        switch (segments.last, segment) {
        case (.reasoning(let held)?, .reasoning(let more)):
            segments[segments.count - 1] = .reasoning(held + more)
        case (.content(let held)?, .content(let more)):
            segments[segments.count - 1] = .content(held + more)
        default: segments.append(segment)
        }
    }
}
