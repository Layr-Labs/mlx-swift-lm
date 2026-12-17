// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// A collected chat completion returns the logprob entries a stream of the
/// same output would carry.
///
/// Engines emit a token's entries before its text. A stream attaches the
/// pending entries to the next chunk with visible content and drops those no
/// visible content follows, e.g. the final `<|im_end|>` or tokens of reasoning
/// that ends the output. The collected path used to keep every entry. It now
/// keeps an entry only when visible content follows it, decided by the same
/// streaming reasoning parser the stream uses.
///
/// `DARKBLOOM_COLLECTED_LOGPROBS_AS_STREAMED=0` (or `false`, `no`, `off`; read
/// once per process) restores every captured entry.
public enum CollectedLogprobs {
    public static let environmentKey = "DARKBLOOM_COLLECTED_LOGPROBS_AS_STREAMED"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// The current task's setting (nil: the process's). A server that serves
    /// several models sets `false` for a model whose collected responses keep
    /// every captured entry; tests set either.
    @TaskLocal public static var override: Bool?

    package static var isEnabled: Bool { override ?? enabledInProcess }
}

/// The collected path's entries, kept as a stream would attach them.
struct CollectedLogprobGate {
    private let asStreamed = CollectedLogprobs.isEnabled
    private var probe: StreamingReasoningParser
    private var pending: [OpenAITokenLogprob] = []

    init(format: ReasoningParserFormat) {
        probe = StreamingReasoningParser(format: format)
    }

    /// Entries arrived; with the setting off they are kept at once.
    mutating func entries(_ incoming: [OpenAITokenLogprob], into output: inout ChatLogprobsBuffer) {
        if asStreamed { pending.append(contentsOf: incoming) } else { output.append(incoming) }
    }

    /// Raw content, read as the stream's parser reads it.
    mutating func content(_ text: String, into output: inout ChatLogprobsBuffer) {
        guard asStreamed else { return }
        if probe.parse(text).contains(where: { !$0.content.isEmpty }) { keep(into: &output) }
    }

    /// Native channels skip the parser, as in the stream.
    mutating func parsed(_ parsed: ParsedReasoning, into output: inout ChatLogprobsBuffer) {
        guard asStreamed, !parsed.content.isEmpty else { return }
        keep(into: &output)
    }

    /// The parser's held tail, as the stream flushes it; what is still pending is dropped.
    mutating func finish(into output: inout ChatLogprobsBuffer) {
        guard asStreamed else { return }
        if probe.finish().contains(where: { !$0.content.isEmpty }) { keep(into: &output) }
        pending.removeAll()
    }

    private mutating func keep(into output: inout ChatLogprobsBuffer) {
        guard !pending.isEmpty else { return }
        output.append(pending)
        pending.removeAll(keepingCapacity: true)
    }
}
