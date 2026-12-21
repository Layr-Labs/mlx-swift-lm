// Copyright © 2026 Eigen Labs Inc.

/// Splits `<think>…</think>` reasoning from content. After a thought with no
/// text (a prompt's closed `<think></think>` seed), a `<think>` that follows
/// content other than framing whitespace is the answer's own text, and so is
/// every later marker. After a thought with text, a `<think>` reopens it.
struct StreamingThinkReasoningParser: Sendable {
    private enum State: Sendable {
        case undecided
        case reasoning
        case content
        /// The answer wrote `<think>` itself: the rest is content.
        case literal
    }

    private var state: State = .undecided
    private var buffer = ""
    /// A thought returned reasoning text.
    private var thoughtHadText = false
    /// Content other than framing whitespace was returned.
    private var contentHasText = false

    mutating func parse(_ chunk: String) -> [ParsedReasoning] {
        buffer += chunk
        return drain(final: false)
    }

    mutating func finish() -> [ParsedReasoning] {
        drain(final: true)
    }

    private mutating func drain(final: Bool) -> [ParsedReasoning] {
        let opening = "<think>"
        let closing = "</think>"
        var output: [ParsedReasoning] = []
        var shouldContinue = true

        while shouldContinue {
            switch state {
            case .undecided:
                if let open = markerRange(of: opening, in: buffer) {
                    emitContent(String(buffer[..<open.lowerBound]), to: &output)
                    buffer = String(buffer[open.upperBound...])
                    state = .reasoning
                } else if let close = markerRange(of: closing, in: buffer) {
                    emitReasoning(String(buffer[..<close.lowerBound]), to: &output)
                    buffer = String(buffer[close.upperBound...])
                    state = .content
                } else if final {
                    emitContent(buffer, to: &output)
                    buffer.removeAll(keepingCapacity: true)
                    state = .content
                } else {
                    shouldContinue = false
                }
            case .reasoning:
                if let close = markerRange(of: closing, in: buffer) {
                    emitReasoning(String(buffer[..<close.lowerBound]), to: &output)
                    buffer = String(buffer[close.upperBound...])
                    state = .content
                } else {
                    let reasoning = consumeSafePrefix(
                        from: &buffer,
                        preservingPotentialPrefixOf: closing,
                        final: final
                    )
                    emitReasoning(reasoning, to: &output)
                    shouldContinue = false
                }
            case .content:
                if let open = markerRange(of: opening, in: buffer) {
                    let before = String(buffer[..<open.lowerBound])
                    emitContent(before, to: &output)
                    if !thoughtHadText, contentHasText {
                        emitContent(opening, to: &output)
                        state = .literal
                    } else {
                        state = .reasoning
                    }
                    buffer = String(buffer[open.upperBound...])
                } else {
                    let content = consumeSafePrefix(
                        from: &buffer,
                        preservingPotentialPrefixOf: opening,
                        final: final
                    )
                    emitContent(content, to: &output)
                    shouldContinue = false
                }
            case .literal:
                emitContent(buffer, to: &output)
                buffer.removeAll(keepingCapacity: true)
                shouldContinue = false
            }
        }

        return output
    }

    private mutating func emitContent(_ content: String, to output: inout [ParsedReasoning]) {
        if !contentHasText, !isFramingWhitespace(content) { contentHasText = true }
        appendContent(content, to: &output)
    }

    private mutating func emitReasoning(_ reasoning: String, to output: inout [ParsedReasoning]) {
        if !reasoning.isEmpty { thoughtHadText = true }
        appendReasoning(reasoning, to: &output)
    }

    /// Space, tab, LF and CR only, as a template writes around a thought.
    private func isFramingWhitespace(_ text: String) -> Bool {
        text.utf8.allSatisfy { $0 == 0x20 || $0 == 0x09 || $0 == 0x0A || $0 == 0x0D }
    }
}
