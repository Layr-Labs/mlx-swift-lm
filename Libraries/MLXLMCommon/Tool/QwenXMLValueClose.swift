// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Where a Qwen XML parameter value ends (F31).
///
/// The Qwen XML dialect writes a value as `<parameter=KEY>\nVALUE\n</parameter>\n`
/// followed by the next `<parameter=` or by `</function>`. Read up to the first
/// `</parameter>`, a value that holds that literal itself (a note on the
/// format: `use </parameter> to close a parameter`) broke its call: the text
/// after the literal is no parameter, so the call was refused and its markup
/// reached the answer.
///
/// On (the default), a value ends at the first `</parameter>` that is followed
/// by optional ASCII whitespace (space, tab, line feed, carriage return; any
/// count, none included) and then `<parameter=` or `</function>`. Any other
/// `</parameter>` is value text. No line feed is needed before the
/// `</parameter>`, so compact frames (`v</parameter><parameter=k>`) read as
/// before, and the value keeps its single framing line feed trim
/// (`QwenXMLPayloadScanner.trimmingFramingNewlines`). The rule is the same for
/// every value, text or JSON.
///
/// Every payload that read before reads the same, except one whose
/// whitespace after a `</parameter>` holds anything but those four ASCII
/// characters (a no-break space, say): that `</parameter>` is value text now.
/// Accepted limitation: an in-value `</parameter>` that is itself followed by
/// optional whitespace and `<parameter=` or `</function>` still closes the
/// value. In a `.qwen35` frame, past such a stray `</parameter>` the frame's
/// own `</tool_call>` and `<tool_call>` end the frame (`Qwen35ToolFrameScanner`),
/// so a broken call fails where it did before and the text or call after it
/// is read on its own.
///
/// At the end of a final text (end-of-stream repair, and the end of
/// generation for a streamed call), a `</parameter>` followed by nothing but
/// that whitespace closes its value.
///
/// One rule for every reader of the dialect: `QwenXMLPayloadScanner` (the
/// `.qwen35`, `.xmlFunction` and `.nemotron` parsers and cross-dialect
/// recovery), `Qwen35ArgumentStreamer` and `Qwen35ToolFrameScanner`, every
/// family alike: they follow the process switch alone (`override` is for
/// tests). `.mimoV2` keeps its own first-`</parameter>` reading.
///
/// The provider's half, its argument grammar (held call frames) and its
/// Qwen 3.5 call-end guard, applies the rule only where this switch is on
/// and the provider's `DARKBLOOM_QWEN_VALUE_CLOSE_GRAMMAR` covers the model
/// type: unset, Qwen4-35B-A3B's types (`qwen4_moe`, `qwen4_moe_text`); `1`,
/// every family; `0`, `off`, `false`, `no`, `none` or `disabled`, none.
/// Elsewhere it keeps the first-`</parameter>` reading. So
/// `DARKBLOOM_QWEN_VALUE_CLOSE=0` turns both halves off together, and
/// `DARKBLOOM_QWEN_VALUE_CLOSE_GRAMMAR=0` only the provider's. By default, on
/// Qwen4-35B-A3B the grammar and this parser read values alike. On other
/// families a held frame's value still ends at a `</parameter>` this parser
/// closes too (the grammar admits only framing after it), but the guard,
/// which holds no argument bytes, can track a value holding `</parameter>`
/// by the earlier rule while this parser reads it by this one.
///
/// `DARKBLOOM_QWEN_VALUE_CLOSE=0` (or `false`, `no`, `off`; read once per
/// process) restores the first `</parameter>` as the close everywhere: in
/// these readers and in the provider's half.
public enum QwenXMLValueClose {
    public static let environmentKey = "DARKBLOOM_QWEN_VALUE_CLOSE"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal public static var override: Bool?

    public static var isEnabled: Bool { override ?? enabledInProcess }

    /// The whitespace that may separate a closing `</parameter>` from the tag
    /// after it: space, tab, line feed and carriage return.
    public static func isSeparator(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x20, 0x09, 0x0A, 0x0D: true
        default: false
        }
    }

    /// The tag after a closing `</parameter>`.
    public enum Continuation: Sendable, Equatable {
        case parameterOpen
        case functionClose
        /// The frame's end tag (`Lookahead(frameEnd:)`): a frame that ends
        /// without `</function>` ends where it ended before.
        case frameEnd
    }

    public enum Verdict: Sendable, Equatable {
        /// Separators, or a proper prefix of a tag, so far.
        case undecided
        /// The `</parameter>` closes the value.
        case close(Continuation)
        /// The `</parameter>` is value text.
        case valueText
    }

    /// Reads the text after a `</parameter>`, one scalar at a time, until the
    /// verdict is decided. Feeding it after that is a programming error.
    public struct Lookahead: Sendable {
        private static let parameterOpen = Array("<parameter=".unicodeScalars)
        private static let functionClose = Array("</function>".unicodeScalars)

        private let frameEnd: [Unicode.Scalar]
        private var tag: [Unicode.Scalar] = []

        /// `frameEnd`: an end tag that also closes the value (a frame scanner's).
        public init(frameEnd: String? = nil) {
            self.frameEnd = frameEnd.map { Array($0.unicodeScalars) } ?? []
        }

        /// Whether nothing but separators has been read. At the end of a final
        /// text, such a `</parameter>` closes the last parameter of a call
        /// missing its `</function>` (end-of-stream repair).
        public var hasReadOnlySeparators: Bool { tag.isEmpty }

        public mutating func consume(_ scalar: Unicode.Scalar) -> Verdict {
            if tag.isEmpty, QwenXMLValueClose.isSeparator(scalar) { return .undecided }
            tag.append(scalar)
            var prefix = false
            for (continuation, literal) in [
                (Continuation.parameterOpen, Self.parameterOpen),
                (.functionClose, Self.functionClose), (.frameEnd, frameEnd),
            ] where literal.count >= tag.count && literal.starts(with: tag) {
                if literal.count == tag.count { return .close(continuation) }
                prefix = true
            }
            return prefix ? .undecided : .valueText
        }
    }
}
