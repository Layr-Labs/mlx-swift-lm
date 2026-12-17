import Foundation

/// Finds the outer Qwen tool delimiter without interpreting argument data.
/// JSON strings use JSON's quote/escape rules; XML parameter values end only
/// at their parameter delimiter. This is framing, not JSON/XML repair.
/// With `valueClose` (`QwenXMLValueClose`), a value ends where the payload
/// parser ends it: at a `</parameter>` followed by optional ASCII whitespace
/// and `<parameter=` or `</function>`, or by the end tag (a frame missing its
/// `</function>` ends where it did before). Any other `</parameter>` is value
/// text. Past such a stray `</parameter>` the frame's own tags are a hard
/// boundary, as the grammar refuses them in values: the end tag ends the frame
/// there, and a start tag ends it just before itself (`endedAtNextStart`), so
/// a broken frame fails where it did before and what follows is read on its
/// own. Elsewhere in a value both are data. Without `valueClose`, a value ends
/// at its first `</parameter>`. The payload parser still validates the
/// complete frame.
public struct Qwen35ToolFrameScanner: Sendable {
    private enum State: Sendable {
        case payload, xmlOpening, xml, parameterOpening, parameter
        case json, malformed
    }

    private var state: State = .payload
    private var marker = ""
    private var inString = false
    private var escaped = false
    private let endTag: String
    private let startTag: String?
    private let valueClose: Bool
    /// The text after a `</parameter>` that may close the value.
    private var lookahead: QwenXMLValueClose.Lookahead?
    /// The value has held a `</parameter>` that did not close it.
    private var pastStrayClose = false

    /// The frame ended at a start tag in a value past a stray `</parameter>`:
    /// it has no end tag, and the start tag, the last scalars read, opens the
    /// next frame.
    public private(set) var endedAtNextStart = false

    /// The opening wrapper has already been consumed by the caller.
    /// `startTag`: the frame's start tag (by default `endTag` without its `/`).
    /// `valueClose`: end XML values by `QwenXMLValueClose`'s rule (`.mimoV2`
    /// reads its values to the first `</parameter>` and passes `false`).
    public init(
        endTag: String = "</tool_call>", startTag: String? = nil,
        valueClose: Bool = QwenXMLValueClose.isEnabled
    ) {
        self.endTag = endTag
        self.startTag =
            startTag ?? (endTag.hasPrefix("</") ? "<" + String(endTag.dropFirst(2)) : nil)
        self.valueClose = valueClose
    }

    /// Bounded lexer state only; the owner may independently buffer the payload.
    public var bufferedCharacterCount: Int { marker.unicodeScalars.count }

    /// Returns true exactly when an outer closing delimiter is completed.
    public mutating func consume(_ scalar: Unicode.Scalar) -> Bool {
        switch state {
        case .payload:
            if marker.isEmpty, scalar.properties.isWhitespace { return false }
            if marker.isEmpty, scalar.value == 123 {
                state = .json
                return false
            }
            marker.unicodeScalars.append(scalar)
            if "<function=".hasPrefix(marker) {
                if marker == "<function=" {
                    state = .xmlOpening
                    marker = ""
                }
                return false
            }
            state = .malformed
            return marker.hasSuffix(endTag)
        case .json:
            if inString {
                if escaped {
                    escaped = false
                } else if scalar.value == 92 {
                    escaped = true
                } else if scalar.value == 34 {
                    inString = false
                }
                return false
            }
            if scalar.value == 34 {
                inString = true
                marker = ""
                return false
            }
            remember(scalar)
            return marker.hasSuffix(endTag)
        case .xmlOpening, .parameterOpening:
            if scalar.value == 62 {
                state = state == .xmlOpening ? .xml : .parameter
                marker = ""
                pastStrayClose = false
            }
            return false
        case .xml:
            remember(scalar)
            if marker.hasSuffix("<parameter=") {
                state = .parameterOpening
                marker = ""
                return false
            }
            return marker.hasSuffix(endTag)
        case .parameter:
            remember(scalar)
            if var pending = lookahead {
                lookahead = nil
                switch pending.consume(scalar) {
                case .undecided:
                    lookahead = pending
                    return false
                case .close(.parameterOpen):
                    state = .parameterOpening
                    marker = ""
                    pastStrayClose = false
                    return false
                case .close(.functionClose):
                    state = .xml
                    marker = ""
                    pastStrayClose = false
                    return false
                case .close(.frameEnd):
                    state = .xml
                    return true
                case .valueText:
                    pastStrayClose = true
                }
            }
            if pastStrayClose {
                if marker.hasSuffix(endTag) {
                    state = .xml
                    return true
                }
                if let startTag, marker.hasSuffix(startTag) {
                    state = .xml
                    endedAtNextStart = true
                    return true
                }
            }
            if marker.hasSuffix("</parameter>") {
                if valueClose {
                    lookahead = QwenXMLValueClose.Lookahead(frameEnd: endTag)
                } else {
                    state = .xml
                    marker = ""
                }
            }
            return false
        case .malformed:
            remember(scalar)
            return marker.hasSuffix(endTag)
        }
    }

    private mutating func remember(_ scalar: Unicode.Scalar) {
        marker.unicodeScalars.append(scalar)
        let bound = max(endTag.unicodeScalars.count, "</parameter>".count, "<parameter=".count)
        if marker.unicodeScalars.count > bound {
            marker.unicodeScalars.removeFirst(marker.unicodeScalars.count - bound)
        }
    }

    /// Scan one wrapper-prefixed buffer. Literal wrappers inside JSON strings
    /// or XML parameter values are ignored; trailing text remains untouched.
    static func endRange(
        in text: String, startTag: String, endTag: String,
        valueClose: Bool = QwenXMLValueClose.isEnabled
    ) -> Range<String.Index>? {
        guard text.hasPrefix(startTag) else { return nil }
        var scanner = Self(endTag: endTag, startTag: startTag, valueClose: valueClose)
        let scalars = text.unicodeScalars
        var index = scalars.index(scalars.startIndex, offsetBy: startTag.unicodeScalars.count)
        while index < scalars.endIndex {
            let next = scalars.index(after: index)
            if scanner.consume(scalars[index]) {
                if scanner.endedAtNextStart {
                    // No end tag: the frame ends where the next one starts.
                    let start = scalars.index(next, offsetBy: -startTag.unicodeScalars.count)
                    return start ..< start
                }
                return scalars.index(next, offsetBy: -endTag.unicodeScalars.count) ..< next
            }
            index = next
        }
        return nil
    }
}
