// Copyright © 2026 Apple Inc.

import Foundation
#if canImport(os)
import os
#endif

/// Shared structural scanner for the Qwen XML function dialect:
/// `<function=name><parameter=key>value</parameter>...</function>`.
///
/// `XMLFunctionParser` and `Qwen35ToolCallParser` validate native payloads with
/// this scanner, and the cross-dialect recovery scanner uses the same
/// implementation for candidate extents and argument extraction. There is
/// exactly one definition of a canonical payload, so a malformed or ambiguous
/// payload cannot be promoted through a looser secondary path:
///
/// - the function close is the structural close, not the first textual
///   `</function>` (a parameter value may contain that literal),
/// - every opened `<parameter=` must close with `</parameter>`; a value may
///   hold that literal itself, and only a `</parameter>` followed by optional
///   whitespace and the next tag closes it (`QwenXMLValueClose`),
/// - the payload must be consumed in full, apart from whitespace.
enum QwenXMLPayloadScanner {

    /// A canonically valid payload.
    struct Payload {
        let name: String
        /// Parameters in source order. Each value is the verbatim text between
        /// the parameter's `>` and its matching `</parameter>`.
        let parameters: [(name: String, value: Substring)]
        /// Index just past the payload (after `</function>`, or after the last
        /// parameter when a missing close is explicitly allowed).
        let end: String.Index
    }

    enum ScanResult {
        /// The payload is structurally complete and canonical.
        case complete(Payload)
        /// The buffer ended before completeness or malformation could be
        /// decided; more input may still complete it.
        case needMore
        /// A structural violation was found. `consumed` marks the extent that
        /// was examined, suitable for a bounded rejection diagnostic.
        case malformed(consumed: String.Index)
    }

    #if canImport(os)
    static let log = Logger(subsystem: "darkbloom", category: "ToolCallParser")
    #else
    static let log = LinuxLogger(subsystem: "darkbloom", category: "ToolCallParser")
    #endif

    static let functionOpen = "<function="
    static let functionClose = "</function>"
    static let parameterOpen = "<parameter="
    static let parameterClose = "</parameter>"

    /// Scan a payload that must begin with `<function=`.
    ///
    /// - Parameter allowMissingFunctionClose: when `true`, a payload that is
    ///   canonical except for the final `</function>` also reports
    ///   `.complete`. Used only by permissive end-of-stream repair.
    static func scan(
        _ text: Substring,
        allowMissingFunctionClose: Bool = false
    ) -> ScanResult {
        var index = text.startIndex

        switch matchLiteral(functionOpen, in: text, at: index) {
        case .matched(let after): index = after
        case .needMore: return .needMore
        case .noMatch: return .malformed(consumed: index)
        }

        // Function name: everything up to `>`; non-empty, no whitespace.
        guard let nameEnd = closingAngle(in: text, from: index) else { return .needMore }
        let name = text[index ..< nameEnd]
        guard Self.acceptsFunctionName(name) else {
            return .malformed(consumed: text.unicodeScalars.index(after: nameEnd))
        }
        index = text.unicodeScalars.index(after: nameEnd)

        var parameters: [(name: String, value: Substring)] = []
        // By Unicode scalar (`ToolParserFixes`): a prepend or combining mark
        // next to a tag forms one `Character` with its `<` or `>`, which a
        // `Character` match misses (C3, C4).
        let byScalar = ToolParserFixes.isEnabled

        while true {
            if byScalar {
                // Whitespace, with any marks extending it: a mark on a space
                // between parameters was skipped with it as one `Character`
                // before, and the reference ignores text there.
                let scalars = text.unicodeScalars
                var afterWhitespace = false
                while index < text.endIndex {
                    let properties = scalars[index].properties
                    if properties.isWhitespace {
                        afterWhitespace = true
                    } else if !(afterWhitespace && properties.isGraphemeExtend) {
                        break
                    }
                    index = scalars.index(after: index)
                }
            } else {
                while index < text.endIndex, text[index].isWhitespace {
                    index = text.index(after: index)
                }
            }
            guard index < text.endIndex else {
                if allowMissingFunctionClose {
                    return .complete(
                        Payload(name: String(name), parameters: parameters, end: index))
                }
                return .needMore
            }

            switch matchLiteral(functionClose, in: text, at: index) {
            case .matched(let after):
                return .complete(
                    Payload(name: String(name), parameters: parameters, end: after))
            case .needMore:
                return .needMore
            case .noMatch:
                break
            }

            switch matchLiteral(parameterOpen, in: text, at: index) {
            case .matched(let after):
                index = after
            case .needMore:
                return .needMore
            case .noMatch:
                return .malformed(consumed: index)
            }

            guard let parameterNameEnd = closingAngle(in: text, from: index) else {
                return .needMore
            }
            let parameterName = text[index ..< parameterNameEnd]
            guard Self.acceptsParameterName(parameterName) else {
                return .malformed(consumed: text.unicodeScalars.index(after: parameterNameEnd))
            }
            let valueStart = text.unicodeScalars.index(after: parameterNameEnd)

            // The parameter value is opaque text up to its closing
            // `</parameter>` (`QwenXMLValueClose`). An unterminated value may
            // simply need more input; the bounded buffer upstream decides when
            // to give up.
            guard
                let valueEnd = valueClose(
                    in: text, from: valueStart, byScalar: byScalar,
                    final: allowMissingFunctionClose)
            else { return .needMore }
            parameters.append(
                (name: String(parameterName), value: text[valueStart ..< valueEnd.lowerBound]))
            index = valueEnd.upperBound
        }
    }

    /// A parameter name: everything up to its `>` but a line break, as vLLM's
    /// `qwen3_coder` reads `<parameter=(.*?)>`, so a declared property named
    /// `first name`, `geo.lat` or `δ_value` reads (`ToolParserFixes`). Off, a
    /// name holds no whitespace.
    static func acceptsParameterName(_ name: some StringProtocol) -> Bool {
        guard !name.isEmpty else { return false }
        guard ToolParserFixes.isEnabled else { return !name.contains(where: \.isWhitespace) }
        return !name.unicodeScalars.contains { $0 == "\n" || $0 == "\r" }
    }

    /// A function name: read like a parameter name (`acceptsParameterName`),
    /// everything up to its `>` but a line break, as vLLM's `qwen3_coder`
    /// reads `<function=(.*?)>`. Whether the name is declared is the
    /// format's own check. Off (`ToolParserFixes`), it holds no whitespace.
    static func acceptsFunctionName(_ name: some StringProtocol) -> Bool {
        acceptsParameterName(name)
    }

    /// The `</parameter>` that closes the value starting at `start`, or `nil`
    /// when the text ends before one is decided: the first one followed by
    /// optional ASCII whitespace and `<parameter=` or `</function>`
    /// (`QwenXMLValueClose`), or, off, the first one.
    ///
    /// - Parameter final: the text is complete (end-of-stream repair), so a
    ///   `</parameter>` followed by nothing but that whitespace closes the
    ///   last parameter of a call missing its `</function>`, as before.
    static func valueClose(
        in text: Substring, from start: String.Index, byScalar: Bool, final: Bool
    ) -> Range<String.Index>? {
        let byRule = QwenXMLValueClose.isEnabled
        let scalars = text.unicodeScalars
        var from = start
        while let candidate =
            byScalar
            ? scalarRange(of: parameterClose, in: text, from: from)
            : text.range(of: parameterClose, range: from ..< text.endIndex)
        {
            guard byRule else { return candidate }
            var lookahead = QwenXMLValueClose.Lookahead()
            var index = candidate.upperBound
            decide: while true {
                guard index < scalars.endIndex else {
                    return final && lookahead.hasReadOnlySeparators ? candidate : nil
                }
                switch lookahead.consume(scalars[index]) {
                case .undecided: index = scalars.index(after: index)
                case .close: return candidate
                case .valueText: break decide
                }
            }
            // Value text: a later `</parameter>` cannot start inside this one.
            from = candidate.upperBound
        }
        return nil
    }

    /// The first occurrence of `literal` in `text` at or after `start`, by
    /// Unicode scalar: a mark next to its `<` or `>` does not hide it.
    static func scalarRange(
        of literal: String, in text: Substring, from start: String.Index
    ) -> Range<String.Index>? {
        let needle = Array(literal.utf8)
        let utf8 = text.utf8
        guard let first = needle.first else { return nil }
        var index = start
        while index < utf8.endIndex {
            guard let candidate = utf8[index...].firstIndex(of: first) else { return nil }
            var end = candidate
            var matched = 0
            while matched < needle.count, end < utf8.endIndex, utf8[end] == needle[matched] {
                matched += 1
                end = utf8.index(after: end)
            }
            if matched == needle.count { return candidate ..< end }
            guard end < utf8.endIndex else { return nil }
            index = utf8.index(after: candidate)
        }
        return nil
    }

    /// The first `>` at or after `index`, found by Unicode scalar.
    ///
    /// A value may begin with a combining mark, which forms one `Character`
    /// with the `>` before it. A `Character` search would miss that `>`, so the
    /// tag end and the value start are located by scalar.
    private static func closingAngle(
        in text: Substring, from index: String.Index
    ) -> String.Index? {
        text.unicodeScalars[index...].firstIndex(of: ">")
    }

    /// Whether `payload` is canonical in full: structurally valid with nothing
    /// but whitespace after the closing tag.
    static func isCanonical(_ payload: Substring) -> Bool {
        guard case .complete(let parsed) = scan(payload) else { return false }
        return payload[parsed.end...].allSatisfy(\.isWhitespace)
    }

    /// Parse a payload that must be canonical *in full* into a `ToolCall`.
    ///
    /// This is the only supported way to turn the Qwen XML dialect into an
    /// executable call. Validation and value extraction share one grammar, so a
    /// structurally degraded payload can never be downgraded into a call with
    /// silently missing arguments.
    ///
    /// - Parameter allowMissingFunctionClose: see ``scan(_:allowMissingFunctionClose:)``.
    ///   Only documented end-of-stream repair may set this.
    static func parseCanonical(
        _ payload: Substring,
        tools: [[String: any Sendable]]?,
        allowMissingFunctionClose: Bool = false
    ) -> ToolCall? {
        guard
            case .complete(let parsed) = scan(
                payload, allowMissingFunctionClose: allowMissingFunctionClose),
            payload[parsed.end...].allSatisfy(\.isWhitespace)
        else { return nil }
        return parsed.toolCall(tools: tools)
    }

    /// Trims a single leading and trailing line feed, as the Qwen3 Coder
    /// reference implementation does (it formats values on their own line).
    /// By Unicode scalar: a value ending in a carriage return keeps it. With
    /// `ToolParserFixes` off, by `Character`, so a trailing CR LF stays whole.
    static func trimmingFramingNewlines(_ value: String) -> String {
        guard ToolParserFixes.isEnabled else {
            var value = value
            if value.hasPrefix("\n") { value = String(value.dropFirst()) }
            if value.hasSuffix("\n") { value = String(value.dropLast()) }
            return value
        }
        var scalars = value.unicodeScalars[...]
        if scalars.first == "\n" { scalars = scalars.dropFirst() }
        if scalars.last == "\n" { scalars = scalars.dropLast() }
        return String(String.UnicodeScalarView(scalars))
    }

    /// Strip the optional framing tags from `content`, returning the payload a
    /// parser must then validate in full.
    ///
    /// Returns `nil` when `endTag` appears anywhere other than the very end: the
    /// streaming processor separates trailing content before parsing, so a
    /// direct caller must never have it silently discarded. A close marker
    /// *inside* a parameter value is unaffected, because the trailing marker is
    /// removed as a suffix before that check can apply.
    static func framedPayload(
        in content: String,
        startTag: String?,
        endTag: String?
    ) -> String? {
        var payload = content.trimmingCharacters(in: .whitespacesAndNewlines)

        if let startTag, payload.hasPrefix(startTag) {
            payload.removeFirst(startTag.count)
            payload = payload.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let endTag {
            if payload.hasSuffix(endTag) {
                payload.removeLast(endTag.count)
                payload = payload.trimmingCharacters(in: .whitespacesAndNewlines)
            } else if payload.contains(endTag) {
                return nil
            }
        }

        return payload
    }

    private enum LiteralMatch {
        case matched(after: String.Index)
        case needMore
        case noMatch
    }

    /// Match `literal` at `index`, distinguishing "not here" from "the buffer
    /// ended while it could still complete".
    private static func matchLiteral(
        _ literal: String,
        in text: Substring,
        at index: String.Index
    ) -> LiteralMatch {
        if ToolParserFixes.isEnabled {
            let scalars = text.unicodeScalars
            var textIndex = index
            for scalar in literal.unicodeScalars {
                guard textIndex < scalars.endIndex else { return .needMore }
                guard scalars[textIndex] == scalar else { return .noMatch }
                textIndex = scalars.index(after: textIndex)
            }
            return .matched(after: textIndex)
        }
        var literalIndex = literal.startIndex
        var textIndex = index
        while literalIndex < literal.endIndex {
            guard textIndex < text.endIndex else { return .needMore }
            guard text[textIndex] == literal[literalIndex] else { return .noMatch }
            literalIndex = literal.index(after: literalIndex)
            textIndex = text.index(after: textIndex)
        }
        return .matched(after: textIndex)
    }
}

extension QwenXMLPayloadScanner.Payload {

    /// The single definition of how a canonical payload becomes call arguments.
    ///
    /// Every caller — the native ``XMLFunctionParser`` and ``Qwen35ToolCallParser``
    /// paths as well as cross-dialect recovery — funnels through this method, so
    /// argument extraction cannot drift between them.
    ///
    /// The arguments keep the order the parameters were written in
    /// (`ToolArgumentOrder`). A repeated parameter keeps its first value and
    /// the repeat is dropped (`ToolParserFixes`), so every JSON reader of the
    /// arguments agrees; this deviates on purpose from the reference parser,
    /// which keeps the last. With `ToolParserFixes` off the last value wins,
    /// in the dictionary. A value JSON cannot carry also keeps the dictionary.
    func toolCall(tools: [[String: any Sendable]]?) -> ToolCall {
        var arguments: [String: any Sendable] = [:]
        var pairs: [ToolCall.ArgumentPair] = []
        let ordered = ToolArgumentOrder.isEnabled
        let firstWins = ToolParserFixes.isEnabled
        for parameter in parameters {
            if firstWins, arguments[parameter.name] != nil {
                QwenXMLPayloadScanner.log.debug(
                    "Dropped a repeat of parameter \(parameter.name) in a call to \(name); its first value is kept"
                )
                continue
            }
            let value = QwenXMLPayloadScanner.trimmingFramingNewlines(String(parameter.value))
            let converted = convertParameterValue(
                value, paramName: parameter.name, funcName: name, tools: tools,
                resolvingReferences: true)
            arguments[parameter.name] = converted
            if ordered {
                pairs.append(.init(name: parameter.name, value: JSONValue.from(converted)))
            }
        }
        if ordered, arguments.count == pairs.count,
            let function = try? ToolCall.Function(name: name, argumentPairs: pairs)
        {
            return ToolCall(function: function)
        }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }
}

/// Structural framing for `<tool_call>...</tool_call>` payloads, shared by the
/// native tagged streaming path and cross-dialect recovery so both always agree
/// on where a frame ends.
///
/// A frame closes only after a structurally complete payload:
///
/// - a JSON payload must balance as one top-level value, honoring string
///   escapes — a literal `</tool_call>` inside a string argument is data and
///   cannot close the frame;
/// - a Qwen XML payload must be canonical per ``QwenXMLPayloadScanner`` — a
///   literal `</function>` inside a parameter value cannot close it.
///
/// Payloads in neither dialect fall back to the first textual close, matching
/// the historical framing the native parsers already used.
enum ToolCallFrameScanner {
    static let startTag = "<tool_call>"
    static let endTag = "</tool_call>"

    /// Whether the last `appendedByteCount` bytes of `text` can have completed
    /// an occurrence of `marker`.
    ///
    /// A streaming scanner that keeps a growing buffer and looks for its close
    /// marker on every chunk does work quadratic in the buffered length. Only
    /// the bytes a chunk appends can complete the marker, though — an
    /// occurrence that ended earlier was in the buffer when the previous chunk
    /// was scanned — so checking the appended bytes plus the marker's overlap
    /// with what preceded them keeps the scan linear, and a full scan is only
    /// paid when this returns `true`.
    static func marker(_ marker: String, mayHaveArrivedIn text: String, appendedByteCount: Int)
        -> Bool
    {
        // Literally with `ToolParserFixes`: a mark joined to the marker's `<`
        // or `>` in one `Character` does not hide it.
        let literal: String.CompareOptions = ToolParserFixes.isEnabled ? .literal : []
        let window = appendedByteCount + marker.utf8.count - 1
        guard window < text.utf8.count else {
            return text.range(of: marker, options: literal) != nil
        }
        return Substring(text.utf8.suffix(window)).range(of: marker, options: literal) != nil
    }

    /// The index just past the frame's structural close, or `nil` when the
    /// buffer does not yet contain a complete frame. `text` must begin with
    /// `<tool_call>`.
    static func frameEnd(in text: String) -> String.Index? {
        if ToolParserFixes.isEnabled { return scalarFrameEnd(in: text) }
        guard text.hasPrefix(startTag) else { return nil }
        var payloadStart = text.index(text.startIndex, offsetBy: startTag.count)
        while payloadStart < text.endIndex, text[payloadStart].isWhitespace {
            payloadStart = text.index(after: payloadStart)
        }
        guard payloadStart < text.endIndex else { return nil }

        if text[payloadStart] == "{" {
            let jsonScanner = JSONLeadingObjectScanner(startCharacter: "{")
            let payloadAndSuffix = String(text[payloadStart...])
            guard let split = jsonScanner.splitLeadingObject(from: payloadAndSuffix) else {
                return nil
            }
            var afterPayload = text.index(payloadStart, offsetBy: split.object.count)
            while afterPayload < text.endIndex, text[afterPayload].isWhitespace {
                afterPayload = text.index(after: afterPayload)
            }
            guard afterPayload < text.endIndex,
                text[afterPayload...].hasPrefix(endTag)
            else { return nil }
            return text.index(afterPayload, offsetBy: endTag.count)
        }

        if text[payloadStart...].hasPrefix(QwenXMLPayloadScanner.functionOpen) {
            guard
                case .complete(let payload) = QwenXMLPayloadScanner.scan(text[payloadStart...])
            else { return nil }
            var afterPayload = payload.end
            while afterPayload < text.endIndex, text[afterPayload].isWhitespace {
                afterPayload = text.index(after: afterPayload)
            }
            guard afterPayload < text.endIndex,
                text[afterPayload...].hasPrefix(endTag)
            else { return nil }
            return text.index(afterPayload, offsetBy: endTag.count)
        }

        // A split `<function=` prefix may still complete; anything else uses
        // the first textual close.
        if QwenXMLPayloadScanner.functionOpen.hasPrefix(String(text[payloadStart...])) {
            return nil
        }
        return text.range(of: endTag).map(\.upperBound)
    }

    /// `frameEnd` by Unicode scalar (`ToolParserFixes`). A `Character` joins a
    /// combining mark, ZWJ or VS16 after `</tool_call>` with its `>`, so a
    /// `Character` prefix check missed the close: the call and the text after
    /// it were lost.
    private static func scalarFrameEnd(in text: String) -> String.Index? {
        let scalars = text.unicodeScalars
        guard scalars.starts(with: startTag.unicodeScalars) else { return nil }
        var payloadStart = scalars.index(
            scalars.startIndex, offsetBy: startTag.unicodeScalars.count)
        while payloadStart < scalars.endIndex, scalars[payloadStart].properties.isWhitespace {
            payloadStart = scalars.index(after: payloadStart)
        }
        guard payloadStart < scalars.endIndex else { return nil }

        // The end tag after the payload's own close (and any whitespace).
        func close(after end: String.Index) -> String.Index? {
            var after = end
            while after < scalars.endIndex, scalars[after].properties.isWhitespace {
                after = scalars.index(after: after)
            }
            guard after < scalars.endIndex, scalars[after...].starts(with: endTag.unicodeScalars)
            else {
                return nil
            }
            return scalars.index(after, offsetBy: endTag.unicodeScalars.count)
        }

        if scalars[payloadStart] == "{" {
            let jsonScanner = JSONLeadingObjectScanner(startCharacter: "{")
            let payloadAndSuffix = String(text[payloadStart...])
            guard let split = jsonScanner.splitLeadingObject(from: payloadAndSuffix) else {
                return nil
            }
            return close(
                after: scalars.index(payloadStart, offsetBy: split.object.unicodeScalars.count))
        }

        if scalars[payloadStart...].starts(with: QwenXMLPayloadScanner.functionOpen.unicodeScalars)
        {
            guard
                case .complete(let payload) = QwenXMLPayloadScanner.scan(text[payloadStart...])
            else { return nil }
            return close(after: payload.end)
        }

        // A split `<function=` prefix may still complete; anything else uses
        // the first textual close.
        if QwenXMLPayloadScanner.functionOpen.unicodeScalars.starts(with: scalars[payloadStart...])
        {
            return nil
        }
        return text.range(of: endTag, options: .literal).map(\.upperBound)
    }
}
