import Foundation

/// Recursive Flint's arg_key/arg_value protocol. Unlike permissive GLM parsing,
/// require a complete frame, retain raw string whitespace, and never repair JSON.
public struct FlintToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = FlintToolMarkers.start
    public let endTag: String? = FlintToolMarkers.end
    public init() {}

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        // With `ToolParserFixes` the frame is walked by Unicode scalar: a
        // `Character` joins a combining mark, ZWJ or VS16 at the start of a
        // value with the `>` of `<arg_value>` (and CR with LF), which hid the
        // marker and lost the call.
        let byScalar = ToolParserFixes.isEnabled
        func starts(_ text: Substring, with marker: String) -> Bool {
            byScalar
                ? text.unicodeScalars.starts(with: marker.unicodeScalars) : text.hasPrefix(marker)
        }
        func dropping(_ marker: String, from text: Substring) -> Substring {
            guard byScalar else { return text.dropFirst(marker.count) }
            return text[
                text.unicodeScalars.index(text.startIndex, offsetBy: marker.unicodeScalars.count)...
            ]
        }
        let frame = content.trimmingCharacters(in: .whitespacesAndNewlines)
        let body: String
        if byScalar {
            let scalars = frame.unicodeScalars
            let start = FlintToolMarkers.start.unicodeScalars
            let end = FlintToolMarkers.end.unicodeScalars
            guard scalars.count >= start.count + end.count, scalars.starts(with: start),
                scalars.reversed().starts(with: end.reversed())
            else { return nil }
            body = String(
                frame[
                    scalars.index(scalars.startIndex, offsetBy: start.count)
                        ..< scalars.index(
                            scalars.endIndex, offsetBy: -end.count)])
        } else {
            guard frame.hasPrefix(FlintToolMarkers.start), frame.hasSuffix(FlintToolMarkers.end)
            else {
                return nil
            }
            body = String(
                frame.dropFirst(FlintToolMarkers.start.count).dropLast(FlintToolMarkers.end.count))
        }
        let nameEnd =
            (byScalar ? body.unicodeScalars.firstIndex(of: "<") : body.firstIndex(of: "<"))
            ?? body.endIndex
        let name = String(body[..<nameEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty,
            name.range(of: "^[A-Za-z_][A-Za-z0-9_.-]*$", options: .regularExpression) != nil
        else { return nil }
        var remaining = body[nameEnd...]
        var arguments: [String: any Sendable] = [:]
        while !remaining.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if byScalar {
                let scalars = remaining.unicodeScalars
                let first =
                    scalars.firstIndex { !($0 == " " || $0 == "\n" || $0 == "\r" || $0 == "\t") }
                    ?? scalars.endIndex
                remaining = remaining[first...]
            } else {
                remaining = remaining.drop(while: {
                    $0 == " " || $0 == "\n" || $0 == "\r" || $0 == "\t"
                })
            }
            guard starts(remaining, with: FlintToolMarkers.keyStart),
                let keyEnd = remaining.range(
                    of: FlintToolMarkers.keyEnd, options: byScalar ? .literal : [])
            else { return nil }
            let keyStart = dropping(FlintToolMarkers.keyStart, from: remaining).startIndex
            guard keyStart <= keyEnd.lowerBound else { return nil }
            let key = String(remaining[keyStart ..< keyEnd.lowerBound])
            guard !key.isEmpty, !(byScalar ? key.unicodeScalars.contains("<") : key.contains("<")),
                arguments[key] == nil
            else { return nil }
            remaining = remaining[keyEnd.upperBound...]
            guard starts(remaining, with: FlintToolMarkers.valueStart) else { return nil }
            remaining = dropping(FlintToolMarkers.valueStart, from: remaining)
            // Find the argument terminator using the same JSON-aware lexer as
            // streaming. A quoted terminator inside an object is data.
            let rawString = isStringType(funcName: name, argName: key, tools: tools)
            guard let valueEnd = argumentEnd(in: remaining, rawString: rawString) else {
                return nil
            }
            let value = String(remaining[..<valueEnd.lowerBound])
            if rawString {
                arguments[key] = value
            } else if let parsed = parseJSONArgument(value) {
                // Unlike a whole JSON tool payload, each Flint argument can be
                // a scalar (including false, zero, and null).
                arguments[key] = parsed
            } else if tools == nil, !startsStructuredValue(value) {
                arguments[key] = value
            } else {
                return nil
            }
            remaining = remaining[valueEnd.upperBound...]
        }
        return ToolCall(function: .init(name: name, arguments: arguments))
    }

    public func parseEOS(_ buffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        parse(content: buffer, tools: tools).map { [$0] } ?? []
    }

    private func startsStructuredValue(_ value: String) -> Bool {
        let first = value.first(where: { !$0.isWhitespace })
        return first == "{" || first == "["
    }

    private func parseJSONArgument(_ value: String) -> (any Sendable)? {
        // Foundation accepts trailing commas even though Flint requires valid
        // JSON. Reject them outside strings without changing literal payloads.
        var quoted = false
        var escaped = false
        var previous: Unicode.Scalar?
        for scalar in value.unicodeScalars {
            if quoted {
                if escaped {
                    escaped = false
                } else if scalar == "\\" {
                    escaped = true
                } else if scalar == "\"" {
                    quoted = false
                }
                continue
            }
            if scalar == "\"" { quoted = true }
            if scalar.properties.isWhitespace { continue }
            if previous == ",", scalar == "}" || scalar == "]" { return nil }
            previous = scalar
        }
        guard
            let parsed = try? JSONSerialization.jsonObject(
                with: Data(value.utf8), options: .fragmentsAllowed)
        else { return nil }
        return asSendable(parsed)
    }

    private func argumentEnd(in text: Substring, rawString: Bool) -> Range<String.Index>? {
        // The first delimiter ends a declared raw string. The pinned template
        // has no escape for a literal delimiter; trailing non-frame data fails
        // parsing rather than being repaired or appended to a truncated value.
        var scanner = FlintArgumentValueScanner(rawString: rawString)
        let scalars = text.unicodeScalars
        for index in scalars.indices where scanner.consume(scalars[index]) {
            let end = scalars.index(after: index)
            return scalars.index(end, offsetBy: -FlintToolMarkers.valueEnd.count) ..< end
        }
        return nil
    }
}
