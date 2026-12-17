// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Qwen 3.5 frames: the XML dialect `<function=NAME><parameter=K>V</parameter>`
/// streams string parameters as they are generated and exposes converted
/// values once their parameter closes; the framed JSON dialect delegates to
/// `JSONFrameArgumentStreamer`. A value ends where the complete parse ends it
/// (`QwenXMLValueClose`): after a `</parameter>`, nothing more of the value is
/// exposed until the text after it shows whether it closes the value or is
/// value text. Nemotron's `XMLFunctionParser` reads the same
/// XML dialect (`QwenXMLPayloadScanner`) without the JSON one, and also
/// accepts a bare `<function=` frame (`xmlOnly`, `payloadPrefix`).
struct Qwen35ArgumentStreamer: ToolCallArgumentStreamer {
    private enum Phase {
        case dialect
        case json
        case functionTag
        case betweenParameters
        case parameterTag
        case stringValue(started: Bool)
        case bufferedValue(String)
        /// A repeated parameter's value: never exposed (`ToolParserFixes`).
        case skippedValue
        case finished
    }

    private static let functionOpen = Array("<function=".unicodeScalars)
    private static let functionClose = Array("</function>".unicodeScalars)
    private static let parameterOpen = Array("<parameter=".unicodeScalars)
    private static let parameterClose = Array("</parameter>".unicodeScalars)
    private static let framedParameterClose = Array("\n</parameter>".unicodeScalars)
    private static let tagLimit = 256

    private let tools: [[String: any Sendable]]?
    private let xmlOnly: Bool
    private var jsonDialect: JSONFrameArgumentStreamer
    private var xmlName: String?
    private(set) var abandoned = false
    private var phase = Phase.dialect
    private var token = [Unicode.Scalar]()
    private var lastStringScalar: Unicode.Scalar?
    private var exposed = ExposedArgumentObject()
    /// Values end by `QwenXMLValueClose`'s rule, as the complete parse ends them.
    private let valueClose = QwenXMLValueClose.isEnabled
    /// A `</parameter>` in a value that may close it: where it starts in
    /// `token`, and the text after it so far. Nothing of the value is exposed
    /// until it is decided.
    private var pendingClose: (start: Int, lookahead: QwenXMLValueClose.Lookahead)?

    /// How a scalar appended to a value's `token` leaves the value.
    private enum ValueStep {
        /// Value text.
        case open
        /// A `</parameter>` that may close the value, still undecided.
        case pending
        /// The value is `token[..<end]`; `next` follows (`nil`: the first
        /// `</parameter>` closed it, with `QwenXMLValueClose` off).
        case closed(end: Int, next: QwenXMLValueClose.Continuation?)
    }

    /// `xmlOnly`: a payload starting `{` is not a call this streamer
    /// exposes. `payloadPrefix`: markup the frame's start tag consumed (a
    /// bare `<function=` frame's), fed before the payload.
    init(tools: [[String: any Sendable]]?, xmlOnly: Bool = false, payloadPrefix: String = "") {
        self.tools = tools
        self.xmlOnly = xmlOnly
        self.jsonDialect = JSONFrameArgumentStreamer(tools: tools)
        if !payloadPrefix.isEmpty { _ = append(payloadPrefix) }
    }

    var name: String? {
        if case .json = phase { return jsonDialect.name }
        return xmlName
    }

    mutating func append(_ text: String) -> String {
        if case .json = phase { return appendJSON(text) }
        var out = ""
        var scalars = text.unicodeScalars[...]
        while let scalar = scalars.first {
            scalars = scalars.dropFirst()
            out += consume(scalar)
            if case .json = phase {
                // The opening brace selected the JSON dialect.
                return appendJSON("{" + scalarString(scalars))
            }
        }
        return xmlName == nil ? "" : out
    }

    func remainder(completing arguments: [String: JSONValue]) -> String? {
        if case .json = phase { return jsonDialect.remainder(completing: arguments) }
        return exposed.remainder(completing: arguments)
    }

    /// An XML call keeps its parameters in the order they were written
    /// (`ToolArgumentOrder`), so the remainder follows that order.
    func remainder(completing function: ToolCall.Function) -> String? {
        if case .json = phase { return jsonDialect.remainder(completing: function) }
        return exposed.remainder(completing: function)
    }

    private mutating func appendJSON(_ text: String) -> String {
        let out = jsonDialect.append(text)
        abandoned = jsonDialect.abandoned
        return out
    }

    private mutating func consume(_ scalar: Unicode.Scalar) -> String {
        switch phase {
        case .dialect:
            if scalar.isFramingWhitespace { return "" }
            switch scalar {
            case "{" where !xmlOnly: phase = .json
            case "<":
                token = [scalar]
                phase = .functionTag
            default: abandon()
            }
            return ""
        case .json:
            return ""
        case .functionTag:
            token.append(scalar)
            if token.count <= Self.functionOpen.count {
                if !Self.functionOpen.starts(with: token) { abandon() }
                return ""
            }
            guard scalar == ">" else {
                if token.count > Self.tagLimit { abandon() }
                return ""
            }
            let function = scalarString(token.dropFirst(Self.functionOpen.count).dropLast())
            guard QwenXMLPayloadScanner.acceptsFunctionName(function),
                isDeclaredTool(function, tools: tools)
            else {
                abandon()
                return ""
            }
            xmlName = function
            token = []
            phase = .betweenParameters
            return ""
        case .betweenParameters:
            if token.isEmpty, scalar.isFramingWhitespace { return "" }
            token.append(scalar)
            if token == Self.functionClose {
                phase = .finished
            } else if token == Self.parameterOpen {
                token = []
                phase = .parameterTag
            } else if !Self.functionClose.starts(with: token),
                !Self.parameterOpen.starts(with: token)
            {
                phase = .finished
            }
            return ""
        case .parameterTag:
            guard scalar == ">" else {
                token.append(scalar)
                if token.count > Self.tagLimit { phase = .finished }
                return ""
            }
            let key = scalarString(token)
            token = []
            guard QwenXMLPayloadScanner.acceptsParameterName(key) else {
                phase = .finished
                return ""
            }
            if exposed.contains(key) {
                // A repeated parameter keeps its first value, as the complete
                // parse does: the repeat is skipped (`ToolParserFixes`). Off,
                // the call stops exposing here.
                phase = ToolParserFixes.isEnabled ? .skippedValue : .finished
                return ""
            }
            guard streamsAsString(key) else {
                phase = .bufferedValue(key)
                return ""
            }
            lastStringScalar = nil
            phase = .stringValue(started: false)
            return exposed.beginString(key)
        case .stringValue(let started):
            // One framing LF after the opening tag is never part of the value.
            if !started {
                phase = .stringValue(started: true)
                if scalar == "\n" { return "" }
            }
            token.append(scalar)
            switch stepValue(scalar) {
            case .pending:
                return ""
            case .closed(let end, let next):
                return closeValue(end: end, next: next)
            case .open:
                let released = releasedPrefix(
                    of: &token, before: [Self.parameterClose, Self.framedParameterClose])
                if let last = released.last { lastStringScalar = last }
                return released.isEmpty ? "" : exposed.appendString(released)
            }
        case .bufferedValue:
            token.append(scalar)
            guard case .closed(let end, let next) = stepValue(scalar) else { return "" }
            return closeValue(end: end, next: next)
        case .skippedValue:
            token.append(scalar)
            switch stepValue(scalar) {
            case .closed(let end, let next):
                _ = closeValue(end: end, next: next)
            case .pending:
                break
            case .open:
                if token.count > Self.parameterClose.count {
                    token.removeFirst(token.count - Self.parameterClose.count)
                }
            }
            return ""
        case .finished:
            return ""
        }
    }

    /// Where `scalar`, just appended to `token`, leaves the value: its
    /// closing `</parameter>` is the first one followed by optional ASCII
    /// whitespace and `<parameter=` or `</function>` (`QwenXMLValueClose`),
    /// or, off, the first one.
    private mutating func stepValue(_ scalar: Unicode.Scalar) -> ValueStep {
        if var pending = pendingClose {
            pendingClose = nil
            switch pending.lookahead.consume(scalar) {
            case .undecided:
                pendingClose = pending
                return .pending
            case .close(let next):
                return .closed(end: pending.start, next: next)
            case .valueText:
                // The `</parameter>` and the text after it are value text.
                break
            }
        }
        guard token.count >= Self.parameterClose.count,
            token[(token.count - Self.parameterClose.count)...].elementsEqual(Self.parameterClose)
        else { return .open }
        let start = token.count - Self.parameterClose.count
        guard valueClose else { return .closed(end: start, next: nil) }
        pendingClose = (start, QwenXMLValueClose.Lookahead())
        return .pending
    }

    /// The value is `token[..<end]`: exposes it (a string's rest and its
    /// close, a buffered value converted, a skipped one nothing) and leaves
    /// it for `next`.
    private mutating func closeValue(end: Int, next: QwenXMLValueClose.Continuation?) -> String {
        switch phase {
        case .stringValue:
            var content = Array(token[..<end])
            // One framing LF before the closing tag is stripped too
            // (`QwenXMLPayloadScanner.trimmingFramingNewlines`): always,
            // or, with `ToolParserFixes` off, unless it is the second half
            // of a CRLF character.
            if content.last == "\n" {
                let previous =
                    content.count >= 2 ? content[content.count - 2] : lastStringScalar
                if previous != "\r" || ToolParserFixes.isEnabled { content.removeLast() }
            }
            endValue(next)
            return exposed.appendString(content) + exposed.endString()
        case .bufferedValue(let key):
            let value = QwenXMLPayloadScanner.trimmingFramingNewlines(scalarString(token[..<end]))
            endValue(next)
            guard let function = xmlName,
                let text = exposed.member(
                    key,
                    JSONValue.from(
                        convertParameterValue(
                            value, paramName: key, funcName: function, tools: tools,
                            resolvingReferences: true)))
            else {
                phase = .finished
                return ""
            }
            return text
        default:
            endValue(next)
            return ""
        }
    }

    /// The end of generation: the payload is final, so a `</parameter>`
    /// followed by nothing but ASCII whitespace closes its value, as the
    /// complete reading of a final text does (`QwenXMLPayloadScanner.valueClose`,
    /// `final`) and as the value closed before `QwenXMLValueClose`. A close
    /// that turned out to be value text, or one before a partial tag, leaves
    /// the value open.
    mutating func finish() -> String {
        guard xmlName != nil, let pending = pendingClose, pending.lookahead.hasReadOnlySeparators
        else { return "" }
        pendingClose = nil
        let text = closeValue(end: pending.start, next: nil)
        phase = .finished
        return text
    }

    /// Leaves a closed value for what follows its `</parameter>`.
    private mutating func endValue(_ next: QwenXMLValueClose.Continuation?) {
        token = []
        switch next {
        case nil: phase = .betweenParameters
        case .parameterOpen: phase = .parameterTag
        case .functionClose, .frameEnd: phase = .finished
        }
    }

    /// A parameter streams as text only when the complete parse keeps every
    /// text of it as written (`parameterKeepsText`, the parse's own reading of
    /// unions, type lists, `nullable` and local `$ref`s); any other waits for
    /// its closing tag and leaves converted, so the parse never disagrees.
    private func streamsAsString(_ key: String) -> Bool {
        guard let function = xmlName else { return true }
        return parameterKeepsText(paramName: key, funcName: function, tools: tools)
    }

    private mutating func abandon() {
        if xmlName == nil { abandoned = true }
        phase = .finished
    }
}
