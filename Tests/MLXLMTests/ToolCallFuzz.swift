// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon
import Testing

/// Seeded, model-free generator for the tool-call fuzz suites: tool schemas,
/// conforming calls, the message a model writes for them, and the chunks a
/// decoder hands the parser. One seed always yields the same case.
///
/// Environment:
/// - `DARKBLOOM_TOOL_FUZZ_ITERATIONS`: cases per test (default 250);
/// - `DARKBLOOM_TOOL_FUZZ_SEED`: base seed, decimal or `0x` hex (each case
///   uses base + its index, offset by format);
/// - `DARKBLOOM_TOOL_FUZZ_CASE`: replay one case index.
enum ToolCallFuzz {

    // MARK: - Configuration

    static let environment = ProcessInfo.processInfo.environment

    static let iterations = max(1, Int(environment["DARKBLOOM_TOOL_FUZZ_ITERATIONS"] ?? "") ?? 250)

    static let baseSeed: UInt64 =
        environment["DARKBLOOM_TOOL_FUZZ_SEED"].flatMap(parseSeed) ?? 0x5EED_2026

    static let replayCase = Int(environment["DARKBLOOM_TOOL_FUZZ_CASE"] ?? "")

    static var caseIndices: [Int] {
        if let replayCase { return [replayCase] }
        return Array(0 ..< iterations)
    }

    static func parseSeed(_ text: String) -> UInt64? {
        text.hasPrefix("0x") ? UInt64(text.dropFirst(2), radix: 16) : UInt64(text)
    }

    static func seed(index: Int, stream: Int) -> UInt64 {
        baseSeed &+ UInt64(index) &+ (UInt64(stream) << 40)
    }

    // MARK: - Random source

    struct SplitMix64: RandomNumberGenerator {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    // MARK: - Schemas

    indirect enum Kind {
        case string(enumValues: [String]?)
        case integer(min: Int, max: Int)
        case number
        case boolean
        case null
        case array(Kind)
        case object([(key: String, kind: Kind)])

        var schema: [String: any Sendable] {
            switch self {
            case .string(let values):
                var schema: [String: any Sendable] = ["type": "string"]
                if let values { schema["enum"] = values }
                return schema
            case .integer(let min, let max):
                return ["type": "integer", "minimum": min, "maximum": max]
            case .number: return ["type": "number"]
            case .boolean: return ["type": "boolean"]
            case .null: return ["type": "null"]
            case .array(let items): return ["type": "array", "items": items.schema]
            case .object(let members):
                var properties: [String: any Sendable] = [:]
                for member in members { properties[member.key] = member.kind.schema }
                return ["type": "object", "properties": properties]
            }
        }

        var isString: Bool {
            if case .string = self { return true }
            return false
        }
    }

    struct Parameter {
        let name: String
        let kind: Kind
        let required: Bool
    }

    struct Tool {
        let name: String
        let parameters: [Parameter]

        var declaration: [String: any Sendable] {
            var properties: [String: any Sendable] = [:]
            for parameter in parameters { properties[parameter.name] = parameter.kind.schema }
            let required: [String] = parameters.filter { $0.required }.map { $0.name }
            let schema: [String: any Sendable] = [
                "type": "object", "properties": properties, "required": required,
            ]
            let function: [String: any Sendable] = ["name": name, "parameters": schema]
            return ["type": "function", "function": function]
        }
    }

    // MARK: - Calls

    struct Argument {
        let name: String
        let kind: Kind
        let value: JSONValue
        /// The parameter text an XML frame carries for `value`.
        let text: String
    }

    struct Call {
        let name: String
        /// In generation order.
        let arguments: [Argument]

        var object: [String: JSONValue] {
            var object: [String: JSONValue] = [:]
            for argument in arguments where object[argument.name] == nil {
                object[argument.name] = argument.value
            }
            return object
        }

        var names: [String] { arguments.map { $0.name } }

        var description: String {
            name + "(" + names.joined(separator: ", ") + ")"
        }
    }

    /// How one call is written.
    enum Dialect: CaseIterable {
        /// `<tool_call>` + `<function=NAME><parameter=K>V</parameter></function>`.
        case taggedXML
        /// `<tool_call>` + `{"name": …, "arguments": {…}}` (Qwen 3.5/3.6/4).
        case taggedJSON
        /// Nemotron's bare `<function=NAME>…</function>`.
        case bareXML
    }

    struct Case {
        let index: Int
        let seed: UInt64
        let format: String
        let tools: [Tool]
        let calls: [Call]
        /// One frame per call, as written in `message`.
        let frames: [String]
        /// How each call was written.
        var dialects: [Dialect] = []
        /// Text outside the frames, in order (calls + 1 pieces).
        let texts: [String]
        let message: String
        let chunks: [String]

        var declarations: [[String: any Sendable]] { tools.map { $0.declaration } }
        var toolNames: Set<String> { Set(tools.map { $0.name }) }
        var text: String { texts.joined() }

        /// The known issues a case's text triggers by itself (not by its
        /// chunking): each is the exact trigger of a confirmed defect, so a
        /// failure in such a case is recorded as that known issue.
        /// `textualFrameClose`: the format ends a frame at the first textual
        /// close tag (`.xmlFunction`, `.nemotron`), not structurally.
        func featureIssues(textualFrameClose: Bool) -> [KnownIssue] {
            var issues: [KnownIssue] = []
            let scalars = Array(message.unicodeScalars)
            if ToolCallFuzz.count(scalars, "\u{0600}<")
                > ToolCallFuzz.count(scalars, "\u{0600}</parameter>")
            {
                issues.append(.prependMark)
            }
            if ToolCallFuzz.contains(scalars, "\u{0600}</parameter>") {
                issues.append(.prependMarkInValue)
            }
            if calls.contains(where: { call in
                call.arguments.contains { $0.name.unicodeScalars.contains(" ") }
            }) {
                issues.append(.spaceInParameterName)
            }
            if ToolCallFuzz.contains(scalars, "\r\n</parameter>") {
                issues.append(.carriageReturnBeforeFramingNewline)
            }
            let parsedJSON = zip(
                calls,
                dialects.isEmpty ? Array(repeating: .taggedXML, count: calls.count) : dialects
            )
            .flatMap { call, dialect in
                call.arguments.filter { dialect == .taggedJSON || !$0.kind.isString }.map {
                    $0.value
                }
            }
            if parsedJSON.contains(where: ToolCallFuzz.hasLeadingByteOrderMark) {
                issues.append(.byteOrderMarkDropped)
            }
            if textualFrameClose,
                ToolCallFuzz.contains(scalars, "</tool_call>\u{0301}")
                    || ToolCallFuzz.contains(scalars, "</function>\u{0301}")
            {
                issues.append(.combiningMarkAfterCloseTag)
            }
            if textualFrameClose,
                calls.contains(where: { call in
                    // By scalar: a mark after its `>` must not hide the tag here either.
                    call.arguments.contains { argument in
                        let scalars = Array(argument.text.unicodeScalars)
                        return ToolCallFuzz.contains(scalars, "</tool_call>")
                            || ToolCallFuzz.contains(scalars, "</function>")
                    }
                })
            {
                issues.append(.closeTagInValue)
            }
            return issues
        }

        /// The same message with each frame that opens in a chunk after other
        /// text kept whole in that chunk, or nil when no frame does: text in
        /// the chunk that opens an unfinished frame is dropped on some paths
        /// (`KnownIssue.textBeforeOpenFrame`).
        func keepingOpenedFramesWhole() -> Case? {
            guard frames.count == calls.count, texts.count == frames.count + 1 else { return nil }
            // Frame spans, in scalars.
            var spans: [Range<Int>] = []
            var offset = 0
            for (text, frame) in zip(texts, frames) {
                offset += text.unicodeScalars.count
                spans.append(offset ..< offset + frame.unicodeScalars.count)
                offset += frame.unicodeScalars.count
            }
            // Chunk boundaries, in scalars (after each chunk but the last).
            var boundaries: [Int] = []
            offset = 0
            for chunk in chunks.dropLast() {
                offset += chunk.unicodeScalars.count
                boundaries.append(offset)
            }
            var removed = Set<Int>()
            for span in spans {
                // The chunk that opens the frame starts at the last boundary at or before it.
                let chunkStart = boundaries.last(where: { $0 <= span.lowerBound }) ?? 0
                guard chunkStart < span.lowerBound else { continue }
                for boundary in boundaries
                where boundary > span.lowerBound && boundary < span.upperBound {
                    removed.insert(boundary)
                }
            }
            guard !removed.isEmpty else { return nil }
            var merged: [String] = []
            var joinNext = false
            offset = 0
            for chunk in chunks {
                if joinNext { merged[merged.count - 1] += chunk } else { merged.append(chunk) }
                offset += chunk.unicodeScalars.count
                joinNext = removed.contains(offset)
            }
            return Case(
                index: index, seed: seed, format: format, tools: tools, calls: calls,
                frames: frames,
                dialects: dialects, texts: texts, message: message, chunks: merged)
        }

        /// The same message with every chunk boundary that holds a disproved
        /// tag start removed, or nil when there is none. At such a boundary
        /// the text so far ends in a proper prefix of `<tool_call>` or
        /// `<function=` that the next text does not complete. The processor
        /// then misses a frame in the next chunk (`KnownIssue.heldStart`).
        func mergingHeldStarts() -> Case? {
            let scalars = Array(message.unicodeScalars)
            var merged: [String] = []
            var held = false
            var offset = 0
            for (position, chunk) in chunks.enumerated() {
                if held, !merged.isEmpty {
                    merged[merged.count - 1] += chunk
                } else {
                    merged.append(chunk)
                }
                offset += chunk.unicodeScalars.count
                held =
                    position < chunks.count - 1
                    && ToolCallFuzz.holdsDisprovedStart(scalars, at: offset)
            }
            guard merged.count < chunks.count else { return nil }
            return Case(
                index: index, seed: seed, format: format, tools: tools, calls: calls,
                frames: frames,
                dialects: dialects, texts: texts, message: message, chunks: merged)
        }

        var label: String {
            "format=\(format) case=\(index) seed=0x\(String(seed, radix: 16)) "
                + "(replay: DARKBLOOM_TOOL_FUZZ_SEED=0x\(String(baseSeed, radix: 16)) DARKBLOOM_TOOL_FUZZ_CASE=\(index))"
        }
    }

    // MARK: - Text

    /// Value text a frame cannot carry: it closes the parameter.
    static let reservedInValues = ["</parameter>"]

    /// Text kept out of the prose around calls: it opens or closes a frame
    /// or a reasoning span.
    static let reservedInText = [
        "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>",
        "<think>", "</think>",
    ]

    /// Pieces a string is built from: JSON syntax and escapes, quotes,
    /// backslashes, control characters, line endings (CR, LF, CRLF),
    /// combining and prepended marks that merge with neighbouring scalars,
    /// emoji sequences, wide scripts, and fragments of the frame tags.
    static let pieces: [String] = {
        var pieces = Array("abcdefghijklmnopqrstuvwxyz ABCXYZ0123456789").map(String.init)
        pieces += [
            "\"", "'", "\\", "\\\\", "\\n", "\\u0041", "/", "<", ">", "&", "&amp;", "{", "}", "[",
            "]", ":",
            ",", "=", "\t", "\n", "\r", "\r\n", "\u{01}", "\u{08}", "\u{0C}", "\u{1F}", "\u{7F}",
            "é",
            "e\u{0301}", "\u{0301}", "\u{0600}", "ß", "漢字", "日本語", "😀", "👍🏽", "👩‍👩‍👧", "🇫🇷",
            "\u{200B}", "\u{2028}", "\u{FEFF}", "𝔘", "null", "true", "123", "-0", "1e3",
            "<function=x>",
            "</function>", "<tool_call>", "</tool_call>", "<parameter=y>", "</param", "</paramete",
            "<think>",
            "</think>",
        ]
        return pieces
    }()

    static func string(_ rng: inout SplitMix64, maxPieces: Int = 24, long: Bool = true) -> String {
        let roll = Int.random(in: 0 ..< 20, using: &rng)
        if roll == 0 { return "" }
        if roll == 1, long {
            // A very long value: a short unit repeated.
            let unit = (0 ..< Int.random(in: 1 ... 4, using: &rng))
                .map { _ in pieces.randomElement(using: &rng)! }.joined()
            return removing(
                reservedInValues,
                from: String(repeating: unit, count: Int.random(in: 100 ... 700, using: &rng)))
        }
        let count = Int.random(in: 1 ... maxPieces, using: &rng)
        return removing(
            reservedInValues,
            from: (0 ..< count).map { _ in pieces.randomElement(using: &rng)! }.joined())
    }

    static func removing(_ reserved: [String], from text: String) -> String {
        var text = text
        var changed = true
        while changed {
            changed = false
            for marker in reserved {
                while let range = text.range(of: marker, options: .literal) {
                    text.replaceSubrange(range, with: "<x>")
                    changed = true
                }
            }
        }
        return text
    }

    static func prose(_ rng: inout SplitMix64) -> String {
        switch Int.random(in: 0 ..< 4, using: &rng) {
        case 0: return ""
        case 1: return "\n"
        default: return removing(reservedInText, from: string(&rng, maxPieces: 12, long: false))
        }
    }

    static func identifier(_ rng: inout SplitMix64, avoiding used: Set<String>) -> String {
        let heads = Array("abcdefghijklmnopqrstuvwxyz_").map(String.init) + ["名", "ü", "ß"]
        let tails =
            Array("abcdefghijklmnopqrstuvwxyz_0123456789").map(String.init) + [
                "-", ".", "é", " ", "$",
            ]
        while true {
            let name =
                heads.randomElement(using: &rng)!
                + (0 ..< Int.random(in: 0 ... 10, using: &rng)).map { _ in
                    tails.randomElement(using: &rng)!
                }
                .joined()
            if !used.contains(name) { return name }
        }
    }

    /// A function name OpenAI accepts (`^[a-zA-Z0-9_-]{1,64}$`; servers refuse
    /// any other). Parameter names, JSON object keys, may hold anything.
    static func toolName(_ rng: inout SplitMix64, avoiding used: Set<String>) -> String {
        let characters = Array("abcdefghijklmnopqrstuvwxyzABCXYZ0123456789_-").map(String.init)
        while true {
            let length =
                Int.random(in: 0 ..< 10, using: &rng) == 0
                ? 64 : Int.random(in: 1 ... 16, using: &rng)
            let name = (0 ..< length).map { _ in characters.randomElement(using: &rng)! }.joined()
            if !used.contains(name) { return name }
        }
    }

    // MARK: - Schemas and values

    static func kind(_ rng: inout SplitMix64, depth: Int) -> Kind {
        switch Int.random(in: 0 ..< (depth >= 2 ? 6 : 9), using: &rng) {
        case 0, 1: return .string(enumValues: nil)
        case 2:
            let values = (0 ..< Int.random(in: 1 ... 4, using: &rng)).map { _ in
                string(&rng, maxPieces: 6, long: false)
            }
            return .string(enumValues: Array(Set(values)).sorted())
        case 3:
            if Int.random(in: 0 ..< 8, using: &rng) == 0 {
                return .integer(min: -9_007_199_254_740_991, max: 9_007_199_254_740_991)
            }
            let a = Int.random(in: -1_000_000 ... 1_000_000, using: &rng)
            let b = Int.random(in: -1_000_000 ... 1_000_000, using: &rng)
            return .integer(min: Swift.min(a, b), max: Swift.max(a, b))
        case 4: return .number
        case 5: return Int.random(in: 0 ..< 4, using: &rng) == 0 ? .null : .boolean
        case 6, 7: return .array(kind(&rng, depth: depth + 1))
        default:
            var used = Set<String>()
            let members = (0 ..< Int.random(in: 0 ... 4, using: &rng)).map {
                _ -> (key: String, kind: Kind) in
                // Nested keys are JSON strings and may hold anything.
                var key =
                    Int.random(in: 0 ..< 3, using: &rng) == 0
                    ? string(&rng, maxPieces: 4, long: false) : identifier(&rng, avoiding: used)
                while used.contains(key) { key += "_" }
                used.insert(key)
                return (key, kind(&rng, depth: depth + 1))
            }
            return .object(members)
        }
    }

    static func value(_ kind: Kind, _ rng: inout SplitMix64) -> JSONValue {
        switch kind {
        case .string(let values):
            if let values, !values.isEmpty { return .string(values.randomElement(using: &rng)!) }
            return .string(string(&rng))
        case .integer(let min, let max):
            switch Int.random(in: 0 ..< 6, using: &rng) {
            case 0: return .int(min)
            case 1: return .int(max)
            default: return .int(Int.random(in: min ... max, using: &rng))
            }
        case .number:
            let mantissa = Double(Int.random(in: -10_000_000 ... 10_000_000, using: &rng))
            let scale = [1.0, 10, 1000, 1e6, 1e-3, 1e12, 3.0].randomElement(using: &rng)!
            return .double(mantissa / scale)
        case .boolean: return .bool(Bool.random(using: &rng))
        case .null: return .null
        case .array(let items):
            return .array(
                (0 ..< Int.random(in: 0 ... 4, using: &rng)).map { _ in value(items, &rng) })
        case .object(let members):
            var object: [String: JSONValue] = [:]
            for member in members where Int.random(in: 0 ..< 5, using: &rng) > 0 {
                object[member.key] = value(member.kind, &rng)
            }
            return .object(object)
        }
    }

    /// JSON text of `value` as a model writes it: compact or spaced, slashes
    /// escaped or not.
    static func json(_ value: JSONValue, _ rng: inout SplitMix64) -> String {
        let encoder = JSONEncoder()
        var formatting: JSONEncoder.OutputFormatting = [.sortedKeys]
        if Int.random(in: 0 ..< 4, using: &rng) == 0 { formatting.insert(.prettyPrinted) }
        if Bool.random(using: &rng) { formatting.insert(.withoutEscapingSlashes) }
        encoder.outputFormatting = formatting
        return String(decoding: try! encoder.encode(value), as: UTF8.self)
    }

    /// The parameter text for `value`: a string-typed value verbatim,
    /// anything else as JSON (numbers sometimes in Swift's spelling).
    static func parameterText(_ value: JSONValue, kind: Kind, _ rng: inout SplitMix64) -> String {
        if case .string(let text) = value, kind.isString { return text }
        if case .double(let number) = value, Bool.random(using: &rng) { return "\(number)" }
        return json(value, &rng)
    }

    static func call(of tool: Tool, _ rng: inout SplitMix64) -> Call {
        var arguments = tool.parameters
            .filter { $0.required || Int.random(in: 0 ..< 3, using: &rng) > 0 }
            .map { parameter -> Argument in
                let value = value(parameter.kind, &rng)
                return Argument(
                    name: parameter.name, kind: parameter.kind, value: value,
                    text: parameterText(value, kind: parameter.kind, &rng))
            }
        arguments.shuffle(using: &rng)
        return Call(name: tool.name, arguments: arguments)
    }

    // MARK: - Rendering

    static func newline(_ rng: inout SplitMix64) -> String {
        ["\n", "\n", "", " \n", "\n\n"].randomElement(using: &rng)!
    }

    /// `<function=…>…</function>`. A value is framed by newlines (as the chat
    /// templates write it) unless it has none to lose: the parser trims one
    /// framing newline on each side.
    static func xmlPayload(_ call: Call, _ rng: inout SplitMix64) -> String {
        var payload = "<function=\(call.name)>" + newline(&rng)
        for argument in call.arguments {
            let text = argument.text
            let framed =
                text.unicodeScalars.first == "\n" || text.unicodeScalars.last == "\n"
                || Int.random(in: 0 ..< 5, using: &rng) > 0
            payload +=
                "<parameter=\(argument.name)>" + (framed ? "\n" + text + "\n" : text)
                + "</parameter>"
            payload += newline(&rng)
        }
        return payload + "</function>"
    }

    static func render(_ call: Call, dialect: Dialect, _ rng: inout SplitMix64) -> String {
        switch dialect {
        case .taggedXML:
            return "<tool_call>" + newline(&rng) + xmlPayload(call, &rng) + newline(&rng)
                + "</tool_call>"
        case .bareXML:
            return xmlPayload(call, &rng)
        case .taggedJSON:
            // Members in generation order.
            let members = call.arguments.map {
                json(.string($0.name), &rng) + ": " + json($0.value, &rng)
            }
            let arguments = "{" + members.joined(separator: ", ") + "}"
            return "<tool_call>\n{\"name\": " + json(.string(call.name), &rng) + ", \"arguments\": "
                + arguments
                + "}\n</tool_call>"
        }
    }

    /// Chunks split at random Unicode scalars: inside tags, escapes, CRLF
    /// pairs, combining sequences and emoji clusters.
    static func chunks(_ text: String, _ rng: inout SplitMix64) -> [String] {
        let scalars = Array(text.unicodeScalars)
        if Int.random(in: 0 ..< 20, using: &rng) == 0 { return [text] }
        var out: [String] = []
        var start = 0
        while start < scalars.count {
            let size: Int
            switch Int.random(in: 0 ..< 10, using: &rng) {
            case 0 ..< 3: size = 1
            case 3 ..< 7: size = Int.random(in: 2 ... 8, using: &rng)
            case 7 ..< 9: size = Int.random(in: 9 ... 64, using: &rng)
            default: size = Int.random(in: 65 ... 4096, using: &rng)
            }
            let end = Swift.min(scalars.count, start + size)
            out.append(scalarText(scalars[start ..< end]))
            start = end
        }
        return out
    }

    static func scalarText<S: Sequence>(_ scalars: S) -> String where S.Element == Unicode.Scalar {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }

    static func tools(_ rng: inout SplitMix64) -> [Tool] {
        var names = Set<String>()
        return (0 ..< Int.random(in: 1 ... 3, using: &rng)).map { _ -> Tool in
            let name = toolName(&rng, avoiding: names)
            names.insert(name)
            var used = Set<String>()
            let parameters = (0 ..< Int.random(in: 0 ... 6, using: &rng)).map { _ -> Parameter in
                let parameter = identifier(&rng, avoiding: used)
                used.insert(parameter)
                return Parameter(
                    name: parameter, kind: kind(&rng, depth: 0), required: Bool.random(using: &rng))
            }
            return Tool(name: name, parameters: parameters)
        }
    }

    /// A message of one to three calls with prose around them.
    static func makeCase(format: String, stream: Int, index: Int, dialects: [Dialect]) -> Case {
        let seed = seed(index: index, stream: stream)
        var rng = SplitMix64(seed: seed)
        let tools = tools(&rng)
        let calls = (0 ..< Int.random(in: 1 ... 3, using: &rng)).map { _ in
            call(of: tools.randomElement(using: &rng)!, &rng)
        }
        var texts: [String] = []
        var frames: [String] = []
        var written: [Dialect] = []
        var message = ""
        for call in calls {
            let text = prose(&rng)
            let dialect = dialects.randomElement(using: &rng)!
            let frame = render(call, dialect: dialect, &rng)
            texts.append(text)
            frames.append(frame)
            written.append(dialect)
            message += text + frame
        }
        texts.append(prose(&rng))
        message += texts.last!
        return Case(
            index: index, seed: seed, format: format, tools: tools, calls: calls, frames: frames,
            dialects: written,
            texts: texts, message: message, chunks: chunks(message, &rng))
    }

    // MARK: - Known issues

    /// A confirmed defect, recorded as a known issue until it is fixed.
    struct KnownIssue: Hashable {
        /// Short name, appended to the finding's kind.
        let name: String
        let comment: String

        static let heldStart = KnownIssue(
            name: "held start",
            comment:
                "A chunk ending in a held partial start tag ('<', '<t', ...) that the next chunk disproves hides "
                + "every frame in that next chunk (ToolCallProcessor.frameTaggedChunk, .potentialToolCall)"
        )
        static let textBeforeOpenFrame = KnownIssue(
            name: "text before an open frame",
            comment:
                "Without streaming, .nemotron and .xmlFunction drop the text that precedes a frame start in the "
                + "chunk that opens it when the frame does not close in that chunk")
        static let prependMark = KnownIssue(
            name: "prepend mark",
            comment:
                "C3: a Grapheme_Cluster_Break=Prepend scalar (U+0600...) before '<' merges with it into one "
                + "Character, so the processor's Character-based search misses a frame start after it"
        )
        static let prependMarkInValue = KnownIssue(
            name: "prepend mark in a value",
            comment:
                "C3: an unframed parameter value ending in a prepend mark (U+0600...) hides its "
                + "</parameter> from QwenXMLPayloadScanner's Character-based search and swallows the next parameter"
        )
        static let combiningMarkAfterCloseTag = KnownIssue(
            name: "combining mark after a close tag",
            comment:
                ".nemotron and .xmlFunction miss a </tool_call> (a bare frame's </function>) followed by a "
                + "combining mark, which merges with its '>' into one Character: the call and the next are lost"
        )
        static let spaceInParameterName = KnownIssue(
            name: "space in a parameter name",
            comment:
                "F16: a parameter name holding a space (`<parameter=first name>`) makes the call malformed; "
                + "vLLM's qwen3_coder reads any name up to '>'")
        static let spaceInFunctionName = KnownIssue(
            name: "space in a function name",
            comment:
                "F16: a function name holding a space (`<function=get weather>`) makes the call malformed; "
                + "vLLM's qwen3_coder reads any name up to '>'")
        static let carriageReturnBeforeFramingNewline = KnownIssue(
            name: "CR before the framing LF",
            comment:
                "A value ending in CR keeps the framing LF (CR LF is one Character, so hasSuffix(\"\\n\") is "
                + "false); the reference parser strips it")
        static let byteOrderMarkDropped = KnownIssue(
            name: "leading U+FEFF dropped",
            comment:
                "JSON-parsed values lose a U+FEFF at the start of a string or key (JSONSerialization)"
        )
        static let closeTagInValue = KnownIssue(
            name: "close tag in a value",
            comment:
                ".nemotron and .xmlFunction end a frame at the first textual </tool_call> (a bare frame at "
                + "</function>), so a value holding one breaks the call")
        static let undeclaredToolAccepted = KnownIssue(
            name: "undeclared tool accepted",
            comment:
                "XMLFunctionParser (.nemotron, .xmlFunction) returns calls to undeclared tools; "
                + "Qwen35ToolCallParser rejects them")
        static let repeatedParameter = KnownIssue(
            name: "repeated parameter",
            comment:
                "C9 (parent, 18:15Z): a repeated parameter keeps its FIRST value on every path; later repeats "
                + "are dropped from the stream and the completed call, no member name is emitted twice, and the "
                + "streamed arguments equal the final ones byte for byte. Today .qwen35 keeps the last value and "
                + "fails the streamed call as diverged, .xmlFunction keeps the last value, .nemotron rejects the call"
        )
        static let cutInsideEndTag = KnownIssue(
            name: "cut inside the end tag",
            comment: "Generation that stops inside a frame's end tag after its payload closed "
                + "(`</function>\\n</tool_`) loses the complete call at the end-of-generation parse"
        )
        static let startTagInValueAtEOS = KnownIssue(
            name: "start tag in a value at the end",
            comment:
                ".xmlFunction's end-of-generation parse splits its buffer at every <tool_call>, so a frame "
                + "whose value holds one, cut after its payload closed, loses the complete call")
        static let escapeSpelling = KnownIssue(
            name: "escape spelling",
            comment:
                "Streamed arguments spell control characters as \\u00XX where JSONEncoder writes \\b, \\f "
                + "(ToolArgumentJSON.escaped; any spelling decodes the same)")
        static var all: [KnownIssue] {
            [
                .heldStart, .textBeforeOpenFrame, .prependMark, .prependMarkInValue,
                .combiningMarkAfterCloseTag,
                .carriageReturnBeforeFramingNewline, .byteOrderMarkDropped, .closeTagInValue,
                .undeclaredToolAccepted,
                .repeatedParameter, .escapeSpelling, .jsonSpelling, .argumentOrderXML,
                .argumentOrderJSON,
                .spaceInParameterName, .spaceInFunctionName, .cutInsideEndTag,
                .startTagInValueAtEOS,
            ]
        }
        static let jsonSpelling = KnownIssue(
            name: "JSON dialect spelling",
            comment:
                "A call written in the JSON dialect streams the model's own JSON text (spacing, escapes), not "
                + "the server's encoding of the completed call")
    }

    /// Chunk variants that isolate chunking-dependent defects: a failure that
    /// goes away on the variant is that defect.
    static let chunkVariants: [(issue: KnownIssue, variant: @Sendable (Case) -> Case?)] = [
        (.heldStart, { $0.mergingHeldStarts() }),
        (.textBeforeOpenFrame, { $0.keepingOpenedFramesWhole() }),
    ]

    static func count(_ scalars: [Unicode.Scalar], _ needle: String) -> Int {
        let pattern = Array(needle.unicodeScalars)
        guard scalars.count >= pattern.count else { return 0 }
        return (0 ... scalars.count - pattern.count).filter {
            Array(scalars[$0 ..< $0 + pattern.count]) == pattern
        }.count
    }

    static func contains(_ scalars: [Unicode.Scalar], _ needle: String) -> Bool {
        let pattern = Array(needle.unicodeScalars)
        guard scalars.count >= pattern.count else { return false }
        return (0 ... scalars.count - pattern.count).contains {
            Array(scalars[$0 ..< $0 + pattern.count]) == pattern
        }
    }

    static func hasLeadingByteOrderMark(_ value: JSONValue) -> Bool {
        switch value {
        case .string(let text): return text.unicodeScalars.first == "\u{FEFF}"
        case .array(let items): return items.contains(where: hasLeadingByteOrderMark)
        case .object(let members):
            return members.contains {
                $0.key.unicodeScalars.first == "\u{FEFF}" || hasLeadingByteOrderMark($0.value)
            }
        default: return false
        }
    }

    static let startTags = ["<tool_call>", "<function="].map { Array($0.unicodeScalars) }

    /// Whether `scalars[..<offset]` ends in a proper prefix of a start tag
    /// that `scalars[offset...]` does not complete.
    static func holdsDisprovedStart(_ scalars: [Unicode.Scalar], at offset: Int) -> Bool {
        var held = false
        for tag in startTags {
            for length in stride(from: Swift.min(tag.count - 1, offset), to: 0, by: -1)
            where Array(scalars[(offset - length) ..< offset]) == Array(tag[..<length]) {
                held = true
                let begin = offset - length
                for other in startTags
                where scalars.count - begin >= other.count
                    && Array(scalars[begin ..< begin + other.count]) == other
                {
                    return false
                }
            }
        }
        return held
    }

    // MARK: - Comparison

    /// JSON value equality: numbers compare by value (`2 == 2.0`).
    static func same(_ a: JSONValue, _ b: JSONValue) -> Bool {
        switch (a, b) {
        case (.int(let x), .double(let y)), (.double(let y), .int(let x)): return Double(x) == y
        case (.double(let x), .double(let y)): return x == y
        case (.array(let x), .array(let y)):
            return x.count == y.count && zip(x, y).allSatisfy { same($0, $1) }
        case (.object(let x), .object(let y)):
            return x.count == y.count
                && x.allSatisfy { key, value in y[key].map { same(value, $0) } ?? false }
        default: return a == b
        }
    }

    static func same(_ a: [String: JSONValue], _ b: [String: JSONValue]) -> Bool {
        same(.object(a), .object(b))
    }

    static func decodeObject(_ text: String) -> [String: JSONValue]? {
        try? JSONDecoder().decode([String: JSONValue].self, from: Data(text.utf8))
    }

    /// The server's tool-argument encoder (`JSONEncoder.openAIServer`).
    static var serverEncoder: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }

    static func serverEncoding(_ arguments: [String: JSONValue]) -> String {
        String(decoding: (try? serverEncoder.encode(arguments)) ?? Data(), as: UTF8.self)
    }

    /// The arguments string a server sends for a complete call.
    static func transported(_ call: ToolCall) -> String {
        String(
            decoding: (try? call.function.encodedArguments(using: serverEncoder)) ?? Data(),
            as: UTF8.self)
    }

    /// Top-level member names of a JSON object text, in written order.
    static func topLevelKeys(_ text: String) -> [String]? {
        let bytes = Array(text.utf8)
        var keys: [String] = []
        var depth = 0
        var index = 0
        while index < bytes.count {
            let byte = bytes[index]
            if byte == UInt8(ascii: "\"") {
                var end = index + 1
                while end < bytes.count, bytes[end] != UInt8(ascii: "\"") {
                    end += bytes[end] == UInt8(ascii: "\\") ? 2 : 1
                }
                guard end < bytes.count else { return nil }
                if depth == 1 {
                    var after = end + 1
                    while after < bytes.count, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[after]) {
                        after += 1
                    }
                    if after < bytes.count, bytes[after] == UInt8(ascii: ":") {
                        guard
                            let key = try? JSONDecoder().decode(
                                String.self, from: Data(bytes[index ... end]))
                        else { return nil }
                        keys.append(key)
                    }
                }
                index = end + 1
                continue
            }
            if byte == UInt8(ascii: "{") || byte == UInt8(ascii: "[") { depth += 1 }
            if byte == UInt8(ascii: "}") || byte == UInt8(ascii: "]") { depth -= 1 }
            index += 1
        }
        return keys
    }

    /// `text` with every JSON escape in one spelling (`\b`, `\f`, lowercase
    /// `\u` hex), so texts that differ only in escape spelling compare equal.
    static func canonicalEscapes(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var out = String.UnicodeScalarView()
        var index = 0
        var inString = false
        while index < scalars.count {
            let scalar = scalars[index]
            if inString, scalar == "\\", index + 1 < scalars.count {
                let next = scalars[index + 1]
                if next == "u", index + 5 < scalars.count,
                    let value = UInt32(scalarText(scalars[(index + 2) ... (index + 5)]), radix: 16)
                {
                    switch value {
                    case 0x08: out.append(contentsOf: #"\b"#.unicodeScalars)
                    case 0x0C: out.append(contentsOf: #"\f"#.unicodeScalars)
                    case 0x0A: out.append(contentsOf: #"\n"#.unicodeScalars)
                    case 0x0D: out.append(contentsOf: #"\r"#.unicodeScalars)
                    case 0x09: out.append(contentsOf: #"\t"#.unicodeScalars)
                    case 0x22: out.append(contentsOf: #"\""#.unicodeScalars)
                    case 0x5C: out.append(contentsOf: #"\\"#.unicodeScalars)
                    case ..<0x20, 0xD800 ... 0xDFFF:
                        out.append(contentsOf: String(format: "\\u%04x", value).unicodeScalars)
                    default: out.append(Unicode.Scalar(value)!)
                    }
                    index += 6
                } else if next == "/" {
                    out.append("/")
                    index += 2
                } else {
                    out.append(scalar)
                    out.append(next)
                    index += 2
                }
                continue
            }
            if scalar == "\"" { inString.toggle() }
            out.append(scalar)
            index += 1
        }
        return String(out)
    }

    /// `text` with JSON whitespace outside strings removed and every escape in
    /// one spelling: two JSON texts that differ only in spelling compare equal.
    static func canonicalJSON(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        var inString = false
        var escaped = false
        for scalar in canonicalEscapes(text).unicodeScalars {
            if inString {
                if escaped {
                    escaped = false
                } else if scalar == "\\" {
                    escaped = true
                } else if scalar == "\"" {
                    inString = false
                }
            } else if scalar == "\"" {
                inString = true
            } else if [" ", "\n", "\r", "\t"].contains(scalar) {
                continue
            }
            out.append(scalar)
        }
        return String(out)
    }

    /// `text` without whitespace (frame boundaries may absorb it).
    static func stripped(_ text: String) -> String {
        scalarText(text.unicodeScalars.filter { !$0.properties.isWhitespace })
    }

    static func brief(_ text: String, limit: Int = 400) -> String {
        let scalars = Array(text.unicodeScalars)
        guard scalars.count > limit else { return text.debugDescription }
        return scalarText(scalars[..<limit]).debugDescription + "…(\(scalars.count) scalars)"
    }

    // MARK: - Findings

    /// Records each failure class at most `shown` times with its case label,
    /// then once more with its total, and prints a per-test summary.
    final class Findings {
        typealias Failure = (kind: String, detail: String, knownIssue: KnownIssue?)

        let test: String
        /// The format under test: a known issue covers a failure only while
        /// its repro still fails on it (`KnownIssue.isPresent(on:)`).
        let format: ToolCallFormat
        /// Whether the format ends frames at the first textual close tag
        /// (`.xmlFunction`, `.nemotron`; also the formats that drop text
        /// before an open frame).
        let textualFrameClose: Bool
        private(set) var cases = 0
        private(set) var counts: [String: Int] = [:]
        private var known: [String: KnownIssue] = [:]
        private var pending: [Failure] = []
        static let shown = 3

        init(_ test: String, format: ToolCallFormat, textualFrameClose: Bool = false) {
            self.test = test
            self.format = format
            self.textualFrameClose = textualFrameClose
        }

        /// Records a failure of kind `kind` unless `condition` holds;
        /// `knownIssue` records it as that known issue.
        func check(
            _ condition: Bool, _ kind: String, _ detail: @autoclosure () -> String,
            knownIssue: KnownIssue? = nil
        ) {
            guard !condition else { return }
            pending.append((kind, detail(), knownIssue))
        }

        private func run(_ c: Case, _ body: (Case) -> Void) -> [Failure] {
            pending = []
            body(c)
            defer { pending = [] }
            return pending
        }

        /// Runs the checks in `body` on `c` and records what fails. A failure
        /// that goes away on a chunk variant (`chunkVariants`, applied in
        /// turn) is that variant's known issue; one left in a case whose text
        /// triggers a known issue (`Case.featureIssues`) is that issue; any
        /// other is a failure. `featureCases` add the text features of the
        /// cases `c` was derived from.
        func evaluate(_ c: Case, featuresOf featureCases: [Case] = [], _ body: (Case) -> Void) {
            cases += 1
            var remaining: [Failure] = []
            for failure in run(c, body) {
                // A failure the check marked with a fixed issue is attributed like any other.
                if let issue = failure.knownIssue, isPresent(issue) {
                    record(failure)
                } else {
                    remaining.append((failure.kind, failure.detail, nil))
                }
            }
            var current = c
            for (issue, variant) in chunkVariants
            where !remaining.isEmpty && (issue != .textBeforeOpenFrame || textualFrameClose) {
                guard let next = variant(current) else { continue }
                var left = Dictionary(run(next, body).map { ($0.kind, 1) }, uniquingKeysWith: +)
                var unexplained: [Failure] = []
                for failure in remaining {
                    if left[failure.kind, default: 0] > 0 {
                        left[failure.kind]! -= 1
                        unexplained.append(failure)
                    } else {
                        record((failure.kind, failure.detail, issue))
                    }
                }
                remaining = unexplained
                current = next
            }
            var issues: [KnownIssue] = []
            for source in [c] + featureCases {
                for issue in source.featureIssues(textualFrameClose: textualFrameClose)
                where !issues.contains(issue) {
                    issues.append(issue)
                }
            }
            for failure in remaining {
                if issues.isEmpty {
                    record(failure)
                } else if issues.count == 1 {
                    record((failure.kind, failure.detail, issues[0]))
                } else {
                    let present = issues.filter { $0.isPresent(on: format) }
                    let named = present.isEmpty ? issues : present
                    let name = named.map(\.name).joined(separator: " / ")
                    record(
                        (
                            failure.kind, failure.detail,
                            KnownIssue(name: name, comment: named[0].comment)
                        ))
                }
            }
        }

        /// Whether `issue` (possibly a combination named "a / b") still reproduces.
        private func isPresent(_ issue: KnownIssue) -> Bool {
            if issue.isPresent(on: format) { return true }
            return KnownIssue.all.contains {
                issue.name.components(separatedBy: " / ").contains($0.name)
                    && $0.isPresent(on: format)
            }
        }

        private func record(_ failure: Failure) {
            var failure = failure
            if let issue = failure.knownIssue, !isPresent(issue) {
                // Fixed: what it used to cover now fails the test.
                failure = (
                    failure.kind
                        + " [fixed known issue: \(issue.name); regression or incomplete fix]",
                    failure.detail, nil
                )
            }
            let kind = failure.kind + (failure.knownIssue.map { " [known: \($0.name)]" } ?? "")
            counts[kind, default: 0] += 1
            if let issue = failure.knownIssue { known[kind] = issue }
            guard counts[kind]! <= Self.shown else { return }
            let comment = Comment(rawValue: "\(test) [\(kind)] \(failure.detail)")
            if let issue = failure.knownIssue {
                withKnownIssue(Comment(rawValue: issue.comment)) { Issue.record(comment) }
            } else {
                Issue.record(comment)
            }
        }

        func finish() {
            for (kind, count) in counts.sorted(by: { $0.key < $1.key }) where count > Self.shown {
                let comment = Comment(
                    rawValue: "\(test) [\(kind)] \(count) failures in \(cases) cases")
                if let issue = known[kind] {
                    withKnownIssue(Comment(rawValue: issue.comment)) { Issue.record(comment) }
                } else {
                    Issue.record(comment)
                }
            }
            let summary =
                counts.isEmpty
                ? "no failures"
                : counts.sorted(by: { $0.key < $1.key }).map { "\($0.key)=\($0.value)" }.joined(
                    separator: " ")
            print(
                "[tool-fuzz] \(test): \(cases) cases, base seed 0x\(String(baseSeed, radix: 16)): \(summary)"
            )
        }
    }
}
