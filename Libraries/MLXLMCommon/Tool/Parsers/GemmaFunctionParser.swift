// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for Gemma format: call:name{key:value,k:<escape>str<escape>}
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/function_gemma.py
public struct GemmaFunctionParser: ToolCallParser, Sendable {
    /// Schema conversion (`DARKBLOOM_GEMMA_SCHEMA_COERCION=1`; the provider sets it
    /// by default): a value whose property declares a known type is read as
    /// that type, so a string parameter keeps `"false"` / `"420"` as text and a
    /// boolean, integer or number parameter gets its literal; a property of no
    /// known type, or conversion off, keeps every value's raw form. It gates
    /// the marker-quoted numbers (`numericReading`), the quoted literals
    /// (`quotedLiterals`) and the compatibility reader's unquoted scalars
    /// (`compatSchemaReading`), each of which keeps its own rollback switch.
    static let schemaCoercionInProcess =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_SCHEMA_COERCION"] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal package static var schemaCoercionOverride: Bool?
    static var schemaCoercionEnabled: Bool { schemaCoercionOverride ?? schemaCoercionInProcess }

    /// On with schema conversion (`schemaCoercionEnabled`;
    /// `DARKBLOOM_GEMMA_COMPAT_SCHEMA_READING=0` rolls back): the compatibility
    /// reader (a call the strict parser refuses, such as one with a string
    /// whose markers the model left out) reads each unquoted scalar as the
    /// strict parser does, by its property's schema (`bareLiteral`) from the
    /// scalar's JSON reading (`bareScalarReading`): a typed field gets its
    /// value (`count:5` is 5, `flag:true` is true) and a string field keeps its
    /// exact text (`version:1.10` stays "1.10").
    /// Disabled: the reader keeps each unquoted scalar's text,
    /// typed fields included, as before (`deserializeJSON` refuses a top-level
    /// scalar).
    static let compatSchemaReadingInProcess =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_COMPAT_SCHEMA_READING"] != "0"
    /// Tests only (nil: the process's setting).
    @TaskLocal package static var compatSchemaReadingOverride: Bool?
    package static var compatSchemaReading: Bool {
        compatSchemaReadingOverride ?? (compatSchemaReadingInProcess && schemaCoercionEnabled)
    }

    /// On with schema conversion (`schemaCoercionEnabled`;
    /// `DARKBLOOM_GEMMA_QUOTED_LITERALS=0` rolls back): a marker-quoted `true`,
    /// `false` or `null` becomes that literal where its property's declared
    /// `type` (one type, or a list of types without `string`) includes
    /// `boolean` (for `true` / `false`) or `null` (for `null`); a schema whose
    /// types include `string`, an `anyOf` / `oneOf` / `allOf` / `not` / `if`
    /// / `$ref`, or no `type` keeps the text. Disabled: quoted
    /// text stays a string, as before. Numbers keep
    /// `DARKBLOOM_GEMMA_SCHEMA_COERCION`.
    static let quotedLiteralsInProcess =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_QUOTED_LITERALS"] != "0"
    /// Tests only (nil: the process's setting).
    @TaskLocal package static var quotedLiteralsOverride: Bool?
    package static var quotedLiterals: Bool {
        quotedLiteralsOverride ?? (quotedLiteralsInProcess && schemaCoercionEnabled)
    }

    /// An unquoted scalar's JSON reading (`true`, `false`, `null` or a number),
    /// as the strict parser reads a bare literal; nil for any other text, which
    /// keeps the compatibility reader's own value.
    static func bareScalarReading(_ text: String) -> JSONValue? {
        guard let value = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8)) else {
            return nil
        }
        switch value {
        case .bool, .int, .double, .null: return value
        default: return nil
        }
    }

    /// A marker-quoted value read by its schema: a number
    /// (`numericReading`), else `true` / `false` / `null`
    /// (`quotedLiteralReading`), else nil (the text stays a string).
    static func quotedReading(_ text: String, schema: [String: any Sendable]?) -> JSONValue? {
        numericReading(text, schema: schema) ?? quotedLiteralReading(text, schema: schema)
    }

    /// `true`, `false` or `null`, written in quotes, as the literal its
    /// property's schema demands: only with `quotedLiterals` on, only for the
    /// exact spelling, and only where the declared `type` (one type, or a list
    /// without `string`) includes the literal's type, with no combinator, so a
    /// string field never changes. A list without `string` is unambiguous for
    /// these three spellings: `["boolean", "integer"]` reads `"true"` only as
    /// `true`.
    static func quotedLiteralReading(_ text: String, schema: [String: any Sendable]?) -> JSONValue?
    {
        guard quotedLiterals, let schema else { return nil }
        guard
            ["anyOf", "oneOf", "allOf", "not", "if", "$ref", "$dynamicRef"].allSatisfy({
                schema[$0] == nil
            })
        else { return nil }
        let types: [String]
        if let type = schema["type"] as? String {
            types = [type]
        } else if let list = schema["type"] as? [String] {
            types = list
        } else {
            return nil
        }
        guard !types.contains("string") else { return nil }
        switch text {
        case "true" where types.contains("boolean"): return .bool(true)
        case "false" where types.contains("boolean"): return .bool(false)
        case "null" where types.contains("null"): return .null
        default: return nil
        }
    }

    static func numericReading(_ text: String, schema: [String: any Sendable]?) -> JSONValue? {
        guard schemaCoercionEnabled else { return nil }
        // Nested combinators can carry render types at multiple levels.
        // Preserve quoted text rather than infer the caller's original union.
        let combinators = ["anyOf", "oneOf", "allOf"]
        if combinators.contains(where: { keyword in
            let branches = schema?[keyword] as? [[String: any Sendable]] ?? []
            return branches.contains { branch in combinators.contains { branch[$0] != nil } }
        }) {
            return nil
        }
        let value = ToolArgumentNormalization.normalize(
            .string(text), schema: schema, literals: .never)
        switch value {
        case .int, .double: break
        default: return nil
        }
        // Gemma templates receive a single render type beside union branches.
        // That type must not turn a string-admitting union into numeric-only.
        if var union = schema, union["type"] != nil,
            union["anyOf"] != nil || union["oneOf"] != nil
        {
            union.removeValue(forKey: "type")
            switch ToolArgumentNormalization.normalize(
                .string(text), schema: union, literals: .never)
            {
            case .int, .double: break
            default: return nil
            }
        }
        return value
    }

    /// Unsupported container constraints cannot establish a quoted child's type.
    private static func supportsQuotedChildren(_ schema: [String: any Sendable]?) -> Bool {
        guard let schema else { return false }
        return [
            "$ref", "$dynamicRef", "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
            "dependentSchemas", "patternProperties",
        ].allSatisfy { schema[$0] == nil }
    }

    static func quotedMemberSchema(_ key: String, in schema: [String: any Sendable]?)
        -> [String: any Sendable]?
    {
        guard supportsQuotedChildren(schema) else { return nil }
        let properties = schema?["properties"] as? [String: any Sendable] ?? [:]
        if let property = properties[key] { return property as? [String: any Sendable] }
        return schema?["additionalProperties"] as? [String: any Sendable]
    }

    static func quotedItemSchema(in schema: [String: any Sendable]?) -> [String: any Sendable]? {
        guard supportsQuotedChildren(schema), schema?["prefixItems"] == nil else { return nil }
        return schema?["items"] as? [String: any Sendable]
    }

    private struct ArgumentSchema {
        let names: Set<String>
        let allowsAdditional: Bool
    }

    public let startTag: String?
    public let endTag: String?
    /// The escape marker of a single-dialect parser. `nil` selects the
    /// superset parser, which accepts both Gemma tag styles and both markers.
    public let escapeMarker: String?
    public var alternateStartTags: [String] {
        strict || escapeMarker != nil ? [] : ["<start_function_call>"]
    }
    public var alternateEndTags: [String] {
        strict || escapeMarker != nil ? [] : ["<end_function_call>"]
    }
    private let strict: Bool
    /// False restores the schema refusal: under `additionalProperties: false`
    /// a call with an undeclared argument does not parse
    /// (`GrammarOnlyToolParsing`).
    private let grammarOnly: Bool

    private let quoteMarkers = ["<|\"|>", "<escape>"]
    private let wrapperTags = [
        "<|tool_call>",
        "<tool_call|>",
        "<start_function_call>",
        "<end_function_call>",
    ]

    /// Values are either wrapped in the escape marker or written as bare JSON,
    /// so both spans have to be opaque while the argument list is split.
    private let scanner: StructuredTextScanner

    /// Nested objects and arrays are written in the dialect's brace form, whose keys are unquoted.
    private let structuredValues = BareKeyJSONParser()

    /// The superset parser used by the fork's server. It accepts the Gemma 4
    /// `<|tool_call>` frame and the older `<start_function_call>` frame.
    /// `strict` accepts only the exact Gemma 4 template language.
    public init(strict: Bool = false, grammarOnly: Bool = GrammarOnlyToolParsing.isEnabled) {
        self.startTag = "<|tool_call>"
        self.endTag = "<tool_call|>"
        self.escapeMarker = nil
        self.strict = strict
        self.grammarOnly = grammarOnly
        self.scanner = StructuredTextScanner(quotes: ["\""], escapeMarkers: quoteMarkers)
    }

    /// A parser for one Gemma dialect with explicit tags and escape marker.
    public init(
        startTag: String, endTag: String, escapeMarker: String,
        grammarOnly: Bool = GrammarOnlyToolParsing.isEnabled
    ) {
        self.startTag = startTag
        self.endTag = endTag
        self.escapeMarker = escapeMarker
        self.strict = false
        self.grammarOnly = grammarOnly
        self.scanner = StructuredTextScanner(quotes: ["\""], escapeMarker: escapeMarker)
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        if let escapeMarker {
            return parseSingleDialect(content: content, marker: escapeMarker, tools: tools)
        }

        // Strip tags if present. Gemma 4 emits the newer `<|tool_call>` form,
        // while older Gemma-family templates use `<start_function_call>`.
        var text = content.trimmingCharacters(in: .whitespacesAndNewlines)
        if strict {
            guard text.hasPrefix("<|tool_call>"), text.hasSuffix("<tool_call|>") else { return nil }
            text = String(text.dropFirst("<|tool_call>".count).dropLast("<tool_call|>".count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard text.hasPrefix("call:"), text.hasSuffix("}") else { return nil }
        } else {
            for tag in wrapperTags {
                text =
                    ToolParserFixes.isEnabled
                    ? text.replacingOccurrences(of: tag, with: "", options: .literal)
                    : text.replacingOccurrences(of: tag, with: "")
            }
        }

        // With `ToolParserFixes` the frame is read by Unicode scalar: a mark
        // that joins a brace into one `Character` does not hide it.
        let byScalar = ToolParserFixes.isEnabled

        // Pattern: call:(\w+)\{(.*?)\}
        // Find "call:" followed by function name and arguments in braces
        guard
            let callRange = byScalar
                ? text.range(of: "call:", options: .literal) : text.range(of: "call:")
        else { return nil }

        let remaining = String(text[callRange.upperBound...])

        // Extract function name (word characters until {)
        guard
            let braceStart = byScalar
                ? remaining.unicodeScalars.firstIndex(of: "{") : remaining.firstIndex(of: "{")
        else { return nil }
        let rawFuncName = String(remaining[..<braceStart])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let funcName = resolveFunctionName(rawFuncName, tools: tools) else { return nil }

        // Extract arguments string (everything between { and })
        guard
            let braceEnd = byScalar
                ? remaining.unicodeScalars.lastIndex(of: "}") : remaining.lastIndex(of: "}")
        else { return nil }
        let argumentsStart =
            byScalar
            ? remaining.unicodeScalars.index(after: braceStart) : remaining.index(after: braceStart)
        guard argumentsStart <= braceEnd else { return nil }
        let argsStr = String(remaining[argumentsStart ..< braceEnd])
        guard let arguments = parseArguments(argsStr, funcName: funcName, tools: tools)
        else { return nil }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }

    /// A token limit may omit the closing tag, but cannot supply a missing argument brace.
    func popCallAtLimit(_ frame: inout Substring, tools: [[String: any Sendable]]?) -> ToolCall? {
        guard let start = acceptedStartTags.first(where: { frame.hasPrefix($0) }),
            let open = frame.firstIndex(of: "{"),
            !frame.dropFirst(start.count).prefix(upTo: open).contains("<"),
            let close = scanner.endOfToolObject(in: frame, openedAt: open),
            let call = parse(content: String(frame[...close]), tools: tools)
        else { return nil }
        frame = frame[scanner.index(after: close, in: frame)...].drop(while: \.isWhitespace)
        // The close is one special token on the catalog model. A text stream
        // may also stop partway through that tag after a whole argument body.
        if acceptedEndTags.contains(where: { $0.hasPrefix(frame) }) {
            frame = frame[frame.endIndex...]
        }
        return call
    }

    /// Shared with the incremental streamer so an exposed name is exactly the
    /// name this parser will later resolve for the complete frame.
    func resolveFunctionName(
        _ rawName: String,
        tools: [[String: any Sendable]]?
    ) -> String? {
        guard !rawName.isEmpty else { return nil }
        guard let tools, !tools.isEmpty else { return rawName }

        let declaredNames = tools.compactMap { tool in
            (tool["function"] as? [String: any Sendable])?["name"] as? String
        }
        guard !declaredNames.isEmpty else { return rawName }
        if declaredNames.contains(rawName) { return rawName }
        if strict { return nil }

        // Repair only a unique, nearby declared name. This covers observed
        // Gemma token glitches without turning arbitrary text into a tool call.
        let likelyMatches = declaredNames.filter { declaredName in
            let maxDistance = declaredName.count < 5 ? 0 : max(1, declaredName.count / 4)
            return (declaredName.count >= 5 && rawName.hasPrefix(declaredName + " "))
                || editDistance(rawName, declaredName) <= maxDistance
        }
        return likelyMatches.count == 1 ? likelyMatches[0] : nil
    }

    private func editDistance(_ lhs: String, _ rhs: String) -> Int {
        let left = Array(lhs)
        let right = Array(rhs)
        var previous = Array(0 ... right.count)

        for (leftIndex, leftCharacter) in left.enumerated() {
            var current = [leftIndex + 1]
            current.reserveCapacity(right.count + 1)
            for (rightIndex, rightCharacter) in right.enumerated() {
                current.append(
                    min(
                        current[rightIndex] + 1,
                        previous[rightIndex + 1] + 1,
                        previous[rightIndex] + (leftCharacter == rightCharacter ? 0 : 1)
                    ))
            }
            previous = current
        }
        return previous[right.count]
    }

    private func parseArguments(
        _ text: String,
        funcName: String,
        tools: [[String: any Sendable]]?
    ) -> [String: JSONValue]? {
        let schema = argumentSchema(funcName: funcName, tools: tools)
        let refusesUndeclared = !grammarOnly && !schema.allowsAdditional
        let parameters = tools.flatMap {
            ToolSchemaValidator.parametersSchema(ofToolNamed: funcName, in: $0)
        }
        var parser = GemmaArgumentValueParser(text, rejectDuplicates: strict)
        if let parsed = parser.parseTopLevelArguments(schema: parameters),
            parser.isAtEnd,
            !refusesUndeclared || parsed.keys.allSatisfy(schema.names.contains)
        {
            // A bare scalar is read as its parameter's schema asks, so
            // `zip:01000` for a string parameter stays "01000".
            return GemmaArgumentValueParser.Literal.values(parsed, schema: parameters)
        }
        if strict { return nil }

        // Historical unconstrained auto output is intentionally accepted by
        // the bounded compatibility parser below (missing markers, comma-
        // bearing bare strings). Required/named output never needs this path:
        // its sampler emits only the strict template language above.
        var arguments: [String: JSONValue] = [:]
        // Gemma occasionally omits its string markers. The schema lets us keep
        // a comma in `Boston, MA` while still splitting before `unit:`.
        for pair in splitTopLevel(text, separator: ",") {
            guard let colon = pair.firstIndex(of: ":") else { continue }
            let key = parseArgumentKey(pair[..<colon])
            let rawValue = pair[pair.index(after: colon)...].trimmingCharacters(
                in: .whitespacesAndNewlines)
            guard !key.isEmpty else { continue }
            guard !refusesUndeclared || schema.names.contains(key) else { return nil }
            let value = JSONValue.from(parseValue(rawValue))
            let parameter = Self.quotedMemberSchema(key, in: parameters)
            let quoted = quoteMarkers.contains(where: {
                rawValue.hasPrefix($0) && rawValue.hasSuffix($0)
            })
            if case .string(let text) = value, quoted {
                arguments[key] = Self.quotedReading(text, schema: parameter) ?? value
            } else if Self.compatSchemaReading, !quoted, let parameter,
                Self.supportsQuotedChildren(parameter), parameter["type"] != nil,
                let scalar = Self.bareScalarReading(rawValue)
            {
                // An unquoted scalar, read as the strict parser reads one: by
                // its property's schema, keeping its exact text for a string.
                let types = (parameter["type"] as? [String])
                    ?? (parameter["type"] as? String).map { [$0] } ?? []
                let allowed: Bool
                switch scalar {
                case .null: allowed = types.contains("null")
                case .bool: allowed = types.contains("boolean")
                case .int: allowed = types.contains("integer") || types.contains("number")
                case .double(let number):
                    allowed = types.contains("number")
                        || (types.contains("integer") && number.rounded() == number)
                default: allowed = false
                }
                arguments[key] = allowed ? scalar : value
            } else {
                arguments[key] = value
            }
        }
        return arguments
    }

    private func argumentSchema(
        funcName: String,
        tools: [[String: any Sendable]]?
    ) -> ArgumentSchema {
        guard
            let function = tools?.lazy.compactMap({ tool in
                tool["function"] as? [String: any Sendable]
            }).first(where: { $0["name"] as? String == funcName }),
            let parameters = function["parameters"] as? [String: any Sendable]
        else {
            return ArgumentSchema(names: [], allowsAdditional: true)
        }
        let properties = parameters["properties"] as? [String: any Sendable]
        return ArgumentSchema(
            names: Set(properties?.keys.map { $0 } ?? []),
            allowsAdditional: parameters["additionalProperties"] as? Bool != false)
    }

    public func parseEOS(_ content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        if strict { return parse(content: content, tools: tools).map { [$0] } ?? [] }
        var normalized = content
        for tag in alternateStartTags {
            normalized = normalized.replacingOccurrences(of: tag, with: startTag!)
        }
        return normalized.components(separatedBy: startTag!).filter { !$0.isEmpty }
            .compactMap { parse(content: $0, tools: tools) }
    }

    private func parseArgumentKey(_ rawKey: Substring) -> String {
        let key = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
        return decodeJSONString(key) ?? key
    }

    // The compatibility path (unconstrained output the strict parser refuses)
    // also reads by Unicode scalar with `ToolParserFixes`: a `Character` joins
    // a Prepend scalar (U+0600…) with a closing `<|"|>`'s `<` and a combining
    // mark, ZWJ or VS16 with an opening one's `>`, which hid the marker.
    private var compatByScalar: Bool { ToolParserFixes.isEnabled }

    private func unit(_ text: String, at index: String.Index) -> Character {
        compatByScalar ? Character(text.unicodeScalars[index]) : text[index]
    }

    private func step(_ text: String, from index: String.Index) -> String.Index {
        compatByScalar ? text.unicodeScalars.index(after: index) : text.index(after: index)
    }

    private func parseValue(_ rawValue: String) -> any Sendable {
        if compatByScalar {
            let scalars = rawValue.unicodeScalars
            for marker in quoteMarkers {
                let markerScalars = marker.unicodeScalars
                guard scalars.count >= 2 * markerScalars.count, scalars.starts(with: markerScalars),
                    scalars.reversed().starts(with: markerScalars.reversed())
                else { continue }
                let start = scalars.index(scalars.startIndex, offsetBy: markerScalars.count)
                let end = scalars.index(scalars.endIndex, offsetBy: -markerScalars.count)
                return String(rawValue[start ..< end])
            }
        } else {
            for marker in quoteMarkers
            where rawValue.hasPrefix(marker) && rawValue.hasSuffix(marker) {
                let start = rawValue.index(rawValue.startIndex, offsetBy: marker.count)
                let end = rawValue.index(rawValue.endIndex, offsetBy: -marker.count)
                return String(rawValue[start ..< end])
            }
        }
        if let string = decodeJSONString(rawValue) {
            return string
        }
        if let data = rawValue.data(using: .utf8),
            let json = deserializeJSON(data)
        {
            return json
        }
        return rawValue
    }

    private func decodeJSONString(_ rawValue: String) -> String? {
        guard rawValue.first == "\"", rawValue.last == "\"",
            let data = rawValue.data(using: .utf8)
        else { return nil }
        return try? JSONDecoder().decode(String.self, from: data)
    }

    private func splitTopLevel(
        _ text: String,
        separator: Character
    ) -> [String] {
        var result: [String] = []
        var start = text.startIndex
        var index = text.startIndex
        var depth = 0
        var inJSONString = false
        var isEscaped = false

        while index < text.endIndex {
            if !inJSONString,
                let marker = quoteMarkers.first(where: {
                    compatByScalar
                        ? text.unicodeScalars[index...].starts(with: $0.unicodeScalars)
                        : text[index...].hasPrefix($0)
                })
            {
                let afterStart =
                    compatByScalar
                    ? text.unicodeScalars.index(index, offsetBy: marker.unicodeScalars.count)
                    : text.index(index, offsetBy: marker.count)
                if let end = text.range(
                    of: marker, options: compatByScalar ? .literal : [],
                    range: afterStart ..< text.endIndex)
                {
                    index = end.upperBound
                    continue
                }
            }

            if inJSONString {
                if isEscaped {
                    isEscaped = false
                } else if unit(text, at: index) == "\\" {
                    isEscaped = true
                } else if unit(text, at: index) == "\"" {
                    inJSONString = false
                }
                index = step(text, from: index)
                continue
            }

            if unit(text, at: index) == "\"" {
                inJSONString = true
                index = step(text, from: index)
                continue
            }

            switch unit(text, at: index) {
            case "{", "[":
                depth += 1
            case "}", "]":
                depth = max(0, depth - 1)
            case separator where depth == 0:
                let next = step(text, from: index)
                if startsArgument(in: text, at: next) {
                    result.append(String(text[start ..< index]))
                    start = next
                }
            default:
                break
            }
            index = step(text, from: index)
        }

        result.append(String(text[start ..< text.endIndex]))
        return result
    }

    private func startsArgument(
        in text: String,
        at start: String.Index
    ) -> Bool {
        var keyStart = start
        while keyStart < text.endIndex, unit(text, at: keyStart).isWhitespace {
            keyStart = step(text, from: keyStart)
        }

        var index = keyStart
        var inJSONString = false
        var isEscaped = false
        while index < text.endIndex {
            let character = unit(text, at: index)
            if inJSONString {
                if isEscaped {
                    isEscaped = false
                } else if character == "\\" {
                    isEscaped = true
                } else if character == "\"" {
                    inJSONString = false
                }
            } else if character == "\"" {
                inJSONString = true
            } else if character == ":" {
                let key = parseArgumentKey(text[keyStart ..< index])
                return !key.isEmpty
            } else if character == "," || character == "{" || character == "}" {
                return false
            }
            index = step(text, from: index)
        }
        return false
    }

    // MARK: - Single-dialect parser

    private func parseSingleDialect(
        content: String, marker: String, tools: [[String: any Sendable]]?
    ) -> ToolCall? {
        guard let startTag, let endTag else { return nil }

        // Strip tags if present (literally with `ToolParserFixes`: a mark
        // that joins a tag's `<` or `>` into one `Character` does not hide it).
        let literal: String.CompareOptions = ToolParserFixes.isEnabled ? .literal : []
        var text = content[...]
        if let startRange = text.range(of: startTag, options: literal) {
            text = text[startRange.upperBound...]
        }
        if let endRange = text.range(of: endTag, options: literal) {
            text = text[..<endRange.lowerBound]
        }

        // Pattern: call:(\w+)\{(.*)\}, where the closing brace is the one that
        // balances the opening brace rather than the first or last in the text.
        guard let callRange = text.range(of: "call:", options: literal) else { return nil }
        let remaining = text[callRange.upperBound...]

        guard let braceStart = scanner.firstTopLevelIndex(of: "{", in: remaining),
            let braceEnd = scanner.endOfGroup(in: remaining, openedAt: braceStart)
        else { return nil }

        let funcName = String(remaining[..<braceStart])
        guard !funcName.isEmpty else { return nil }

        let body = remaining[scanner.index(after: braceStart, in: remaining) ..< braceEnd]
        var arguments: [String: any Sendable] = [:]

        // Each field is `key:value`. Splitting at top level keeps a comma that
        // belongs to an escaped string or a nested object out of the split, so a
        // value is never truncated and its remainder never becomes a stray key.
        for field in scanner.splitTopLevel(body, separator: ",") {
            guard let colon = scanner.firstTopLevelIndex(of: ":", in: field) else { continue }
            let key = Self.unmarked(field[..<colon].trimmingWhitespace(), marker: marker)
            guard !key.isEmpty else { continue }

            let rawValue = field[scanner.index(after: colon, in: field)...].trimmingWhitespace()
            arguments[key] = value(
                of: rawValue, key: key, funcName: funcName, marker: marker, tools: tools)
        }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }

    /// Decodes one field value.
    ///
    /// A marker-wrapped value is a string the model escaped precisely because it
    /// may contain protocol punctuation, so it is taken verbatim. Everything else
    /// is typed from the schema when the parameter is declared, and otherwise
    /// decoded as JSON, falling back to the literal text.
    ///
    /// A parameter the schema declares structured is read as a brace-form literal first: the
    /// dialect writes those without quoting their keys, which strict JSON refuses.
    private func value(
        of rawValue: Substring,
        key: String,
        funcName: String,
        marker: String,
        tools: [[String: any Sendable]]?
    ) -> any Sendable {
        let byScalar = ToolParserFixes.isEnabled
        if byScalar
            ? rawValue.unicodeScalars.starts(with: marker.unicodeScalars)
            : rawValue.hasPrefix(marker)
        {
            let contentStart =
                byScalar
                ? rawValue.unicodeScalars.index(
                    rawValue.startIndex, offsetBy: marker.unicodeScalars.count)
                : rawValue.index(rawValue.startIndex, offsetBy: marker.count)
            let unescaped =
                rawValue[contentStart...].range(of: marker, options: byScalar ? .literal : [])
                .map { String(rawValue[contentStart ..< $0.lowerBound]) }
                ?? String(rawValue[contentStart...])
            return convertParameterValue(
                unescaped, paramName: key, funcName: funcName, tools: tools, readsLiterals: false)
        }

        let literal = String(rawValue)
        guard let declaredType = getParameterType(funcName: funcName, paramName: key, tools: tools)
        else {
            return parseStructured(literal, marker: marker) ?? literal
        }

        if Self.isStructured(declaredType), let value = parseStructured(literal, marker: marker) {
            return value
        }
        return convertParameterValue(
            literal, paramName: key, funcName: funcName, tools: tools, readsLiterals: false)
    }

    /// Strips a marker pair around a key, which the model sometimes writes.
    /// Nested keys get this from `quotingMarkedStrings`; a top-level key is read directly.
    private static func unmarked(_ key: Substring, marker: String) -> String {
        guard key.count >= 2 * marker.count, key.hasPrefix(marker), key.hasSuffix(marker)
        else { return String(key) }
        return String(key.dropFirst(marker.count).dropLast(marker.count))
    }

    /// Parses a brace-form literal, then retries with nested marker strings quoted as JSON.
    /// The original text goes first: FunctionGemma's `<escape>` can sit inside a JSON-quoted
    /// string, as in `{a:"<escape>hi<escape>"}`, which the rewrite would break.
    private func parseStructured(_ literal: String, marker: String) -> (any Sendable)? {
        if let value = structuredValues.parse(literal) { return value }
        guard literal.contains(marker) else { return nil }
        return structuredValues.parse(Self.quotingMarkedStrings(literal, marker: marker))
    }

    /// Rewrites each `marker…marker` span as a JSON string literal.
    /// An unterminated marker leaves the rest of the text unchanged.
    private static func quotingMarkedStrings(_ literal: String, marker: String) -> String {
        var out = ""
        var rest = literal[...]
        while let open = rest.range(of: marker) {
            out += rest[..<open.lowerBound]
            let afterOpen = rest[open.upperBound...]
            guard let close = afterOpen.range(of: marker) else {
                out += rest[open.lowerBound...]
                return out
            }
            out += jsonStringLiteral(afterOpen[..<close.lowerBound])
            rest = afterOpen[close.upperBound...]
        }
        out += rest
        return out
    }

    /// Quotes `text` as a JSON string, escaping backslash, double quote, and control characters.
    private static func jsonStringLiteral(_ text: Substring) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            case _ where scalar.value < 0x20:
                let hex = String(scalar.value, radix: 16, uppercase: true)
                out += (scalar.value < 0x10 ? "\\u000" : "\\u00") + hex
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        return out + "\""
    }

    /// Whether a declared schema type is one the dialect writes in brace form.
    private static func isStructured(_ type: String) -> Bool {
        let type = type.lowercased()
        return type == "object" || type == "array" || type.hasPrefix("dict")
            || type.hasPrefix("list")
    }
}

/// Strict recursive parser for the exact value syntax produced by Gemma's
/// `format_argument(..., escape_keys=False)` macro. The older permissive
/// parser remains as a fallback only for historical unconstrained auto output.
struct GemmaArgumentValueParser {
    /// A value as written. A bare scalar keeps its text beside its JSON
    /// reading, so a declared schema can still read it as a string.
    indirect enum Literal {
        case string(String)
        case bare(String, JSONValue)
        case object([String: Literal])
        case array([Literal])

        /// The schema-blind reading: a bare scalar is its JSON value.
        var value: JSONValue { value(schema: nil) }

        /// The reading `schema` asks for (`ToolArgumentNormalization.bareLiteral`).
        func value(schema: [String: any Sendable]?) -> JSONValue {
            value(schema: schema, quotedSchema: schema)
        }

        private func value(schema: [String: any Sendable]?, quotedSchema: [String: any Sendable]?)
            -> JSONValue
        {
            switch self {
            case .string(let text):
                return GemmaFunctionParser.quotedReading(text, schema: quotedSchema)
                    ?? .string(text)
            case .bare(let text, let reading):
                return ToolArgumentNormalization.bareLiteral(text, reading: reading, schema: schema)
            case .object(let members):
                return .object(Self.values(members, schema: schema, quotedSchema: quotedSchema))
            case .array(let items):
                let itemSchema = schema?["items"] as? [String: any Sendable]
                let quotedItem = GemmaFunctionParser.quotedItemSchema(in: quotedSchema)
                return .array(items.map { $0.value(schema: itemSchema, quotedSchema: quotedItem) })
            }
        }

        /// Each member read with its property's schema, else with
        /// `additionalProperties`.
        static func values(_ members: [String: Literal], schema: [String: any Sendable]?)
            -> [String: JSONValue]
        {
            values(members, schema: schema, quotedSchema: schema)
        }

        private static func values(
            _ members: [String: Literal], schema: [String: any Sendable]?,
            quotedSchema: [String: any Sendable]?
        ) -> [String: JSONValue] {
            let properties = schema?["properties"] as? [String: any Sendable] ?? [:]
            let additional = schema?["additionalProperties"] as? [String: any Sendable]
            var values: [String: JSONValue] = [:]
            for (key, member) in members {
                values[key] = member.value(
                    schema: properties[key] as? [String: any Sendable] ?? additional,
                    quotedSchema: GemmaFunctionParser.quotedMemberSchema(key, in: quotedSchema))
            }
            return values
        }
    }

    private let text: String
    private let rejectDuplicates: Bool
    private var index: String.Index
    /// Arrays and objects open around the value being read, at most
    /// `ToolArgumentNormalization.maximumValueDepth`, as in JSON text.
    private var depth = 0
    /// `ToolParserFixes`: the text is read by Unicode scalar. A `Character`
    /// joins a Prepend scalar (U+0600…) with the `<` of a closing `<|"|>`,
    /// and a combining mark, ZWJ or VS16 with the `>` of an opening one, so
    /// reading by `Character` missed the marker: a value swallowed the next
    /// argument, or kept its markers.
    private let byScalar: Bool

    init(_ text: String, rejectDuplicates: Bool = false) {
        self.text = text
        self.rejectDuplicates = rejectDuplicates
        self.index = text.startIndex
        self.byScalar = ToolParserFixes.isEnabled
    }

    /// One complete value with nothing but whitespace around it, or nil.
    static func parseCompleteValue(_ text: String) -> JSONValue? {
        var parser = Self(text)
        guard let value = parser.parseValue(), parser.isAtEnd else { return nil }
        return value.value
    }

    var isAtEnd: Bool {
        var copy = self
        copy.skipWhitespace()
        return copy.index == text.endIndex
    }

    mutating func parseTopLevelArguments(schema: [String: any Sendable]? = nil) -> [String:
        Literal]?
    {
        skipWhitespace()
        if index == text.endIndex { return [:] }
        var output: [String: Literal] = [:]
        while index < text.endIndex {
            guard let key = parseKey(schema: schema), consume(":"),
                let value = parseValue(schema: Self.property(key, in: schema))
            else { return nil }
            if rejectDuplicates && output[key] != nil { return nil }
            output[key] = value
            skipWhitespace()
            if index == text.endIndex { return output }
            guard consume(",") else { return nil }
        }
        return output
    }

    private mutating func parseValue(schema: [String: any Sendable]? = nil) -> Literal? {
        skipWhitespace()
        for marker in ["<|\"|>", "<escape>"] where startsHere(marker) {
            advance(over: marker)
            guard let range = nextMarker(marker, from: index) else {
                return nil
            }
            let value = String(text[index ..< range.lowerBound])
            index = range.upperBound
            return .string(value)
        }
        if consume("{") {
            guard openContainer() else { return nil }
            defer { depth -= 1 }
            let schema = Self.containerSchema("object", in: schema)
            var object: [String: Literal] = [:]
            skipWhitespace()
            if consume("}") { return .object(object) }
            while true {
                guard let key = parseKey(schema: schema), consume(":"),
                    let value = parseValue(schema: Self.property(key, in: schema))
                else { return nil }
                if rejectDuplicates && object[key] != nil { return nil }
                object[key] = value
                if consume("}") { return .object(object) }
                guard consume(",") else { return nil }
            }
        }
        if consume("[") {
            guard openContainer() else { return nil }
            defer { depth -= 1 }
            let schema = Self.containerSchema("array", in: schema)
            var array: [Literal] = []
            skipWhitespace()
            if consume("]") { return .array(array) }
            while true {
                guard let value = parseValue(schema: schema?["items"] as? [String: any Sendable])
                else { return nil }
                array.append(value)
                if consume("]") { return .array(array) }
                guard consume(",") else { return nil }
            }
        }
        if consume("true") { return .bare("true", .bool(true)) }
        if consume("false") { return .bare("false", .bool(false)) }
        if consume("null") { return .bare("null", .null) }
        if startsHere("\""), let string = parseJSONString() {
            return .string(string)
        }
        return parseNumber()
    }

    private mutating func openContainer() -> Bool {
        guard depth < ToolArgumentNormalization.maximumValueDepth else { return false }
        depth += 1
        return true
    }

    // Bare keys can contain commas. Carry their declarations through a nullable
    // container while parsing nested members, including objects inside arrays.
    private static func containerSchema(_ type: String, in schema: [String: any Sendable]?)
        -> [String: any Sendable]?
    {
        guard let schema, schema["properties"] == nil, schema["items"] == nil,
            schema["allOf"] == nil, (schema["anyOf"] == nil) != (schema["oneOf"] == nil),
            let branches = (schema["anyOf"] ?? schema["oneOf"]) as? [[String: any Sendable]]
        else { return schema }
        let nonNull = branches.filter { $0["type"] as? String != "null" }
        guard nonNull.count == 1, nonNull[0]["type"] as? String == type else { return schema }
        return nonNull[0]
    }

    private static func property(_ name: String, in schema: [String: any Sendable]?) -> [String:
        any Sendable]?
    {
        let properties = schema?["properties"] as? [String: any Sendable]
        return properties?[name] as? [String: any Sendable]
    }

    // The template writes object keys bare. A comma inside a declared key belongs
    // to the name. Leave malformed fields on the existing fallback path.
    private static func declares(_ key: String, in schema: [String: any Sendable]?) -> Bool {
        guard let schema else { return false }
        func hasKey(_ node: [String: any Sendable]) -> Bool {
            (node["properties"] as? [String: any Sendable])?[key] != nil
        }
        if hasKey(schema) { return true }
        for keyword in ["anyOf", "oneOf", "allOf"] {
            if let branches = schema[keyword] as? [[String: any Sendable]],
                branches.contains(where: hasKey)
            {
                return true
            }
        }
        return false
    }

    private mutating func parseKey(schema: [String: any Sendable]?) -> String? {
        skipWhitespace()
        if startsHere("\"") { return parseJSONString() }
        let start = index
        var containsComma = false
        while index < text.endIndex {
            let character = unit(at: index)
            if character == ":" { break }
            if character == "," { containsComma = true }
            if character == "{" || character == "}" || character == "["
                || character == "]"
            {
                return nil
            }
            index = step(from: index)
        }
        let key = text[start ..< index].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !containsComma || Self.declares(key, in: schema) else { return nil }
        return key
    }

    private mutating func parseJSONString() -> String? {
        let start = index
        guard consume("\"") else { return nil }
        var escaped = false
        while index < text.endIndex {
            let character = unit(at: index)
            index = step(from: index)
            if escaped {
                escaped = false
            } else if character == "\\" {
                escaped = true
            } else if character == "\"" {
                let raw = String(text[start ..< index])
                return try? JSONDecoder().decode(String.self, from: Data(raw.utf8))
            }
        }
        return nil
    }

    private mutating func parseNumber() -> Literal? {
        let start = index
        while index < text.endIndex {
            let character = unit(at: index)
            guard
                character.isNumber || character == "-" || character == "+"
                    || character == "." || character == "e" || character == "E"
            else { break }
            index = step(from: index)
        }
        guard start != index else { return nil }
        let raw = String(text[start ..< index])
        if let integer = Int(raw) { return .bare(raw, .int(integer)) }
        if let number = Double(raw), number.isFinite { return .bare(raw, .double(number)) }
        return nil
    }

    private mutating func consume(_ literal: String) -> Bool {
        skipWhitespace()
        guard startsHere(literal) else { return false }
        advance(over: literal)
        return true
    }

    private mutating func skipWhitespace() {
        while index < text.endIndex, unit(at: index).isWhitespace {
            index = step(from: index)
        }
    }

    /// Whether `literal` starts at `index`.
    private func startsHere(_ literal: String) -> Bool {
        guard byScalar else { return text[index...].hasPrefix(literal) }
        return text.unicodeScalars[index...].starts(with: literal.unicodeScalars)
    }

    private mutating func advance(over literal: String) {
        index =
            byScalar
            ? text.unicodeScalars.index(index, offsetBy: literal.unicodeScalars.count)
            : text.index(index, offsetBy: literal.count)
    }

    /// The next `marker` at or after `start`.
    private func nextMarker(_ marker: String, from start: String.Index) -> Range<String.Index>? {
        guard byScalar else { return text.range(of: marker, range: start ..< text.endIndex) }
        return text.range(of: marker, options: .literal, range: start ..< text.endIndex)
    }

    /// The unit at `position`: its `Character`, or (`byScalar`) its scalar.
    private func unit(at position: String.Index) -> Character {
        byScalar ? Character(text.unicodeScalars[position]) : text[position]
    }

    private func step(from position: String.Index) -> String.Index {
        byScalar ? text.unicodeScalars.index(after: position) : text.index(after: position)
    }
}
