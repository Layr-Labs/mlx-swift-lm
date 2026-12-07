// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for JSON format: <tag>{"name": "...", "arguments": {...}}</tag>
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/default.py
public struct JSONToolCallParser: ToolCallParser, Sendable {
    public let startTag: String?
    public let endTag: String?
    public let supportsBareJSON: Bool
    private let jsonObjectScanner = JSONLeadingObjectScanner(startCharacter: "{")

    public init(startTag: String, endTag: String, supportsBareJSON: Bool = false) {
        self.supportsBareJSON = supportsBareJSON
        self.startTag = startTag
        self.endTag = endTag
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        guard let start = startTag, let end = endTag else { return nil }

        var text = content.trimmingCharacters(in: .whitespacesAndNewlines)
        // A bare JSON payload may contain literal protocol markers in its
        // strings. Only wrapper tags outside that payload are delimiters.
        if !text.hasPrefix("{"), let startRange = text.range(of: start) {
            text = String(text[startRange.upperBound...]).trimmingCharacters(
                in: .whitespacesAndNewlines)
        }
        if text.hasSuffix(end) {
            text.removeLast(end.count)
        }

        return parsePayload(text)
    }

    /// Parse an already-extracted JSON payload without searching for protocol
    /// delimiters again. Framing-aware callers use this after finding the
    /// structural outer close, so a literal end-tag string inside an argument
    /// remains JSON data rather than truncating the payload.
    func parsePayload(_ payload: String) -> ToolCall? {
        let json = payload.trimmingCharacters(in: .whitespacesAndNewlines)
        return parseToolCall(from: json) ?? parseRedundantOuterBraces(from: json)
    }

    /// Some Qwen chat templates emit an EOS-delimited JSON call with a
    /// redundant leading brace and two redundant closing braces.
    /// Recover only that exact shape and only when the enclosed prefix is one
    /// complete, valid tool-call object followed solely by those braces.
    private func parseRedundantOuterBraces(from text: String) -> ToolCall? {
        guard text.hasPrefix("{{") else { return nil }
        let withoutLeadingBrace = String(text.dropFirst())
        guard let split = jsonObjectScanner.splitLeadingObject(from: withoutLeadingBrace) else {
            return nil
        }
        let trailing = split.trailing.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trailing == "}}" else {
            return nil
        }
        return parseToolCall(from: split.object)
    }

    private func parseToolCall(from text: String) -> ToolCall? {
        guard let data = text.data(using: .utf8) else { return nil }
        return parseToolCall(from: data)
    }

    private func parseToolCall(from data: Data) -> ToolCall? {
        if case .object(let object)? = byteOrderMarkPreservingJSON(data) {
            return parseToolCall(from: object, data: data)
        }
        guard var jsonObject = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return nil
        }

        var id = jsonObject["id"] as? String
        if let functionObject = jsonObject["function"] as? [String: Any] {
            id = id ?? functionObject["id"] as? String
            jsonObject = functionObject
        }

        if let stringifiedArguments = jsonObject["arguments"] as? String {
            guard
                let argumentsData = stringifiedArguments.data(using: .utf8),
                let argumentsObject = try? JSONSerialization.jsonObject(with: argumentsData)
                    as? [String: Any]
            else { return nil }
            jsonObject["arguments"] = argumentsObject
        }

        guard
            let name = jsonObject["name"] as? String,
            let object = jsonObject["arguments"] as? [String: Any],
            let argumentsData = try? JSONSerialization.data(withJSONObject: object),
            let arguments = try? JSONDecoder().decode([String: JSONValue].self, from: argumentsData)
        else { return nil }

        return ToolCall(
            function: Self.function(name: name, arguments: arguments, call: data), id: id)
    }

    /// The call's function, its arguments in the order the model wrote them
    /// when `ToolArgumentOrder` and `ToolParserFixes` are on (F7 for JSON:
    /// `JSONMemberOrder`); otherwise, or when the written members cannot be
    /// read back to exactly these arguments, the dictionary (key-sorted).
    static func function(name: String, arguments: [String: JSONValue], call: Data)
        -> ToolCall.Function
    {
        if ToolArgumentOrder.isEnabled, ToolParserFixes.isEnabled,
            let names = JSONMemberOrder.argumentNames(inCall: call),
            let pairs = JSONMemberOrder.pairs(arguments, in: names),
            let function = try? ToolCall.Function(name: name, argumentPairs: pairs)
        {
            return function
        }
        return .init(name: name, arguments: arguments)
    }

    /// The same reading of a call decoded with `JSONDecoder`, which keeps a
    /// leading U+FEFF in its strings (`byteOrderMarkPreservingJSON`).
    private func parseToolCall(from object: [String: JSONValue], data: Data) -> ToolCall? {
        var object = object
        var id: String? = if case .string(let id)? = object["id"] { id } else { nil }
        if case .object(let function)? = object["function"] {
            if id == nil, case .string(let functionID)? = function["id"] { id = functionID }
            object = function
        }
        var arguments: [String: JSONValue]
        switch object["arguments"] {
        case .object(let members)?:
            arguments = members
        case .string(let text)?:
            if case .object(let members)? = byteOrderMarkPreservingJSON(Data(text.utf8)) {
                arguments = members
            } else if let members = try? JSONDecoder().decode(
                [String: JSONValue].self, from: Data(text.utf8))
            {
                arguments = members
            } else {
                return nil
            }
        default:
            return nil
        }
        guard case .string(let name)? = object["name"] else { return nil }
        return ToolCall(
            function: Self.function(name: name, arguments: arguments, call: data), id: id)
    }
}
