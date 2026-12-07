// Copyright © 2025 Apple Inc.

import CoreFoundation
import Foundation

// MARK: - JSON to Sendable Bridge

/// Convert a JSON-deserialized value to `any Sendable`.
///
/// `JSONSerialization` returns `Any`, but all JSON types it produces
/// (String, NSNumber, NSNull, Array, Dictionary) are Sendable.
func asSendable(_ value: Any) -> any Sendable {
    switch value {
    case let s as String: return s
    case let n as NSNumber:
        // NSNumber booleans also bridge to Int, which Jinja tests before Bool.
        // Preserve their native type without treating numeric 0/1 as booleans.
        if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue }
        return n
    case let a as [Any]: return a.map(asSendable)
    case let d as [String: Any]: return d.mapValues(asSendable)
    case let null as NSNull: return null
    default: return "\(value)"
    }
}

/// Deserialize JSON data, returning a Sendable value.
func deserializeJSON(_ data: Data) -> (any Sendable)? {
    if let value = byteOrderMarkPreservingJSON(data) { return value.sendableValue }
    guard let object = try? JSONSerialization.jsonObject(with: data) else { return nil }
    return asSendable(object)
}

/// `JSONSerialization` drops a U+FEFF at the start of every string it reads
/// (keys too), written or escaped; `JSONDecoder` keeps it. JSON text that
/// holds one is read with `JSONDecoder` (`ToolParserFixes`); nil for any
/// other, so it keeps the `JSONSerialization` reading.
func byteOrderMarkPreservingJSON(_ data: Data) -> JSONValue? {
    guard ToolParserFixes.isEnabled, containsByteOrderMark(data),
        let value = try? JSONDecoder().decode(JSONValue.self, from: data)
    else { return nil }
    switch value {
    case .array, .object: return value
    default: return nil
    }
}

/// U+FEFF in UTF-8 (`EF BB BF`) or as a `\uFEFF` escape, in any case.
private func containsByteOrderMark(_ data: Data) -> Bool {
    let bytes = [UInt8](data)
    guard bytes.count >= 3 else { return false }
    for index in bytes.indices {
        if bytes[index] == 0xEF, index + 2 < bytes.count, bytes[index + 1] == 0xBB,
            bytes[index + 2] == 0xBF
        {
            return true
        }
        if bytes[index] == UInt8(ascii: "\\"), index + 5 < bytes.count,
            bytes[index + 1] == UInt8(ascii: "u"),
            String(decoding: bytes[index + 2 ... index + 5], as: UTF8.self).lowercased() == "feff"
        {
            return true
        }
    }
    return false
}

/// Normalize an OpenAI tool-call `arguments` payload for chat-template rendering.
///
/// The OpenAI wire format delivers `function.arguments` as a JSON-encoded
/// *string* (e.g. `#"{"command":"ls -la"}"#`). Gemma's `chat_template.jinja`
/// opens its own `{ … }` block around the call and, on the `is string` branch,
/// dumps that string verbatim — producing a malformed double brace
/// `call:run_terminal{{"command":"ls -la"}}`. The model then imitates that
/// shape on the next turn and the output parser shreds it (splitting the inner
/// object at its first `:`), corrupting `function.arguments`.
///
/// Decoding the string into a `[String: any Sendable]` object makes the
/// template take the `is mapping` branch and emit valid `command:<|"|>ls -la<|"|>`
/// pairs instead. Returns the decoded object when `raw` is a JSON object;
/// otherwise returns `raw` unchanged so non-JSON arguments (and JSON
/// non-objects) keep their original shape. This only normalizes the
/// *template-input* shape — the OpenAI request/response contract still carries
/// `arguments` as a `String`.
public func decodeToolCallArguments(_ raw: String) -> any Sendable {
    guard let data = raw.data(using: .utf8),
        let decoded = deserializeJSON(data),
        let object = decoded as? [String: any Sendable]
    else {
        return raw
    }
    return object
}

// MARK: - Basic Deserialization

/// Deserialize a string value to JSON or return as string.
///
/// Attempts JSON parsing first, falling back to the original string value.
/// Reference: Python's `ast.literal_eval` / `json.loads` pattern
func tryParseJSON(_ value: String) -> (any Sendable)? {
    guard let data = value.data(using: .utf8) else { return nil }
    return deserializeJSON(data)
}

func deserialize(_ value: String) -> any Sendable {
    tryParseJSON(value) ?? value
}

// MARK: - Schema Lookup Functions

/// Check if a parameter is a string type in the tool schema.
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/glm47.py
func isStringType(funcName: String, argName: String, tools: [[String: any Sendable]]?) -> Bool {
    guard let type = getParameterType(funcName: funcName, paramName: argName, tools: tools) else {
        return false
    }
    return type == "string"
}

/// Get the parameter type from tool schema for a specific function and parameter.
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/qwen3_coder.py
func getParameterType(
    funcName: String, paramName: String, tools: [[String: any Sendable]]?
) -> String? {
    guard let tools else { return nil }
    for tool in tools {
        guard let function = tool["function"] as? [String: any Sendable],
            function["name"] as? String == funcName,
            let parameters = function["parameters"] as? [String: any Sendable],
            let properties = parameters["properties"] as? [String: any Sendable],
            let param = properties[paramName] as? [String: any Sendable],
            let type = param["type"] as? String
        else { continue }
        return type
    }
    return nil
}

/// Get parameter configuration for a function from tools schema.
func getParameterConfig(
    funcName: String, tools: [[String: any Sendable]]?
) -> [String: any Sendable] {
    guard let tools else { return [:] }
    for tool in tools {
        guard let function = tool["function"] as? [String: any Sendable],
            function["name"] as? String == funcName,
            let parameters = function["parameters"] as? [String: any Sendable],
            let properties = parameters["properties"] as? [String: any Sendable]
        else { continue }
        return properties
    }
    return [:]
}

// MARK: - Schema Type Extraction

/// Extract types from JSON schema (handles anyOf, oneOf, allOf, enums).
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/minimax_m2.py
func extractTypesFromSchema(_ schema: [String: any Sendable]?) -> [String] {
    guard let schema else { return ["string"] }

    var types: Set<String> = []

    // Handle direct "type" field
    if let typeValue = schema["type"] {
        if let typeString = typeValue as? String {
            types.insert(typeString)
        } else if let typeArray = typeValue as? [String] {
            types.formUnion(typeArray)
        }
    }

    // Handle enum - infer types from enum values
    if let enumValues = schema["enum"] as? [any Sendable], !enumValues.isEmpty {
        for value in enumValues {
            switch value {
            case is NSNull: types.insert("null")
            case is Bool: types.insert("boolean")
            case is Int: types.insert("integer")
            case is Double: types.insert("number")
            case is String: types.insert("string")
            case is [any Sendable]: types.insert("array")
            case is [String: any Sendable]: types.insert("object")
            default: break
            }
        }
    }

    // Handle anyOf, oneOf, allOf - recursively extract types
    for choiceField in ["anyOf", "oneOf", "allOf"] {
        if let choices = schema[choiceField] as? [[String: any Sendable]] {
            for choice in choices {
                types.formUnion(extractTypesFromSchema(choice))
            }
        }
    }

    return types.isEmpty ? ["string"] : Array(types)
}

// MARK: - Slicing

extension Substring {
    /// The slice without leading or trailing whitespace, avoiding the copy that
    /// `trimmingCharacters(in:)` makes when the caller only needs a view.
    func trimmingWhitespace() -> Substring {
        var slice = drop(while: \.isWhitespace)
        while let last = slice.last, last.isWhitespace {
            slice = slice.dropLast()
        }
        return slice
    }
}

// MARK: - Type Conversion

/// Whether a generated function name belongs to the caller-provided tool set.
/// An absent or empty schema list preserves parser-only use cases.
func isDeclaredTool(
    _ functionName: String, tools: [[String: any Sendable]]?
) -> Bool {
    guard let tools, !tools.isEmpty else { return true }
    return tools.contains { tool in
        let function = tool["function"] as? [String: any Sendable]
        return function?["name"] as? String == functionName
    }
}

/// Convert parameter value based on multiple possible types.
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/minimax_m2.py
func convertValueWithTypes(_ value: String, types: [String]) -> any Sendable {
    ToolArgumentNormalization.normalize(.string(value), schema: ["type": types]).sendableValue
}

/// For XML, a field can belong to one branch of a root object union. Read it
/// with that declaration only when every other branch forbids the field.
private func xmlParameterSchema(_ key: String, in root: [String: any Sendable]) -> [String:
    any Sendable]?
{
    typealias Schema = [String: any Sendable]
    // Keep the original document as the reference base when reading a field.
    if root["$ref"] != nil {
        guard let object = ToolArgumentNormalization.xmlParametersObject(root) else { return nil }
        return xmlParameterSchema(key, in: object)
    }
    let properties = root["properties"] as? Schema
    if let direct = properties?[key] { return direct as? Schema }
    // A plain integer map types unlisted keys. Patterns and nested schema
    // scopes can give the same key a different declaration.
    if root["type"] as? String == "object",
        let extra = root["additionalProperties"] as? Schema, extra.count == 1,
        extra["type"] as? String == "integer",
        root["properties"] == nil || properties != nil,
        root.keys.allSatisfy({
            ["type", "properties", "required", "additionalProperties"].contains($0)
        })
    {
        return extra
    }
    guard root["anyOf"] != nil || root["oneOf"] != nil || root["allOf"] != nil else { return nil }
    let choices = ["anyOf", "oneOf", "allOf"].filter { root[$0] != nil }
    guard choices.count == 1, let keyword = choices.first,
        let branches = root[keyword] as? [Schema], branches.count <= 32,
        keyword != "allOf" || branches.count == 1
    else { return nil }
    var match: Schema?
    for branch in branches {
        guard branch["type"] as? String == "object", branch["$id"] == nil else { return nil }
        if let field = (branch["properties"] as? Schema)?[key] {
            guard match == nil, let schema = field as? Schema else { return nil }
            match = schema
        } else if branch["additionalProperties"] as? Bool != false
            || branch["patternProperties"] != nil
        {
            return nil
        }
    }
    return match
}

/// Read a textual parameter using its declared schema; unknown or ambiguous
/// schemas preserve the original text. Validation is a separate boundary.
/// `resolvingReferences` reads a local `$ref` as the schema it names in the
/// tool's parameters (the Qwen XML dialect, whose every value is text), and
/// reads a JSON literal the schema admits as that literal
/// (`ToolArgumentNormalization.LiteralReading.preferred`). `readsLiterals:
/// false` keeps the text under a schema with no single non-string type.
func convertParameterValue(
    _ value: String, paramName: String, funcName: String, tools: [[String: any Sendable]]?,
    resolvingReferences: Bool = false, readsLiterals: Bool = true
) -> any Sendable {
    guard let tools,
        let parameters = ToolSchemaValidator.parametersSchema(ofToolNamed: funcName, in: tools)
    else { return value }
    let properties = parameters["properties"] as? [String: any Sendable]
    let field =
        resolvingReferences
        ? xmlParameterSchema(paramName, in: parameters)
        : properties?[paramName] as? [String: any Sendable]
    return ToolArgumentNormalization.normalize(
        .string(value), schema: field,
        root: resolvingReferences ? parameters : nil,
        literals: !readsLiterals ? .never : resolvingReferences ? .preferred : .whenTextRejected
    ).sendableValue
}

/// Whether `convertParameterValue(_:paramName:funcName:tools:resolvingReferences: true)`
/// keeps every text of the parameter as written, so a streamed call can
/// expose it while it is generated and its complete parse still agrees.
func parameterKeepsText(
    paramName: String, funcName: String, tools: [[String: any Sendable]]?
) -> Bool {
    guard let tools,
        let parameters = ToolSchemaValidator.parametersSchema(ofToolNamed: funcName, in: tools)
    else { return true }
    return ToolArgumentNormalization.keepsText(
        schema: xmlParameterSchema(paramName, in: parameters), root: parameters)
}

// MARK: - String Utilities

/// Extract name from a potentially quoted string.
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/minimax_m2.py
func extractName(_ nameStr: String) -> String {
    let trimmed = nameStr.trimmingCharacters(in: .whitespaces)
    if (trimmed.hasPrefix("\"") && trimmed.hasSuffix("\""))
        || (trimmed.hasPrefix("'") && trimmed.hasSuffix("'"))
    {
        return String(trimmed.dropFirst().dropLast())
    }
    return trimmed
}
