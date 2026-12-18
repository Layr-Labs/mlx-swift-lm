// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

/// Content-free categories for a completed answer that failed validation.
public enum ResponseFormatFailureRule: String, Sendable {
    case syntax, fence, type, required, length, `enum`, other

    init(reason: String, text: String) {
        switch reason {
        case "model output was not valid JSON":
            self = text.drop(while: { $0.isWhitespace }).hasPrefix("```") ? .fence : .syntax
        case "response_format json_object requires a JSON object",
            "value does not match any schema type":
            self = .type
        case "string is shorter than schema minLength", "string is longer than schema maxLength":
            self = .length
        case "value is not one of the schema enum values", "value does not match schema const":
            self = .enum
        default:
            if reason.hasPrefix("required property '") {
                self = .required
            } else if reason.hasPrefix("value does not match schema type '") {
                self = .type
            } else {
                self = .other
            }
        }
    }
}

public enum OpenAIResponseFormatSupport {
    public static func preparedRequest(_ request: OpenAIChatCompletionRequest) throws
        -> OpenAIChatCompletionRequest
    {
        guard let responseFormat = request.responseFormat,
            responseFormat.requiresJSONOutput
        else {
            return request
        }

        var prepared = request
        prepared.messages = request.messages.insertingResponseFormatInstruction(
            try instruction(for: responseFormat)
        )
        return prepared
    }

    public static func normalizedContent(
        _ content: String,
        for responseFormat: OpenAIResponseFormat?
    ) throws -> String {
        guard let responseFormat,
            responseFormat.requiresJSONOutput
        else {
            return content
        }

        let decoded = try decodeJSONCandidate(
            from: content, rootMustBeObject: responseFormat.type == .jsonObject)
        try validate(decoded.value, for: responseFormat)
        return decoded.text
    }

    /// Validate the assistant channel as delivered, without extracting a JSON substring.
    static func validateAssistantText(
        _ text: String, for format: OpenAIResponseFormat?, hasToolCalls: Bool
    ) throws {
        guard let format, format.requiresJSONOutput, !hasToolCalls || !text.isEmpty else { return }
        guard hasStrictJSONDelimiters(text),
            let value = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
        else {
            throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                "model output was not valid JSON")
        }
        try validate(value, for: format)
    }

    /// Foundation accepts trailing commas and a leading BOM. Reject both on the
    /// wire (RFC 8259 §8.1); leave the rest of the grammar to JSONDecoder.
    private static func hasStrictJSONDelimiters(_ text: String) -> Bool {
        var quoted = false
        var escaped = false
        var afterComma = false
        for scalar in text.unicodeScalars {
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
            switch scalar {
            case " ", "\t", "\r", "\n": continue
            case "\u{FEFF}", "\0": return false
            case "\"": quoted = true
            case "}", "]":
                if afterComma { return false }
            default: break
            }
            afterComma = scalar == ","
        }
        return true
    }

    private static func validate(_ value: JSONValue, for responseFormat: OpenAIResponseFormat)
        throws
    {
        switch responseFormat.type {
        case .text:
            return
        case .jsonObject:
            guard case .object = value else {
                throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "response_format json_object requires a JSON object"
                )
            }
        case .jsonSchema:
            guard let schema = responseFormat.jsonSchema else {
                throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "response_format json_schema requires a json_schema payload"
                )
            }
            try JSONSchemaSubsetValidator.validate(value, schema: schema.schema)
        }
    }

    private static func instruction(for responseFormat: OpenAIResponseFormat) throws -> String {
        switch responseFormat.type {
        case .text:
            return ""
        case .jsonObject:
            return """
                You must respond with a single valid JSON object. Do not include markdown, code fences, comments, \
                explanations, or extra text. The first non-whitespace character must be "{" and the final \
                non-whitespace character must be "}".
                """
        case .jsonSchema:
            guard let schema = responseFormat.jsonSchema else {
                throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "response_format json_schema requires a json_schema payload"
                )
            }
            let schemaText = try schema.schema.encodedJSONString()
            let strictText =
                schema.strict == true
                ? " The output must strictly conform to the schema."
                : ""
            let description = schema.description.map { " Description: \($0)" } ?? ""
            let name = schema.name.map { " Schema name: \($0)." } ?? ""
            return """
                You must respond with a single valid JSON value that conforms to the supplied JSON Schema. Do not \
                include markdown, code fences, comments, explanations, or extra text.\(name)\(description)\(strictText)
                JSON Schema:
                \(schemaText)
                """
        }
    }

    private static func decodeJSONCandidate(
        from content: String,
        rootMustBeObject: Bool
    ) throws -> (value: JSONValue, text: String) {
        let candidates = jsonCandidates(from: content, rootMustBeObject: rootMustBeObject)
        for candidate in candidates {
            if let value = try? JSONDecoder().decode(JSONValue.self, from: Data(candidate.utf8)) {
                return (value, candidate)
            }
        }

        throw MLXOpenAIServiceError.invalidResponseFormatOutput(
            "model output was not valid JSON"
        )
    }

    private static func jsonCandidates(from content: String, rootMustBeObject: Bool) -> [String] {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        var candidates: [String] = []
        if !trimmed.isEmpty {
            candidates.append(trimmed)
        }
        if let unfenced = trimmed.unfencedMarkdownJSON(), !unfenced.isEmpty {
            candidates.append(unfenced)
        }
        if let balanced = trimmed.firstBalancedJSONValue(rootMustBeObject: rootMustBeObject),
            !balanced.isEmpty
        {
            candidates.append(balanced)
        }
        return candidates.uniqued()
    }
}

private struct JSONSchemaSubsetValidator {
    static func validate(_ value: JSONValue, schema: JSONValue) throws {
        guard case .object(let object) = schema else {
            return
        }

        if let enumValues = object["enum"], case .array(let allowedValues) = enumValues,
            !allowedValues.contains(value)
        {
            throw invalid("value is not one of the schema enum values")
        }

        if let constValue = object["const"], constValue != value {
            throw invalid("value does not match schema const")
        }

        // The provider's grammar admits null for OpenAPI nullable types. Keep
        // enum and const binding even when the type admits null.
        if value == .null, object["nullable"] == .bool(true) { return }
        if let typeValue = object["type"] {
            try validateType(value, typeValue: typeValue)
        }

        switch value {
        case .object(let valueObject):
            try validateObject(valueObject, schemaObject: object)
        case .array(let values):
            if let itemsSchema = object["items"] {
                for item in values {
                    try validate(item, schema: itemsSchema)
                }
            }
        case .int(let value):
            try validateNumber(Double(value), schemaObject: object)
        case .double(let value):
            try validateNumber(value, schemaObject: object)
        case .string(let value):
            try validateString(value, schemaObject: object)
        case .null, .bool:
            break
        }
    }

    private static func validateObject(
        _ value: [String: JSONValue],
        schemaObject: [String: JSONValue]
    ) throws {
        let properties = schemaObject["properties"]?.objectValue ?? [:]
        let required = schemaObject["required"]?.stringArrayValue ?? []

        for key in required where value[key] == nil {
            throw invalid("required property '\(key)' is missing")
        }

        for (key, propertySchema) in properties {
            if let propertyValue = value[key] {
                try validate(propertyValue, schema: propertySchema)
            }
        }

        if schemaObject["additionalProperties"] == .bool(false) {
            let extraKeys = Set(value.keys).subtracting(properties.keys)
            if let extraKey = extraKeys.sorted().first {
                throw invalid("additional property '\(extraKey)' is not allowed")
            }
        } else if let additionalSchema = schemaObject["additionalProperties"],
            case .object = additionalSchema
        {
            for (key, propertyValue) in value where properties[key] == nil {
                try validate(propertyValue, schema: additionalSchema)
            }
        }
    }

    private static func validateType(_ value: JSONValue, typeValue: JSONValue) throws {
        switch typeValue {
        case .string(let type):
            guard matches(value, type: type) else {
                throw invalid("value does not match schema type '\(type)'")
            }
        case .array(let types):
            let rawTypes = types.compactMap(\.stringValue)
            guard rawTypes.contains(where: { matches(value, type: $0) }) else {
                throw invalid("value does not match any schema type")
            }
        default:
            break
        }
    }

    private static func validateNumber(_ value: Double, schemaObject: [String: JSONValue]) throws {
        if let minimum = schemaObject["minimum"]?.doubleCompatibleValue,
            value < minimum
        {
            throw invalid("number is below schema minimum")
        }
        if let maximum = schemaObject["maximum"]?.doubleCompatibleValue,
            value > maximum
        {
            throw invalid("number is above schema maximum")
        }
    }

    private static func validateString(_ value: String, schemaObject: [String: JSONValue]) throws {
        if let minLength = schemaObject["minLength"]?.intValue,
            value.count < minLength
        {
            throw invalid("string is shorter than schema minLength")
        }
        if let maxLength = schemaObject["maxLength"]?.intValue,
            value.count > maxLength
        {
            throw invalid("string is longer than schema maxLength")
        }
    }

    private static func matches(_ value: JSONValue, type: String) -> Bool {
        switch (value, type) {
        case (.object, "object"), (.array, "array"), (.string, "string"),
            (.bool, "boolean"), (.null, "null"), (.int, "integer"):
            return true
        case (.int, "number"), (.double, "number"):
            return true
        case (.double(let value), "integer"):
            return value.rounded() == value
        default:
            return false
        }
    }

    private static func invalid(_ message: String) -> MLXOpenAIServiceError {
        .invalidResponseFormatOutput(message)
    }
}

extension JSONValue {
    fileprivate var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }

    fileprivate var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    fileprivate var stringArrayValue: [String]? {
        guard case .array(let values) = self else { return nil }
        return values.compactMap(\.stringValue)
    }

    fileprivate var intValue: Int? {
        if case .int(let value) = self { return value }
        return nil
    }

    fileprivate var doubleCompatibleValue: Double? {
        switch self {
        case .int(let value):
            return Double(value)
        case .double(let value):
            return value
        default:
            return nil
        }
    }

    fileprivate func encodedJSONString() throws -> String {
        let data = try JSONEncoder.openAIServer.encode(self)
        return String(decoding: data, as: UTF8.self)
    }
}

extension Array where Element == OpenAIChatMessage {
    fileprivate func insertingResponseFormatInstruction(_ instruction: String)
        -> [OpenAIChatMessage]
    {
        let message = OpenAIChatMessage(
            role: .system,
            content: .text(instruction)
        )
        let insertionIndex = firstIndex { $0.role != .system } ?? endIndex
        var messages = self
        messages.insert(message, at: insertionIndex)
        return messages
    }
}

extension Array where Element: Hashable {
    fileprivate func uniqued() -> [Element] {
        var seen = Set<Element>()
        return filter { seen.insert($0).inserted }
    }
}

extension String {
    fileprivate func unfencedMarkdownJSON() -> String? {
        guard hasPrefix("```") else {
            return nil
        }

        var lines = components(separatedBy: .newlines)
        guard !lines.isEmpty else {
            return nil
        }
        lines.removeFirst()
        if lines.last?.trimmingCharacters(in: .whitespacesAndNewlines) == "```" {
            lines.removeLast()
        }
        return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    fileprivate func firstBalancedJSONValue(rootMustBeObject: Bool) -> String? {
        let scalars = Array(unicodeScalars)
        guard
            let start = scalars.firstIndex(where: { scalar in
                rootMustBeObject ? scalar == "{" : (scalar == "{" || scalar == "[")
            })
        else {
            return nil
        }

        var stack: [UnicodeScalar] = []
        var inString = false
        var escaped = false

        for index in start ..< scalars.endIndex {
            let scalar = scalars[index]
            if inString {
                if escaped {
                    escaped = false
                } else if scalar == "\\" {
                    escaped = true
                } else if scalar == "\"" {
                    inString = false
                }
                continue
            }

            switch scalar {
            case "\"":
                inString = true
            case "{":
                stack.append("}")
            case "[":
                stack.append("]")
            case "}", "]":
                guard stack.last == scalar else {
                    return nil
                }
                stack.removeLast()
                if stack.isEmpty {
                    let substring = String(String.UnicodeScalarView(scalars[start ... index]))
                    return substring.trimmingCharacters(in: .whitespacesAndNewlines)
                }
            default:
                break
            }
        }

        return nil
    }
}
