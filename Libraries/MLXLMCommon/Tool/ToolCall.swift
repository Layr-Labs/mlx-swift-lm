// Copyright © 2025 Apple Inc.

import Foundation

public struct ToolCall: Hashable, Codable, Sendable {
    /// A parsed member of the top-level argument object. JSON names compare by scalar sequence.
    public struct ArgumentPair: Codable, Sendable, Hashable {
        public let name: String
        public let value: JSONValue

        public init(name: String, value: JSONValue) {
            self.name = name
            self.value = value
        }

        // JSON numbers alone cannot distinguish parsed integers from integral doubles or signed zero.
        private enum ArchivedValue: Codable {
            case null
            case bool(Bool)
            case int(Int)
            case doubleBits(UInt64)
            case string(String)
            case array([ArchivedValue])
            case object([String: ArchivedValue])

            init(_ value: JSONValue) {
                switch value {
                case .null: self = .null
                case .bool(let b): self = .bool(b)
                case .int(let n): self = .int(n)
                case .double(let n): self = .doubleBits(n.bitPattern)
                case .string(let s): self = .string(s)
                case .array(let items): self = .array(items.map(Self.init))
                case .object(let members): self = .object(members.mapValues(Self.init))
                }
            }

            var value: JSONValue {
                switch self {
                case .null: .null
                case .bool(let b): .bool(b)
                case .int(let n): .int(n)
                case .doubleBits(let bits): .double(Double(bitPattern: bits))
                case .string(let s): .string(s)
                case .array(let items): .array(items.map(\.value))
                case .object(let members): .object(members.mapValues(\.value))
                }
            }
        }

        private enum CodingKeys: CodingKey { case name, value }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.name = try container.decode(String.self, forKey: .name)
            self.value = try container.decode(ArchivedValue.self, forKey: .value).value
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(name, forKey: .name)
            try container.encode(ArchivedValue(value), forKey: .value)
        }

        public static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.name.utf8.elementsEqual(rhs.name.utf8) && lhs.value == rhs.value
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(Data(name.utf8))
            hasher.combine(value)
        }
    }

    /// Represents the function details for a tool call.
    public struct Function: Hashable, Codable, Sendable {
        public let name: String

        /// Dictionary compatibility view. The first member wins for Swift-equal names.
        public let arguments: [String: JSONValue]

        /// Original ordered members, when supplied by a pair-aware parser.
        public let argumentPairs: [ArgumentPair]?

        // Also used by nonthrowing history renderers. Build only for the paired initializer.
        package let exactArgumentsJSON: String?

        public init(name: String, arguments: [String: JSONValue]) {
            self.name = name
            self.arguments = arguments
            self.argumentPairs = nil
            self.exactArgumentsJSON = nil
        }

        public init(name: String, arguments: [String: any Sendable]) {
            self.init(name: name, arguments: arguments.mapValues { JSONValue.from($0) })
        }

        /// Keeps decoded top-level names and order. Nested objects use normal JSONValue semantics.
        /// Throws if a value cannot be encoded as JSON.
        public init(name: String, argumentPairs: [ArgumentPair]) throws {
            self.name = name
            self.argumentPairs = argumentPairs
            var projection = [String: JSONValue]()
            // Each member as a streamed call writes it (`ToolArgumentJSON.member`),
            // so the streamed fragments and this text agree byte for byte.
            var json = "{"
            for (index, pair) in argumentPairs.enumerated() {
                if projection[pair.name] == nil { projection[pair.name] = pair.value }
                if index > 0 { json += "," }
                json += try ToolArgumentJSON.member(pair.name, pair.value)
            }
            json += "}"
            self.arguments = projection
            self.exactArgumentsJSON = json
        }

        /// JSON object for transport. Dictionary calls retain the supplied encoder's formatting.
        public func encodedArguments(using encoder: JSONEncoder = JSONEncoder()) throws -> Data {
            if let exactArgumentsJSON { return Data(exactArgumentsJSON.utf8) }
            return try encoder.encode(arguments)
        }

        private enum CodingKeys: String, CodingKey {
            case name, arguments, argumentPairs, argumentEncoding
        }
        private static let pairedEncoding = "scalarPairsV1"

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let name = try container.decode(String.self, forKey: .name)
            guard
                (try? container.decode(String.self, forKey: .argumentEncoding))
                    == Self.pairedEncoding
            else {
                self.init(
                    name: name,
                    arguments: try container.decode([String: JSONValue].self, forKey: .arguments))
                return
            }
            guard !container.contains(.arguments) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .arguments, in: container,
                    debugDescription: "A paired archive cannot also declare a dictionary")
            }
            try self.init(
                name: name,
                argumentPairs: container.decode([ArgumentPair].self, forKey: .argumentPairs))
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(name, forKey: .name)
            if let argumentPairs {
                try container.encode(Self.pairedEncoding, forKey: .argumentEncoding)
                try container.encode(argumentPairs, forKey: .argumentPairs)
            } else {
                try container.encode(arguments, forKey: .arguments)
            }
        }

        var argumentsObject: [String: any Sendable] {
            arguments.mapValues { $0.sendableValue }
        }
    }

    /// The function to be called
    public let function: Function

    /// Optional id used to correlate a tool call with its tool result.
    public let id: String?

    public init(function: Function, id: String? = nil) {
        self.function = function
        self.id = id
    }
}

extension ToolCall {
    public func execute<Input, Output>(with tool: Tool<Input, Output>) async throws -> Output {
        // Check that the tool name matches the function name
        guard tool.name == function.name else {
            throw ToolError.nameMismatch(toolName: tool.name, functionName: function.name)
        }

        // Convert the JSONValue arguments dictionary to a JSON-encoded Data object
        let jsonData: Data
        if let exact = function.exactArgumentsJSON {
            jsonData = Data(exact.utf8)
        } else {
            let jsonObject = function.arguments.mapValues { $0.anyValue }
            // A parser can read a number past the range of a double as an
            // infinity, which Foundation's writer raises for instead of throwing.
            guard let data = WritableJSON.data(withJSONObject: jsonObject) else {
                throw EncodingError.invalidValue(
                    jsonObject,
                    .init(
                        codingPath: [],
                        debugDescription: "tool call arguments are not writable JSON"))
            }
            jsonData = data
        }

        // Decode the Input type from the JSON data
        let input = try JSONDecoder().decode(Input.self, from: jsonData)

        // Execute the tool's handler with the decoded input
        return try await tool.handler(input)
    }
}

// Define Tool-related errors
public enum ToolError: Error, LocalizedError {
    case nameMismatch(toolName: String, functionName: String)

    public var errorDescription: String? {
        switch self {
        case .nameMismatch(let toolName, let functionName):
            return "Tool name mismatch: expected '\(toolName)' but got '\(functionName)'"
        }
    }
}
