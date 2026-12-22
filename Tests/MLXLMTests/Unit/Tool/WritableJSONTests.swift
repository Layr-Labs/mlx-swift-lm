// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Foundation's JSON parser reads a negative number past the range of a
    /// double, such as `-1e400`, as negative infinity, and its writer raises an
    /// Objective-C exception for that value, which `try?` does not catch. A value
    /// read from generated text is checked before it is written back out.
    @Suite
    struct WritableJSONTests {
        static func parsed(_ text: String) throws -> Any {
            try JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed])
        }

        @Test("Values the writer raises for are not written")
        func unwritableValues() throws {
            let values: [(String, Any, JSONSerialization.WritingOptions)] = [
                ("a parsed negative overflow", try Self.parsed(#"{"x":-1e400}"#), []),
                ("a nested one", try Self.parsed(#"{"a":[{"b":-1e999}]}"#), []),
                ("a fragment", try Self.parsed("-1e400"), [.fragmentsAllowed]),
                ("NaN", [Double.nan], []),
                ("a date", ["x": Date(timeIntervalSince1970: 0)], []),
                ("a fragment without fragmentsAllowed", "x", []),
            ]
            for (name, value, options) in values {
                #expect(!WritableJSON.isWritable(value, options: options), "\(name)")
                #expect(
                    WritableJSON.data(withJSONObject: value, options: options) == nil, "\(name)")
            }
        }

        @Test("Finite values are written as JSONSerialization writes them")
        func finiteValues() throws {
            for text in [
                #"{"x":-1.7976931348623157e308,"y":1e308,"z":1e-400}"#,
                #"{"big":100000000000000000000000000000000000000000,"s":"-1e400"}"#,
            ] {
                let value = try Self.parsed(text)
                #expect(
                    WritableJSON.data(withJSONObject: value)
                        == (try JSONSerialization.data(withJSONObject: value)), "\(text)")
            }
        }

        @Test("A JSON tool call whose arguments overflow a double is no call")
        func toolCallWithOverflowingArguments() throws {
            let parser = JSONToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            for arguments in [#"{"x":-1e400}"#, #""{\"x\":-1e400}""#] {
                let text = #"<tool_call>{"name":"f","arguments":"# + arguments + "}</tool_call>"
                #expect(parser.parse(content: text, tools: nil) == nil, "\(arguments)")
            }
            let finite =
                #"<tool_call>{"name":"f","arguments":{"x":-1.7976931348623157e308}}</tool_call>"#
            let call = try #require(parser.parse(content: finite, tools: nil))
            #expect(call.function.arguments["x"] == .double(-1.7976931348623157e308))
        }

        @Test("Executing a call whose arguments hold an infinity throws")
        func executeWithInfiniteArguments() async {
            struct Input: Codable { let x: Double }
            let tool = Tool<Input, String>(
                name: "f", description: "f",
                parameters: [.required("x", type: .double, description: "x")]
            ) { _ in "" }
            let call = ToolCall(
                function: .init(name: "f", arguments: ["x": JSONValue.double(-.infinity)]))
            await #expect(throws: EncodingError.self) { try await call.execute(with: tool) }
        }
    }
}
