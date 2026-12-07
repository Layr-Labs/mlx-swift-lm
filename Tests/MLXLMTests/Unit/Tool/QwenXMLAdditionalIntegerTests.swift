import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite
    struct QwenXMLAdditionalIntegerTests {
        private typealias Schema = [String: any Sendable]

        private func check(
            _ root: Schema, literal: String, expected: JSONValue, buffersInteger: Bool = false
        ) throws {
            let tools: [Schema] = [
                [
                    "type": "function",
                    "function": ["name": "other", "parameters": [:] as Schema] as Schema,
                ],
                [
                    "type": "function",
                    "function": ["name": "record", "parameters": root] as Schema,
                ],
            ]
            let open = "<function=record>\n<parameter=east>\n"
            let body = open + literal + "\n</parameter>\n</function>"
            let parser = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            let complete = try #require(
                parser.parse(content: "<tool_call>" + body + "</tool_call>", tools: tools))
            #expect(complete.function.name == "record")
            #expect(complete.function.arguments == ["east": expected])

            let native = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
            #expect(
                native.parse(content: body, tools: tools)?.function.arguments == ["east": expected])
            // The value is exposed once its close is decided: by the tag
            // after the `</parameter>` (`QwenXMLValueClose`), or, off, at the
            // `</parameter>`.
            let parameterEnd =
                QwenXMLValueClose.isEnabled
                ? try #require(body.range(of: "</parameter>\n</function>")).upperBound
                : try #require(body.range(of: "</parameter>")).upperBound
            for width in [1, 7, body.count] {
                var stream = Qwen35ArgumentStreamer(tools: tools)
                var wire = ""
                var index = body.startIndex
                while index < body.endIndex {
                    let end =
                        body.index(index, offsetBy: width, limitedBy: body.endIndex)
                        ?? body.endIndex
                    wire += stream.append(String(body[index ..< end]))
                    if buffersInteger {
                        if end < parameterEnd {
                            #expect(!wire.contains("east"))
                        } else {
                            #expect(wire.contains("\"east\":" + literal))
                        }
                    }
                    index = end
                }
                let suffix = try #require(stream.remainder(completing: complete.function.arguments))
                #expect(stream.name == "record")
                #expect(ToolArgumentJSON.decodeObject(wire + suffix) == ["east": expected])
            }
        }

        @Test func unnamedIntegerFromOriginalDeclaration() throws {
            let root: Schema = [
                "type": "object", "properties": [:] as Schema,
                "additionalProperties": ["type": "integer"] as Schema,
            ]
            try check(root, literal: "17", expected: .int(17), buffersInteger: true)
            try check(root, literal: "-12", expected: .int(-12), buffersInteger: true)
            try check(root, literal: "not-a-number", expected: .string("not-a-number"))
            try QwenXMLValueClose.$override.withValue(false) {
                try check(root, literal: "17", expected: .int(17), buffersInteger: true)
            }
        }

        @Test func preservesTextWithoutAnUnambiguousIntegerDeclaration() throws {
            let integer: Schema = ["type": "integer"]
            let plain: Schema = ["type": "object", "additionalProperties": integer]
            let alternatives: [any Sendable] = [
                NSNull(), false, true, ["type": "null"] as Schema,
                ["type": ["string", "integer"]] as Schema,
                ["oneOf": [integer, ["type": "string"]]] as Schema,
                ["$id": "child", "type": "integer"] as Schema,
            ]
            for additional in alternatives {
                try check(
                    ["type": "object", "additionalProperties": additional], literal: "17",
                    expected: .string("17"))
            }
            try check(
                ["type": "object", "additionalProperties": ["type": "null"]], literal: "null",
                expected: .string("null"))
            try check(
                ["type": "object", "additionalProperties": ["type": ["integer", "null"]]],
                literal: "null", expected: .string("null"))
            try check(plain, literal: "null", expected: .string("null"))
            for extra: Schema in [
                ["properties": ["east": ["type": "string"]]],
                ["patternProperties": ["^east$": ["type": "string"]]],
                ["properties": "invalid"], ["$id": "resource"], ["oneOf": [[:] as Schema]],
            ] {
                try check(
                    plain.merging(extra) { _, new in new }, literal: "17", expected: .string("17"))
            }
        }
    }
}
