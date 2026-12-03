// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite
    struct QwenXMLReferenceScopeTests {
        typealias Schema = [String: any Sendable]

        @Test func scopedReferencesPreserveLeadingZeros() throws {
            let integer: Schema = ["type": "integer"]
            let outer: Schema = ["Code": integer]
            let text: Schema = ["Code": ["type": "string"]]
            let reference: Schema = ["$ref": "#/$defs/Code"]
            let field: Schema = ["code": reference]
            let object: Schema = ["type": "object", "properties": field]
            let scoped: Schema = object.merging(["$id": "branch", "$defs": text]) { _, new in new }
            let sibling: Schema = ["type": "object", "additionalProperties": false]
            let nested: Schema = [
                "$id": "child", "$defs": ["Leaf": reference, "Code": ["type": "string"]] as Schema,
            ]

            let schemas: [Schema] = [
                ["$defs": outer, "oneOf": [scoped, sibling]],
                [
                    "$id": "parameters", "$ref": "#/$defs/Record",
                    "$defs": ["Record": scoped, "Code": integer] as Schema,
                ],
                [
                    "$ref": "#/$defs/Record",
                    "$defs": ["Record": scoped, "Code": integer] as Schema,
                ],
                [
                    "$defs": outer,
                    "properties": [
                        "code": ["$id": "field", "$defs": text, "$ref": "#/$defs/Code"] as Schema
                    ],
                ],
                [
                    "$defs": ["Child": nested, "Code": integer] as Schema,
                    "properties": ["code": ["$ref": "#/$defs/Child/$defs/Leaf"]],
                ],
                [
                    "$defs": ["Child": nested, "Code": integer] as Schema,
                    "properties": [
                        "code": ["$ref": "#/$defs/Child/$defs/Leaf", "type": "integer"]
                    ],
                ],
            ]
            for schema in schemas { try check(schema, expected: .string("007")) }
            try check(["$defs": outer, "oneOf": [object, sibling]], expected: .int(7))
            try check(
                ["$id": "parameters", "$defs": outer, "properties": field], expected: .int(7))
            // A property name of "$id" in a schema map does not introduce a resource.
            try check(
                ["$defs": ["$id": integer, "Code": integer], "properties": field], expected: .int(7)
            )
        }

        private func check(_ parameters: Schema, expected: JSONValue) throws {
            let tools: [Schema] = [
                [
                    "type": "function",
                    "function": ["name": "record", "parameters": parameters] as Schema,
                ]
            ]
            let frame =
                "<tool_call><function=record><parameter=code>007</parameter></function></tool_call>"
            let parser = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            let full = try #require(parser.parse(content: frame, tools: tools))
            #expect(full.function.name == "record")
            #expect(full.function.arguments == ["code": expected])
            let processor = ToolCallProcessor(
                format: .qwen35, tools: tools, streaming: .init(exposesName: { _ in true }))
            let chunks =
                frame.flatMap { processor.processChunkSegments(String($0)) }
                + processor.processEOSSegments()
            var wire = ""
            var names: [String] = []
            var completed: [ToolCall] = []
            for segment in chunks {
                switch segment {
                case .callStarted(let name): names.append(name)
                case .callArguments(let fragment): wire += fragment
                case .callCompleted(let call, let remainder):
                    completed.append(call)
                    wire += remainder
                default: break
                }
            }
            #expect(names == ["record"])
            #expect(completed.count == 1)
            #expect(completed.first?.function.arguments == ["code": expected])
            #expect(
                try JSONDecoder().decode([String: JSONValue].self, from: Data(wire.utf8)) == [
                    "code": expected
                ])
        }
    }
}
