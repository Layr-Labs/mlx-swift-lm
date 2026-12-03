// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

struct GemmaNestedToolMemberTests {
    typealias Schema = [String: any Sendable]

    @Test(arguments: ["anyOf", "oneOf"], [false, true])
    func nullableContainerCarriesNestedKeyDeclarations(keyword: String, strict: Bool) throws {
        let key = "notifications, enabled"
        let leafSchema: Schema = ["type": "object", "properties": [key: ["type": "boolean"]]]
        let leaf = JSONValue.object([key: .bool(false)])
        let object: Schema = ["type": "object", "properties": ["group": leafSchema]]
        let array: Schema = ["type": "array", "items": leafSchema]
        let null: Schema = ["type": "null"]
        let properties: Schema = [
            "settings": [keyword: [object, null]], "list": [keyword: [null, array]],
        ]
        let parameters: Schema = ["type": "object", "properties": properties]
        let tools: [Schema] = [
            ["function": ["name": "record", "parameters": parameters] as Schema]
        ]
        let frame =
            "<|tool_call>call:record{settings:{group:{notifications, enabled:false}},list:[{notifications, enabled:false}]}<tool_call|>"
        let expected: [String: JSONValue] = [
            "settings": .object(["group": leaf]), "list": .array([leaf]),
        ]
        let parser = GemmaFunctionParser(strict: strict)
        #expect(parser.parse(content: frame, tools: tools)?.function.arguments == expected)
        for width in [1, 7, frame.utf8.count] {
            let handler = BatchedToolStreamHandler(
                format: .gemma, tools: tools, strictGemma: strict)
            let chars = Array(frame)
            for start in stride(from: 0, to: chars.count, by: width) {
                _ = handler.processChunk(String(chars[start ..< min(start + width, chars.count)]))
            }
            #expect(handler.finish().map(\.function.arguments) == [expected])
        }
        if strict {
            let invalid = frame.replacingOccurrences(
                of: "notifications, enabled", with: "unknown, flag")
            #expect(parser.parse(content: invalid, tools: tools) == nil)
        }
    }

    @Test func multipleObjectBranchesKeepTheExistingChildParse() {
        let leaf: Schema = ["type": "object", "properties": ["field, part": ["type": "boolean"]]]
        let branch: Schema = ["type": "object", "properties": ["inner": leaf]]
        let other: Schema = ["type": "object", "properties": ["inner": ["type": "string"]]]
        let root: Schema = ["properties": ["box": ["anyOf": [branch, other]]]]
        let tools: [Schema] = [["function": ["name": "record", "parameters": root] as Schema]]
        let frame = "<|tool_call>call:record{box:{inner:{field, part:false}}}<tool_call|>"
        #expect(GemmaFunctionParser(strict: true).parse(content: frame, tools: tools) == nil)
    }
}
