import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite(.timeLimit(.minutes(1)))
    struct ToolPatternWorkTests {
        /// Backtracks exponentially in the repeated group on a text that does not end in `x`.
        private static let backtracking = #"^ *(?:(?:t?|t?)){30}x$"#

        private func tools(_ schema: [String: any Sendable]) -> [[String: any Sendable]] {
            let parameters: [String: any Sendable] = [
                "type": "object", "properties": ["value": schema],
            ]
            return [
                ["function": ["name": "read", "parameters": parameters] as [String: any Sendable]]
            ]
        }

        private func parsed(
            _ format: ToolCallFormat, _ payload: String, _ schema: [String: any Sendable]
        ) -> JSONValue? {
            let processor = ToolCallProcessor(
                format: format, tools: tools(schema),
                toolCallPolicy: ToolCallPolicy(returnsFailedCallsAsText: false))
            _ = processor.processChunk(payload)
            processor.processEOS()
            return processor.toolCalls.first?.function.arguments["value"]
        }

        private func qwenXML(_ text: String) -> String {
            "<tool_call>\n<function=read>\n<parameter=value>\n\(text)\n</parameter>\n</function>\n</tool_call>"
        }

        private func miniMax(_ text: String) -> String {
            "<minimax:tool_call><invoke name=\"read\"><parameter name=\"value\">\(text)</parameter></invoke></minimax:tool_call>"
        }

        @Test("Ordinary patterns are decided")
        func decidesOrdinaryPatterns() {
            var work = ToolPatternWork()
            #expect(work.test("^[a-z]+$", "hello") == true)
            #expect(work.test("^[a-z]+$", "Hello") == false)
            #expect(work.test("(", "x") == nil)
            #expect(work.remaining == ToolPatternWork.unitsPerValue - 3)
        }

        @Test("A pattern that refers back to a group is undecided")
        func backreferencesAreUndecided() {
            var work = ToolPatternWork()
            #expect(work.test(#"^(a)\1$"#, "aa") == nil)
            #expect(work.test(#"^(?<x>a)\k<x>$"#, "aa") == nil)
            #expect(work.test(#"^\\1$"#, "\\1") == true)
            #expect(work.test(#"^a\d$"#, "a1") == true)
        }

        @Test("A test in a cancelled task is undecided")
        func cancelledTestIsUndecided() async {
            let task = Task { () -> Bool? in
                while !Task.isCancelled { await Task.yield() }
                var work = ToolPatternWork()
                return work.test("^[a-z]+$", "hello")
            }
            task.cancel()
            #expect(await task.value == nil)
        }

        @Test("A backtracking test stops when the budget runs out")
        func backtrackingTestIsUndecided() {
            var work = ToolPatternWork()
            #expect(work.test(Self.backtracking, " true ") == nil)
            #expect(work.remaining == 0)
            #expect(work.test("^[a-z]+$", "hello") == nil)
        }

        @Test("Each test spends a unit, so one value runs a bounded number of tests")
        func testsPerValueAreBounded() {
            var work = ToolPatternWork(units: 3)
            #expect(work.test("^a", "abc") == true)
            #expect(work.test("^b", "abc") == false)
            #expect(work.test("^abc$", "abc") == true)
            #expect(work.test("^a", "abc") == nil)
        }

        @Test("An unanchored test spends a unit at each start it tries")
        func unanchoredStartsAreCounted() {
            var work = ToolPatternWork()
            #expect(work.test("c$", "abc") == true)
            #expect(work.remaining == ToolPatternWork.unitsPerValue - 3)
            #expect(work.test("x", "  12345678  ") == nil)
            #expect(work.remaining == 0)
        }

        @Test("Patterns and texts past their bounds are undecided")
        func lengthBounds() {
            var work = ToolPatternWork()
            let pattern = String(repeating: "a", count: ToolPatternWork.maximumPatternScalars + 1)
            #expect(work.test(pattern, "a") == nil)
            let text = String(repeating: "a", count: ToolPatternWork.maximumTextBytes + 1)
            #expect(work.test("a", text) == nil)
            #expect(work.remaining == ToolPatternWork.unitsPerValue - 2)
        }

        @Test("A backtracking pattern under a string or Boolean union keeps the text, promptly")
        func backtrackingPatternKeepsText() {
            let schema: [String: any Sendable] = [
                "type": ["string", "boolean"], "pattern": Self.backtracking,
            ]
            #expect(parsed(.qwen35, qwenXML(" true "), schema) == .string(" true "))
            #expect(parsed(.xmlFunction, qwenXML(" true "), schema) == .string(" true "))
            #expect(parsed(.minimaxM2, miniMax("true"), schema) == .string("true"))
        }

        @Test("A backtracking pattern in a union's string branch is bounded")
        func backtrackingPatternInBranch() {
            let schema: [String: any Sendable] = [
                "anyOf": [
                    ["type": "string", "pattern": Self.backtracking] as [String: any Sendable],
                    ["type": "boolean"] as [String: any Sendable],
                ]
            ]
            #expect(parsed(.qwen35, qwenXML(" true "), schema) == .string(" true "))
            #expect(parsed(.minimaxM2, miniMax("true"), schema) == .string("true"))
        }

        @Test("A decided pattern still chooses between the text and the literal")
        func decidedPatternsStillRead() {
            let letters: [String: any Sendable] = [
                "type": ["string", "boolean"], "pattern": "^[a-z]+$",
            ]
            let digits: [String: any Sendable] = [
                "type": ["string", "boolean"], "pattern": "^[0-9]+$",
            ]
            // The text matches, so it may be the string: MiniMax keeps it.
            #expect(parsed(.minimaxM2, miniMax("true"), letters) == .string("true"))
            // The pattern rejects the text, so only the literal is valid.
            #expect(parsed(.minimaxM2, miniMax("true"), digits) == .bool(true))
            #expect(parsed(.qwen35, qwenXML(" true "), letters) == .bool(true))
            #expect(parsed(.qwen35, qwenXML("true"), letters) == .bool(true))
        }
    }
}
