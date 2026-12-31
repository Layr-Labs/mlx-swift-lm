import Foundation
import Testing

@testable import MLXLMCommon

/// Many tool calls that arrive in one chunk are read one after the other. Not covered: GLM 5,
/// Harmony, DSML, Mistral, Llama 3 and plain XML functions, whose calls do not follow each
/// other in one chunk this way.
@Suite("Tool calls: many in one chunk")
struct ToolCallManyCallsTests {
    static let parameter =
        "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
    static let calls: [(format: ToolCallFormat, call: String)] = [
        (.qwen35, parameter), (.nemotron, parameter + "\n"), (.mimoV2, parameter),
        (.json, #"<tool_call>{"name":"f","arguments":{"a":1}}</tool_call>"#),
        (.gemma, "<start_function_call>call:f{a:1}<end_function_call>"),
        (.gemma4, "<|tool_call>call:f{a:1}<tool_call|>"),
        (.glm4, "<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"),
        (.flint, "<tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>"),
        (.lfm2, "<|tool_call_start|>[f(a=1)]<|tool_call_end|>"),
        (
            .kimiK2,
            #"<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{"a":1}<|tool_call_end|><|tool_calls_section_end|>"#
        ),
        (
            .minimaxM2,
            #"<minimax:tool_call><invoke name="f"><parameter name="a">1</parameter></invoke></minimax:tool_call>"#
        ),
    ]

    static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "f", "description": "d",
                "parameters": [
                    "type": "object",
                    "properties": ["a": ["type": "integer"] as [String: any Sendable]]
                        as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]

    /// `body` on a thread of its own.
    static func onOwnThread<Value: Sendable>(_ body: @escaping @Sendable () -> Value) -> Value {
        nonisolated(unsafe) var value: Value?
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            value = body()
            done.signal()
        }
        thread.stackSize = 512 * 1024
        thread.start()
        done.wait()
        return value!
    }

    @Test(arguments: 0 ..< calls.count)
    func twoThousandCallsInOneChunk(_ index: Int) {
        let (format, call) = Self.calls[index]
        let count = 2_000
        let whole = Self.onOwnThread {
            let processor = ToolCallProcessor(format: format, tools: Self.tools)
            _ = processor.processChunk(String(repeating: call, count: count))
            return processor.toolCalls.map(\.function)
        }
        #expect(whole.count == count, "\(format)")
        #expect(whole.allSatisfy { $0 == whole.first }, "\(format)")
        #expect(whole.first?.name == "f", "\(format)")
    }

    @Test(arguments: 0 ..< calls.count)
    func textBetweenCallsStaysInItsPlace(_ index: Int) {
        let (format, call) = Self.calls[index]
        let words = (0 ..< 40).map { "word \($0) " }
        func read(_ chunks: [String]) -> (text: String, calls: Int) {
            let processor = ToolCallProcessor(format: format, tools: Self.tools)
            var text = chunks.compactMap { processor.processChunk($0) }.joined()
            text += processor.processEOS(returnBufferedText: true) ?? ""
            return (text, processor.toolCalls.count)
        }
        let answer = words.map { $0 + call }.joined() + " end"
        for chunks in [[answer], answer.map(String.init)] {
            let (text, calls) = read(chunks)
            #expect(calls == 40, "\(format)")
            #expect(
                text.split(whereSeparator: \.isWhitespace)
                    == (words.joined() + "end").split(whereSeparator: \.isWhitespace), "\(format)")
        }
    }
}
