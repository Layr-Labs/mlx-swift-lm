// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// JSON read from generated text nests at most 64 levels. Without the bound,
    /// these depths exhaust a cooperative thread's stack: `JSONDecoder` below its
    /// 512-level limit, `JSONSerialization` at any depth past a few hundred.
    @Suite
    struct GeneratedJSONDepthTests {
        /// Levels from the document's root: 65 is the first refused.
        static let pastTheBound = [65, 500, 100_000]

        static func objects(_ depth: Int) -> String {
            String(repeating: #"{"a":"#, count: depth) + "1" + String(repeating: "}", count: depth)
        }

        static func arrays(_ depth: Int) -> String {
            String(repeating: "[", count: depth) + "1" + String(repeating: "]", count: depth)
        }

        static func gemmaObjects(_ depth: Int) -> String {
            String(repeating: "{a:", count: depth) + "1" + String(repeating: "}", count: depth)
        }

        static func quoted(_ text: String) -> String {
            "\"" + text.replacingOccurrences(of: "\"", with: "\\\"") + "\""
        }

        /// Runs `body` on a detached task: a cooperative thread, as a request has.
        static func onTaskStack<T: Sendable>(_ body: @escaping @Sendable () -> T) async -> T {
            await Task.detached { body() }.value
        }

        @Test("The scan counts arrays and objects outside strings, and refuses a NUL")
        func scan() {
            #expect(!GeneratedJSON.nestsTooDeeply(Data(Self.arrays(64).utf8)))
            #expect(GeneratedJSON.nestsTooDeeply(Data(Self.arrays(65).utf8)))
            #expect(!GeneratedJSON.nestsTooDeeply(Data(Self.quoted(Self.arrays(100)).utf8)))
            #expect(!GeneratedJSON.nestsTooDeeply(Data(#"["\"[[["]"#.utf8), limit: 1))
            // Stray closers lend no levels to the openers after them.
            #expect(
                GeneratedJSON.nestsTooDeeply(Data(("]]" + String(repeating: "[", count: 65)).utf8)))
            #expect(GeneratedJSON.nestsTooDeeply(Data("{\"a\":1}\u{0}".utf8)))
            #expect(GeneratedJSON.nestsTooDeeply(Data([0x00, 0x7B, 0x00, 0x7D])))
        }

        @Test("JSONValue decodes 64 levels from the document's root and refuses more")
        func jsonValueDepth() async throws {
            func depth(of value: JSONValue?) -> Int {
                switch value {
                case .array(let items): 1 + depth(of: items.first)
                case .object(let members): 1 + depth(of: members.values.first)
                default: 0
                }
            }
            let atBound = try JSONDecoder().decode(JSONValue.self, from: Data(Self.arrays(64).utf8))
            #expect(depth(of: atBound) == 64)
            let members = try JSONDecoder().decode(
                [String: JSONValue].self, from: Data(Self.objects(64).utf8))
            #expect(depth(of: .object(members)) == 64)
            for count in Self.pastTheBound {
                for text in [Self.arrays(count), Self.objects(count)] {
                    let refused = await Self.onTaskStack {
                        (try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))) == nil
                    }
                    #expect(refused, "\(count)")
                }
            }
        }

        @Test("A generated call at the bound parses")
        func callAtTheBound() throws {
            // The call object is one level: its arguments nest 63 more.
            let qwen = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            let call = try #require(
                qwen.parse(
                    content:
                        "<tool_call>\n{\"name\":\"f\",\"arguments\":\(Self.objects(63))}\n</tool_call>",
                    tools: nil))
            #expect(call.function.name == "f")
            #expect(
                HarmonyToolCallParser().parse(
                    content:
                        "<|start|>assistant to=functions.f<|channel|>commentary json<|message|>\(Self.objects(64))<|call|>",
                    tools: nil) != nil)
            #expect(
                GemmaFunctionParser(strict: true).parse(
                    content: "<|tool_call>call:f{a:\(Self.gemmaObjects(63))}<tool_call|>",
                    tools: nil)
                    != nil)
            #expect(tryParseJSON(Self.arrays(64)) != nil)
        }

        @Test("A generated call nested past the bound is refused", arguments: pastTheBound)
        func callPastTheBound(depth: Int) async {
            let deep = Self.objects(depth)
            let parsed = await Self.onTaskStack {
                let qwen = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
                let json = JSONToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
                return [
                    qwen.parse(
                        content:
                            "<tool_call>\n{\"name\":\"f\",\"arguments\":\(Self.objects(depth - 1))}\n</tool_call>",
                        tools: nil),
                    json.parse(
                        content:
                            "<tool_call>{\"name\":\"f\",\"arguments\":\(Self.quoted(deep))}</tool_call>",
                        tools: nil),
                    HarmonyToolCallParser().parse(
                        content:
                            "<|start|>assistant to=functions.f<|channel|>commentary json<|message|>\(deep)<|call|>",
                        tools: nil),
                    GemmaFunctionParser(strict: true).parse(
                        content:
                            "<|tool_call>call:f{a:\(Self.gemmaObjects(depth - 1))}<tool_call|>",
                        tools: nil),
                ].map { $0 != nil }
            }
            #expect(parsed == [false, false, false, false])
        }

        @Test("Argument text nested past the bound keeps its spelling", arguments: pastTheBound)
        func argumentTextPastTheBound(depth: Int) async {
            let deep = Self.arrays(depth)
            let read = await Self.onTaskStack {
                let gemma = GemmaFunctionParser().parse(
                    content: "<|tool_call>call:f{a:\(Self.gemmaObjects(depth))}<tool_call|>",
                    tools: nil)
                return (tryParseJSON(deep) == nil, gemma?.function.arguments["a"])
            }
            #expect(read.0)
            #expect(read.1 == .string(Self.gemmaObjects(depth)))
        }

        @Test("Bare-key text is rewritten to at most 64 levels")
        func bareKeyDepth() async {
            let parser = BareKeyJSONParser()
            #expect(parser.parse(Self.gemmaObjects(64)) != nil)
            #expect(parser.parse("{a:\(Self.arrays(63))}") != nil)
            for count in Self.pastTheBound {
                let refused = await Self.onTaskStack {
                    parser.parse(Self.gemmaObjects(count)) == nil
                        && parser.parse("{a:\(Self.arrays(count))}") == nil
                }
                #expect(refused, "\(count)")
            }
        }

        @Test(
            "A Gemma 4 dialect value nested past the bound keeps its text", arguments: pastTheBound)
        func gemmaDialectPastTheBound(depth: Int) async {
            let literal = Self.gemmaObjects(depth)
            let value = await Self.onTaskStack {
                GemmaFunctionParser(
                    startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: "<|\"|>"
                ).parse(content: "<|tool_call>call:f{a:\(literal)}<tool_call|>", tools: nil)?
                .function.arguments["a"]
            }
            #expect(value == .string(literal))
        }

        @Test(
            "The processor refuses a streamed call nested past the bound", arguments: pastTheBound)
        func processorPastTheBound(depth: Int) async {
            let outcome = await Self.onTaskStack {
                let processor = ToolCallProcessor(
                    format: .qwen35, toolCallPolicy: ToolCallPolicy(returnsFailedCallsAsText: false)
                )
                let frame =
                    "<tool_call>\n{\"name\":\"f\",\"arguments\":\(Self.objects(depth - 1))}\n</tool_call>"
                let bytes = Array(frame.utf8)
                for start in stride(from: 0, to: bytes.count, by: 4096) {
                    let chunk = bytes[start ..< min(start + 4096, bytes.count)]
                    _ = processor.processChunk(String(decoding: chunk, as: UTF8.self))
                }
                _ = processor.processEOS(returnBufferedText: true)
                return (processor.toolCalls.count, processor.rejectedToolCalls.count)
            }
            #expect(outcome.0 == 0)
            #expect(outcome.1 == 1)
        }
    }
}
