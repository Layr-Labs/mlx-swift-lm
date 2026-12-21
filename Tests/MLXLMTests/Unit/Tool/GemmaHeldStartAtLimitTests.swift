import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// A Gemma 4 answer the token limit cut right after a proper prefix of a
    /// start tag (`<|`, `<|tool_c`, `<start_`): the prefix opened no frame
    /// (Gemma 4 writes `<|tool_call>` as one special token), so it leaves as
    /// text and counts no failed or cut call. A frame the limit cut after its
    /// start tag keeps its rule (`GemmaHeldStartAtLimit`, TC).
    @Suite(.serialized)
    struct GemmaHeldStartAtLimitTests {

        private static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "f",
                    "parameters": [
                        "type": "object",
                        "properties": ["a": ["type": "string"] as [String: any Sendable]]
                            as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
        ]

        private static func text(of segments: [ToolCallStreamSegment]) -> String {
            segments.map { segment -> String in
                if case .text(let text) = segment { return text }
                return ""
            }.joined()
        }

        private static func failures(in segments: [ToolCallStreamSegment]) -> Int {
            segments.filter { if case .callFailed = $0 { return true } else { return false } }.count
        }

        /// Whatever holds the prefix at the limit, the limit settle or the end
        /// of generation after it (ordinary text such as a trailing `<` is the
        /// end's to flush, as before), every byte leaves as text.
        @Test(arguments: ["<|", "<|tool_c", "<|tool_call", "<start_", "<start_function_c", "<"])
        func aHeldPrefixAtTheLimitIsText(prefix: String) throws {
            for streaming in [nil, ToolCallStreamingOptions(exposesName: { _ in true })] as [ToolCallStreamingOptions?] {
                let processor = ToolCallProcessor(format: .gemma4, tools: Self.tools, streaming: streaming)
                let shown: String
                if streaming == nil {
                    shown = processor.processChunk("Compare a " + prefix) ?? ""
                } else {
                    shown = Self.text(of: processor.processChunkSegments("Compare a " + prefix))
                }
                let settled = processor.finishGemmaFrameAtLimit() ?? []
                let ended: [ToolCallStreamSegment]
                if streaming == nil {
                    ended = (processor.processEOS(returnBufferedText: true)).map { [.text($0)] } ?? []
                } else {
                    ended = processor.processEOSSegments()
                }
                #expect(shown + Self.text(of: settled + ended) == "Compare a " + prefix, "\(prefix)")
                #expect(Self.failures(in: settled + ended) == 0, "\(prefix)")
                #expect(processor.toolCalls.isEmpty)
                #expect(processor.parseFailureCount == 0)
            }
        }

        /// A held `<|` prefix is settled as text by the limit itself, before
        /// the end of generation.
        @Test func theLimitSettlesAHeldGemmaPrefix() throws {
            let processor = ToolCallProcessor(format: .gemma4, tools: Self.tools)
            let shown = processor.processChunk("Compare a <|tool_c") ?? ""
            let settled = try #require(processor.finishGemmaFrameAtLimit())
            #expect(shown + Self.text(of: settled) == "Compare a <|tool_c")
            #expect(Self.failures(in: settled) == 0 && processor.parseFailureCount == 0)
        }

        @Test func aFrameTheLimitCutKeepsItsRule() throws {
            let processor = ToolCallProcessor(format: .gemma4, tools: Self.tools)
            _ = processor.processChunk("<|tool_call>call:f{a:<|\"|>v<|\"|>}")
            let settled = try #require(processor.finishGemmaFrameAtLimit())
            #expect(Self.failures(in: settled) == 0)
            #expect(processor.toolCalls.map(\.function.name) == ["f"])

            let cut = ToolCallProcessor(format: .gemma4, tools: Self.tools)
            _ = cut.processChunk("<|tool_call>call:f{a:<|\"|>v")
            let failed = try #require(cut.finishGemmaFrameAtLimit())
            #expect(Self.failures(in: failed) == 1)
        }

        @Test func offRestoresSettlingThePrefixAsACutCall() throws {
            try GemmaHeldStartAtLimit.$override.withValue(false) {
                let processor = ToolCallProcessor(format: .gemma4, tools: Self.tools)
                _ = processor.processChunk("Compare a <|")
                let settled = try #require(processor.finishGemmaFrameAtLimit())
                #expect(Self.failures(in: settled) == 1)
                #expect(Self.text(of: settled).isEmpty)
            }
            #expect(GemmaHeldStartAtLimit.environmentKey == "DARKBLOOM_GEMMA_HELD_START_AT_LIMIT_TEXT")
            #expect(GemmaHeldStartAtLimit.enabled(in: [:]))
            #expect(!GemmaHeldStartAtLimit.enabled(in: [GemmaHeldStartAtLimit.environmentKey: " Off "]))
        }
    }
}
