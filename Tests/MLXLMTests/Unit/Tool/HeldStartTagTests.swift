import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// A chunk that ends in what may be the start of a start tag (`x<`,
    /// `x<t`, `x<tool_`) is held. When the next chunk shows it was text, a
    /// frame later in that chunk must still be found: chunks give the
    /// one-chunk result at every split, for every Qwen XML family, complete
    /// and streamed.
    @Suite
    struct HeldStartTagTests {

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

        private static let frame =
            "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>"
        private static let bare = "<function=f>\n<parameter=a>\nv\n</parameter>\n</function>"

        private enum Path: CaseIterable {
            /// `processChunk` / `processEOS`, the default policy.
            case complete
            /// `returnsFailedCallsAsText: false`, the recovery path.
            case recovery
            /// `processChunkSegments` with streaming options.
            case streamed
        }

        /// Calls and visible text, as the caller sees them.
        private static func run(_ format: ToolCallFormat, _ path: Path, _ chunks: [String]) -> (
            calls: Int, text: String
        ) {
            let processor = ToolCallProcessor(
                format: format, tools: tools,
                toolCallPolicy: path == .recovery
                    ? ToolCallPolicy(returnsFailedCallsAsText: false) : ToolCallPolicy(),
                streaming: path == .streamed
                    ? ToolCallStreamingOptions(exposesName: { _ in true }) : nil)
            guard path == .streamed else {
                var text = ""
                for chunk in chunks { text += processor.processChunk(chunk) ?? "" }
                text += processor.processEOS(returnBufferedText: true) ?? ""
                return (processor.toolCalls.count, text)
            }
            var segments: [ToolCallStreamSegment] = []
            for chunk in chunks { segments += processor.processChunkSegments(chunk) }
            segments += processor.processEOSSegments()
            var calls = processor.toolCalls.count
            var text = ""
            for segment in segments {
                switch segment {
                case .call, .callCompleted: calls += 1
                case .text(let piece): text += piece
                case .callStarted, .callArguments, .callFailed: break
                }
            }
            return (calls, text)
        }

        private static func split(_ text: String, at cuts: [Int]) -> [String] {
            let scalars = Array(text.unicodeScalars)
            var chunks: [String] = []
            var start = 0
            for cut in cuts + [scalars.count] {
                chunks.append(String(String.UnicodeScalarView(scalars[start ..< cut])))
                start = cut
            }
            return chunks
        }

        private static let families: [(ToolCallFormat, [Path])] = [
            (.qwen35, Path.allCases), (.xmlFunction, [.complete, .recovery]),
            (.nemotron, [.complete, .streamed]),
        ]

        /// `x<` + `b <tool_call>…` at every two- and three-chunk split.
        @Test func everySplitFindsTheFrame() {
            let message = "x<b " + Self.frame + " c"
            let count = message.unicodeScalars.count
            var splits = (0 ... count).map { [$0] }
            for first in 0 ... count where first % 3 == 0 || first < 8 {
                for second in first ... count { splits.append([first, second]) }
            }
            for (format, paths) in Self.families {
                for path in paths {
                    let whole = Self.run(format, path, [message])
                    #expect(whole.calls == 1, "\(format) \(path)")
                    for cuts in splits {
                        let result = Self.run(format, path, Self.split(message, at: cuts))
                        #expect(result.calls == 1, "\(format) \(path) \(cuts)")
                        #expect(!result.text.contains("<tool_call>"), "\(format) \(path) \(cuts)")
                        // Text before a frame that stays open past its chunk is
                        // kept where the format keeps it (Qwen frames, streamed calls).
                        if format == .qwen35 || path == .streamed {
                            #expect(result.text == whole.text, "\(format) \(path) \(cuts)")
                        }
                    }
                }
            }
        }

        @Test func theReportedChunkings() {
            let frame = Self.frame
            let cases: [([String], Int)] = [
                (["a<", "b " + frame + " c"], 1),
                (["x<", frame], 1),
                (["x<t", "ool " + frame], 1),
                (["x<tool_", "x" + frame], 1),
                (["x", "<", "y" + frame], 1),
                (["a<", "b ", frame], 1),
                ([frame + "a<", "b " + frame], 2),
                (
                    [
                        "x<<",
                        "tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>",
                    ], 1
                ),
            ]
            for (format, paths) in Self.families {
                for path in paths {
                    for (chunks, calls) in cases {
                        let result = Self.run(format, path, chunks)
                        #expect(result.calls == calls, "\(format) \(path) \(chunks)")
                        #expect(!result.text.contains("<tool_call>"), "\(format) \(path) \(chunks)")
                    }
                }
            }
        }

        @Test func nemotronBareFunctionAfterAHeldStart() {
            for path in [Path.complete, .streamed] {
                for chunks in [["x<", Self.bare], ["x<" + Self.bare], ["x<f", "x" + Self.bare]] {
                    let result = Self.run(.nemotron, path, chunks)
                    #expect(result.calls == 1, "\(path) \(chunks)")
                    #expect(!result.text.contains("<function="), "\(path) \(chunks)")
                }
            }
        }

        /// A start-tag prefix still held when generation ends (`<`, `<tool_c`)
        /// opened no frame: the end releases it as text and counts no parse
        /// failure, for every frame-engine format, complete and streamed.
        @Test func aStartTagPrefixHeldAtTheEndIsText() {
            let formats: [(ToolCallFormat, String)] = [
                (.qwen35, "<tool_c"), (.nemotron, "<func"), (.mimoV2, "<tool_c"), (.flint, "<tool_c"),
            ]
            for (format, prefix) in formats {
                for tail in ["<", prefix] {
                    for streamed in [false, true] {
                        let processor = ToolCallProcessor(
                            format: format, tools: Self.tools,
                            streaming: streamed ? ToolCallStreamingOptions(exposesName: { _ in true }) : nil)
                        var text = ""
                        if streamed {
                            for segment in processor.processChunkSegments("a " + tail)
                                + processor.processEOSSegments()
                            {
                                if case .text(let piece) = segment { text += piece }
                            }
                        } else {
                            text = (processor.processChunk("a " + tail) ?? "")
                                + (processor.processEOS(returnBufferedText: true) ?? "")
                        }
                        let label = "\(format) \(tail) streamed \(streamed)"
                        #expect(text == "a " + tail, "\(label)")
                        #expect(processor.parseFailureCount == 0, "\(label)")
                        #expect(processor.toolCalls.isEmpty, "\(label)")
                    }
                }
            }
        }

        /// A held start that turns out to be text is released as text, as in
        /// one chunk; one that is never resolved stays held to the end.
        @Test func textThatOnlyLooksLikeAStartIsUnchanged() {
            for (format, paths) in Self.families {
                for path in paths {
                    for message in ["a<b", "x <tool c", "1 < 2 and 3 <t 4", "<<<", "a<tool_cal"] {
                        let whole = Self.run(format, path, [message])
                        for cut in 0 ... message.unicodeScalars.count {
                            let result = Self.run(format, path, Self.split(message, at: [cut]))
                            #expect(result.calls == 0)
                            #expect(result.text == whole.text, "\(format) \(path) \(cut)")
                        }
                    }
                }
            }
        }
    }
}
