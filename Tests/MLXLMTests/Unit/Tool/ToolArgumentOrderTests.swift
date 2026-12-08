import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// Calls in the Qwen XML dialect (Qwen 3.5 and later, Qwen4, Nemotron)
    /// keep their arguments in the order the model wrote them, and the
    /// streamed fragments make exactly the complete call's arguments.
    @Suite
    struct ToolArgumentOrderTests {

        private static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "create_event",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "title": ["type": "string"] as [String: any Sendable],
                            "attendees": [
                                "type": "array",
                                "items": ["type": "string"] as [String: any Sendable],
                            ] as [String: any Sendable],
                            "duration_minutes": ["type": "integer"] as [String: any Sendable],
                            "all_day": ["type": "boolean"] as [String: any Sendable],
                            "location": ["type": "string"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ],
            [
                "type": "function",
                "function": [
                    "name": "note",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "text": ["type": "string"] as [String: any Sendable],
                            "count": ["type": "integer"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ],
        ]

        private static let createEvent: [(String, String)] = [
            ("title", "Design review"), ("attendees", #"["ana", "bo"]"#),
            ("duration_minutes", "45"), ("all_day", "false"), ("location", "Room 4"),
        ]
        private static let createEventJSON =
            #"{"title":"Design review","attendees":["ana","bo"],"duration_minutes":45,"#
            + #""all_day":false,"location":"Room 4"}"#

        /// `compact`: no framing newlines, so a value starts right after `>`.
        private static func frame(
            _ name: String, _ parameters: [(String, String)], wrapped: Bool = true,
            compact: Bool = false
        ) -> String {
            let nl = compact ? "" : "\n"
            let function =
                "<function=\(name)>\(nl)"
                + parameters.map { "<parameter=\($0.0)>\(nl)\($0.1)\(nl)</parameter>\(nl)" }
                .joined()
                + "</function>"
            return wrapped ? "<tool_call>\(nl)" + function + "\(nl)</tool_call>" : function
        }

        private static func complete(_ format: ToolCallFormat, _ text: String) -> [ToolCall] {
            let processor = ToolCallProcessor(format: format, tools: tools)
            _ = processor.processChunk(text)
            _ = processor.processEOS(returnBufferedText: true)
            return processor.toolCalls
        }

        /// Streams `chunks` and returns, per call, the concatenated argument
        /// fragments and the completed call.
        private static func streamed(_ format: ToolCallFormat, _ chunks: [String]) -> (
            calls: [(arguments: String, call: ToolCall?)], failures: [ToolCallStreamFailure]
        ) {
            let processor = ToolCallProcessor(
                format: format, tools: tools,
                streaming: ToolCallStreamingOptions(exposesName: { _ in true }))
            var segments: [ToolCallStreamSegment] = []
            for chunk in chunks { segments += processor.processChunkSegments(chunk) }
            segments += processor.processEOSSegments()
            var calls: [(arguments: String, call: ToolCall?)] = []
            var failures: [ToolCallStreamFailure] = []
            for segment in segments {
                switch segment {
                case .callStarted: calls.append(("", nil))
                case .callArguments(let fragment): calls[calls.count - 1].arguments += fragment
                case .callCompleted(let call, let remainder):
                    calls[calls.count - 1].arguments += remainder
                    calls[calls.count - 1].call = call
                case .call(let call):
                    calls.append(
                        (
                            String(decoding: try! call.function.encodedArguments(), as: UTF8.self),
                            call
                        ))
                case .callFailed(let failure): failures.append(failure)
                case .text: break
                }
            }
            return (calls, failures)
        }

        private static func splits(_ text: String) -> [[String]] {
            let scalars = Array(text.unicodeScalars)
            var all = [scalars.map { String($0) }]
            for cut in 0 ... scalars.count {
                all.append([
                    String(String.UnicodeScalarView(scalars[..<cut])),
                    String(String.UnicodeScalarView(scalars[cut...])),
                ])
            }
            return all
        }

        private static func exact(_ call: ToolCall?) -> String? {
            (try? call?.function.encodedArguments()).map { String(decoding: $0, as: UTF8.self) }
        }

        // MARK: - Parse

        @Test(arguments: [ToolCallFormat.qwen35, .nemotron, .xmlFunction])
        func membersLeaveInGenerationOrder(format: ToolCallFormat) throws {
            let call = try #require(
                Self.complete(format, Self.frame("create_event", Self.createEvent)).first)
            #expect(
                call.function.argumentPairs?.map(\.name)
                    == ["title", "attendees", "duration_minutes", "all_day", "location"])
            #expect(Self.exact(call) == Self.createEventJSON)
            // The dictionary view is unchanged.
            #expect(call.function.arguments["duration_minutes"] == .int(45))
            #expect(
                call.function.arguments["attendees"] == .array([.string("ana"), .string("bo")]))
        }

        @Test func bareNemotronFunctionAndRecoveryKeepTheOrderToo() throws {
            let bare = try #require(
                Self.complete(
                    .nemotron, Self.frame("create_event", Self.createEvent, wrapped: false)
                )
                .first)
            #expect(Self.exact(bare) == Self.createEventJSON)
            let payload = Self.frame("create_event", Self.createEvent, wrapped: false)
            let parsed = try #require(
                QwenXMLPayloadScanner.parseCanonical(payload[...], tools: Self.tools))
            #expect(Self.exact(parsed) == Self.createEventJSON)
        }

        /// A repeated parameter keeps its first value (`ToolParserFixes`), in
        /// order; with the fixes off the dictionary keeps the last.
        @Test func aRepeatedParameterKeepsItsFirstValue() throws {
            let payload = Self.frame(
                "note", [("text", "first"), ("count", "1"), ("text", "second")], wrapped: false)
            let call = try #require(
                QwenXMLPayloadScanner.parseCanonical(payload[...], tools: Self.tools))
            #expect(Self.exact(call) == #"{"text":"first","count":1}"#)
            #expect(call.function.arguments == ["text": .string("first"), "count": .int(1)])
            try ToolParserFixes.$override.withValue(false) {
                let call = try #require(
                    QwenXMLPayloadScanner.parseCanonical(payload[...], tools: Self.tools))
                #expect(call.function.argumentPairs == nil)
                #expect(call.function.arguments == ["text": .string("second"), "count": .int(1)])
            }
        }

        @Test func switchedOffTheMembersLeaveSortedAsBefore() throws {
            try ToolArgumentOrder.$override.withValue(false) {
                let call = try #require(
                    Self.complete(.qwen35, Self.frame("create_event", Self.createEvent)).first)
                #expect(call.function.argumentPairs == nil)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
                #expect(
                    String(
                        decoding: try call.function.encodedArguments(using: encoder), as: UTF8.self)
                        == #"{"all_day":false,"attendees":["ana","bo"],"duration_minutes":45,"#
                        + #""location":"Room 4","title":"Design review"}"#)
                // Streamed, the members never exposed follow sorted, as before.
                let run = Self.streamed(.qwen35, [Self.frame("create_event", Self.createEvent)])
                #expect(run.failures.isEmpty)
                #expect(
                    ToolArgumentJSON.decodeObject(run.calls.first?.arguments ?? "")
                        == call.function.arguments)
            }
        }

        @Test func theSwitchReadsTheOffWords() {
            #expect(ToolArgumentOrder.enabled(in: [:]))
            for on in ["1", "true", "", "yes"] {
                #expect(
                    ToolArgumentOrder.enabled(in: [ToolArgumentOrder.environmentKey: on]), "\(on)")
            }
            for off in ["0", "false", " OFF ", "no"] {
                #expect(
                    !ToolArgumentOrder.enabled(in: [ToolArgumentOrder.environmentKey: off]),
                    "\(off)")
            }
        }

        // MARK: - Streaming

        /// Every escape class, at every two-chunk split and one scalar at a
        /// time: the fragments concatenate to exactly the complete call's
        /// arguments, in generation order.
        @Test(arguments: [
            #"say "hi""#, #"C:\new\\dir"#, "bell\u{8}form\u{C}feed", "a\nb\r\nc\td",
            "nul\u{0}esc\u{1B}us\u{1F}del\u{7F}", "line\u{2028}para\u{2029}bom\u{FEFF}",
            "emoji 🩺 é e\u{301}", "\u{301}starts with a combining mark",
            "</function> <parameter=x> </parameter <tool_call>", "a/b",
        ])
        func streamedFragmentsEqualTheCompleteArguments(_ value: String) throws {
            for (format, compact) in [
                (ToolCallFormat.qwen35, false), (.qwen35, true), (.nemotron, false),
                (.nemotron, true),
            ] {
                let text = Self.frame("note", [("text", value), ("count", "3")], compact: compact)
                let whole = try #require(Self.complete(format, text).first)
                let json = try #require(Self.exact(whole))
                #expect(json.hasPrefix(#"{"text":"#), "\(format)")
                #expect(
                    ToolArgumentJSON.decodeObject(json) == [
                        "text": .string(value), "count": .int(3),
                    ])
                for chunks in Self.splits(text) {
                    let run = Self.streamed(format, chunks)
                    #expect(run.failures.isEmpty, "\(format) \(chunks.count)")
                    #expect(run.calls.count == 1)
                    #expect(run.calls.first?.arguments == json, "\(format) \(chunks.count)")
                    #expect(run.calls.first?.call?.function == whole.function)
                }
            }
        }

        @Test func theSharedMemberEncodingIsJSONEncoders() throws {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            var samples = (0 ..< 0x80).map { String(Unicode.Scalar(UInt8($0))) }
            samples += [
                "\u{80}", "\u{85}", "\u{A0}", "\u{2028}", "\u{2029}", "\u{FEFF}", "🩺", "e\u{301}",
            ]
            for sample in samples {
                let text = "a" + sample + "b"
                #expect(
                    ToolArgumentJSON.quoted(text)
                        == String(decoding: try encoder.encode(text), as: UTF8.self),
                    "U+\(String(sample.unicodeScalars.first!.value, radix: 16))")
            }
        }

        @Test func theCreateEventCallStreamsInGenerationOrder() throws {
            let text = Self.frame("create_event", Self.createEvent)
            for chunks in Self.splits(text) {
                let run = Self.streamed(.qwen35, chunks)
                #expect(run.failures.isEmpty)
                #expect(run.calls.first?.arguments == Self.createEventJSON, "\(chunks.count)")
            }
        }

        @Test func exposedMembersOutOfThePairOrderDiverge() throws {
            let function = try ToolCall.Function(
                name: "note",
                argumentPairs: [
                    .init(name: "text", value: .string("hi")), .init(name: "count", value: .int(1)),
                ])
            var inOrder = ExposedArgumentObject()
            var prefix = inOrder.beginString("text") + inOrder.appendString("h".unicodeScalars)
            #expect(
                prefix + (inOrder.remainder(completing: function) ?? "")
                    == Self.exact(.init(function: function)))
            var outOfOrder = ExposedArgumentObject()
            prefix = outOfOrder.member("count", .int(1)) ?? ""
            #expect(outOfOrder.remainder(completing: function) == nil)
            // The dictionary view alone would have accepted it.
            #expect(outOfOrder.remainder(completing: function.arguments) != nil)
            var wrongOpen = ExposedArgumentObject()
            _ = wrongOpen.member("text", .string("hi"))
            _ = wrongOpen.beginString("other")
            #expect(wrongOpen.remainder(completing: function) == nil)
        }

        @Test func schemaNormalizationKeepsTheOrder() throws {
            let tools: [[String: any Sendable]] = [
                [
                    "type": "function",
                    "function": [
                        "name": "f",
                        "parameters": [
                            "type": "object",
                            "properties": [
                                "z": ["type": "string"] as [String: any Sendable],
                                "a": ["type": "integer"] as [String: any Sendable],
                            ] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ]
            ]
            let call = ToolCall(
                function: try .init(
                    name: "f",
                    argumentPairs: [
                        .init(name: "z", value: .string("x")),
                        .init(name: "a", value: .string("7")),
                    ]))
            let normalized = ToolArgumentNormalization.normalize(call, tools: tools)
            #expect(Self.exact(normalized) == #"{"z":"x","a":7}"#)
            let dictionary = ToolArgumentNormalization.normalize(
                ToolCall(function: .init(name: "f", arguments: call.function.arguments)),
                tools: tools)
            #expect(normalized.function.arguments == dictionary.function.arguments)
        }
    }
}
