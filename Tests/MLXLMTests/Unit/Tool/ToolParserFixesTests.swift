import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// `ToolParserFixes`: each fix on, and the earlier behaviour with
    /// `DARKBLOOM_TOOL_PARSER_FIXES=0`.
    @Suite
    struct ToolParserFixesTests {

        private static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "f",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "a": ["type": "string"] as [String: any Sendable],
                            "b": ["type": "object"] as [String: any Sendable],
                            "n": ["type": "integer"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
        ]

        private static func frame(_ parameters: [(String, String)], wrapped: Bool = true) -> String
        {
            let function =
                "<function=f>\n"
                + parameters.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
                + "</function>"
            return wrapped ? "<tool_call>\n" + function + "\n</tool_call>" : function
        }

        /// Calls, visible text and, streamed, each call's concatenated fragments.
        private static func run(
            _ format: ToolCallFormat, _ chunks: [String], streamed: Bool
        ) -> (calls: [ToolCall], text: String, fragments: [String], failures: Int) {
            let processor = ToolCallProcessor(
                format: format, tools: tools,
                streaming: streamed ? ToolCallStreamingOptions(exposesName: { _ in true }) : nil)
            guard streamed else {
                var text = ""
                for chunk in chunks { text += processor.processChunk(chunk) ?? "" }
                text += processor.processEOS(returnBufferedText: true) ?? ""
                return (processor.toolCalls, text, [], 0)
            }
            var segments: [ToolCallStreamSegment] = []
            for chunk in chunks { segments += processor.processChunkSegments(chunk) }
            segments += processor.processEOSSegments()
            var calls: [ToolCall] = []
            var text = ""
            var fragments: [String] = []
            var failures = 0
            for segment in segments {
                switch segment {
                case .text(let piece): text += piece
                case .callStarted: fragments.append("")
                case .callArguments(let piece): fragments[fragments.count - 1] += piece
                case .callCompleted(let call, let remainder):
                    fragments[fragments.count - 1] += remainder
                    calls.append(call)
                case .call(let call): calls.append(call)
                case .callFailed: failures += 1
                }
            }
            return (calls, text, fragments, failures)
        }

        private static func wire(_ call: ToolCall?) -> String? {
            (try? call?.function.encodedArguments()).map { String(decoding: $0, as: UTF8.self) }
        }

        // MARK: - Repeated parameter

        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func aRepeatedParameterKeepsItsFirstValue(format: ToolCallFormat) {
            let text = Self.frame([("a", "first"), ("n", "1"), ("a", "second")])
            let expected = #"{"a":"first","n":1}"#
            let complete = Self.run(format, [text], streamed: false)
            #expect(complete.calls.count == 1, "\(format)")
            #expect(Self.wire(complete.calls.first) == expected, "\(format)")
            guard ToolCallStreamingOptions.supports(format) else { return }
            for cut in 0 ... text.unicodeScalars.count {
                let scalars = Array(text.unicodeScalars)
                let chunks = [
                    String(String.UnicodeScalarView(scalars[..<cut])),
                    String(String.UnicodeScalarView(scalars[cut...])),
                ]
                let run = Self.run(format, chunks, streamed: true)
                #expect(run.failures == 0, "\(format) \(cut)")
                // No duplicate key: the fragments are the complete string.
                #expect(run.fragments == [expected], "\(format) \(cut)")
                #expect(Self.wire(run.calls.first) == expected, "\(format) \(cut)")
            }
        }

        @Test func switchedOffARepeatIsHandledAsBefore() {
            ToolParserFixes.$override.withValue(false) {
                let text = Self.frame([("a", "first"), ("n", "1"), ("a", "second")])
                #expect(
                    Self.run(.qwen35, [text], streamed: false).calls.first?.function.arguments["a"]
                        == .string("second"))
                #expect(Self.run(.qwen35, [text], streamed: true).failures == 1)
                #expect(
                    Self.run(.xmlFunction, [text], streamed: false).calls.first?.function.arguments[
                        "a"] == .string("second"))
                #expect(Self.run(.nemotron, [text], streamed: false).calls.isEmpty)
            }
        }

        // MARK: - Text before an open frame

        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func textBeforeAFrameOpenPastItsChunkIsKept(format: ToolCallFormat) {
            var frames = [Self.frame([("a", "v")])]
            if format == .nemotron { frames.append(Self.frame([("a", "v")], wrapped: false)) }
            for frame in frames {
                let split = frame.index(frame.startIndex, offsetBy: 15)
                let chunks = ["hello " + String(frame[..<split]), String(frame[split...]) + " bye"]
                let run = Self.run(format, chunks, streamed: false)
                #expect(run.calls.count == 1, "\(format) \(chunks)")
                #expect(run.text == "hello  bye", "\(format) \(chunks)")
                ToolParserFixes.$override.withValue(false) {
                    let off = Self.run(format, chunks, streamed: false)
                    #expect(
                        off.text == (format == .qwen35 ? "hello  bye" : " bye"), "\(format) off")
                }
            }
        }

        // MARK: - Framing line feeds

        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func aValueEndingInCarriageReturnKeepsIt(format: ToolCallFormat) {
            let text =
                "<tool_call>\n<function=f>\n<parameter=a>\nx\r\n</parameter>\n</function>\n</tool_call>"
            let complete = Self.run(format, [text], streamed: false)
            #expect(complete.calls.first?.function.arguments["a"] == .string("x\r"), "\(format)")
            if ToolCallStreamingOptions.supports(format) {
                for chunks in [[text], text.unicodeScalars.map { String($0) }] {
                    let run = Self.run(format, chunks, streamed: true)
                    #expect(run.calls.first?.function.arguments["a"] == .string("x\r"), "\(format)")
                    #expect(run.fragments == [#"{"a":"x\r"}"#], "\(format)")
                }
            }
            // A CR LF value and plain framing keep their meaning.
            let crlf =
                "<tool_call>\n<function=f>\n<parameter=a>\nx\r\n\n</parameter>\n</function>\n</tool_call>"
            #expect(
                Self.run(format, [crlf], streamed: false).calls.first?.function.arguments["a"]
                    == .string("x\r\n"))
            ToolParserFixes.$override.withValue(false) {
                #expect(
                    Self.run(format, [text], streamed: false).calls.first?.function.arguments["a"]
                        == .string("x\r\n"), "\(format) off")
            }
        }

        // MARK: - U+FEFF

        @Test func aLeadingByteOrderMarkSurvivesJSONValues() {
            for raw in ["{\"\u{FEFF}k\": \"\u{FEFF}v\"}", #"{"\ufeffk": "\uFEFFv"}"#] {
                let text = Self.frame([("b", raw)])
                for format in [ToolCallFormat.qwen35, .xmlFunction, .nemotron] {
                    let call = Self.run(format, [text], streamed: false).calls.first
                    #expect(
                        call?.function.arguments["b"]
                            == .object(["\u{FEFF}k": .string("\u{FEFF}v")]),
                        "\(format) \(raw)")
                }
            }
            let json =
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"\u{FEFF}v\"}}\n</tool_call>"
            #expect(
                Self.run(.qwen35, [json], streamed: false).calls.first?.function.arguments["a"]
                    == .string("\u{FEFF}v"))
            // Numbers read as before.
            let numbers = Self.frame([("b", "{\"\u{FEFF}k\": [1, 1.0, 2.5, -0, true, null]}")])
            #expect(
                Self.run(.qwen35, [numbers], streamed: false).calls.first?.function.arguments["b"]
                    == .object([
                        "\u{FEFF}k": .array([
                            .int(1), .int(1), .double(2.5), .int(0), .bool(true), .null,
                        ])
                    ]))
            ToolParserFixes.$override.withValue(false) {
                let call = Self.run(
                    .qwen35, [Self.frame([("b", "{\"\u{FEFF}k\": 1}")])], streamed: false
                )
                .calls.first
                #expect(call?.function.arguments["b"] == .object(["k": .int(1)]))
            }
        }

        // MARK: - Parameter names

        /// Any name up to `>` but a line break, as vLLM's `qwen3_coder` reads it.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func parameterNamesWithSpacesDotsOrSymbolsRead(format: ToolCallFormat) {
            let names = ["first name", "geo.lat", "δ_value", "$ref_id", "@type", " padded "]
            var properties: [String: any Sendable] = [:]
            for name in names { properties[name] = ["type": "string"] as [String: any Sendable] }
            let tools: [[String: any Sendable]] = [
                [
                    "type": "function",
                    "function": [
                        "name": "f",
                        "parameters": ["type": "object", "properties": properties]
                            as [String: any Sendable],
                    ] as [String: any Sendable],
                ]
            ]
            let text = Self.frame(names.map { ($0, "v") })
            let expected = "{" + names.map { "\"\($0)\":\"v\"" }.joined(separator: ",") + "}"
            func run(_ chunks: [String], streamed: Bool) -> (
                calls: [ToolCall], text: String, fragments: [String]
            ) {
                let processor = ToolCallProcessor(
                    format: format, tools: tools,
                    streaming: streamed ? ToolCallStreamingOptions(exposesName: { _ in true }) : nil
                )
                var segments: [ToolCallStreamSegment] = []
                for chunk in chunks { segments += processor.processChunkSegments(chunk) }
                segments += processor.processEOSSegments()
                var calls = processor.toolCalls
                var text = ""
                var fragments: [String] = []
                for segment in segments {
                    switch segment {
                    case .text(let piece): text += piece
                    case .callStarted: fragments.append("")
                    case .callArguments(let piece): fragments[fragments.count - 1] += piece
                    case .callCompleted(let call, let remainder):
                        fragments[fragments.count - 1] += remainder
                        calls.append(call)
                    case .call(let call): calls.append(call)
                    case .callFailed: break
                    }
                }
                return (calls, text, fragments)
            }
            let complete = run([text], streamed: false)
            #expect(Self.wire(complete.calls.first) == expected, "\(format)")
            #expect(!complete.text.contains("<tool_call>"))
            if ToolCallStreamingOptions.supports(format) {
                for chunks in [[text], text.unicodeScalars.map { String($0) }] {
                    let streamed = run(chunks, streamed: true)
                    #expect(streamed.fragments == [expected], "\(format) \(chunks.count)")
                    #expect(
                        Self.wire(streamed.calls.first) == expected, "\(format) \(chunks.count)")
                }
            }
            // A line break in a name is still malformed.
            let broken = run([Self.frame([("first\nname", "v")])], streamed: false)
            #expect(broken.calls.isEmpty)
            ToolParserFixes.$override.withValue(false) {
                #expect(run([Self.frame([("first name", "v")])], streamed: false).calls.isEmpty)
            }
        }

        /// F16 for function names: a declared function named with a space, a
        /// dot or a non-ASCII letter reads, complete and streamed (in one
        /// chunk and one scalar at a time), bare on Nemotron too; a line break
        /// in a name stays malformed, and the switch off restores the refusal.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func functionNamesWithSpacesDotsOrSymbolsRead(format: ToolCallFormat) {
            for name in ["get weather", "geo.lookup", "δ_tool"] {
                let tools: [[String: any Sendable]] = [
                    [
                        "type": "function",
                        "function": [
                            "name": name,
                            "parameters": [
                                "type": "object",
                                "properties": ["a": ["type": "string"] as [String: any Sendable]],
                            ] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ]
                ]
                let bare = "<function=\(name)>\n<parameter=a>\nv\n</parameter>\n</function>"
                let frames =
                    format == .nemotron
                    ? ["<tool_call>\n" + bare + "\n</tool_call>", bare]
                    : ["<tool_call>\n" + bare + "\n</tool_call>"]
                func calls(_ chunks: [String], streamed: Bool) -> [ToolCall] {
                    let processor = ToolCallProcessor(
                        format: format, tools: tools,
                        streaming: streamed
                            ? ToolCallStreamingOptions(exposesName: { $0 == name }) : nil)
                    var found: [ToolCall] = []
                    for chunk in chunks {
                        for segment in processor.processChunkSegments(chunk) {
                            if case .callCompleted(let call, _) = segment { found.append(call) }
                            if case .call(let call) = segment { found.append(call) }
                        }
                    }
                    for segment in processor.processEOSSegments() {
                        if case .callCompleted(let call, _) = segment { found.append(call) }
                        if case .call(let call) = segment { found.append(call) }
                    }
                    return found + processor.toolCalls
                }
                for frame in frames {
                    let whole = calls([frame], streamed: false)
                    #expect(whole.map(\.function.name) == [name], "\(format) \(name)")
                    #expect(
                        whole.first?.function.arguments == ["a": .string("v")], "\(format) \(name)")
                    if ToolCallStreamingOptions.supports(format) {
                        for chunks in [[frame], frame.unicodeScalars.map { String($0) }] {
                            #expect(
                                calls(chunks, streamed: true).map(\.function.name) == [name],
                                "\(format) \(name) \(chunks.count) chunks")
                        }
                    }
                    ToolParserFixes.$override.withValue(false) {
                        #expect(
                            name.contains(" ") ? calls([frame], streamed: false).isEmpty : true,
                            "\(format) \(name): off refuses a name with a space")
                    }
                }
                let broken =
                    "<tool_call>\n<function=get\nweather>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>"
                #expect(calls([broken], streamed: false).isEmpty, "\(format)")
            }
        }

        // MARK: - JSON dialect argument order (F7)

        /// A JSON call keeps its arguments in the order written, as an XML
        /// call does: in a Qwen frame and in the `.json` format, arguments as
        /// an object or a string, the call bare or under `function`; a
        /// repeated name keeps its first value, as the JSON readers do. Either
        /// switch off restores the dictionary (key-sorted on the wire).
        @Test func jsonCallsKeepTheirArgumentOrder() {
            let tools: [[String: any Sendable]] = [
                ["type": "function", "function": ["name": "f"] as [String: any Sendable]]
            ]
            let objects = [
                #"{"name": "f", "arguments": {"z": 1, "a": {"y": 2, "b": 3}, "m": "x"}}"#,
                #"{"name": "f", "arguments": "{\"z\": 1, \"a\": {\"y\": 2, \"b\": 3}, \"m\": \"x\"}"}"#,
                #"{"function": {"name": "f", "arguments": {"z": 1, "a": {"y": 2, "b": 3}, "m": "x"}}}"#,
                #"{"name": "f", "arguments": {"z": 1, "a": {"y": 2, "b": 3}, "m": "x", "z": 9}}"#,
            ]
            let ordered = #"{"z":1,"a":{"b":3,"y":2},"m":"x"}"#
            let dictionary: [String: JSONValue] = [
                "z": .int(1), "a": .object(["y": .int(2), "b": .int(3)]), "m": .string("x"),
            ]
            for format in [ToolCallFormat.qwen35, .json] {
                for object in objects {
                    let text = "<tool_call>\n" + object + "\n</tool_call>"
                    func complete() -> ToolCall? {
                        let processor = ToolCallProcessor(format: format, tools: tools)
                        _ = processor.processChunk(text)
                        _ = processor.processEOS()
                        return processor.toolCalls.first
                    }
                    #expect(Self.wire(complete()) == ordered, "\(format) \(object)")
                    #expect(complete()?.function.arguments == dictionary, "\(format) \(object)")
                    ToolParserFixes.$override.withValue(false) {
                        #expect(
                            complete()?.function.argumentPairs == nil,
                            "\(format) \(object): fixes off")
                        #expect(
                            complete()?.function.arguments == dictionary,
                            "\(format) \(object): fixes off")
                    }
                    ToolArgumentOrder.$override.withValue(false) {
                        #expect(
                            complete()?.function.argumentPairs == nil,
                            "\(format) \(object): order off")
                    }
                }
            }
        }

        /// A streamed JSON call exposed only once its arguments are complete
        /// (here: arguments written as a string) leaves in the parsed order,
        /// equal to its completed call byte for byte.
        @Test func aJSONCallExposedWholeLeavesInGenerationOrder() {
            let tools: [[String: any Sendable]] = [
                ["type": "function", "function": ["name": "f"] as [String: any Sendable]]
            ]
            let text = #"<tool_call>{"name": "f", "arguments": "{\"z\": 1, \"a\": 2}"}</tool_call>"#
            for format in [ToolCallFormat.qwen35, .json] {
                let processor = ToolCallProcessor(
                    format: format, tools: tools,
                    streaming: ToolCallStreamingOptions(exposesName: { _ in true }))
                var fragments = ""
                var completed: ToolCall?
                var started = 0
                var whole = 0
                for segment in processor.processChunkSegments(text) + processor.processEOSSegments()
                {
                    switch segment {
                    case .callStarted: started += 1
                    case .callArguments(let piece): fragments += piece
                    case .callCompleted(let call, let remainder):
                        // Nothing streamed: the remainder is the whole arguments text.
                        fragments += remainder
                        completed = call
                    case .call: whole += 1
                    default: break
                    }
                }
                // Exposed by name, completed through the streamer's remainder.
                #expect(started == 1 && whole == 0, "\(format)")
                #expect(completed?.function.argumentPairs?.map(\.name) == ["z", "a"], "\(format)")
                #expect(Self.wire(completed) == #"{"z":1,"a":2}"#, "\(format)")
                #expect(fragments == #"{"z":1,"a":2}"#, "\(format)")
            }
        }

        // MARK: - Marks next to a tag (C3)

        /// A value written without framing newlines that ends in a prepend
        /// mark (U+0600) or holds one before `<`: the mark and the `<` of
        /// `</parameter>` are one `Character`, which hid the close from the
        /// scanner, so the value swallowed the next parameter. Read by scalar,
        /// both parameters come back as written, complete and streamed at
        /// every chunking; off, the earlier reading returns.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func aPrependMarkBeforeACloseTagEndsTheValue(format: ToolCallFormat) {
            for mark in ["\u{0600}", "\u{0605}", "\u{06DD}"] {
                let text =
                    "<tool_call>\n<function=f>\n<parameter=a>x\(mark)</parameter>\n"
                    + "<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>"
                let expected = "{\"a\":\"x\(mark)\",\"n\":7}"
                #expect(
                    Self.wire(Self.run(format, [text], streamed: false).calls.first) == expected,
                    "\(format)")
                if ToolCallStreamingOptions.supports(format) {
                    for chunks in [[text], text.unicodeScalars.map { String($0) }] {
                        let run = Self.run(format, chunks, streamed: true)
                        #expect(run.fragments == [expected], "\(format) \(chunks.count) chunks")
                        #expect(
                            Self.wire(run.calls.first) == expected,
                            "\(format) \(chunks.count) chunks")
                    }
                }
                ToolParserFixes.$override.withValue(false) {
                    #expect(
                        Self.wire(Self.run(format, [text], streamed: false).calls.first)
                            != expected,
                        "\(format): off reads the value past its close")
                }
            }
        }

        /// Whitespace between parameters that carries a combining mark is
        /// skipped with the mark, as it was when the payload was read by
        /// `Character` (the reference ignores text between parameters). After
        /// a `</parameter>`, only ASCII whitespace separates the close from
        /// the next tag (`QwenXMLValueClose`): there a mark makes the
        /// `</parameter>` value text, so this payload is no call; off, it is.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func aMarkOnWhitespaceBetweenParametersIsSkipped(format: ToolCallFormat) {
            let text =
                "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter> \u{0301}<parameter=n>\n7\n</parameter>"
                + "\n \u{0301}\u{0308}</function>\n</tool_call>"
            QwenXMLValueClose.$override.withValue(false) {
                #expect(
                    Self.wire(Self.run(format, [text], streamed: false).calls.first)
                        == #"{"a":"v","n":7}"#, "\(format)")
            }
            QwenXMLValueClose.$override.withValue(true) {
                #expect(Self.run(format, [text], streamed: false).calls.isEmpty, "\(format)")
            }
            // Before the first parameter, a mark on whitespace is skipped as before.
            let first =
                "<tool_call>\n<function=f> \u{0301}<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>"
            #expect(
                Self.wire(Self.run(format, [first], streamed: false).calls.first) == #"{"a":"v"}"#,
                "\(format)")
        }

        /// A prepend mark (U+0600…) right before a frame start (C3) and a
        /// combining mark right after a close tag (C4) form one `Character`
        /// with the tag's `<` or `>`. The frame engine finds tags by scalar,
        /// so both calls are read and the marks stay text, complete and
        /// streamed, in one chunk and at every scalar; off, a call is lost.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron])
        func marksNextToTagsDoNotHideFrames(format: ToolCallFormat) {
            let frame =
                "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>"
            // Text pieces around the frames (joined without them: the visible text).
            let pieces = [
                ["x\u{0600}", " y"],  // C3
                ["x ", "\u{0301}y ", ""],  // C4
                ["\u{06DD}", "\u{0308}\u{0600}", "\u{0301}"],  // both
            ]
            let texts = pieces.map { $0.joined(separator: frame) }
            for (text, piece) in zip(texts, pieces) {
                let calls = piece.count - 1
                let visible = piece.joined()
                let complete = Self.run(format, [text], streamed: false)
                #expect(complete.calls.count == calls, "\(format) \(text.debugDescription)")
                #expect(complete.text == visible, "\(format) \(text.debugDescription)")
                if ToolCallStreamingOptions.supports(format) {
                    for chunks in [[text], text.unicodeScalars.map { String($0) }] {
                        let streamed = Self.run(format, chunks, streamed: true)
                        #expect(streamed.calls.count == calls, "\(format) \(chunks.count) chunks")
                        #expect(streamed.failures == 0, "\(format) \(chunks.count) chunks")
                        #expect(streamed.text == visible, "\(format) \(chunks.count) chunks")
                    }
                }
            }
            ToolParserFixes.$override.withValue(false) {
                // A close followed by a combining mark is missed by .nemotron and .xmlFunction.
                if format != .qwen35 {
                    #expect(
                        Self.run(format, [texts[1]], streamed: false).calls.count < 2,
                        "\(format): off")
                }
            }
        }

        /// The end-of-generation signal `processEOSSegments` documents: the EOS
        /// parse completes a call if and only if its payload closed
        /// (`</function>`, the JSON call object). Every cut of each frame,
        /// complete and streamed (whole and per scalar): a cut at the close or
        /// later, inside the end tag too, returns the call and nothing of its
        /// markup; any earlier cut returns no call, and a bare frame (closed
        /// only by its end tag) none. A value holding the start tag changes
        /// nothing. Off, a cut inside the end tag loses the call on `.qwen35`
        /// and `.xmlFunction`, as does a start tag in a value on `.xmlFunction`.
        @Test(arguments: [ToolCallFormat.qwen35, .xmlFunction, .nemotron, .json])
        func eosCompletesACallIffItsPayloadClosed(format: ToolCallFormat) {
            let xml = Self.frame([("a", "v"), ("n", "7")])
            // A value holding the start tag must not split the frame at the end either.
            let startTagInValue = Self.frame([("a", "x<tool_call>y"), ("n", "7")])
            let json =
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"v\", \"n\": 7}}\n</tool_call>"
            let bare = Self.frame([("a", "v"), ("n", "7")], wrapped: false)
            // Each frame, its payload's close (nil: closed only by its end tag) and its arguments.
            let v = (wire: #"{"a":"v","n":7}"#, decoded: ["a": "v", "n": 7] as NSDictionary)
            let x = (
                wire: #"{"a":"x<tool_call>y","n":7}"#,
                decoded: ["a": "x<tool_call>y", "n": 7] as NSDictionary
            )
            let frames:
                [(text: String, close: String?, arguments: (wire: String, decoded: NSDictionary))] =
                    switch format {
                    case .qwen35:
                        [
                            (xml, "</function>", v), (startTagInValue, "</function>", x),
                            (json, "}}", v),
                        ]
                    case .json: [(json, "}}", v)]
                    default:
                        [
                            (xml, "</function>", v), (startTagInValue, "</function>", x),
                            (bare, nil, v),
                        ]
                    }
            for (text, close, arguments) in frames {
                let scalars = Array(text.unicodeScalars)
                let closeEnd =
                    close.flatMap { text.range(of: $0, options: .backwards) }.map {
                        text.unicodeScalars.distance(
                            from: text.unicodeScalars.startIndex, to: $0.upperBound)
                    } ?? scalars.count
                for cut in 1 ..< scalars.count {
                    var kept = String.UnicodeScalarView()
                    kept.append(contentsOf: scalars[..<cut])
                    let message = "Sure.\n" + String(kept)
                    let calls = cut >= closeEnd ? 1 : 0
                    let label =
                        "\(format) cut \(cut)/\(scalars.count) \(String(kept).suffix(16).debugDescription)"
                    let complete = Self.run(format, [message], streamed: false)
                    #expect(complete.calls.count == calls, "\(label)")
                    if calls == 1 {
                        #expect(Self.wire(complete.calls.first) == arguments.wire, "\(label)")
                        #expect(complete.text == "Sure.\n", "\(label)")
                    }
                    guard ToolCallStreamingOptions.supports(format) else { continue }
                    for chunks in [[message], message.unicodeScalars.map { String($0) }] {
                        let streamed = Self.run(format, chunks, streamed: true)
                        let streamedLabel = "\(label), \(chunks.count) chunks"
                        #expect(streamed.calls.count == calls, "\(streamedLabel)")
                        guard calls == 1 else { continue }
                        #expect(streamed.failures == 0, "\(streamedLabel)")
                        #expect(
                            Self.wire(streamed.calls.first) == arguments.wire, "\(streamedLabel)")
                        #expect(streamed.text == "Sure.\n", "\(streamedLabel)")
                        let fragments = streamed.fragments.first.flatMap {
                            (try? JSONSerialization.jsonObject(with: Data($0.utf8)))
                                as? NSDictionary
                        }
                        #expect(
                            fragments == arguments.decoded,
                            "\(streamedLabel): \(streamed.fragments)")
                    }
                }
            }
            ToolParserFixes.$override.withValue(false) {
                // Off, a cut inside the end tag loses the call (.qwen35, .xmlFunction), and so does a
                // cut after `</function>` in a frame whose value holds the start tag (.xmlFunction).
                if format == .qwen35 || format == .xmlFunction {
                    let cut = "Sure.\n" + String(xml.unicodeScalars.dropLast(4))
                    #expect(
                        Self.run(format, [cut], streamed: false).calls.isEmpty, "\(format): off")
                }
                if format == .xmlFunction {
                    let cut = "Sure.\n" + String(startTagInValue.unicodeScalars.dropLast(12))
                    #expect(
                        Self.run(format, [cut], streamed: false).calls.isEmpty, "\(format): off")
                }
            }
        }

        /// Without streaming, `.json`, `.gemma`, `.gemma4`, `.lfm2`, `.glm4`,
        /// `.minimaxM2`, `.atem`, `.gptOSS` and `.kimiK2` keep the text before a frame
        /// that does not close in the chunk that opens it, as `.nemotron` and
        /// `.xmlFunction` do: split at every scalar of the frame, the call is
        /// read and the text around it stays. Gemma 4 and Qwen3-VL MoE
        /// (`.json`) are served this way. Off, the text was dropped.
        @Test(arguments: [
            ToolCallFormat.json, .gemma, .gemma4, .lfm2, .glm4, .minimaxM2, .atem, .gptOSS, .kimiK2,
        ])
        func keepsTheTextBeforeAnOpenFrame(format: ToolCallFormat) {
            let frame =
                switch format {
                case .json:
                    "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"v\"}}\n</tool_call>"
                case .lfm2: "<|tool_call_start|>[f(a=\"v\")]<|tool_call_end|>"
                case .glm4: "<tool_call>f<arg_key>a</arg_key><arg_value>v</arg_value></tool_call>"
                case .minimaxM2:
                    "<minimax:tool_call><invoke name=\"f\"><parameter name=\"a\">v</parameter></invoke></minimax:tool_call>"
                case .atem:
                    "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"a\">v</atem:parameter>"
                        + "</atem:invoke></atem:function_calls>"
                case .gptOSS:
                    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"v\"}}</tool_call>"
                case .kimiK2:
                    "<|tool_calls_section_begin|>functions.f:0<|tool_call_argument_begin|>{\"a\": \"v\"}"
                        + "<|tool_calls_section_end|>"
                default: "<|tool_call>call:f{a:<|\"|>v<|\"|>}<tool_call|>"
                }
            let scalars = Array(frame.unicodeScalars)
            for split in 1 ..< scalars.count {
                var head = String.UnicodeScalarView()
                head.append(contentsOf: scalars[..<split])
                var tail = String.UnicodeScalarView()
                tail.append(contentsOf: scalars[split...])
                let result = Self.run(
                    format, ["Sure. " + String(head), String(tail) + " Done."], streamed: false)
                #expect(result.calls.count == 1, "\(format) split \(split)")
                #expect(Self.wire(result.calls.first) == #"{"a":"v"}"#, "\(format) split \(split)")
                #expect(
                    result.text == "Sure.  Done.",
                    "\(format) split \(split): \(result.text.debugDescription)")
            }
            ToolParserFixes.$override.withValue(false) {
                // Split inside the frame past its start tag (a held partial start tag keeps the
                // text): the call is read, the text lost.
                let split = frame.index(frame.startIndex, offsetBy: 34)
                let result = Self.run(
                    format, ["Sure. " + frame[..<split], frame[split...] + " Done."],
                    streamed: false)
                #expect(result.calls.count == 1, "\(format): off")
                // LFM2 (#304) came after the fix: its frames keep the text either way.
                let expected = format == .lfm2 ? "Sure.  Done." : " Done."
                #expect(result.text == expected, "\(format): off \(result.text.debugDescription)")
            }
        }

        @Test func theSwitchReadsTheOffWords() {
            #expect(ToolParserFixes.enabled(in: [:]))
            for off in ["0", "false", " OFF ", "no"] {
                #expect(!ToolParserFixes.enabled(in: [ToolParserFixes.environmentKey: off]))
            }
            #expect(ToolParserFixes.enabled(in: [ToolParserFixes.environmentKey: "1"]))
        }
    }
}
