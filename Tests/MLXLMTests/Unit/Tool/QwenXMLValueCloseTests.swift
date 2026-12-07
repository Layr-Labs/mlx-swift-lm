// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// `QwenXMLValueClose` (F31): a Qwen XML value ends at the first
    /// `</parameter>` followed by optional ASCII whitespace and `<parameter=`
    /// or `</function>`; with `DARKBLOOM_QWEN_VALUE_CLOSE=0`, at the first
    /// `</parameter>`.
    @Suite
    struct QwenXMLValueCloseTests {

        private static func object(_ properties: [String: String]) -> [String: any Sendable] {
            [
                "type": "object",
                "properties": properties.mapValues { ["type": $0] as [String: any Sendable] }
                    as [String: any Sendable],
            ]
        }

        private static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "add_note",
                    "parameters": object(["note": "string", "ticket_id": "integer"]),
                ] as [String: any Sendable],
            ],
            [
                "type": "function",
                "function": [
                    "name": "f",
                    "parameters": object([
                        "a": "string", "b": "string", "n": "integer", "o": "object",
                    ]),
                ] as [String: any Sendable],
            ],
        ]

        private static let formats: [ToolCallFormat] = [.qwen35, .xmlFunction, .nemotron]

        /// QUAL's repro (fuzz v3 `vw20261204-xmlclose`): the model writes the
        /// template's frame around a note that holds the close literal.
        private static let repro =
            "<tool_call>\n<function=add_note>\n<parameter=note>\nuse </parameter> to close a parameter\n</parameter>\n<parameter=ticket_id>\n42\n</parameter>\n</function>\n</tool_call>"

        /// The template's frame for `f` (`<parameter=K>\nV\n</parameter>\n`).
        private static func frame(_ parameters: [(String, String)]) -> String {
            "<tool_call>\n<function=f>\n"
                + parameters.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
                + "</function>\n</tool_call>"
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

        private static func wires(_ calls: [ToolCall]) -> [String] {
            calls.map { "\($0.function.name) \(wire($0) ?? "?")" }
        }

        private static func scalarChunks(_ text: String, cuts: [Int]) -> [String] {
            let scalars = Array(text.unicodeScalars)
            var chunks: [String] = []
            var start = 0
            for cut in cuts.sorted() + [scalars.count] where cut >= start {
                chunks.append(String(String.UnicodeScalarView(scalars[start ..< cut])))
                start = cut
            }
            return chunks
        }

        /// Every two-way cut, one scalar a chunk, and seeded random chunkings.
        private static func chunkings(_ text: String, seed: UInt64) -> [[String]] {
            let count = text.unicodeScalars.count
            var result = (0 ... count).map { scalarChunks(text, cuts: [$0]) }
            result.append(text.unicodeScalars.map { String($0) })
            var random = Generator(seed: seed)
            for _ in 0 ..< 40 {
                let cuts = (0 ..< Int.random(in: 1 ... 8, using: &random)).map { _ in
                    Int.random(in: 0 ... count, using: &random)
                }
                result.append(scalarChunks(text, cuts: cuts))
            }
            return result
        }

        private struct Generator: RandomNumberGenerator {
            var state: UInt64
            init(seed: UInt64) { state = seed }
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }

        /// The complete parse, and the same text streamed under every
        /// chunking: the same calls and text, and fragments that are exactly
        /// each call's arguments.
        private static func expectStreamMatchesComplete(
            _ format: ToolCallFormat, _ text: String, seed: UInt64,
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            let complete = run(format, [text], streamed: false)
            guard ToolCallStreamingOptions.supports(format) else { return }
            for chunks in chunkings(text, seed: seed) {
                let streamed = run(format, chunks, streamed: true)
                #expect(
                    wires(streamed.calls) == wires(complete.calls), "\(format) \(chunks)",
                    sourceLocation: sourceLocation)
                // A streamed call that fails is reported as failed rather
                // than returned as text.
                #expect(
                    streamed.text == complete.text
                        || (complete.calls.isEmpty && streamed.failures > 0),
                    "\(format) \(chunks)", sourceLocation: sourceLocation)
                if !complete.calls.isEmpty {
                    #expect(
                        streamed.failures == 0, "\(format) \(chunks)",
                        sourceLocation: sourceLocation)
                    #expect(
                        streamed.fragments == complete.calls.compactMap(wire),
                        "\(format) \(chunks)",
                        sourceLocation: sourceLocation)
                }
            }
        }

        // MARK: - The switch

        @Test func theSwitchReadsItsKey() {
            #expect(QwenXMLValueClose.environmentKey == "DARKBLOOM_QWEN_VALUE_CLOSE")
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(
                    !QwenXMLValueClose.enabled(in: [QwenXMLValueClose.environmentKey: off]),
                    "\(off)")
            }
            for on in ["1", "on", "true", ""] {
                #expect(
                    QwenXMLValueClose.enabled(in: [QwenXMLValueClose.environmentKey: on]), "\(on)")
            }
            #expect(QwenXMLValueClose.enabled(in: [:]))
            QwenXMLValueClose.$override.withValue(false) { #expect(!QwenXMLValueClose.isEnabled) }
            QwenXMLValueClose.$override.withValue(true) { #expect(QwenXMLValueClose.isEnabled) }
        }

        // MARK: - QUAL's repro

        @Test(arguments: formats)
        func qualsReproReadsTheWholeNote(format: ToolCallFormat) {
            let complete = Self.run(format, [Self.repro], streamed: false)
            #expect(complete.text == "", "\(format)")
            #expect(complete.calls.count == 1, "\(format)")
            #expect(
                Self.wire(complete.calls.first)
                    == #"{"note":"use </parameter> to close a parameter","ticket_id":42}"#,
                "\(format)")
            Self.expectStreamMatchesComplete(format, Self.repro, seed: 31)
        }

        @Test(arguments: formats)
        func switchedOffTheReproFailsAsBefore(format: ToolCallFormat) {
            QwenXMLValueClose.$override.withValue(false) {
                let complete = Self.run(format, [Self.repro], streamed: false)
                #expect(complete.calls.isEmpty, "\(format)")
                #expect(complete.text.contains("use </parameter> to close"), "\(format)")
            }
        }

        // MARK: - Continuations

        /// Each continuation after each separator closes, compact frames
        /// included, and reads as it did with the switch off.
        @Test(arguments: formats)
        func eachContinuationClosesAfterAnyASCIISeparator(format: ToolCallFormat) {
            for separator in ["", "\n", " ", "\t", "\r", "\r\n", "\n\n", " \t\r\n ", "\n\n\n"] {
                for lead in ["", "\n"] {
                    let text =
                        "<tool_call>\n<function=f>\n<parameter=a>" + lead + "v" + lead
                        + "</parameter>"
                        + separator + "<parameter=n>" + lead + "1" + lead + "</parameter>"
                        + separator
                        + "</function>\n</tool_call>"
                    let on = Self.run(format, [text], streamed: false)
                    #expect(
                        on.calls.first?.function.arguments == ["a": .string("v"), "n": .int(1)],
                        "\(format) \(text.debugDescription)")
                    let off = QwenXMLValueClose.$override.withValue(false) {
                        Self.run(format, [text], streamed: false)
                    }
                    #expect(
                        Self.wires(on.calls) == Self.wires(off.calls),
                        "\(format) \(text.debugDescription)")
                    #expect(on.text == off.text, "\(format) \(text.debugDescription)")
                }
            }
            Self.expectStreamMatchesComplete(
                format,
                "<tool_call><function=f><parameter=a>v</parameter> \t<parameter=n>1</parameter>\r\n</function></tool_call>",
                seed: 1)
        }

        // MARK: - In-value closes

        static let inValueTexts = [
            "use </parameter> to close a parameter",
            "</parameter>x",
            "a</parameter>\nb",
            "a </parameter>\t\n b",
            "a\n</parameter>\nb",
            "a\n</parameter>\n\nnot a tag",
            "a</parameter><b>bold</b>",
            "a</parameter><parameter>b",
            "a</parameter></parameterx",
            "a</parameter></func",
            "a</parameter> </functions>",
            "a</parameter> x <tool b",
            "a</parameter>\u{A0}b",
            "</parameter></parameter> x",
            "</parameter>",
            "x</parameter>",
            "close with </parameter>",
            "two </parameter> closes </parameter> here",
        ]

        /// An in-value `</parameter>` followed by anything but optional
        /// whitespace and a tag is value text, before another parameter and
        /// before the function close, and so is a value ending in the literal.
        @Test(arguments: formats)
        func anInValueCloseIsValueText(format: ToolCallFormat) {
            for (index, value) in Self.inValueTexts.enumerated() {
                for text in [
                    Self.frame([("a", value), ("n", "7")]),
                    Self.frame([("n", "7"), ("a", value)]),
                    Self.frame([("a", value), ("b", value)]),
                ] {
                    let complete = Self.run(format, [text], streamed: false)
                    #expect(complete.calls.count == 1, "\(format) \(text.debugDescription)")
                    #expect(complete.text == "", "\(format) \(text.debugDescription)")
                    #expect(
                        complete.calls.first?.function.arguments["a"] == .string(value),
                        "\(format) \(text.debugDescription)")
                    Self.expectStreamMatchesComplete(format, text, seed: UInt64(index))
                }
            }
        }

        /// A JSON value holding the literal in a string reads too.
        @Test(arguments: formats)
        func aJSONValueMayHoldTheLiteral(format: ToolCallFormat) {
            let text = Self.frame([("o", #"{"k": "x </parameter> y"}"#), ("a", "v")])
            let complete = Self.run(format, [text], streamed: false)
            #expect(
                complete.calls.first?.function.arguments["o"]
                    == .object(["k": .string("x </parameter> y")]))
            #expect(complete.calls.first?.function.arguments["a"] == .string("v"))
            Self.expectStreamMatchesComplete(format, text, seed: 5)
        }

        // MARK: - Pinned limitation and the ASCII rule

        /// Accepted limitation: an in-value `</parameter>` followed by
        /// optional whitespace and `<parameter=` or `</function>` closes.
        @Test(arguments: formats)
        func anInValueCloseBeforeATagStillCloses(format: ToolCallFormat) {
            // Splits into two parameters.
            let split = Self.frame([("a", "x</parameter> <parameter=b>y")])
            let call = Self.run(format, [split], streamed: false).calls.first
            #expect(
                call?.function.arguments == ["a": .string("x"), "b": .string("y")], "\(format)")
            Self.expectStreamMatchesComplete(format, split, seed: 11)
            // Ends the function early: the rest is no payload, so no call.
            let early = Self.frame([("a", "x</parameter>\n</function> more")])
            #expect(Self.run(format, [early], streamed: false).calls.isEmpty, "\(format)")
            // `.qwen35`'s frame scanner also ends the frame at a close
            // followed by optional whitespace and the end tag, where a frame
            // missing its `</function>` ended before: no call.
            let frameEnd = Self.frame([("a", "x</parameter>\n</tool_call> more")])
            if format == .qwen35 {
                #expect(Self.run(format, [frameEnd], streamed: false).calls.isEmpty)
            }
        }

        /// Only space, tab, line feed and carriage return separate a close
        /// from its tag. Any other whitespace makes the `</parameter>` value
        /// text, the one change for a payload that read before.
        @Test(arguments: formats)
        func onlyASCIIWhitespaceSeparatesACloseFromItsTag(format: ToolCallFormat) {
            for separator in [
                "\u{A0}", "\u{0B}", "\u{0C}", "\u{85}", "\u{2028}", "\u{3000}", " \u{301}",
            ] {
                let text =
                    "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>" + separator
                    + "<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
                let on = Self.run(format, [text], streamed: false).calls.first
                #expect(
                    on?.function.arguments
                        == ["a": .string("v\n</parameter>" + separator + "<parameter=n>\n1")],
                    "\(format) \(separator.unicodeScalars.map(\.value))")
                let off = QwenXMLValueClose.$override.withValue(false) {
                    Self.run(format, [text], streamed: false).calls.first
                }
                #expect(
                    off?.function.arguments == ["a": .string("v"), "n": .int(1)], "\(format) off")
                if separator == "\u{A0}" {
                    Self.expectStreamMatchesComplete(format, text, seed: 13)
                }
            }
        }

        // MARK: - Every payload that read before

        /// Seeded payloads in every shape that read before (compact and
        /// sloppy frames, ASCII separators, values without the literal) read
        /// the same on and off, complete and streamed.
        @Test(arguments: formats)
        func everyPayloadThatReadBeforeReadsTheSame(format: ToolCallFormat) {
            let values = [
                "v", "", "\n", "a b", "<", "</", "<parameter", "</function", "</parameter",
                "<b>x</b>", "x\r", "line\nline", "  padded  ", "</tool_call", "<function=g>",
                "\u{301}", "\u{A0}", "</parameter >",
            ]
            let separators = ["", "\n", " ", "\t", "\r\n", "\n\n", " \n"]
            var random = Generator(seed: 0xF31)
            for index in 0 ..< 400 {
                let keys = ["a", "b", "n"].shuffled(using: &random).prefix(
                    Int.random(in: 0 ... 3, using: &random))
                let lead = Bool.random(using: &random) ? "\n" : ""
                var body = "<function=f>" + (separators.randomElement(using: &random) ?? "")
                for key in keys {
                    let value =
                        key == "n"
                        ? "\(Int.random(in: 0 ... 99, using: &random))"
                        : values.randomElement(using: &random)!
                    body += "<parameter=\(key)>" + lead + value + lead + "</parameter>"
                    body += separators.randomElement(using: &random)!
                }
                let text =
                    "<tool_call>" + (separators.randomElement(using: &random) ?? "") + body
                    + "</function>"
                    + (separators.randomElement(using: &random) ?? "") + "</tool_call>"
                let on = Self.run(format, [text], streamed: false)
                let off = QwenXMLValueClose.$override.withValue(false) {
                    Self.run(format, [text], streamed: false)
                }
                #expect(
                    Self.wires(on.calls) == Self.wires(off.calls),
                    "\(format) \(index) \(text.debugDescription)")
                #expect(on.text == off.text, "\(format) \(index) \(text.debugDescription)")
                if index % 20 == 0 {
                    Self.expectStreamMatchesComplete(format, text, seed: UInt64(index))
                }
            }
        }

        // MARK: - Streaming holds back while undecided

        @Test func theStreamerHoldsTheValueWhileACloseIsUndecided() {
            var streamer = Qwen35ArgumentStreamer(tools: Self.tools)
            var out = streamer.append("<function=add_note>\n<parameter=note>\nuse ")
            #expect(out == #"{"note":"use "#)
            out = streamer.append("</parameter>")
            #expect(out == "")
            out = streamer.append(" \n\t")
            #expect(out == "")
            out = streamer.append("<param")
            #expect(out == "")
            // `<paramx` is no tag: everything held is value text.
            out = streamer.append("x")
            #expect(out == #"</parameter> \n\t<paramx"#)
            out = streamer.append("\n</parameter>\n<parameter")
            #expect(out == "")
            out = streamer.append("=")
            #expect(out == "\"")
            out = streamer.append("ticket_id>\n42\n</parameter>\n</function>")
            #expect(out == #","ticket_id":42"#)
        }

        // MARK: - End of generation

        /// The decoded arguments a streamed call exposed, with the object closed.
        private static func exposedObject(_ fragments: [String]) -> NSDictionary? {
            guard let fragment = fragments.last else { return nil }
            return (try? JSONSerialization.jsonObject(with: Data((fragment + "}").utf8)))
                as? NSDictionary
        }

        /// The end of generation (a length cut, or EOS) decides a held close:
        /// followed by nothing but ASCII whitespace, it closes the value, as
        /// the complete reading of a final text does and as before the rule.
        /// A close that is value text, or one before a partial tag, leaves the
        /// value open. Neither is a call: the frame never closed.
        @Test func theEndOfGenerationDecidesAHeldClose() {
            let open = "<tool_call>\n<function=f>\n<parameter=a>\nfib.py\n</parameter>"
            let path: NSDictionary = ["a": "fib.py"]
            let both: NSDictionary = ["a": "fib.py", "n": 3]
            let cuts: [(String, NSDictionary)] = [
                (open + "\n", path), (open, path), (open + " \t\r\n", path),
                (open + "\n<parameter=n>\n3\n</parameter>\n", both), (open + "\n</tool_", path),
            ]
            for (cut, expected) in cuts {
                for chunks in Self.chunkings(cut, seed: 61) {
                    let run = Self.run(.qwen35, chunks, streamed: true)
                    #expect(
                        run.calls.isEmpty && run.failures == 1, "\(cut.debugDescription) \(chunks)")
                    #expect(
                        Self.exposedObject(run.fragments) == expected,
                        "\(cut.debugDescription) \(chunks)")
                }
                QwenXMLValueClose.$override.withValue(false) {
                    let off = Self.run(.qwen35, [cut], streamed: true)
                    #expect(
                        Self.exposedObject(off.fragments) == expected, "off \(cut.debugDescription)"
                    )
                }
            }
            // A stray close followed by text stays value text: the value, and
            // the call, stay open at the end (unterminated).
            let stray = "<tool_call>\n<function=f>\n<parameter=a>\nuse </parameter> to"
            for chunks in Self.chunkings(stray, seed: 62) {
                let run = Self.run(.qwen35, chunks, streamed: true)
                #expect(run.calls.isEmpty && run.failures == 1, "\(chunks)")
                #expect(run.fragments == [#"{"a":"use </parameter> to"#], "\(chunks)")
            }
            // Off, the first close ended the value there.
            QwenXMLValueClose.$override.withValue(false) {
                #expect(Self.run(.qwen35, [stray], streamed: true).fragments == [#"{"a":"use ""#])
            }
            // A partial tag after the close is undecided: the value stays open.
            let partial = open + "\n<param"
            #expect(Self.run(.qwen35, [partial], streamed: true).fragments == [#"{"a":"fib.py"#])
            // The streamer alone, and a complete call cut inside its end tag.
            var streamer = Qwen35ArgumentStreamer(tools: Self.tools)
            let held = streamer.append("<function=f>\n<parameter=a>\nx\n</parameter>\n")
            #expect(held == #"{"a":"x"#)
            #expect(streamer.finish() == "\"")
            #expect(streamer.finish() == "")
            let complete = Self.frame([("a", "x")])
            let cutInEnd = String(complete.dropLast(3))
            let run = Self.run(.qwen35, [cutInEnd], streamed: true)
            #expect(Self.wires(run.calls) == [#"f {"a":"x"}"#])
            #expect(run.fragments == [#"{"a":"x"}"#])
        }

        // MARK: - Frame scanner

        @Test func theFrameScannerEndsTheFrameWhereTheParserEndsItsValues() {
            let start = "<tool_call>"
            let end = "</tool_call>"
            func endOffset(_ text: String, valueClose: Bool? = nil) -> Int? {
                let range =
                    valueClose.map {
                        Qwen35ToolFrameScanner.endRange(
                            in: text, startTag: start, endTag: end, valueClose: $0)
                    } ?? Qwen35ToolFrameScanner.endRange(in: text, startTag: start, endTag: end)
                return range.map {
                    text.unicodeScalars.distance(from: text.startIndex, to: $0.upperBound)
                }
            }
            // In a value, the frame's tags are data (opaque framing)...
            let opaque =
                "<tool_call>\n<function=f>\n<parameter=a>\nsee <tool_call>x</tool_call> here\n</parameter>\n</function>\n</tool_call>"
            #expect(endOffset(opaque) == opaque.unicodeScalars.count)
            #expect(endOffset(opaque, valueClose: false) == opaque.unicodeScalars.count)
            // ...but past a stray `</parameter>` the end tag ends the frame,
            // where the value had ended before (off).
            let stray =
                "<tool_call>\n<function=f>\n<parameter=a>\nsee </parameter> then </tool_call>"
            let inValue = stray + " here\n</parameter>\n</function>\n</tool_call>"
            #expect(endOffset(inValue) == stray.unicodeScalars.count)
            #expect(endOffset(inValue, valueClose: false) == stray.unicodeScalars.count)
            // A start tag there ends the frame just before itself: an empty
            // range where the next frame starts.
            let broken = "<tool_call>\n<function=f>\n<parameter=a>\nsee </parameter> then\n"
            let next =
                "<tool_call>\n<function=f>\n<parameter=a>\nw\n</parameter>\n</function>\n</tool_call>"
            let range = Qwen35ToolFrameScanner.endRange(
                in: broken + next, startTag: start, endTag: end)
            #expect(
                range.map {
                    (broken + next).unicodeScalars.distance(
                        from: (broken + next).startIndex, to: $0.lowerBound)
                } == broken.unicodeScalars.count)
            #expect(range?.isEmpty == true)
            // Off, the start tag is data: the frame ends at the next frame's end tag.
            #expect(
                endOffset(broken + next, valueClose: false) == (broken + next).unicodeScalars.count)
            // A frame missing `</function>` ends at its end tag, as before.
            let noFunctionClose =
                "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>\n</tool_call>"
            #expect(endOffset(noFunctionClose + " tail") == noFunctionClose.unicodeScalars.count)
            #expect(
                endOffset(noFunctionClose + " tail", valueClose: false)
                    == noFunctionClose.unicodeScalars.count)
            // Compact and template frames end at their end tag.
            for frame in [
                "<tool_call><function=f><parameter=a>v</parameter><parameter=b>w</parameter></function></tool_call>",
                Self.repro,
            ] {
                #expect(endOffset(frame + "\nafter") == frame.unicodeScalars.count)
            }
            // The lexer state stays bounded over a long value of in-value closes.
            var scanner = Qwen35ToolFrameScanner()
            for scalar in "<function=f><parameter=a>".unicodeScalars { _ = scanner.consume(scalar) }
            for _ in 0 ..< 2000 {
                for scalar in "x </parameter> \t</tool_ca y ".unicodeScalars {
                    let completed = scanner.consume(scalar)
                    #expect(!completed)
                }
                #expect(scanner.bufferedCharacterCount <= 13)
            }
            for scalar in "\n</parameter>\n</function>\n".unicodeScalars {
                let completed = scanner.consume(scalar)
                #expect(!completed)
            }
            let close = Array(end.unicodeScalars)
            for (i, scalar) in close.enumerated() {
                let completed = scanner.consume(scalar)
                #expect(completed == (i == close.count - 1))
            }
        }

        /// Past a stray `</parameter>`, the frame's own tags end a `.qwen35`
        /// frame: a broken call fails where it did before, and the call after
        /// it is read on its own, complete and streamed.
        @Test func aBrokenFrameDoesNotSwallowTheCallAfterIt() {
            let second = Self.frame([("a", "w")])
            let brokenAtEnd =
                "<tool_call>\n<function=f>\n<parameter=a>\nParis\n</parameter>\noops</function>\n</tool_call>"
            let brokenAtStart =
                "<tool_call>\n<function=f>\n<parameter=a>\nParis\n</parameter>\noops\n"
            // Off reads the end-tag case the same; the start-tag case is new.
            for (broken, settings) in [(brokenAtEnd, [true, false]), (brokenAtStart, [true])] {
                let text = "Before " + broken + "\n" + second + " after"
                for valueClose in settings {
                    QwenXMLValueClose.$override.withValue(valueClose) {
                        let complete = Self.run(.qwen35, [text], streamed: false)
                        #expect(Self.wires(complete.calls) == [#"f {"a":"w"}"#], "\(valueClose)")
                        #expect(complete.text.hasPrefix("Before " + broken), "\(valueClose)")
                        #expect(complete.text.hasSuffix(" after"), "\(valueClose)")
                        #expect(!complete.text.contains("\nw\n"), "\(valueClose)")
                        for chunks in Self.chunkings(text, seed: 52) {
                            let streamed = Self.run(.qwen35, chunks, streamed: true)
                            #expect(
                                Self.wires(streamed.calls) == Self.wires(complete.calls),
                                "\(valueClose) \(chunks)")
                            #expect(streamed.failures == 1, "\(valueClose) \(chunks)")
                            #expect(
                                streamed.fragments.last == #"{"a":"w"}"#, "\(valueClose) \(chunks)")
                        }
                    }
                }
            }
            // Off, a start tag past the stray close was data: the next call
            // went into the broken frame.
            QwenXMLValueClose.$override.withValue(false) {
                #expect(Self.run(.qwen35, [brokenAtStart + second], streamed: false).calls.isEmpty)
            }
            // Before a stray close, both tags in a value stay data.
            let opaque = Self.frame([("a", "x <tool_call>data</tool_call> y"), ("b", "w")])
            let call = Self.run(.qwen35, [opaque], streamed: false).calls.first
            #expect(call?.function.arguments["a"] == .string("x <tool_call>data</tool_call> y"))
            Self.expectStreamMatchesComplete(.qwen35, opaque, seed: 53)
            // The direct parser walks both frames too.
            let parser = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            for broken in [brokenAtEnd, brokenAtStart] {
                let calls = parser.parseEOS(broken + "\n" + second, tools: Self.tools)
                #expect(calls.map { Self.wire($0) } == [#"{"a":"w"}"#])
            }
        }

        @Test func mimoKeepsItsFirstCloseReading() {
            let parser = MiMoV2ToolCallParser()
            let tools: [[String: any Sendable]] = [
                [
                    "type": "function",
                    "function": [
                        "name": "add_note",
                        "parameters": Self.object(["note": "string", "ticket_id": "string"]),
                    ] as [String: any Sendable],
                ]
            ]
            for text in [
                Self.repro,
                "<tool_call>\n<function=add_note>\n<parameter=note>\nhi\n</parameter>\n</function>\n</tool_call>",
                "<tool_call><function=add_note><parameter=note>a </parameter> b</parameter></function></tool_call>",
            ] {
                let on = parser.parse(content: text, tools: tools).map { Self.wires([$0]) }
                let off = QwenXMLValueClose.$override.withValue(false) {
                    parser.parse(content: text, tools: tools).map { Self.wires([$0]) }
                }
                #expect(on == off, "\(text.debugDescription)")
            }
            #expect(parser.parse(content: Self.repro, tools: tools) == nil)
        }

        // MARK: - Direct parsers, end of stream

        @Test func directParsersAndEndOfStreamRepairFollowTheRule() {
            let qwen = Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
            #expect(
                qwen.parse(content: Self.repro, tools: Self.tools)?.function.arguments["note"]
                    == .string("use </parameter> to close a parameter"))
            let second = Self.frame([("a", "w")])
            let calls = qwen.parseEOS(Self.repro + "\n" + second, tools: Self.tools)
            #expect(calls.map(\.function.name) == ["add_note", "f"])
            let xml = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
            #expect(
                xml.parse(content: Self.repro, tools: Self.tools)?.function.arguments["note"]
                    == .string("use </parameter> to close a parameter"))

            // End-of-stream repair: the last parameter of a call missing its
            // `</function>` closes before nothing but whitespace.
            let missing = "<function=f>\n<parameter=a>\nuse </parameter> x\n</parameter>\n"
            #expect(
                QwenXMLPayloadScanner.parseCanonical(
                    missing[...], tools: Self.tools, allowMissingFunctionClose: true)?
                    .function.arguments["a"] == .string("use </parameter> x"))
            #expect(QwenXMLPayloadScanner.parseCanonical(missing[...], tools: Self.tools) == nil)
            // An in-value close followed by text, then the end: no close.
            let open = "<function=f>\n<parameter=a>\nuse </parameter> x"
            #expect(
                QwenXMLPayloadScanner.parseCanonical(
                    open[...], tools: Self.tools, allowMissingFunctionClose: true)
                    == nil)
            // Undecided at the end of a partial buffer: more input needed.
            for partial in [
                "<function=f>\n<parameter=a>\nv\n</parameter>",
                "<function=f>\n<parameter=a>\nv\n</parameter>\n",
                "<function=f>\n<parameter=a>\nv\n</parameter>\n<param",
                "<function=f>\n<parameter=a>\nv</parameter></fun",
            ] {
                guard case .needMore = QwenXMLPayloadScanner.scan(partial[...]) else {
                    Issue.record("\(partial.debugDescription) is decided")
                    continue
                }
            }
        }
    }
}
