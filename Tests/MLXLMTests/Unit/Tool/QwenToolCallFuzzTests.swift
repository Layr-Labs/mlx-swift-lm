// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon
import Testing

extension UnitTests {

    /// Seeded, model-free fuzz of the Qwen XML tool-call path: Qwen 3.5/3.6 and
    /// Qwen4 (`.qwen35`, XML and the framed JSON dialect), Qwen3-Next
    /// (`.xmlFunction`) and Nemotron (`.nemotron`, framed or bare
    /// `<function=`).
    ///
    /// Each case draws tool schemas and conforming calls (`ToolCallFuzz`),
    /// writes one message with one to three calls and prose around them, and
    /// feeds it in chunks split at random Unicode scalars. The ground truth is
    /// the generated call, not another code path:
    ///
    /// - the format's parser reads every frame back to its call;
    /// - the complete-call path returns every call, in order, value-equal;
    /// - the streaming path exposes the same calls: each call's fragments
    ///   concatenate to a JSON object value-equal to the generated arguments
    ///   and to the completed call, every exposed call completes, nothing
    ///   fails, nothing is lost or repeated, and the prose survives;
    /// - fragments concatenate byte for byte to the arguments string the
    ///   server sends for the completed call (when the generation order is
    ///   already key-sorted, so F7 cannot account for a difference);
    /// - argument ORDER is checked apart from value equality: streamed
    ///   members leave in generation order, and the complete path keeps it
    ///   (known issue F7 until pair-aware parsing lands);
    /// - malformed frames (truncated, undeclared tool, extra or repeated
    ///   parameter, unclosed parameter) never crash, never become a call
    ///   with other arguments, and leave the calls around them intact.
    ///
    /// Confirmed defects are known issues (`ToolCallFuzz.KnownIssue`), each
    /// attributed precisely so that any other failure still fails the suite:
    /// a chunking defect by re-running the case with the triggering chunk
    /// boundaries changed (the failure must go away), a text defect by its
    /// exact trigger in the case. Each finding names its kind, its known issue
    /// if any, the case seed and the command that replays it.
    ///
    /// Swift strings cannot split a UTF-8 sequence; splits fall between
    /// scalars, which still separates CRLF pairs, combining marks and emoji
    /// sequences from their neighbours. See `ToolCallFuzz` for the
    /// environment variables (iterations, seed, replay of one case).
    @Suite
    struct QwenToolCallFuzzTests {
        typealias Fuzz = ToolCallFuzz

        enum Format: String, CaseIterable, Sendable, CustomTestStringConvertible {
            case qwen35
            case xmlFunction
            case nemotron

            var toolFormat: ToolCallFormat {
                switch self {
                case .qwen35: .qwen35
                case .xmlFunction: .xmlFunction
                case .nemotron: .nemotron
                }
            }

            var dialects: [Fuzz.Dialect] {
                switch self {
                case .qwen35: [.taggedXML, .taggedXML, .taggedXML, .taggedJSON]
                case .xmlFunction: [.taggedXML]
                case .nemotron: [.taggedXML, .bareXML]
                }
            }

            var streams: Bool { ToolCallStreamingOptions.supports(toolFormat) }
            /// Ends a frame at the first textual close tag, not structurally.
            var closesAtFirstTag: Bool { self != .qwen35 }
            var testDescription: String { rawValue }

            static var streamingCases: [Format] { allCases.filter { $0.streams } }

            func makeCase(_ index: Int) -> Fuzz.Case {
                Fuzz.makeCase(
                    format: rawValue, stream: Format.allCases.firstIndex(of: self)!, index: index,
                    dialects: dialects)
            }
        }

        // MARK: - Runs

        struct Streamed {
            struct Call {
                let name: String
                var arguments: String
                var completed: ToolCall?
                var failure: ToolCallStreamFailure?
                /// Exposed while generated (`callStarted`), not delivered whole.
                let exposed: Bool
            }

            var segments: [ToolCallStreamSegment] = []

            var text: String {
                segments.reduce(into: "") { text, segment in
                    if case .text(let piece) = segment { text += piece }
                }
            }

            var failures: [ToolCallStreamFailure] {
                segments.compactMap { segment in
                    if case .callFailed(let failure) = segment { return failure }
                    return nil
                }
            }

            /// Each call as a client rebuilds it: name from the start,
            /// arguments concatenated.
            var calls: [Call] {
                var calls: [Call] = []
                for segment in segments {
                    switch segment {
                    case .callStarted(let name):
                        calls.append(Call(name: name, arguments: "", exposed: true))
                    case .callArguments(let fragment):
                        if !calls.isEmpty { calls[calls.count - 1].arguments += fragment }
                    case .callCompleted(let call, let remainder):
                        if !calls.isEmpty {
                            calls[calls.count - 1].arguments += remainder
                            calls[calls.count - 1].completed = call
                        }
                    case .callFailed(let failure):
                        if !calls.isEmpty { calls[calls.count - 1].failure = failure }
                    case .call(let call):
                        calls.append(
                            Call(
                                name: call.function.name, arguments: Fuzz.transported(call),
                                completed: call, exposed: false))
                    case .text:
                        break
                    }
                }
                return calls
            }

            /// Every exposed call is closed by exactly one completion or
            /// failure before anything else is emitted.
            var structuralError: String? {
                var open = false
                for (index, segment) in segments.enumerated() {
                    switch segment {
                    case .callStarted:
                        if open { return "segment \(index): a call started inside another" }
                        open = true
                    case .callArguments:
                        if !open { return "segment \(index): arguments outside a call" }
                    case .callCompleted, .callFailed:
                        if !open {
                            return "segment \(index): a completion or failure outside a call"
                        }
                        open = false
                    case .call:
                        if open { return "segment \(index): a whole call inside an exposed one" }
                    case .text:
                        if open { return "segment \(index): text inside an exposed call" }
                    }
                }
                return open ? "the last exposed call never completed or failed" : nil
            }
        }

        static func complete(_ c: Fuzz.Case, format: Format) -> (calls: [ToolCall], text: String) {
            let processor = ToolCallProcessor(format: format.toolFormat, tools: c.declarations)
            var text = ""
            for chunk in c.chunks { text += processor.processChunk(chunk) ?? "" }
            text += processor.processEOS(returnBufferedText: true) ?? ""
            return (processor.toolCalls, text)
        }

        static func stream(_ c: Fuzz.Case, format: Format) -> Streamed {
            let names = c.toolNames
            let processor = ToolCallProcessor(
                format: format.toolFormat, tools: c.declarations,
                streaming: ToolCallStreamingOptions(exposesName: { names.contains($0) }))
            var run = Streamed()
            for chunk in c.chunks { run.segments += processor.processChunkSegments(chunk) }
            run.segments += processor.processEOSSegments()
            return run
        }

        // MARK: - Known issues

        /// Which known issues still reproduce, per format (informational: a
        /// fixed one stops covering fuzz failures by itself).
        @Test func knownIssuesThatStillReproduce() {
            for format in Format.allCases {
                let present = Fuzz.KnownIssue.all.filter { $0.isPresent(on: format.toolFormat) }
                    .map(\.name)
                print("[tool-fuzz] known issues that reproduce on \(format): \(present)")
            }
        }

        // MARK: - Parsers

        /// The format's parser reads each frame back to its generated call.
        @Test(arguments: Format.allCases)
        func parserReadsEveryFrame(format: Format) {
            let findings = Fuzz.Findings(
                "parserReadsEveryFrame/\(format)", format: format.toolFormat,
                textualFrameClose: format.closesAtFirstTag)
            let parser = format.toolFormat.createParser()
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    for (frame, expected) in zip(c.frames, c.calls) {
                        guard let call = parser.parse(content: frame, tools: c.declarations) else {
                            findings.check(
                                false, "frame not parsed",
                                "\(c.label): \(expected.description) frame=\(Fuzz.brief(frame))")
                            continue
                        }
                        findings.check(
                            call.function.name == expected.name, "name",
                            "\(c.label): \(call.function.name) != \(expected.name)")
                        findings.check(
                            Fuzz.same(call.function.arguments, expected.object), "arguments differ",
                            "\(c.label): \(Fuzz.brief(Fuzz.serverEncoding(call.function.arguments))) != \(Fuzz.brief(Fuzz.serverEncoding(expected.object))) frame=\(Fuzz.brief(frame))"
                        )
                    }
                }
            }
            findings.finish()
        }

        // MARK: - Complete-call path

        @Test(arguments: Format.allCases)
        func completeCallsEqualTheGeneratedCalls(format: Format) {
            let findings = Fuzz.Findings(
                "completeCallsEqualTheGeneratedCalls/\(format)", format: format.toolFormat,
                textualFrameClose: format.closesAtFirstTag)
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    let result = Self.complete(c, format: format)
                    findings.check(
                        result.calls.count == c.calls.count, "call count",
                        "\(c.label): \(result.calls.count) calls for \(c.calls.map(\.description)) message=\(Fuzz.brief(c.message))"
                    )
                    for (actual, expected) in zip(result.calls, c.calls) {
                        findings.check(
                            actual.function.name == expected.name, "name",
                            "\(c.label): \(actual.function.name) != \(expected.name)")
                        findings.check(
                            Fuzz.same(actual.function.arguments, expected.object),
                            "arguments differ",
                            "\(c.label): \(Fuzz.brief(Fuzz.serverEncoding(actual.function.arguments))) != \(Fuzz.brief(Fuzz.serverEncoding(expected.object))) message=\(Fuzz.brief(c.message))"
                        )
                        findings.check(
                            Fuzz.decodeObject(Fuzz.transported(actual)) != nil,
                            "arguments not JSON",
                            "\(c.label): \(Fuzz.brief(Fuzz.transported(actual)))")
                    }
                    findings.check(
                        Fuzz.stripped(result.text) == Fuzz.stripped(c.text), "text",
                        "\(c.label): text \(Fuzz.brief(result.text)) != \(Fuzz.brief(c.text)) message=\(Fuzz.brief(c.message))"
                    )
                }
            }
            findings.finish()
        }

        /// The complete path keeps the generation order of the arguments (F7:
        /// a known issue per dialect while its repro still fails).
        @Test(arguments: Format.allCases)
        func completeCallsKeepTheGenerationOrder(format: Format) {
            let findings = Fuzz.Findings(
                "completeCallsKeepTheGenerationOrder/\(format)", format: format.toolFormat,
                textualFrameClose: format.closesAtFirstTag)
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    for (position, (actual, expected)) in zip(
                        Self.complete(c, format: format).calls, c.calls
                    ).enumerated() {
                        let keys = Fuzz.topLevelKeys(Fuzz.transported(actual))
                        let dialect =
                            c.dialects.indices.contains(position)
                            ? c.dialects[position] : .taggedXML
                        findings.check(
                            keys == expected.names, "order",
                            "\(c.label): sent \(keys ?? []) generated \(expected.names) (\(dialect))",
                            knownIssue: dialect == .taggedJSON
                                ? .argumentOrderJSON : .argumentOrderXML)
                    }
                }
            }
            findings.finish()
        }

        // MARK: - Streaming path

        @Test(arguments: Format.streamingCases)
        func streamedCallsEqualTheGeneratedCalls(format: Format) {
            let findings = Fuzz.Findings(
                "streamedCallsEqualTheGeneratedCalls/\(format)", format: format.toolFormat,
                textualFrameClose: format.closesAtFirstTag)
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    let run = Self.stream(c, format: format)
                    let calls = run.calls
                    findings.check(
                        run.structuralError == nil, "segment structure",
                        "\(c.label): \(run.structuralError ?? "")")
                    findings.check(
                        run.failures.isEmpty, "call failed",
                        "\(c.label): \(run.failures) for \(c.calls.map(\.description)) message=\(Fuzz.brief(c.message))"
                    )
                    findings.check(
                        calls.count == c.calls.count, "call count",
                        "\(c.label): \(calls.count) streamed calls for \(c.calls.map(\.description)) message=\(Fuzz.brief(c.message))"
                    )
                    for (actual, expected) in zip(calls, c.calls) {
                        findings.check(
                            actual.name == expected.name, "name",
                            "\(c.label): \(actual.name) != \(expected.name)")
                        findings.check(
                            actual.exposed, "not exposed",
                            "\(c.label): \(expected.name) arrived whole")
                        guard actual.failure == nil else { continue }
                        guard let decoded = Fuzz.decodeObject(actual.arguments) else {
                            findings.check(
                                false, "arguments not JSON",
                                "\(c.label): \(Fuzz.brief(actual.arguments)) message=\(Fuzz.brief(c.message))"
                            )
                            continue
                        }
                        findings.check(
                            Fuzz.same(decoded, expected.object), "arguments differ",
                            "\(c.label): streamed \(Fuzz.brief(actual.arguments)) != \(Fuzz.brief(Fuzz.serverEncoding(expected.object))) message=\(Fuzz.brief(c.message))"
                        )
                        findings.check(
                            actual.completed != nil, "never completed",
                            "\(c.label): \(expected.name)")
                        if let completed = actual.completed {
                            findings.check(
                                Fuzz.same(completed.function.arguments, decoded),
                                "completion differs from fragments",
                                "\(c.label): completed \(Fuzz.brief(Fuzz.serverEncoding(completed.function.arguments))) fragments \(Fuzz.brief(actual.arguments))"
                            )
                        }
                    }
                    findings.check(
                        Fuzz.stripped(run.text) == Fuzz.stripped(c.text), "text",
                        "\(c.label): text \(Fuzz.brief(run.text)) != \(Fuzz.brief(c.text)) message=\(Fuzz.brief(c.message))"
                    )
                }
            }
            findings.finish()
        }

        /// The fragments of an exposed call concatenate to exactly the
        /// arguments string sent for its completed call. Calls generated out
        /// of key order are left to the order tests (F7); a difference only
        /// in escape spelling (`\u0008` for `\b`) is tracked apart.
        @Test(arguments: Format.streamingCases)
        func streamedArgumentsAreTheSentArgumentsByteForByte(format: Format) {
            let findings = Fuzz.Findings(
                "streamedArgumentsAreTheSentArgumentsByteForByte/\(format)",
                format: format.toolFormat, textualFrameClose: format.closesAtFirstTag)
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    let run = Self.stream(c, format: format)
                    for (position, (actual, expected)) in zip(run.calls, c.calls).enumerated()
                    where actual.exposed {
                        guard expected.names == expected.names.sorted(),
                            let completed = actual.completed
                        else {
                            continue
                        }
                        let sent = Fuzz.transported(completed)
                        guard actual.arguments != sent else { continue }
                        let detail =
                            "\(c.label): streamed \(Fuzz.brief(actual.arguments)) sent \(Fuzz.brief(sent))"
                        if c.dialects[position] == .taggedJSON,
                            Fuzz.canonicalJSON(actual.arguments) == Fuzz.canonicalJSON(sent)
                        {
                            // The JSON dialect streams the model's own JSON text.
                            findings.check(
                                false, "JSON dialect spelling", detail, knownIssue: .jsonSpelling)
                        } else if Fuzz.canonicalEscapes(actual.arguments)
                            == Fuzz.canonicalEscapes(sent)
                        {
                            findings.check(
                                false, "escape spelling", detail, knownIssue: .escapeSpelling)
                        } else {
                            findings.check(false, "bytes differ", detail)
                        }
                    }
                }
            }
            findings.finish()
        }

        /// Members leave in the order the model generated them.
        @Test(arguments: Format.streamingCases)
        func streamedMembersKeepTheGenerationOrder(format: Format) {
            let findings = Fuzz.Findings(
                "streamedMembersKeepTheGenerationOrder/\(format)", format: format.toolFormat,
                textualFrameClose: format.closesAtFirstTag)
            for index in Fuzz.caseIndices {
                findings.evaluate(format.makeCase(index)) { c in
                    for (actual, expected) in zip(Self.stream(c, format: format).calls, c.calls)
                    where actual.exposed && actual.failure == nil {
                        let keys = Fuzz.topLevelKeys(actual.arguments)
                        findings.check(
                            keys == expected.names, "order",
                            "\(c.label): streamed \(keys ?? []) generated \(expected.names) fragments \(Fuzz.brief(actual.arguments))"
                        )
                    }
                }
            }
            findings.finish()
        }

        // MARK: - Malformed frames

        enum Malformation: String, CaseIterable, Sendable, CustomTestStringConvertible {
            /// Generation ends at a random scalar inside the last frame. Cut at
            /// its payload's close or later (inside the end tag too), the
            /// frame is a complete call and must come back.
            case truncated
            /// The frame names a tool that was not declared.
            case undeclaredTool
            /// The frame carries a parameter the schema does not declare.
            case extraParameter
            /// The frame writes one parameter twice.
            case repeatedParameter
            /// The frame's last parameter never closes.
            case unclosedParameter

            var testDescription: String { rawValue }

            /// A valid call may follow the malformed frame and must survive it.
            var isFollowed: Bool {
                switch self {
                case .truncated, .unclosedParameter: false
                case .undeclaredTool, .extraParameter, .repeatedParameter: true
                }
            }
        }

        struct MalformedCase {
            let base: Fuzz.Case
            /// Valid calls before the malformed frame.
            let before: [Fuzz.Call]
            /// The call the malformed frame was written from.
            let target: Fuzz.Call
            /// The call as the malformed frame writes it (extra or repeated
            /// parameters included).
            let written: Fuzz.Call
            let frame: String
            /// Valid calls after it, and their frames.
            let after: [Fuzz.Call]
            let afterFrames: [String]
            let message: Fuzz.Case
            /// Values the repeated parameter may legitimately keep.
            let repeated: (name: String, values: [JSONValue])?
            let undeclaredName: String?
        }

        static func malformedCase(format: Format, malformation: Malformation, index: Int)
            -> MalformedCase
        {
            let base = format.makeCase(index)
            var rng = Fuzz.SplitMix64(seed: base.seed ^ 0xBAD_F0A3)
            let before = Array(base.calls.dropLast())
            var target = base.calls.last!
            var message = ""
            for (text, frame) in zip(base.texts, base.frames).dropLast() { message += text + frame }
            message += base.texts[base.calls.count - 1]
            var repeated: (name: String, values: [JSONValue])?
            var undeclared: String?
            let frame: String
            var written = target
            switch malformation {
            case .truncated:
                let full = base.frames.last!
                let scalars = Array(full.unicodeScalars)
                frame = Fuzz.scalarText(
                    scalars[0 ..< Int.random(in: 0 ..< scalars.count, using: &rng)])
            case .undeclaredTool:
                let name = "undeclared_" + Fuzz.toolName(&rng, avoiding: base.toolNames).prefix(40)
                undeclared = name
                target = Fuzz.Call(name: name, arguments: target.arguments)
                written = target
                frame = Fuzz.render(
                    target, dialect: format.dialects.randomElement(using: &rng)!, &rng)
            case .extraParameter:
                let text = Fuzz.string(&rng, maxPieces: 6, long: false)
                var arguments = target.arguments
                arguments.insert(
                    Fuzz.Argument(
                        name: "zz_undeclared", kind: .string(enumValues: nil), value: .string(text),
                        text: text),
                    at: Int.random(in: 0 ... arguments.count, using: &rng))
                written = Fuzz.Call(name: target.name, arguments: arguments)
                frame = Fuzz.render(
                    written,
                    dialect: format.dialects.filter { $0 != .taggedJSON }.randomElement(
                        using: &rng)!, &rng)
            case .repeatedParameter:
                var arguments = target.arguments
                if let first = arguments.first {
                    let second = Fuzz.value(first.kind, &rng)
                    arguments.append(
                        Fuzz.Argument(
                            name: first.name, kind: first.kind, value: second,
                            text: Fuzz.parameterText(second, kind: first.kind, &rng)))
                    repeated = (first.name, [first.value, second])
                } else {
                    let text = Fuzz.string(&rng, maxPieces: 6, long: false)
                    arguments = [
                        Fuzz.Argument(
                            name: "dup", kind: .string(enumValues: nil), value: .string(text),
                            text: text),
                        Fuzz.Argument(
                            name: "dup", kind: .string(enumValues: nil), value: .string(text + "2"),
                            text: text + "2"),
                    ]
                    repeated = ("dup", [.string(text), .string(text + "2")])
                }
                written = Fuzz.Call(name: target.name, arguments: arguments)
                frame = Fuzz.render(
                    written,
                    dialect: format.dialects.filter { $0 != .taggedJSON }.randomElement(
                        using: &rng)!, &rng)
            case .unclosedParameter:
                let name = target.arguments.first?.name ?? "p"
                frame =
                    "<tool_call>\n<function=\(target.name)>\n<parameter=\(name)>\nvalue\n</function>\n</tool_call>"
            }
            message += frame
            var after: [Fuzz.Call] = []
            var afterFrames: [String] = []
            if malformation.isFollowed {
                let follower = Fuzz.call(of: base.tools.randomElement(using: &rng)!, &rng)
                let followerFrame = Fuzz.render(
                    follower, dialect: format.dialects.randomElement(using: &rng)!, &rng)
                message += Fuzz.prose(&rng) + followerFrame
                after = [follower]
                afterFrames = [followerFrame]
            }
            let messageCase = Fuzz.Case(
                index: base.index, seed: base.seed,
                format: "\(format.rawValue)/\(malformation.rawValue)",
                tools: base.tools, calls: before + after, frames: [], texts: [], message: message,
                chunks: Fuzz.chunks(message, &rng))
            return MalformedCase(
                base: base, before: before, target: target, written: written, frame: frame,
                after: after,
                afterFrames: afterFrames,
                message: messageCase, repeated: repeated, undeclaredName: undeclared)
        }

        /// Whether `frames`, sent whole, read back to `calls` on both paths:
        /// the valid calls around a malformed frame must, or the malformed
        /// test would only repeat a defect the main tests already report.
        static func readsBack(
            _ calls: [Fuzz.Call], frames: [String], base: Fuzz.Case, format: Format
        ) -> Bool {
            let text = frames.joined()
            let c = Fuzz.Case(
                index: base.index, seed: base.seed, format: base.format, tools: base.tools,
                calls: calls, frames: frames,
                texts: [], message: text, chunks: [text])
            let whole = complete(c, format: format).calls
            guard whole.count == calls.count,
                zip(whole, calls).allSatisfy({
                    $0.function.name == $1.name && Fuzz.same($0.function.arguments, $1.object)
                })
            else { return false }
            guard format.streams else { return true }
            let streamed = stream(c, format: format).calls
            return streamed.count == calls.count
                && zip(streamed, calls).allSatisfy { actual, expected in
                    actual.failure == nil && actual.name == expected.name
                        && Fuzz.decodeObject(actual.arguments).map {
                            Fuzz.same($0, expected.object)
                        } == true
                }
        }

        /// Scalars of `frame` up to its payload's own close: `</function>` in
        /// the tagged XML dialect, the call object in the JSON dialect. A frame
        /// cut there or later holds a complete call (only its end tag was
        /// cut), which the end-of-generation parse returns. Nil for a bare
        /// frame, whose `</function>` is its end tag.
        static func payloadClose(of frame: String, dialect: Fuzz.Dialect) -> Int? {
            let scalars = Array(frame.unicodeScalars)
            switch dialect {
            case .taggedXML:
                let close = Array("</function>".unicodeScalars)
                guard scalars.count >= close.count else { return nil }
                return stride(from: scalars.count - close.count, through: 0, by: -1)
                    .first { Array(scalars[$0 ..< $0 + close.count]) == close }
                    .map { $0 + close.count }
            case .taggedJSON:
                return scalars.lastIndex(of: "}").map { $0 + 1 }
            case .bareXML:
                return nil
            }
        }

        /// What a call parsed from the malformed frame may carry.
        static func acceptable(_ call: ToolCall, from m: MalformedCase, malformation: Malformation)
            -> String?
        {
            let arguments = call.function.arguments
            switch malformation {
            case .truncated:
                guard call.function.name == m.target.name, Fuzz.same(arguments, m.target.object)
                else {
                    return
                        "a truncated frame became \(call.function.name) \(Fuzz.brief(Fuzz.serverEncoding(arguments)))"
                }
            case .undeclaredTool:
                return "the undeclared tool \(call.function.name) became a call"
            case .extraParameter:
                var declared = arguments
                declared["zz_undeclared"] = nil
                guard call.function.name == m.target.name, Fuzz.same(declared, m.target.object)
                else {
                    return
                        "the declared arguments changed: \(Fuzz.brief(Fuzz.serverEncoding(arguments)))"
                }
            case .repeatedParameter:
                guard let repeated = m.repeated, call.function.name == m.target.name,
                    let kept = arguments[repeated.name],
                    repeated.values.contains(where: { Fuzz.same($0, kept) })
                else {
                    return
                        "the repeated parameter kept neither value: \(Fuzz.brief(Fuzz.serverEncoding(arguments)))"
                }
                if let first = repeated.values.first, !Fuzz.same(kept, first) {
                    return "the repeated parameter kept a later value, not its first (C9)"
                }
                var rest = arguments
                rest[repeated.name] = nil
                var expected = m.target.object
                expected[repeated.name] = nil
                if !Fuzz.same(rest, expected) {
                    return
                        "the other arguments changed: \(Fuzz.brief(Fuzz.serverEncoding(arguments)))"
                }
            case .unclosedParameter:
                return "an unclosed parameter became \(Fuzz.brief(Fuzz.serverEncoding(arguments)))"
            }
            return nil
        }

        /// Splits `calls` into the valid calls before the malformed frame,
        /// the calls taken from it, and the valid calls after it, matching
        /// the valid ones by name and value.
        static func separate<T>(
            _ calls: [T], _ m: MalformedCase, name: (T) -> String,
            arguments: (T) -> [String: JSONValue]?
        ) -> (before: [T], frame: [T], after: [T]) {
            func matches(_ call: T, _ expected: Fuzz.Call) -> Bool {
                name(call) == expected.name
                    && arguments(call).map { Fuzz.same($0, expected.object) } == true
            }
            let before = Array(calls.prefix(m.before.count))
            var rest = Array(calls.dropFirst(m.before.count))
            var after: [T] = []
            if let follower = m.after.last, let last = rest.last, matches(last, follower) {
                after = [last]
                rest.removeLast()
            }
            return (before, rest, after)
        }

        /// No malformed frame crashes the parser, becomes a call with other
        /// arguments, or disturbs the calls around it; every exposed call
        /// completes or fails; streaming and complete paths take the same
        /// calls from the frame.
        @Test(arguments: Format.allCases, Malformation.allCases)
        func malformedFramesNeverFabricateACall(format: Format, malformation: Malformation) {
            let findings = Fuzz.Findings(
                "malformedFramesNeverFabricateACall/\(format)/\(malformation)",
                format: format.toolFormat, textualFrameClose: format.closesAtFirstTag)
            var outcomes: [String: Int] = [:]
            for index in Fuzz.caseIndices {
                let m = Self.malformedCase(format: format, malformation: malformation, index: index)
                guard
                    Self.readsBack(
                        m.before + m.after, frames: Array(m.base.frames.dropLast()) + m.afterFrames,
                        base: m.base,
                        format: format)
                else {
                    outcomes["skipped: the valid calls fail on their own", default: 0] += 1
                    continue
                }
                var runs = 0
                // Where a truncated frame was cut, against its payload's close.
                var cutAfterPayloadClose = false
                var cutInsideEndTag = false
                if malformation == .truncated, let dialect = m.base.dialects.last,
                    let close = Self.payloadClose(of: m.base.frames.last!, dialect: dialect)
                {
                    let kept = Array(m.frame.unicodeScalars)
                    cutAfterPayloadClose = kept.count >= close
                    cutInsideEndTag =
                        cutAfterPayloadClose
                        && kept[close...].contains { !$0.properties.isWhitespace }
                }
                let startTagInValue = m.target.arguments.contains {
                    Fuzz.contains(Array($0.text.unicodeScalars), "<tool_call>")
                }
                let cutAfterCloseIssue: Fuzz.KnownIssue? =
                    cutInsideEndTag
                    ? .cutInsideEndTag : startTagInValue ? .startTagInValueAtEOS : nil
                let writtenFrame = Fuzz.Case(
                    index: m.base.index, seed: m.base.seed, format: m.base.format,
                    tools: m.base.tools, calls: [m.written],
                    frames: [m.frame], texts: [], message: m.frame, chunks: [m.frame])
                findings.evaluate(m.message, featuresOf: [m.base, writtenFrame]) { message in
                    runs += 1
                    let label = "\(message.label) frame=\(Fuzz.brief(m.frame, limit: 200))"

                    let whole = Self.complete(message, format: format)
                    let w = Self.separate(
                        whole.calls, m, name: { $0.function.name },
                        arguments: { $0.function.arguments })
                    findings.check(
                        whole.calls.count >= m.before.count + m.after.count, "lost calls",
                        "\(label): \(whole.calls.count) calls message=\(Fuzz.brief(message.message))"
                    )
                    for (actual, expected) in zip(w.before, m.before) {
                        findings.check(
                            actual.function.name == expected.name
                                && Fuzz.same(actual.function.arguments, expected.object),
                            "earlier call changed",
                            "\(label): \(actual.function.name) \(Fuzz.brief(Fuzz.serverEncoding(actual.function.arguments))) for \(expected.name) \(Fuzz.brief(Fuzz.serverEncoding(expected.object))) message=\(Fuzz.brief(message.message))"
                        )
                    }
                    findings.check(
                        w.after.count == m.after.count, "later call lost",
                        "\(label): \(whole.calls.count) calls")
                    findings.check(
                        w.frame.count <= 1, "frame became several calls",
                        "\(label): \(w.frame.count)")
                    // A frame cut after its payload closed is a complete call.
                    let cutAfterClose = malformation == .truncated && cutAfterPayloadClose
                    if cutAfterClose {
                        findings.check(
                            w.frame.count == 1, "call cut after its payload closed lost",
                            "\(label): \(w.frame.count) calls", knownIssue: cutAfterCloseIssue)
                    }
                    // XMLFunctionParser formats return calls to undeclared tools.
                    let undeclaredAccepted: Fuzz.KnownIssue? =
                        malformation == .undeclaredTool && format.closesAtFirstTag
                        ? .undeclaredToolAccepted : nil
                    for call in w.frame {
                        let problem = Self.acceptable(call, from: m, malformation: malformation)
                        findings.check(
                            problem == nil, "fabricated call", "\(label): \(problem ?? "")",
                            knownIssue: malformation == .repeatedParameter
                                ? .repeatedParameter : undeclaredAccepted)
                    }
                    // C9: a repeated parameter keeps its first value; the call is not dropped.
                    if malformation == .repeatedParameter {
                        findings.check(
                            w.frame.count == 1, "repeated-parameter call dropped",
                            "\(label): \(w.frame.count) calls",
                            knownIssue: .repeatedParameter)
                    }

                    guard format.streams else {
                        if runs == 1 { outcomes["complete \(w.frame.count)", default: 0] += 1 }
                        return
                    }
                    let run = Self.stream(message, format: format)
                    findings.check(
                        run.structuralError == nil, "segment structure",
                        "\(label): \(run.structuralError ?? "")")
                    let s = Self.separate(
                        run.calls, m, name: { $0.name },
                        arguments: { $0.failure == nil ? Fuzz.decodeObject($0.arguments) : nil })
                    for (actual, expected) in zip(s.before, m.before) {
                        findings.check(
                            actual.name == expected.name
                                && Fuzz.decodeObject(actual.arguments).map {
                                    Fuzz.same($0, expected.object)
                                } == true,
                            "earlier streamed call changed",
                            "\(label): \(actual.name) \(Fuzz.brief(actual.arguments)) for \(expected.name) \(Fuzz.brief(Fuzz.serverEncoding(expected.object))) message=\(Fuzz.brief(message.message))"
                        )
                    }
                    findings.check(
                        s.after.count == m.after.count, "later streamed call lost", label)
                    var taken = 0
                    for call in s.frame {
                        if let undeclared = m.undeclaredName, call.name == undeclared {
                            findings.check(!call.exposed, "undeclared tool exposed", label)
                        }
                        guard call.failure == nil, let completed = call.completed else { continue }
                        taken += 1
                        // A whole call with an undeclared name is the caller's to validate.
                        if !call.exposed, m.undeclaredName == completed.function.name { continue }
                        let problem = Self.acceptable(
                            completed, from: m, malformation: malformation)
                        findings.check(
                            problem == nil, "fabricated streamed call",
                            "\(label): \(problem ?? "")",
                            knownIssue: malformation == .repeatedParameter
                                ? .repeatedParameter : nil)
                        findings.check(
                            Fuzz.decodeObject(call.arguments).map {
                                Fuzz.same($0, completed.function.arguments)
                            } == true,
                            "completion differs from fragments",
                            "\(label): \(Fuzz.brief(call.arguments))")
                        // No member name leaves twice (clients disagree on which one wins).
                        let keys = Fuzz.topLevelKeys(call.arguments) ?? []
                        findings.check(
                            Set(keys).count == keys.count, "member name streamed twice",
                            "\(label): \(keys) \(Fuzz.brief(call.arguments))",
                            knownIssue: malformation == .repeatedParameter
                                ? .repeatedParameter : nil)
                        if malformation == .repeatedParameter {
                            // C9: the stream drops the repeat, so it is the final arguments byte for byte.
                            // Bytes that differ only in member order are F7 while the
                            // argument order is off; otherwise the repeat itself.
                            let sent = Fuzz.transported(completed)
                            let reordered =
                                Fuzz.decodeObject(call.arguments) == Fuzz.decodeObject(sent)
                                && Fuzz.topLevelKeys(call.arguments) != Fuzz.topLevelKeys(sent)
                            let orderOff = Fuzz.KnownIssue.argumentOrderXML.isPresent(
                                on: format.toolFormat)
                            findings.check(
                                call.arguments == sent, "repeated-parameter bytes differ",
                                "\(label): streamed \(Fuzz.brief(call.arguments)) sent \(Fuzz.brief(sent))",
                                knownIssue: reordered && orderOff
                                    ? .argumentOrderXML : .repeatedParameter)
                        }
                    }
                    if malformation == .repeatedParameter {
                        findings.check(
                            taken == 1, "repeated-parameter streamed call failed",
                            "\(label): \(s.frame.map { "\($0.name) \($0.failure.map { "\($0)" } ?? "ok")" })",
                            knownIssue: .repeatedParameter)
                    }
                    if cutAfterClose {
                        findings.check(
                            taken == 1 && s.frame.count == 1,
                            "streamed call cut after its payload closed lost",
                            "\(label): \(s.frame.map { "\($0.name) \($0.failure.map { "\($0)" } ?? "ok")" })",
                            knownIssue: cutAfterCloseIssue)
                    }
                    let undeclaredWhole = s.frame.filter {
                        !$0.exposed && $0.name == m.undeclaredName
                    }.count
                    findings.check(
                        taken - undeclaredWhole == w.frame.count,
                        "streaming and complete paths disagree",
                        "\(label): streamed \(s.frame.map { "\($0.name) \($0.failure.map { "\($0)" } ?? "ok")" }) complete \(w.frame.count)",
                        knownIssue: malformation == .repeatedParameter
                            ? .repeatedParameter : undeclaredAccepted)
                    let failures = s.frame.compactMap { $0.failure.map { "\($0)" } }
                    if runs == 1 {
                        outcomes[
                            "complete \(w.frame.count), streamed \(taken) \(failures)", default: 0] +=
                            1
                    }
                }
            }
            findings.finish()
            print(
                "[tool-fuzz] \(format) \(malformation) outcomes: \(outcomes.sorted { $0.key < $1.key })"
            )
        }
    }
}
