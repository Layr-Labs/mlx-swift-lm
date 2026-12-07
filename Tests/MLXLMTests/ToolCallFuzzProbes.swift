// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

/// Whether each known issue still reproduces, decided in-process by its
/// one-line repro on the format under test. A known issue covers the fuzz
/// failures attributed to it only while its repro still fails, so a fix
/// flips its class to an expected pass by itself, and the fuzz stays valid
/// with a fix's kill switch turned off (the repro then fails again).
extension ToolCallFuzz.KnownIssue {
    func isPresent(on format: ToolCallFormat) -> Bool {
        ToolCallFuzz.Probe.present(self, on: format)
    }
}

extension ToolCallFuzz.KnownIssue {
    static let argumentOrderXML = Self(
        name: "F7 XML argument order",
        comment: "F7: complete tool calls in the Qwen XML dialect re-sort their arguments by key")
    static let argumentOrderJSON = Self(
        name: "F7 JSON argument order",
        comment: "F7: complete tool calls in the framed JSON dialect re-sort their arguments by key"
    )
}

extension ToolCallFuzz {
    enum Probe {
        static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "f",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "a": ["type": "string"] as [String: any Sendable],
                            "b": ["type": "string"] as [String: any Sendable],
                            "o": ["type": "object"] as [String: any Sendable],
                            "first name": ["type": "string"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ],
            [
                "type": "function",
                "function": [
                    "name": "get weather",
                    "parameters": [
                        "type": "object",
                        "properties": ["a": ["type": "string"] as [String: any Sendable]]
                            as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ],
        ]

        /// `<tool_call>` frame of `f` (or `name`) with `parameters` written verbatim.
        static func frame(_ parameters: [(String, String)], name: String = "f") -> String {
            "<tool_call>\n" + bare(parameters, name: name) + "\n</tool_call>"
        }

        static func bare(_ parameters: [(String, String)], name: String = "f") -> String {
            "<function=\(name)>\n"
                + parameters.map { "<parameter=\($0.0)>\($0.1)</parameter>\n" }.joined()
                + "</function>"
        }

        static let plain = frame([("a", "\nv\n")])

        static func complete(_ chunks: [String], _ format: ToolCallFormat) -> (
            calls: [ToolCall], text: String
        ) {
            let processor = ToolCallProcessor(format: format, tools: tools)
            var text = ""
            for chunk in chunks { text += processor.processChunk(chunk) ?? "" }
            text += processor.processEOS(returnBufferedText: true) ?? ""
            return (processor.toolCalls, text)
        }

        static func stream(_ chunks: [String], _ format: ToolCallFormat) -> [ToolCallStreamSegment]?
        {
            guard ToolCallStreamingOptions.supports(format) else { return nil }
            let processor = ToolCallProcessor(
                format: format, tools: tools,
                streaming: ToolCallStreamingOptions(exposesName: {
                    $0 == "f" || $0 == "get weather"
                }))
            var segments: [ToolCallStreamSegment] = []
            for chunk in chunks { segments += processor.processChunkSegments(chunk) }
            return segments + processor.processEOSSegments()
        }

        /// The arguments text a streaming client concatenates for the first call.
        static func streamedArguments(_ segments: [ToolCallStreamSegment]) -> String {
            segments.reduce(into: "") { text, segment in
                switch segment {
                case .callArguments(let fragment): text += fragment
                case .callCompleted(_, let remainder): text += remainder
                default: break
                }
            }
        }

        static func value(_ calls: [ToolCall], _ key: String) -> JSONValue? {
            calls.first?.function.arguments[key]
        }

        static func present(_ issue: KnownIssue, on format: ToolCallFormat) -> Bool {
            switch issue {
            case .heldStart:
                return complete(["a<", "b " + plain + " c"], format).calls.count != 1
            case .textBeforeOpenFrame:
                let split = plain.index(plain.startIndex, offsetBy: 18)
                let text = complete(["hello " + plain[..<split], String(plain[split...])], format)
                    .text
                return !text.contains("hello")
            case .prependMark:
                // The text too: .nemotron read the call by its bare `<function=` start but left the
                // `<tool_call>` wrapper in the answer.
                let marked = complete(["x\u{0600}" + plain], format)
                return marked.calls.count != 1 || marked.text != "x\u{0600}"
            case .prependMarkInValue:
                let swallowed = complete([frame([("a", "x\u{0600}"), ("b", "\ny\n")])], format)
                return value(swallowed.calls, "a") != .string("x\u{0600}")
                    || value(swallowed.calls, "b") != .string("y")
            case .combiningMarkAfterCloseTag:
                return complete([plain + "\u{0301}x " + plain], format).calls.count != 2
            case .carriageReturnBeforeFramingNewline:
                return value(complete([frame([("a", "\nx\r\n")])], format).calls, "a")
                    != .string("x\r")
            case .byteOrderMarkDropped:
                let calls = complete([frame([("o", "\n{\"\u{FEFF}k\": 1}\n")])], format).calls
                return value(calls, "o") != .object(["\u{FEFF}k": .int(1)])
            case .closeTagInValue:
                return complete([frame([("a", "\nx</tool_call>y\n")])], format).calls.count != 1
            case .undeclaredToolAccepted:
                return !complete([frame([("a", "\nv\n")], name: "g")], format).calls.isEmpty
            case .repeatedParameter:
                // Expected (C9): the first value wins on every path; the repeat is dropped from the stream
                // and the completed call, so the fragments are the final arguments byte for byte.
                let text = frame([("a", "\nx\n"), ("a", "\ny\n")])
                let whole = complete([text], format).calls
                guard whole.count == 1, value(whole, "a") == .string("x") else { return true }
                guard let segments = stream([text], format) else { return false }
                let completed = segments.compactMap { segment -> ToolCall? in
                    if case .callCompleted(let call, _) = segment { return call }
                    return nil
                }
                guard completed.count == 1, value(completed, "a") == .string("x") else {
                    return true
                }
                return streamedArguments(segments) != transported(completed[0])
            case .escapeSpelling:
                guard let segments = stream([frame([("a", "\n\u{08}\n")])], format) else {
                    return false
                }
                return streamedArguments(segments).contains("\\u0008")
            case .jsonSpelling:
                guard format == .qwen35,
                    let segments = stream(
                        [
                            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"v\"}}\n</tool_call>"
                        ], format)
                else { return false }
                return streamedArguments(segments) != #"{"a":"v"}"#
            case .spaceInParameterName:
                return value(
                    complete([frame([("first name", "\nv\n")])], format).calls, "first name")
                    != .string("v")
            case .spaceInFunctionName:
                let calls = complete([frame([("a", "\nv\n")], name: "get weather")], format).calls
                return calls.first?.function.name != "get weather"
            case .cutInsideEndTag:
                // `plain` cut 4 scalars before its end: inside `</tool_call>`, after `</function>`.
                return complete([String(plain.unicodeScalars.dropLast(4))], format).calls.count != 1
            case .startTagInValueAtEOS:
                // Cut right after `</function>\n`: the whole end tag is missing.
                let text = frame([("a", "\nx<tool_call>y\n")])
                return complete([String(text.unicodeScalars.dropLast(12))], format).calls.count != 1
            case .argumentOrderXML:
                let calls = complete([frame([("b", "\nx\n"), ("a", "\ny\n")])], format).calls
                return calls.first.map { topLevelKeys(transported($0)) != ["b", "a"] } ?? true
            case .argumentOrderJSON:
                guard format == .qwen35 else { return false }
                let calls = complete(
                    [
                        "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"b\": \"x\", \"a\": \"y\"}}\n</tool_call>"
                    ], format
                ).calls
                return calls.first.map { topLevelKeys(transported($0)) != ["b", "a"] } ?? true
            default:
                return true
            }
        }
    }
}
