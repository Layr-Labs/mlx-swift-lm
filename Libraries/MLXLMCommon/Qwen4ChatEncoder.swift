// Copyright © 2026 Eigen Labs.

import Foundation

public enum Qwen4ChatEncoderError: Error, Equatable, CustomStringConvertible {
    case invalidOptions(String)
    case invalidInput(String)
    case invalidJSON(String)

    public var description: String {
        switch self {
        case .invalidOptions(let message): return "Qwen4 chat options: \(message)"
        case .invalidInput(let message): return "Qwen4 chat input: \(message)"
        case .invalidJSON(let message): return "Qwen4 chat JSON: \(message)"
        }
    }
}

/// One contiguous chunk of a rendered Qwen4 conversation (`EncodeSegment`).
public struct Qwen4ChatSegment: Sendable, Equatable {
    /// The raw text.
    public var text: String
    /// True for protocol scaffolding: special-token text becomes control tokens.
    /// False for data (message text, reasoning, tool schemas and calls): it never does.
    public var allowSpecial: Bool
    /// Whether the tokens carry training loss (kept for parity with the reference).
    public var trainable: Bool
    /// Provenance label, for debugging.
    public var tag: String

    public init(text: String, allowSpecial: Bool, trainable: Bool = false, tag: String = "") {
        self.text = text
        self.allowSpecial = allowSpecial
        self.trainable = trainable
        self.tag = tag
    }
}

/// Tokenizes one segment. `allowSpecial == false` must not recognise any
/// special-token text (tiktoken `disallowed_special=()`): use a tokenizer
/// built from the same `tokenizer.json` with `"added_tokens": []`
/// (`Qwen4ChatEncoder.dataTokenizerData(_:)`).
public protocol Qwen4SegmentTokenizer {
    func encodeSegment(_ text: String, allowSpecial: Bool) -> [Int]
}

/// A segment tokenizer from two encode functions: `structure` parses special
/// tokens, `data` does not.
public struct Qwen4DualSegmentTokenizer: Qwen4SegmentTokenizer, @unchecked Sendable {
    private let structure: (String) -> [Int]
    private let data: (String) -> [Int]

    public init(structure: @escaping (String) -> [Int], data: @escaping (String) -> [Int]) {
        self.structure = structure
        self.data = data
    }

    /// From two `MLXLMCommon.Tokenizer`s: the model's own and one loaded from the
    /// same `tokenizer.json` without added tokens.
    public init(structure: any Tokenizer, data: any Tokenizer) {
        self.structure = { structure.encode(text: $0, addSpecialTokens: false) }
        self.data = { data.encode(text: $0, addSpecialTokens: false) }
    }

    public func encodeSegment(_ text: String, allowSpecial: Bool) -> [Int] {
        text.isEmpty ? [] : (allowSpecial ? structure(text) : data(text))
    }
}

/// Native port of Qwen4's chat protocol encoder (`encoding_qwen4.py`,
/// Qwen/Qwen4-35B-A3B). The model ships no Jinja template of its own: its
/// tokenizer renders conversations in Python as segments, each tokenized on
/// its own, with special tokens recognised only in protocol scaffolding. A
/// flat Jinja render followed by one tokenizer call cannot reproduce that
/// (segment boundaries merge differently, and special-token text inside
/// messages becomes control tokens), so Qwen4 prompts are built here.
///
/// Input is OpenAI-compatible messages and tools as `Qwen4ChatJSON` (ordered,
/// so tool schemas and arguments print in the caller's order).
public enum Qwen4ChatEncoder {
    public static let imStart = "<|im_start|>"
    public static let imEnd = "<|im_end|>"
    public static let toolCallOpen = "<tool_call>"
    public static let toolCallClose = "</tool_call>"
    public static let thinkOpen = "<think>"
    public static let thinkClose = "</think>"
    static let imagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>"
    static let videoPlaceholder = "<|vision_start|><|video_pad|><|vision_end|>"
    static let audioPlaceholder = "<|audio_start|><|audio_pad|><|audio_end|>"

    public static let supportedRoles: Set<String> = ["system", "user", "assistant", "tool"]
    public static let reasoningEfforts = ["xhigh", "high", "low", "off"]

    public struct Options: Sendable, Equatable {
        public var addGenerationPrompt: Bool
        public var enableThinking: Bool?
        public var reasoningEffort: String?
        /// nil means true, as in the reference.
        public var preserveThinking: Bool?

        /// The reference `Qwen4ChatEncoder.encode` defaults `add_generation_prompt`
        /// to false; `Qwen4Tokenizer.apply_chat_template` defaults it to true.
        public init(
            addGenerationPrompt: Bool = true, enableThinking: Bool? = nil,
            reasoningEffort: String? = nil,
            preserveThinking: Bool? = true
        ) {
            self.addGenerationPrompt = addGenerationPrompt
            self.enableThinking = enableThinking
            self.reasoningEffort = reasoningEffort
            self.preserveThinking = preserveThinking
        }
    }

    // MARK: Thinking controls

    /// `normalize_thinking_controls`: (enable_thinking, reasoning_effort) -> effective effort.
    public static func effectiveReasoningEffort(enableThinking: Bool?, reasoningEffort: String?)
        throws -> String
    {
        if let effort = reasoningEffort, !reasoningEfforts.contains(effort) {
            throw Qwen4ChatEncoderError.invalidOptions(
                "unsupported reasoning_effort value: \(effort), expected one of \(reasoningEfforts)"
            )
        }
        switch (enableThinking, reasoningEffort) {
        case (nil, nil), (true?, nil): return "high"
        case (nil, let effort?): return effort
        case (false?, nil), (false?, "off"?): return "off"
        case (true?, let effort?) where effort != "off": return effort
        default:
            throw Qwen4ChatEncoderError.invalidOptions(
                "conflict thinking settings: enable_thinking=\(String(describing: enableThinking)) reasoning_effort=\(String(describing: reasoningEffort))"
            )
        }
    }

    // MARK: Message normalisation

    /// `normalize_messages`: developer -> system, role check, `reasoning` alias,
    /// reasoning dropped before the last user turn when `preserveThinking` is
    /// false, and tool results reordered to their calls. Also the view media
    /// must be collected from, so image/video order matches the pads.
    public static func normalizeMessages(
        _ messages: [Qwen4ChatJSON], preserveThinking: Bool? = true
    ) throws
        -> [Qwen4ChatJSON]
    {
        var msgs = messages
        for index in msgs.indices {
            guard msgs[index].isObject else {
                throw Qwen4ChatEncoderError.invalidInput("message is not an object")
            }
            if msgs[index]["role"] == .string("developer") {
                msgs[index].set("role", .string("system"))
            }
            guard let role = msgs[index]["role"]?.stringValue, supportedRoles.contains(role) else {
                throw Qwen4ChatEncoderError.invalidInput(
                    "unsupported message role: \(msgs[index]["role"].map { $0.pythonJSON() } ?? "missing")"
                )
            }
            if !msgs[index].contains("reasoning_content"), let reasoning = msgs[index]["reasoning"]
            {
                msgs[index].set("reasoning_content", reasoning)
                msgs[index].remove("reasoning")
            }
        }
        if preserveThinking == false {
            let lastUser = msgs.lastIndex { $0["role"] == .string("user") } ?? -1
            for index in msgs.indices
            where index < lastUser && msgs[index]["role"] == .string("assistant") {
                msgs[index].set("reasoning_content", .array([]))
            }
        }
        return reorderToolResults(msgs)
    }

    /// Call IDs of an assistant turn -> 1-based position (`_tool_call_id_index`).
    static func toolCallIDIndex(_ toolCalls: Qwen4ChatJSON?) -> [String: Int] {
        guard case .array(let calls)? = toolCalls else { return [:] }
        var index: [String: Int] = [:]
        for (offset, call) in calls.enumerated() {
            guard call.isObject, let id = call["id"], id != .null else { continue }
            let key = id.pythonStr()
            if index[key] == nil { index[key] = offset + 1 }
        }
        return index
    }

    /// `_reorder_tool_results`: each run of consecutive tool messages follows the
    /// preceding assistant's call order when every message resolves by
    /// `tool_call_id` (or, without that key, `id`); otherwise the run is kept.
    static func reorderToolResults(_ messages: [Qwen4ChatJSON]) -> [Qwen4ChatJSON] {
        var out: [Qwen4ChatJSON] = []
        var idIndex: [String: Int] = [:]
        var i = 0
        while i < messages.count {
            let message = messages[i]
            let role = message["role"]?.stringValue
            if role == "assistant" {
                idIndex = toolCallIDIndex(message["tool_calls"])
                out.append(message)
                i += 1
                continue
            }
            if role != "tool" {
                out.append(message)
                i += 1
                continue
            }
            var run: [(position: Int, offset: Int, message: Qwen4ChatJSON)] = []
            var unresolved = false
            var offset = 0
            while i < messages.count, messages[i]["role"]?.stringValue == "tool" {
                let toolMessage = messages[i]
                let callID =
                    toolMessage.contains("tool_call_id")
                    ? toolMessage["tool_call_id"] : toolMessage["id"]
                if let callID, callID != .null, let position = idIndex[callID.pythonStr()] {
                    run.append((position, offset, toolMessage))
                } else {
                    unresolved = true
                    run.append((0, offset, toolMessage))
                }
                offset += 1
                i += 1
            }
            if !unresolved {
                run.sort { ($0.position, $0.offset) < ($1.position, $1.offset) }
            }
            out.append(contentsOf: run.map(\.message))
        }
        return out
    }

    // MARK: Encoding

    /// The segment list for a whole conversation (`Qwen4ChatEncoder.encode`).
    public static func encode(
        messages: [Qwen4ChatJSON], tools: [Qwen4ChatJSON]? = nil, options: Options = Options()
    )
        throws -> [Qwen4ChatSegment]
    {
        let effort = try effectiveReasoningEffort(
            enableThinking: options.enableThinking, reasoningEffort: options.reasoningEffort)
        var msgs = try normalizeMessages(messages, preserveThinking: options.preserveThinking)
        let normalizedTools = try normalizeTools(tools)
        // Always a leading system turn with the effort instruction; tools attach to it.
        msgs.insert(
            .object([
                .init("role", .string("system")),
                .init("content", .string("Reasoning effort is set to \(effort).")),
            ]),
            at: 0)

        var segments: [Qwen4ChatSegment] = []
        for (index, message) in msgs.enumerated() {
            switch message["role"]?.stringValue {
            case "system":
                try renderSystem(&segments, message, tools: index == 0 ? normalizedTools : [])
            case "user":
                segments.append(sp("\(imStart)user\n", "user/role"))
                try renderContent(
                    &segments, message["content"], tag: "user/content", trainable: false)
                segments.append(sp("\(imEnd)\n", "user/role"))
            case "assistant":
                try renderAssistant(&segments, message, thinkingOff: effort == "off")
            case "tool":
                segments.append(sp("\(imStart)tool\n", "tool/role"))
                try renderContent(
                    &segments, message["content"], tag: "tool/content", trainable: false)
                segments.append(sp("\n\(imEnd)\n", "tool/role"))
            default:
                throw Qwen4ChatEncoderError.invalidInput("unsupported message role")
            }
        }
        if options.addGenerationPrompt {
            segments.append(sp("\(imStart)assistant\n", "gen"))
            // Adaptive thinking: no newline after <think>; "off" pre-fills an empty block.
            segments.append(sp(thinkOpen, "gen"))
            if effort == "off" { segments.append(sp(thinkClose, "gen")) }
        }
        return segments
    }

    /// Concatenated segment text (`render_string`; debugging and display only).
    public static func render(_ segments: [Qwen4ChatSegment]) -> String {
        segments.map(\.text).joined()
    }

    /// Token IDs: every segment tokenized on its own with its own `allowSpecial`.
    public static func tokenize(
        _ segments: [Qwen4ChatSegment], with tokenizer: some Qwen4SegmentTokenizer
    ) -> [Int] {
        segments.flatMap {
            $0.text.isEmpty ? [] : tokenizer.encodeSegment($0.text, allowSpecial: $0.allowSpecial)
        }
    }

    public static func encodeTokens(
        messages: [Qwen4ChatJSON], tools: [Qwen4ChatJSON]? = nil, options: Options = Options(),
        tokenizer: some Qwen4SegmentTokenizer
    ) throws -> [Int] {
        tokenize(try encode(messages: messages, tools: tools, options: options), with: tokenizer)
    }

    /// `tokenizer.json` for data segments: the same model without added tokens,
    /// so special-token text in data is encoded as ordinary bytes.
    public static func dataTokenizerData(_ tokenizerData: [NSString: Any]) -> [NSString: Any] {
        var copy = tokenizerData
        copy["added_tokens"] = [Any]()
        return copy
    }

    // MARK: Rendering helpers

    static func sp(_ text: String, _ tag: String, trainable: Bool = false) -> Qwen4ChatSegment {
        Qwen4ChatSegment(text: text, allowSpecial: true, trainable: trainable, tag: tag)
    }

    static func dt(_ text: String, _ tag: String, trainable: Bool = false) -> Qwen4ChatSegment {
        Qwen4ChatSegment(text: text, allowSpecial: false, trainable: trainable, tag: tag)
    }

    static func appendNonEmpty(_ segments: inout [Qwen4ChatSegment], _ segment: Qwen4ChatSegment) {
        if !segment.text.isEmpty { segments.append(segment) }
    }

    static func normalizeTools(_ tools: [Qwen4ChatJSON]?) throws -> [Qwen4ChatJSON] {
        guard let tools, !tools.isEmpty else { return [] }
        return try tools.map { tool in
            guard tool.isObject else {
                throw Qwen4ChatEncoderError.invalidInput(
                    "unsupported tool spec: \(tool.pythonJSON())")
            }
            if tool["type"] == .string("function"), tool.contains("function") { return tool }
            if let function = tool["function"] {
                return .object([.init("type", .string("function")), .init("function", function)])
            }
            return .object([.init("type", .string("function")), .init("function", tool)])
        }
    }

    static func renderSystem(
        _ segments: inout [Qwen4ChatSegment], _ message: Qwen4ChatJSON, tools: [Qwen4ChatJSON]
    )
        throws
    {
        segments.append(sp("\(imStart)system\n", "sys/role"))
        var content: [Qwen4ChatSegment] = []
        try renderContent(&content, message["content"], tag: "sys/content", trainable: false)
        segments.append(contentsOf: content)
        if !tools.isEmpty {
            // Zero-text content must not introduce a separator.
            if content.contains(where: { !$0.text.isEmpty }) {
                segments.append(sp("\n\n", "sys/sep"))
            }
            segments.append(
                sp(
                    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                        + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                    "tools/prose"))
            for tool in tools {
                appendNonEmpty(&segments, dt(tool.pythonJSON(), "tools/schema"))
                segments.append(sp("\n", "tools/sep"))
            }
            segments.append(
                sp(
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                    "tools/prose2"))
            segments.append(sp("\(toolCallOpen)\n", "tools/ex"))
            segments.append(
                dt(
                    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                    "tools/ex"))
            segments.append(sp(toolCallClose, "tools/ex"))
        }
        segments.append(sp("\(imEnd)\n", "sys/role"))
    }

    /// `_render_content`: text parts are data, media parts are placeholders.
    static func renderContent(
        _ segments: inout [Qwen4ChatSegment], _ content: Qwen4ChatJSON?, tag: String,
        trainable: Bool
    ) throws {
        guard let content, content != .null else { return }
        switch content {
        case .string(let text):
            appendNonEmpty(&segments, dt(text, tag, trainable: trainable))
        case .array(let parts):
            for part in parts {
                if case .string(let text) = part {
                    appendNonEmpty(&segments, dt(text, tag, trainable: trainable))
                    continue
                }
                guard part.isObject else {
                    throw Qwen4ChatEncoderError.invalidInput("content part is not an object")
                }
                switch part["type"]?.stringValue {
                case "text":
                    appendNonEmpty(
                        &segments, dt(try dataText(part["text"]), tag, trainable: trainable))
                case "image", "image_url":
                    segments.append(sp(imagePlaceholder, "\(tag)/image"))
                case "video", "video_url":
                    segments.append(sp(videoPlaceholder, "\(tag)/video"))
                case "audio", "audio_url":
                    segments.append(sp(audioPlaceholder, "\(tag)/audio"))
                default:
                    throw Qwen4ChatEncoderError.invalidInput(
                        "unsupported content part type: \(part["type"].map { $0.pythonJSON() } ?? "None")"
                    )
                }
            }
        default:
            appendNonEmpty(&segments, dt(content.pythonJSON(), tag, trainable: trainable))
        }
    }

    /// A text part's `text`: falsy values render nothing; other non-strings are rejected
    /// (the reference fails when it tokenizes them).
    static func dataText(_ value: Qwen4ChatJSON?) throws -> String {
        guard let value, value.isTruthy else { return "" }
        guard let text = value.stringValue else {
            throw Qwen4ChatEncoderError.invalidInput("text part is not a string")
        }
        return text
    }

    /// `_reasoning_to_text`.
    static func reasoningText(_ reasoning: Qwen4ChatJSON?) throws -> String {
        guard let reasoning, reasoning != .null else { return "" }
        switch reasoning {
        case .string(let text):
            return text
        case .array(let parts):
            var out = ""
            for part in parts {
                if case .string(let text) = part {
                    out += text
                } else if part.isObject,
                    part["type"] == nil || part["type"] == .null || part["type"] == .string("text")
                {
                    guard let text = (part["text"] ?? .string("")).stringValue else {
                        throw Qwen4ChatEncoderError.invalidInput(
                            "reasoning text part is not a string")
                    }
                    out += text
                } else {
                    out += part.pythonJSON()
                }
            }
            return out
        default:
            return reasoning.pythonJSON()
        }
    }

    static func renderAssistant(
        _ segments: inout [Qwen4ChatSegment], _ message: Qwen4ChatJSON, thinkingOff: Bool
    )
        throws
    {
        segments.append(sp("\(imStart)assistant\n", "asst/role"))
        var content: [Qwen4ChatSegment] = []
        try renderContent(&content, message["content"], tag: "asst/content", trainable: true)
        // Trim only the outer data-text boundaries, stopping at the first media
        // segment; emptied segments are kept, as in the reference.
        for index in content.indices {
            if content[index].text.isEmpty { continue }
            if content[index].allowSpecial { break }
            content[index].text = Qwen4PythonWhitespace.strip(content[index].text, trailing: false)
            if !content[index].text.isEmpty { break }
        }
        for index in content.indices.reversed() {
            if content[index].text.isEmpty { continue }
            if content[index].allowSpecial { break }
            content[index].text = Qwen4PythonWhitespace.strip(content[index].text, leading: false)
            if !content[index].text.isEmpty { break }
        }
        let reasoning = Qwen4PythonWhitespace.strip(try reasoningText(message["reasoning_content"]))
        segments.append(sp(thinkOpen, "asst/think"))
        appendNonEmpty(&segments, dt(reasoning, "asst/think", trainable: true))
        segments.append(
            sp(thinkClose, "asst/think", trainable: !(thinkingOff && reasoning.isEmpty)))
        segments.append(contentsOf: content)
        if let toolCalls = message["tool_calls"], toolCalls.isTruthy {
            guard case .array(let calls) = toolCalls else {
                throw Qwen4ChatEncoderError.invalidInput("tool_calls is not a list")
            }
            for call in calls { segments.append(contentsOf: try toolCallSegments(call)) }
        }
        segments.append(sp(imEnd, "asst/role", trainable: true))
        segments.append(sp("\n", "asst/role"))
    }

    /// One call: `<tool_call>` and `</tool_call>` are control tokens; the
    /// function/parameter markup between them is one data segment.
    static func toolCallSegments(_ call: Qwen4ChatJSON) throws -> [Qwen4ChatSegment] {
        guard call.isObject else {
            throw Qwen4ChatEncoderError.invalidInput("tool call is not an object")
        }
        let name: Qwen4ChatJSON
        let arguments: Qwen4ChatJSON?
        if let function = call["function"], function.isObject {
            name = function["name"] ?? .string("")
            arguments = function["arguments"]
        } else {
            name = call["name"] ?? .string("")
            arguments = call["arguments"]
        }
        guard let nameText = name.stringValue else {
            throw Qwen4ChatEncoderError.invalidInput("tool call name is not a string")
        }
        var body = "<function=\(nameText)>\n"
        for (key, value) in try normalizeArguments(arguments) {
            body += "<parameter=\(key)>\n\(value.stringValue ?? value.pythonJSON())\n</parameter>\n"
        }
        body += "</function>\n"
        return [
            Qwen4ChatSegment(
                text: "\(toolCallOpen)\n", allowSpecial: true, trainable: true, tag: "tc/open"),
            Qwen4ChatSegment(text: body, allowSpecial: false, trainable: true, tag: "tc/body"),
            Qwen4ChatSegment(
                text: toolCallClose, allowSpecial: true, trainable: true, tag: "tc/close"),
        ]
    }

    /// `_normalize_arguments` (strict): JSON string, object, or list of objects.
    static func normalizeArguments(_ arguments: Qwen4ChatJSON?) throws -> [(String, Qwen4ChatJSON)]
    {
        guard var arguments, arguments != .null else { return [] }
        if case .string(let text) = arguments {
            let stripped = Qwen4PythonWhitespace.strip(text)
            if stripped.isEmpty { return [] }
            do {
                arguments = try Qwen4ChatJSON.parse(stripped)
            } catch {
                throw Qwen4ChatEncoderError.invalidInput("tool arguments not valid JSON: \(text)")
            }
        }
        switch arguments {
        case .object(let members):
            return members.map { ($0.key, $0.value) }
        case .array(let items):
            var pairs: [(String, Qwen4ChatJSON)] = []
            for item in items {
                guard case .object(let members) = item else {
                    throw Qwen4ChatEncoderError.invalidInput("list argument element must be dict")
                }
                pairs.append(contentsOf: members.map { ($0.key, $0.value) })
            }
            return pairs
        default:
            throw Qwen4ChatEncoderError.invalidInput("unsupported arguments type")
        }
    }
}
