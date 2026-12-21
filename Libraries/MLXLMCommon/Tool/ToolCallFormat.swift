// Copyright © 2025 Apple Inc.

import Foundation

// MARK: - ToolCallParser Protocol

/// Protocol for parsing tool call content from model output.
///
/// Different models use different formats for tool calls. This protocol provides
/// a common interface for parsing tool calls from model output text.
///
/// Reference: https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/tool_parsers
public protocol ToolCallParser: Sendable {
    /// The start tag that indicates a tool call is beginning.
    /// Returns `nil` for inline formats that don't use wrapper tags.
    var startTag: String? { get }

    /// The end tag that indicates a tool call has ended.
    /// Returns `nil` for inline formats that don't use wrapper tags.
    var endTag: String? { get }

    /// Additional model-specific start tags accepted by this parser.
    var alternateStartTags: [String] { get }

    /// Additional model-specific end tags accepted by this parser.
    var alternateEndTags: [String] { get }

    /// Select the matching end delimiter when a parser accepts multiple frames.
    func endTags(forStartTag startTag: String) -> [String]

    /// Whether an unframed JSON object is native call syntax for this parser.
    var supportsBareJSON: Bool { get }

    /// Whether a declared tool name that begins a line, followed by a JSON
    /// arguments object, is native call syntax for this parser.
    ///
    /// The dialect has no markers, so `ToolCallProcessor` detects it only when
    /// tool schemas are supplied and the name is one of them.
    var supportsMarkerlessNamedJSON: Bool { get }

    /// Parse the content into a `ToolCall`.
    /// - Parameters:
    ///   - content: The text content to parse (may include tags)
    ///   - tools: Optional tool schemas for type-aware parsing
    /// - Returns: A `ToolCall` if parsing succeeds, `nil` otherwise
    func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall?

    /// Parse remaining buffered content at end-of-sequence.
    ///
    /// Called when generation ends to extract any tool calls still in the buffer.
    /// The default implementation splits on `startTag` (if present) and parses
    /// each segment individually.
    func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall]

    /// Parse one complete start/end frame into every call it carries.
    /// Formats whose frame holds a single call use the default (`parse`);
    /// LFM2 lists all calls of a turn inside one frame.
    func parseFrame(content: String, tools: [[String: any Sendable]]?) -> [ToolCall]
}

extension ToolCallParser {
    public var alternateStartTags: [String] { [] }
    public var alternateEndTags: [String] { [] }
    public func endTags(forStartTag startTag: String) -> [String] { acceptedEndTags }

    package var acceptedStartTags: [String] {
        ([startTag].compactMap { $0 } + alternateStartTags)
    }

    package var acceptedEndTags: [String] {
        ([endTag].compactMap { $0 } + alternateEndTags)
    }

    public var supportsBareJSON: Bool { false }
    public var supportsMarkerlessNamedJSON: Bool { false }

    public func parseFrame(content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        parse(content: content, tools: tools).map { [$0] } ?? []
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        let startTags = acceptedStartTags
        if let startTag = startTags.first {
            var normalized = toolCallBuffer
            for alternateStartTag in startTags.dropFirst() {
                normalized = normalized.replacingOccurrences(of: alternateStartTag, with: startTag)
            }
            return
                normalized
                .components(separatedBy: startTag)
                .filter { !$0.isEmpty }
                .compactMap { parse(content: $0, tools: tools) }
        } else {
            guard let toolCall = parse(content: toolCallBuffer, tools: tools) else {
                return []
            }
            return [toolCall]
        }
    }
}

// MARK: - ToolCallFormat Enum

/// Supported tool call formats for different language models.
///
/// This enum defines the various tool call formats used by different LLM families.
/// Each format has its own syntax for encoding function names and arguments.
///
/// The raw string values can be used for JSON serialization or CLI parameters.
///
/// Reference: https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/tool_parsers
public enum ToolCallFormat: String, Hashable, Sendable, Codable, CaseIterable {
    /// Default JSON format used by Llama, Qwen, and most models.
    /// Example: `<tool_call>{"name": "func", "arguments": {...}}</tool_call>`
    case json

    /// LFM2/LFM2.5 Pythonic format with model-specific tags; one frame may
    /// carry several calls (`LFM2ToolCallParser`).
    /// Example: `<|tool_call_start|>[func(arg='value'), other()]<|tool_call_end|>`
    case lfm2
    case dsml

    /// XML function format used by Nemotron, Qwen3 Coder, Qwen3 Next, and similar models.
    /// Example: `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`
    case xmlFunction = "xml_function"

    /// Nemotron accepts the native complete function frame with or without
    /// the outer tool_call wrapper. It never enables bare JSON recovery.
    case nemotron

    /// Qwen 3.5's XML function format with a framed Hermes-JSON compatibility dialect.
    ///
    /// Qwen 3.5 is prompted to emit `xmlFunction`, but can sporadically emit the
    /// Qwen/Hermes JSON dialect used by earlier Qwen models instead. Both dialects
    /// use the same `<tool_call>` frame; this format accepts either payload without
    /// enabling bare JSON recovery.
    case qwen35 = "qwen3_5"

    /// MiMo V2 native complete XML frame with byte-preserving raw strings.
    case mimoV2 = "mimo_v2"

    /// GLM4 format with arg_key/arg_value tags, plus GLM-4-0414's markerless
    /// function-name-then-JSON dialect.
    /// Examples: `<tool_call>func<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
    /// and `func\n{"k": "v"}` (detected only for a declared tool).
    case glm4

    /// Strict Recursive Flint framing with opaque, whitespace-preserving values.
    case flint

    /// Complete native GLM5 frames with schema-disambiguated raw strings/JSON.
    /// Parsing does not advertise engine support or constrained decoding.
    case glm5

    /// Gemma function call format with the superset parser. It accepts the
    /// older Gemma frame (`<start_function_call>`) and the Gemma 4 frame
    /// (`<|tool_call>`), with either escape marker. `infer(from:)` maps every
    /// Gemma model type to this format.
    /// Example: `<|tool_call>call:name{key:value,k:<|"|>str<|"|>}<tool_call|>`
    case gemma

    /// Gemma4 function call format. It accepts only the Gemma 4 frame.
    /// Example: `<|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>`
    case gemma4

    /// Kimi K2 format with functions prefix.
    /// Example: `functions.name:0<|tool_call_argument_begin|>{"key": "value"}`
    case kimiK2 = "kimi_k2"

    /// MiniMax M2 format with invoke/parameter tags.
    /// Example: `<invoke name="f"><parameter name="k">v</parameter></invoke>`
    case minimaxM2 = "minimax_m2"

    /// Muse Glimmer's Onyx ATEM invoke/parameter format.
    /// Example: `<atem:function_calls><atem:invoke name="f">...</atem:invoke></atem:function_calls>`
    case atem

    /// Mistral V11+ format with [TOOL_CALLS] and [ARGS] delimiters.
    /// Example: `[TOOL_CALLS]get_weather [ARGS]{"location": "Tokyo"}`
    case mistral

    /// Llama 3 inline JSON format.
    /// Example: `<|python_tag|>{ "name": "func", "parameters": {...} }`
    case llama3

    /// GPT-OSS full Harmony response protocol.
    ///
    /// Not a tool-call JSON dialect: selects the Harmony frame parser + router
    /// (channels, recipients, terminators). Tool calls appear only as
    /// `commentary to=functions.<name>` frames within that protocol.
    /// Example: `<|channel|>commentary to=functions.get_weather<|message|>{"location": "Tokyo"}<|call|>`
    case gptOSS = "gpt_oss"

    /// OpenAI Harmony tool-call frames parsed as plain text (the server path).
    /// Example: `<|start|>assistant to=functions.f<|channel|>commentary json<|message|>{"k":"v"}<|call|>`
    case harmony

    // MARK: - Factory Methods

    /// Create the appropriate parser for this format.
    /// - Returns: A parser instance configured for this format
    public func createParser() -> any ToolCallParser {
        switch self {
        case .json:
            return JSONToolCallParser(
                startTag: "<tool_call>", endTag: "</tool_call>", supportsBareJSON: true)
        case .dsml: return DSMLToolCallParser()
        case .lfm2:
            return LFM2ToolCallParser()
        case .xmlFunction:
            return XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
        case .nemotron:
            return XMLFunctionParser(
                startTag: "<tool_call>", endTag: "</tool_call>", acceptBareFunction: true)
        case .qwen35:
            return Qwen35ToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
        case .mimoV2:
            return MiMoV2ToolCallParser()
        case .glm4:
            return GLM4ToolCallParser()
        case .flint:
            return FlintToolCallParser()
        case .glm5:
            return GLM5ToolCallParser()
        case .gemma:
            return GemmaFunctionParser()
        case .gemma4:
            return GemmaFunctionParser(
                startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: "<|\"|>")
        case .kimiK2:
            return KimiK2ToolCallParser()
        case .minimaxM2:
            return MiniMaxM2ToolCallParser()
        case .atem:
            return ATEMToolCallParser()
        case .mistral:
            return MistralToolCallParser()
        case .llama3:
            return Llama3ToolCallParser()
        case .gptOSS:
            return JSONToolCallParser(startTag: "<tool_call>", endTag: "</tool_call>")
        case .harmony:
            return HarmonyToolCallParser()
        }
    }

    /// Builds the response-protocol decoder used by streaming text generation.
    ///
    /// Ordinary formats share the detokenized tool-call decoder. Protocols
    /// with token-level framing provide their own implementation here, keeping
    /// concrete model behavior out of the generic evaluation loop.
    package func makeTokenStreamDecoder(
        tokenizer: any Tokenizer,
        tools: [[String: any Sendable]]?,
        stopStrings: Set<String>,
        toolCallPolicy: ToolCallPolicy = .init()
    ) -> any TokenStreamDecoder {
        if let decoder = makeProtocolTokenStreamDecoder(
            tokenizer: tokenizer, tools: tools, stopStrings: stopStrings,
            toolCallPolicy: toolCallPolicy)
        {
            return decoder
        }
        return StandardTokenStreamDecoder(
            tokenizer: tokenizer, format: self, tools: tools, stopStrings: stopStrings,
            toolCallPolicy: toolCallPolicy)
    }

    /// Builds a decoder only for formats which own a framed token protocol.
    /// Generic callers use this factory and never depend on an Onyx/Harmony
    /// concrete type. Plain text tool syntaxes return `nil` and stay on their
    /// standard detokenized routing path.
    package func makeProtocolTokenStreamDecoder(
        tokenizer: any Tokenizer,
        tools: [[String: any Sendable]]?,
        stopStrings: Set<String>,
        toolCallPolicy: ToolCallPolicy = .init()
    ) -> (any TokenStreamDecoder)? {
        switch self {
        case .gptOSS:
            return HarmonyStreamAdapter(
                tokenizer: tokenizer, tools: tools, stopStrings: stopStrings,
                toolCallPolicy: toolCallPolicy)

        case .atem:
            // Fork: the policy can select the reading of the reference servers.
            if toolCallPolicy.onyxParsing == .referenceParity {
                return OnyxReferenceStreamAdapter(
                    tokenizer: tokenizer, tools: tools, stopStrings: stopStrings,
                    toolCallPolicy: toolCallPolicy)
            }
            return OnyxStreamAdapter(
                tokenizer: tokenizer, tools: tools, stopStrings: stopStrings,
                toolCallPolicy: toolCallPolicy)

        case .json, .lfm2, .dsml, .xmlFunction, .nemotron, .qwen35, .mimoV2, .glm4, .flint, .glm5,
            .gemma, .gemma4, .kimiK2, .minimaxM2, .mistral, .llama3, .harmony:
            return nil
        }
    }

    /// Cache-reuse rules required by this protocol's on-device token stream.
    ///
    /// Most formats are plain text dialects: what the model generates is what a
    /// chat-template re-render produces, so the standard prefix rules suffice
    /// and this returns no extra rules. A protocol that keeps state in the KV
    /// cache which the template cannot reproduce contributes a rule here.
    ///
    /// - Parameter tokenizer: used to resolve protocol control tokens; a
    ///   tokenizer lacking them yields no rules, leaving the model on the
    ///   standard path.
    func promptCacheReuseRules(tokenizer: any Tokenizer) -> [any PromptCacheReuseRule] {
        switch self {
        case .gptOSS:
            return HarmonyToolRestartRule(tokenizer: tokenizer).map { [$0] } ?? []
        case .atem:
            return OnyxToolRestartRule(tokenizer: tokenizer).map { [$0] } ?? []
        case .json, .lfm2, .dsml, .xmlFunction, .nemotron, .qwen35, .mimoV2, .glm4, .flint, .glm5,
            .gemma, .gemma4, .kimiK2, .minimaxM2, .mistral, .llama3, .harmony:
            return []
        }
    }

    /// Number of structured call commits a protocol's chat-template render
    /// contributes to the prompt. Harmony renders at most one call per
    /// assistant message; Onyx renders every call as its own assistant frame.
    func promptCacheStructuredToolCallCount(in messages: [Chat.Message]) -> Int {
        switch self {
        case .gptOSS:
            messages.count {
                $0.role == .assistant && $0.tool?.calls?.isEmpty == false
            }
        case .atem:
            messages.reduce(into: 0) { count, message in
                if message.role == .assistant {
                    count += message.tool?.calls?.count ?? 0
                }
            }
        case .json, .lfm2, .dsml, .xmlFunction, .nemotron, .qwen35, .mimoV2, .glm4, .flint, .glm5,
            .gemma, .gemma4, .kimiK2, .minimaxM2, .mistral, .llama3, .harmony:
            0
        }
    }

    /// Generate an ID compatible with this tool-call syntax.
    func generateToolCallID() -> String {
        let uuid = UUID().uuidString.replacingOccurrences(of: "-", with: "")

        switch self {
        case .mistral:
            return String(uuid.prefix(9))
        default:
            return "call_" + uuid.lowercased()
        }
    }

    /// Infer the tool call format based on model type from config.json.
    ///
    /// This method maps known model types to their corresponding tool call formats,
    /// enabling automatic format detection when loading models.
    ///
    /// - Parameters:
    ///   - modelType: The `model_type` value from config.json
    ///   - configData: The raw config.json data for inspecting secondary signals (e.g. `rope_scaling` for Llama 3)
    /// - Returns: The appropriate `ToolCallFormat`, or `nil` to use the default format
    public static func infer(from modelType: String, configData: Data? = nil) -> ToolCallFormat? {
        let type = modelType.lowercased()
        if type == "flint" { return .flint }

        // Exact native config identity; no prefix/legacy-MiMo architecture alias.
        if type == "mimo_v2" { return .mimoV2 }

        if ["glm5_next", "glm5_next_text", "glm5_next_mtp"].contains(type) { return .glm5 }

        // Muse Glimmer's Onyx protocol. Exact identity: the format replaces the
        // whole response protocol, not one payload shape.
        if type == "muse_glimmer" { return .atem }

        // Llama family (need secondary signal for Llama 3 vs 1/2)
        if type == "llama" {
            guard let data = configData,
                let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { return nil }

            // Secondary signal 1: vocab_size >= 128000 (Llama 3 uses 128256, Llama 2 uses 32000)
            if let vocabSize = json["vocab_size"] as? Int, vocabSize >= 128000 {
                return .llama3
            }

            // Secondary signal 2: rope_scaling with rope_type == "llama3"
            if let ropeScaling = json["rope_scaling"] as? [String: Any],
                let ropeType = ropeScaling["rope_type"] as? String,
                ropeType == "llama3"
            {
                return .llama3
            }

            return nil
        }

        if (type == "deepseek_v4" || type.hasPrefix("deepseek_v4_")),
            ProcessInfo.processInfo.environment["DARKBLOOM_DEEPSEEK_V4_DSML"] != "0"
        { return .dsml }
        // LFM2 family (lfm2, lfm2_moe, lfm2_5, lfm25, etc.)
        if type.hasPrefix("lfm2") {
            return .lfm2
        }

        // GLM4 family (glm4, glm4_moe, glm4_moe_lite, etc.)
        if type.hasPrefix("glm4") {
            return .glm4
        }

        // Gemma family. `gemma4` (and `gemma4_text`, etc.) resolve to `.gemma`:
        // its superset parser accepts both Gemma frames. ToolTests and
        // ToolCallParserIntegrationTests check this mapping.
        if type.hasPrefix("gemma") || type == "diffusion_gemma" {
            return .gemma
        }

        // Nemotron family (nemotron_h, etc.)
        if type.hasPrefix("nemotron") {
            return .nemotron
        }

        // Qwen3.5 family (qwen3_5, qwen3_5_moe, etc.). Resolves to `.qwen35`,
        // not `.xmlFunction`: the model is prompted for the XML dialect but
        // sporadically emits its older Hermes-JSON dialect inside the same
        // <tool_call> frame; a pure XML parser returns nil on those and the
        // call is lost as plain text. `.qwen35` tries XML first (existing
        // behavior unchanged) and falls back to framed JSON.
        if type.hasPrefix("qwen3_5") || type == "prism_hadamard_qwen35" {
            return .qwen35
        }

        // Native Qwen4 shares this framed tool wire format, not Qwen3.5's
        // model architecture. Accept both published XML and framed JSON while
        // retaining the ordinary schema/selection validation boundary.
        if type == "qwen4_exp" || type == "qwen4_exp_text" || type == "qwen4_moe"
            || type == "qwen4_moe_text"
        {
            return .qwen35
        }

        // Qwen3-Next family (qwen3_next, etc.)
        if type.hasPrefix("qwen3_next") {
            return .xmlFunction
        }

        // GPT-OSS / OpenAI Harmony family.
        if type == "gpt_oss" {
            return .harmony
        }

        // Mistral3 family (mistral3, mistral3_text, etc.)
        if type.hasPrefix("mistral3") {
            return .mistral
        }

        return nil
    }
}
