// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Fixes to the tool-call frame engine and the Qwen XML dialect that change
/// output only on inputs it used to get wrong:
///
/// - a frame after a held start-tag prefix that turns out to be text is found
///   (`ToolCallProcessor.frameTaggedChunk`);
/// - a parameter repeated within one Qwen XML call keeps its first value and
///   the repeat is dropped, streamed and complete, so the arguments never
///   hold a duplicate key and every JSON reader agrees (`.qwen35` kept the
///   last value and failed the streamed call, `.xmlFunction` kept the last,
///   `.nemotron` refused the call). The reference parser keeps the last
///   value; this deviates on purpose (`QwenXMLPayloadScanner.Payload.toolCall`,
///   `Qwen35ArgumentStreamer`);
/// - `.nemotron`, `.xmlFunction`, `.json`, `.gemma`, `.gemma4`, `.lfm2`,
///   `.glm4`, `.minimaxM2`, `.atem`, `.gptOSS` and `.kimiK2` keep the text
///   before a frame that stays open past its chunk, as `.qwen35` does;
/// - one framing line feed is stripped by Unicode scalar, so a value ending in
///   a carriage return keeps it (`QwenXMLPayloadScanner.trimmingFramingNewlines`);
/// - JSON values keep a leading U+FEFF (`parseJSONValue`);
/// - function and parameter names are everything up to `>` but a line break
///   (`QwenXMLPayloadScanner.acceptsParameterName`, `acceptsFunctionName`);
/// - JSON calls keep their arguments in generation order, with
///   `ToolArgumentOrder` on (`JSONMemberOrder`);
/// - the Qwen XML payload is matched by Unicode scalar, so a prepend mark at
///   the end of a value does not hide its `</parameter>`
///   (`QwenXMLPayloadScanner.scan`);
/// - the frame engine finds start and end tags by Unicode scalar, so a prepend
///   mark before a frame start or a combining mark after a close tag does not
///   hide the frame (`ToolCallProcessor`, C3 and C4);
/// - at the end of generation the frame engine drops a trailing partial end
///   tag before parsing, so a call cut inside its end tag after its payload
///   closed (`</function>\n</tool_`) is returned
///   (`ToolCallProcessor.processEOSSegments`), and `.xmlFunction` reads such a
///   frame as one frame even when a value holds `<tool_call>`
///   (`XMLFunctionParser.parseEOS`);
/// - the server's reasoning parsers (MLXLMServer: think tags, Gemma 4
///   channels, Harmony) find their markers literally and hold back partial
///   markers by Unicode scalar, so a prepend mark before a marker or a
///   combining mark after one does not keep the answer in the reasoning, or
///   lose it (`ReasoningParserHelpers.markerRange`), and so does
///   `ReasoningEventEmitter` (ChatSession and the generate loop's reasoning
///   events);
/// - Gemma's `<|"|>` / `<escape>` value markers (`GemmaArgumentValueParser`,
///   `StructuredTextScanner` for marker dialects, and the compatibility path
///   for unconstrained output), the GLM-5 frame start
///   (`GLM5ToolStream`) and Flint's `<arg_key>` / `<arg_value>`
///   (`FlintToolCallParser`) are read by Unicode scalar, so a mark at a value's
///   edge or before a frame neither swallows an argument nor loses the call;
///   so are the `.glm4`, `.minimaxM2` and `.atem` tags and the `.lfm2`
///   (Pythonic) quotes (`StructuredTextScanner.scalarWalk`,
///   `PythonLiteralParser`);
/// - `StopStringFilter` (the non-CBv2 generate path's configured stop strings)
///   finds stops literally and holds partial ones by Unicode scalar, as the
///   CBv2 `StopHoldback` does;
/// - the legacy path (`ToolCallPolicy(returnsFailedCallsAsText: false)`):
///   `TextToolCallRecoveryScanner` finds signals and closes literally and holds
///   partial markers by scalar, `ToolCallFrameScanner.frameEnd` and
///   `JSONLeadingObjectScanner` read by scalar.
///
/// `DARKBLOOM_TOOL_PARSER_FIXES=0` (or `false`, `no`, `off`; read once per
/// process) restores the earlier behaviour of all of them.
public enum ToolParserFixes {
    public static let environmentKey = "DARKBLOOM_TOOL_PARSER_FIXES"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal package static var override: Bool?

    package static var isEnabled: Bool { override ?? enabledInProcess }
}

/// At a token limit, a held proper prefix of a Gemma start tag (`<|`,
/// `<|tool_c`, `<start_`) is the answer's text, not a call the limit cut
/// (`ToolCallProcessor.finishGemmaFrameAtLimit`): Gemma 4 writes `<|tool_call>`
/// as one special token, so a partial one never opened a frame. It leaves as
/// text and counts no failed or cut call (TC, 0.11.0); a stop already releases
/// it so (`releaseHeldStartTag`).
///
/// `DARKBLOOM_GEMMA_HELD_START_AT_LIMIT_TEXT`: on unless `0`, `off`, `false`
/// or `no`, which restores settling such a prefix as a cut call (its text
/// dropped). Read once per process; tests set `override`.
public enum GemmaHeldStartAtLimit {
    public static let environmentKey = "DARKBLOOM_GEMMA_HELD_START_AT_LIMIT_TEXT"

    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal package static var override: Bool?

    package static var isEnabled: Bool { override ?? enabledInProcess }
}
