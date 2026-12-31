// Copyright © 2025 Apple Inc.

import Foundation

/// Processes generated text to detect and extract tool calls during streaming generation.
///
/// `ToolCallProcessor` handles the streaming detection of tool calls in model output,
/// buffering partial content and extracting complete tool calls when detected.
///
/// Example:
/// ```swift
/// let processor = ToolCallProcessor(format: .lfm2)
/// for chunk in generatedChunks {
///     if let text = processor.processChunk(chunk) {
///         // Regular text to display
///         print(text)
///     }
/// }
/// // After generation completes:
/// for toolCall in processor.toolCalls {
///     // Handle extracted tool calls
///     print(toolCall.function.name)
/// }
/// ```
public class ToolCallProcessor {

    /// An ordered item emitted while processing generated output.
    public enum Output: Sendable, Equatable {
        case response(String)
        case toolCall(ToolCall)
        case rejectedToolCall(RejectedToolCall)
    }

    // MARK: - Properties

    private let validationPolicy: ToolCallValidationPolicy
    private let format: ToolCallFormat
    private let parser: any ToolCallParser
    private let tools: [[String: any Sendable]]?

    /// True when the frame state machine handles this processor's chunks. See
    /// `init` for when it is selected. It does no cross-dialect recovery,
    /// authorization or schema validation; a frame that fails to parse comes
    /// back as visible text and counts in `parseFailureCount`.
    private let usesFrameEngine: Bool

    // Frame state machine only.
    private let qwenStructuredFrames: Bool
    /// `.qwen35` ends XML values by `QwenXMLValueClose`; `.mimoV2` reads its
    /// own to the first `</parameter>`.
    private let qwenFramesCloseValuesByRule: Bool
    private var qwenFrameScanner: Qwen35ToolFrameScanner?
    private let strictGemma: Bool
    private let glm5Stream: GLM5ToolStream?
    private var gemmaFrameScanner: GemmaToolFrameScanner?
    private let flintFrames: Bool
    private var flintFrameScanner: FlintToolFrameScanner?
    /// Unmatched end of the scanned payload, shorter than the longest end
    /// tag: other formats search only it plus each appended chunk.
    private var endTagScanTail: String.UnicodeScalarView?
    private var activeEndTags: [String]?
    private let streaming: ToolCallStreamingOptions?
    private var callStream: CallStream?
    private var frameParseFailures = 0

    // Recovery state machine only.
    private let allowedToolNames: Set<String>?
    private let supportsBareJSONFallback: Bool
    private let namedJSONScanner: NamedJSONCallScanner?
    private var recoveryScanner: TextToolCallRecoveryScanner?
    private let maxJSONFallbackBufferLength = 32_768
    private let maximumToolCallBufferByteCount = 65_536
    private let jsonObjectScanner = JSONLeadingObjectScanner(startCharacter: "{")
    private var state = State.normal
    private var toolCallBuffer = ""
    private var hasExplicitInlineMarker = false
    private var emittedToolCallIDs: Set<String> = []
    private var orderedOutputQueue: [Output] = []
    private var orderedOutputEnabled = false

    /// The tool calls extracted during processing.
    public var toolCalls: [ToolCall] = []

    /// Tool-call-shaped outputs that were parsed incompletely, were malformed,
    /// or failed authorization.
    public private(set) var rejectedToolCalls: [RejectedToolCall] = []

    /// Total rejected calls observed by this processor, including drained calls.
    public private(set) var rejectedToolCallCount = 0

    /// Provenance for every call produced by cross-dialect recovery, in source
    /// order. Calls produced by the selected native parser are not included.
    public private(set) var recoveryEvents: [ToolCallRecoveryEvent] = []

    /// Total calls promoted by cross-dialect recovery, including events that
    /// have already been drained by a diagnostic consumer.
    public private(set) var recoveredToolCallCount = 0

    /// Number of tool-shaped buffers that failed to become a call. The frame
    /// state machine counts frames returned as text; the recovery state
    /// machine counts rejections. Content is never included in telemetry.
    public var parseFailureCount: Int {
        usesFrameEngine ? frameParseFailures : rejectedToolCallCount
    }

    // MARK: - State Enum

    private enum State {
        case normal
        case potentialToolCall
        case collectingToolCall
        case collectingJSONToolCall
        /// An oversized explicit attempt is ignored until EOS. Resuming in the
        /// middle of its syntax could turn argument data into a new call.
        case quarantiningOversizedToolCall
    }

    private enum TaggedStartMode {
        case none
        case tagged
        case bareJSON
    }

    /// Exposure state of the frame being collected in streaming mode. A
    /// reference, so mutating the streamer never copies the argument text it
    /// has accumulated (a value copy made each chunk quadratic).
    private final class CallStream {
        var streamer: any ToolCallArgumentStreamer
        let startTagScalars: Int
        /// Payload scalars handed to the streamer; `pending` follows them.
        var fedScalars = 0
        /// Payload tail withheld because it may begin the end tag.
        var pending = String.UnicodeScalarView()
        var primed = false
        var exposed = false
        /// The call completes in one piece (name rejected or not renderable).
        var declined = false

        init(streamer: any ToolCallArgumentStreamer, startTagScalars: Int) {
            self.streamer = streamer
            self.startTagScalars = startTagScalars
        }
    }

    // MARK: - Initialization

    /// Initialize with a specific tool call format.
    /// - Parameters:
    ///   - format: The tool call format to use (defaults to `.json` for standard JSON format)
    ///   - tools: Optional tool schemas for type-aware parsing and authorization.
    ///     `nil` accepts any parsed function name; a supplied array, including
    ///     an empty one, authorizes only the names it declares.
    ///     A nonempty declaration also enables bounded cross-dialect recovery;
    ///     only an exactly declared function name can be promoted by recovery.
    ///   - toolCallPolicy: The state machine and its rules. The default selects the
    ///     frame state machine (``ToolCallPolicy/returnsFailedCallsAsText``). With
    ///     `returnsFailedCallsAsText: false`, upstream's recovery state machine applies
    ///     conservative recovery and permissive schema validation by default;
    ///     tool-name authorization always applies.
    ///   - strictGemma: Enables strict function-call parsing and frame scanning for `.gemma` format.
    ///   - streaming: Exposes calls while they are generated through the
    ///     segment API, for formats with an incremental argument renderer.
    ///
    /// The frame state machine also handles `strictGemma`, `streaming`,
    /// parsers with more than one start tag, and the Flint, GLM5, MiMo V2,
    /// Nemotron and Harmony formats. The recovery and validation rules of
    /// `toolCallPolicy` do not apply to it.
    public init(
        format: ToolCallFormat = .json,
        tools: [[String: any Sendable]]? = nil,
        toolCallPolicy: ToolCallPolicy = .init(),
        strictGemma: Bool = false,
        streaming: ToolCallStreamingOptions? = nil
    ) {
        self.validationPolicy = toolCallPolicy.validation
        self.format = format
        self.strictGemma = strictGemma && format == .gemma
        self.flintFrames = format == .flint
        self.parser = self.strictGemma ? GemmaFunctionParser(strict: true) : format.createParser()
        self.tools = tools
        self.glm5Stream = format == .glm5 ? GLM5ToolStream(tools: tools) : nil
        // MiMo shares only the structural XML frame scanner. Its payload
        // parser/EOS policy remains a separate strict dialect.
        self.qwenStructuredFrames = format == .qwen35 || format == .mimoV2
        self.qwenFramesCloseValuesByRule = format == .qwen35 && QwenXMLValueClose.isEnabled
        // Strict Gemma frames may legally contain their end tag inside
        // quoted values; they keep complete-frame exposure.
        self.streaming =
            ToolCallStreamingOptions.supports(format) && !self.strictGemma ? streaming : nil
        let frameFormats: Set<ToolCallFormat> = [.flint, .glm5, .mimoV2, .nemotron, .harmony]
        self.usesFrameEngine =
            toolCallPolicy.returnsFailedCallsAsText || self.streaming != nil || self.strictGemma
            || frameFormats.contains(format) || parser.acceptedStartTags.count > 1
        self.allowedToolNames = tools.map { tools in
            Set(
                tools.compactMap { tool in
                    (tool["function"] as? [String: any Sendable])?["name"] as? String
                })
        }
        self.supportsBareJSONFallback = !usesFrameEngine && parser.supportsBareJSON
        self.namedJSONScanner =
            !usesFrameEngine && parser.supportsMarkerlessNamedJSON
            ? allowedToolNames.flatMap(NamedJSONCallScanner.init(toolNames:)) : nil
        self.recoveryScanner =
            usesFrameEngine
            ? nil
            : TextToolCallRecoveryScanner(
                primaryFormat: format,
                policy: toolCallPolicy.recovery,
                tools: tools,
                allowedToolNames: self.allowedToolNames)
    }

    /// True when `processChunkSegments` exposes calls before their frames
    /// close. Complete calls then arrive as segments, never in `toolCalls`.
    public var streamsCalls: Bool { streaming != nil }

    // MARK: - Computed Properties

    /// Whether this processor uses inline format (no start tag).
    private var isInlineFormat: Bool {
        parser.acceptedStartTags.isEmpty
    }

    /// The first characters of accepted start tags for quick detection.
    private var startTagFirstChars: [Character] {
        Array(Set(parser.acceptedStartTags.compactMap(\.first)))
    }

    /// The first character of the start tag for quick detection.
    private var startTagFirstChar: Character? {
        parser.startTag?.first
    }

    /// Whether the selected format frames calls with `<tool_call>` tags and
    /// therefore closes frames only after a structurally complete payload.
    private var usesStructuralToolCallFrame: Bool {
        parser.startTag == ToolCallFrameScanner.startTag
            && parser.endTag == ToolCallFrameScanner.endTag
    }

    // MARK: - Public Methods

    /// Process a generated text chunk and extract any tool call content.
    /// - Parameter chunk: The text chunk to process
    /// - Returns: Regular text that should be displayed (non-tool call content), or `nil` if buffering
    public func processChunk(_ chunk: String) -> String? {
        if usesFrameEngine {
            return frameChunk(chunk)
        }
        guard recoveryScanner != nil else {
            return processNativeChunk(chunk)
        }
        if recoveryScanner!.consumeIfPassThrough(chunk) {
            if state == .normal,
                isInlineFormat || startTagFirstChar == "<" || startTagFirstChar == "["
            {
                recordResponse(chunk)
                return chunk
            }
            return processNativeChunk(chunk)
        }

        let recovered = recoveryScanner!.process(chunk)
        return processRecoveryOutputs(recovered)
    }

    /// Sends text not claimed by recovery through the selected native parser.
    private func processNativeChunk(_ chunk: String) -> String? {
        if state == .normal, let match = namedJSONCall(opening: chunk) {
            appendToolCall(match.call, rawText: String(chunk[..<match.end]))
            // The lexer already classified this text; do not lex it again.
            return match.end == chunk.endIndex
                ? nil : processNativeChunk(String(chunk[match.end...]))
        }
        if isInlineFormat {
            return processInlineChunk(chunk)
        }
        return processTaggedChunk(chunk)
    }

    /// A markerless `name\n{json}` call at the start of `chunk`, with the
    /// index where it ends.
    ///
    /// The recovery lexer holds such a candidate until its arguments object
    /// closes and then delivers it whole, so no buffering happens here. The
    /// scanner exists only with declared tools, which also means the lexer
    /// exists, so every chunk seen here has already been lexed.
    private func namedJSONCall(opening chunk: String) -> (call: ToolCall, end: String.Index)? {
        guard let namedJSONScanner,
            case .complete(_, let arguments) = namedJSONScanner.scan(chunk[...]),
            let call = parser.parse(content: String(chunk[..<arguments.endIndex]), tools: tools)
        else { return nil }
        return (call, arguments.endIndex)
    }

    /// Processes a generated chunk and removes its output in source order.
    ///
    /// Tool protocol syntax that does not parse as a call is not emitted as a
    /// response. Use this streaming operation when tool calls and response text
    /// must retain their relative order. Do not mix this API with `processChunk`,
    /// `processEOS`, or `drainToolCalls()` on the same processor instance.
    public func processChunkOutputs(_ chunk: String) -> [Output] {
        orderedOutputEnabled = true
        if usesFrameEngine {
            return frameChunkOutputs(chunk)
        }
        let outputCount = orderedOutputQueue.count
        let visible = processChunk(chunk)
        if orderedOutputQueue.count == outputCount, let visible {
            recordResponse(sanitizingProtocol: visible)
        }
        _ = drainToolCalls()
        _ = drainRejectedToolCalls()
        return drainOrderedOutputs()
    }

    /// Removes and returns every parsed call in parse order.
    /// A second call returns an empty array until more chunks are processed.
    public func drainToolCalls() -> [ToolCall] {
        guard !toolCalls.isEmpty else { return [] }
        let drained = toolCalls
        toolCalls.removeAll(keepingCapacity: true)
        return drained
    }

    /// Removes and returns every rejected call in source order.
    /// A second call returns an empty array until more rejections are observed.
    public func drainRejectedToolCalls() -> [RejectedToolCall] {
        guard !rejectedToolCalls.isEmpty else { return [] }
        let drained = rejectedToolCalls
        rejectedToolCalls.removeAll(keepingCapacity: true)
        return drained
    }

    /// Removes and returns every cross-dialect recovery event in source order.
    /// A second call returns an empty array until more calls are recovered.
    public func drainRecoveryEvents() -> [ToolCallRecoveryEvent] {
        guard !recoveryEvents.isEmpty else { return [] }
        let drained = recoveryEvents
        recoveryEvents.removeAll(keepingCapacity: true)
        return drained
    }

    /// Process end-of-sequence, parsing any buffered content as tool call(s).
    ///
    /// Call this when generation ends (e.g., on EOS token) to handle formats
    /// whose end tag is never delivered as text (e.g., Mistral where `</s>`
    /// is intercepted at the token ID level).
    ///
    /// For formats with end tags that appear in the text stream, the buffer
    /// will already be empty at generation end, making this a no-op.
    ///
    /// - Parameter returnBufferedText: When `true`, returns residual text if no
    ///   tool call was parsed from the buffered content.
    /// - Returns: Residual buffered text that should be emitted as regular output,
    ///   or `nil` when the buffer was fully parsed as tool call content (or when
    ///   `returnBufferedText` is `false`).
    @discardableResult
    public func processEOS(returnBufferedText: Bool = false) -> String? {
        if usesFrameEngine {
            return frameEOS(returnBufferedText: returnBufferedText)
        }
        let recoveredText = finishRecoveryStream()
        return combine(
            recoveredText,
            processNativeEOS(returnBufferedText: returnBufferedText))
    }

    private func processNativeEOS(returnBufferedText: Bool) -> String? {
        if state == .quarantiningOversizedToolCall {
            state = .normal
            toolCallBuffer = ""
            hasExplicitInlineMarker = false
            return nil
        }
        guard
            state == .collectingToolCall || state == .potentialToolCall
                || state == .collectingJSONToolCall
        else { return nil }
        guard !toolCallBuffer.isEmpty else {
            state = .normal
            hasExplicitInlineMarker = false
            return nil
        }

        let buffered = toolCallBuffer
        let terminalState = state
        var parsedCalls = parser.parseEOS(buffered, tools: tools)
        let usedRecovery = parsedCalls.isEmpty
        if parsedCalls.isEmpty {
            parsedCalls = recoveryScanner?.recoverEOSPayloads(buffered) ?? []
        }
        let acceptedCalls = appendToolCalls(parsedCalls, rawText: buffered)
        if usedRecovery {
            collectRecoveryEvents(acceptedCandidates: acceptedCalls)
        }

        let didReject: Bool
        if parsedCalls.isEmpty,
            let reason = rejectionReasonForResidual(
                buffered, state: terminalState, explicitInlineMarker: hasExplicitInlineMarker)
        {
            appendRejectedToolCall(
                reason: reason,
                rawText: buffered,
                detail: reason.diagnosticDetail)
            didReject = true
        } else {
            didReject = false
        }

        toolCallBuffer = ""
        state = .normal
        hasExplicitInlineMarker = false

        return returnBufferedText && parsedCalls.isEmpty && !didReject ? buffered : nil
    }

    /// Finishes processing and removes residual output in source order.
    ///
    /// This preserves non-tool text following EOS-delimited calls. Do not mix
    /// this API with the legacy processing and draining APIs.
    public func processEOSOutputs() -> [Output] {
        orderedOutputEnabled = true
        if usesFrameEngine {
            return frameEOSOutputs()
        }
        _ = finishRecoveryStream()
        if format == .mistral, let outputs = processMistralEOSOutputs() {
            orderedOutputQueue.removeAll(keepingCapacity: true)
            return outputs
        }
        if format == .lfm2, let outputs = processLFM2EOSOutputs() {
            orderedOutputQueue.removeAll(keepingCapacity: true)
            return outputs
        }

        let outputCount = orderedOutputQueue.count
        let visible = processNativeEOS(returnBufferedText: true)
        if orderedOutputQueue.count == outputCount, let visible {
            recordEOSResidual(visible)
        }
        _ = drainToolCalls()
        _ = drainRejectedToolCalls()
        return drainOrderedOutputs()
    }

    private func processRecoveryOutputs(_ outputs: [TextToolCallRecoveryScanner.Output])
        -> String?
    {
        var visible: String?
        var acceptedCandidates: [Bool] = []
        for output in outputs {
            switch output {
            case .text(let text):
                visible = combine(visible, processNativeChunk(text))
            case .protectedText(let text):
                // The recovery lexer has already classified this as inert
                // response data. Routing it through the native parser would
                // reopen the trust boundary and allow calls hidden in
                // reasoning, code, or JSON strings to execute.
                recordResponse(text)
                visible = combine(visible, text)
            case .toolCall(let call, let rawText):
                acceptedCandidates.append(appendToolCall(call, rawText: rawText))
            case .rejected(let rawText, let reason, let toolName):
                appendRejectedToolCall(
                    reason: reason,
                    rawText: rawText,
                    toolName: toolName,
                    detail: reason.diagnosticDetail)
            }
        }
        collectRecoveryEvents(acceptedCandidates: acceptedCandidates)
        return visible
    }

    /// Moves provenance for executable promotions into the public log.
    /// Candidates rejected by the common authorization/schema boundary are
    /// rejection telemetry, not successful recoveries.
    private func collectRecoveryEvents(acceptedCandidates: [Bool]) {
        guard let drained = recoveryScanner?.drainEvents(), !drained.isEmpty else { return }
        assert(drained.count == acceptedCandidates.count)
        let acceptedEvents = zip(drained, acceptedCandidates).compactMap { event, accepted in
            accepted ? event : nil
        }
        recoveredToolCallCount += acceptedEvents.count
        recoveryEvents.append(contentsOf: acceptedEvents)
    }

    private func finishRecoveryStream() -> String? {
        guard recoveryScanner != nil else { return nil }
        return processRecoveryOutputs(recoveryScanner!.finish())
    }

    // MARK: - Private Methods

    /// Process chunk for inline formats (no wrapper tags).
    ///
    /// Uses quote-aware JSON object scanning to detect when output looks like a JSON tool call.
    /// While the object is incomplete the content is buffered (returns `nil`)
    /// so partial JSON is never leaked to the UI.
    private func processInlineChunk(_ chunk: String) -> String? {
        switch state {
        case .normal:
            // Check if this chunk starts what looks like a JSON tool call
            if let braceIndex = chunk.firstIndex(of: "{") {
                let leading = String(chunk[..<braceIndex])
                let jsonPart = String(chunk[braceIndex...])
                toolCallBuffer = jsonPart
                state = .collectingToolCall
                hasExplicitInlineMarker =
                    hasExplicitInlineMarker || leading.contains("<|python_tag|>")
                let visibleLeading = cleanInlineLeading(leading)

                if let toolCall = parser.parse(content: toolCallBuffer, tools: tools) {
                    recordResponse(visibleLeading)
                    appendToolCall(toolCall, rawText: leading + toolCallBuffer)
                    toolCallBuffer = ""
                    state = .normal
                    hasExplicitInlineMarker = false
                    return visibleLeading.isEmpty ? nil : visibleLeading
                }

                // Still collecting — check if the first JSON object is complete (would mean parse
                // failed on complete JSON, so it's not a tool call)
                if jsonObjectScanner.splitLeadingObject(from: toolCallBuffer) != nil {
                    let buffered = toolCallBuffer
                    recordResponse(visibleLeading)
                    let rejected = rejectInlinePayloadIfNeeded(
                        buffered, explicitMarker: hasExplicitInlineMarker)
                    state = .normal
                    toolCallBuffer = ""
                    hasExplicitInlineMarker = false
                    let response = rejected ? visibleLeading : visibleLeading + buffered
                    if !rejected { recordResponse(buffered) }
                    return response
                }

                recordResponse(visibleLeading)
                return visibleLeading.isEmpty ? nil : visibleLeading
            }

            // No brace seen — pass through as regular text
            if chunk.contains("<|python_tag|>") {
                hasExplicitInlineMarker = true
            }
            recordResponse(sanitizingProtocol: chunk)
            return chunk

        case .potentialToolCall, .collectingToolCall, .collectingJSONToolCall:
            toolCallBuffer += chunk

            if toolCallBuffer.utf8.count > maximumToolCallBufferByteCount {
                rejectOversizedNativeBuffer()
                return nil
            }

            if let toolCall = parser.parse(content: toolCallBuffer, tools: tools) {
                appendToolCall(toolCall, rawText: toolCallBuffer)
                toolCallBuffer = ""
                state = .normal
                hasExplicitInlineMarker = false
                return nil
            }

            // If the object is complete but parse failed, this isn't a tool call — flush
            if jsonObjectScanner.splitLeadingObject(from: toolCallBuffer) != nil {
                let buffered = toolCallBuffer
                let rejected = rejectInlinePayloadIfNeeded(
                    buffered, explicitMarker: hasExplicitInlineMarker)
                state = .normal
                toolCallBuffer = ""
                hasExplicitInlineMarker = false
                guard !rejected else { return nil }
                recordResponse(buffered)
                return buffered
            }

            // Still collecting
            return nil

        case .quarantiningOversizedToolCall:
            return nil
        }
    }

    private func recordResponse(_ text: String) {
        guard orderedOutputEnabled, !text.isEmpty else { return }
        orderedOutputQueue.append(.response(text))
    }

    private func recordResponse(sanitizingProtocol text: String) {
        recordResponse(stripProtocolSpans(from: text))
    }

    private func recordEOSResidual(_ text: String) {
        recordResponse(sanitizeEOSResidual(text))
    }

    private func drainOrderedOutputs() -> [Output] {
        let outputs = orderedOutputQueue
        orderedOutputQueue.removeAll(keepingCapacity: true)
        return outputs
    }

    private func stripProtocolSpans(from text: String) -> String {
        var result = text
        let tags =
            [parser.startTag, parser.endTag].compactMap { $0 }
            + (format == .llama3 ? ["<|python_tag|>"] : [])

        for tag in tags {
            while let range = result.range(of: tag) {
                if tag == parser.startTag,
                    let endTag = parser.endTag,
                    let end = result.range(of: endTag, range: range.upperBound ..< result.endIndex)
                {
                    result.removeSubrange(range.lowerBound ..< end.upperBound)
                } else {
                    result.removeSubrange(range)
                }
            }

            guard let first = tag.first else { continue }
            var index = result.startIndex
            while index < result.endIndex {
                guard result[index] == first else {
                    index = result.index(after: index)
                    continue
                }
                let suffix = result[index...]
                let matchCount = zip(suffix, tag).prefix { $0 == $1 }.count
                guard matchCount >= nearCompleteMatchLength(for: tag) else {
                    index = result.index(after: index)
                    continue
                }
                let markerEnd =
                    suffix.firstIndex(of: ">")
                    ?? suffix.firstIndex(of: "]")
                let removalEnd = markerEnd.map { result.index(after: $0) } ?? result.endIndex
                result.removeSubrange(index ..< removalEnd)
            }
        }
        return result
    }

    private func sanitizeEOSResidual(_ text: String) -> String {
        guard let startTag = parser.startTag else {
            return stripProtocolSpans(from: text)
        }

        var searchStart = text.startIndex
        while let startRange = text.range(of: startTag, range: searchStart ..< text.endIndex) {
            guard
                let endTag = parser.endTag,
                let endRange = text.range(
                    of: endTag, range: startRange.upperBound ..< text.endIndex)
            else {
                return stripProtocolSpans(from: String(text[..<startRange.lowerBound]))
            }
            searchStart = endRange.upperBound
        }
        return stripProtocolSpans(from: text)
    }

    private func nearCompleteMatchLength(for tag: String) -> Int {
        max(tag.count - 2, 1)
    }

    private func processMistralEOSOutputs() -> [Output]? {
        guard
            state == .collectingToolCall || state == .potentialToolCall
                || state == .collectingJSONToolCall,
            !toolCallBuffer.isEmpty
        else { return nil }

        let startTag = "[TOOL_CALLS]"
        var remaining = toolCallBuffer

        while remaining.hasPrefix(startTag) {
            guard let brace = remaining.firstIndex(of: "{") else {
                appendRejectedToolCall(
                    reason: .incompleteOutput,
                    rawText: remaining,
                    detail: RejectedToolCall.Reason.incompleteOutput.diagnosticDetail)
                remaining = ""
                break
            }
            let arguments = String(remaining[brace...])
            guard let split = jsonObjectScanner.splitLeadingObject(from: arguments) else {
                appendRejectedToolCall(
                    reason: .incompleteOutput,
                    rawText: remaining,
                    detail: RejectedToolCall.Reason.incompleteOutput.diagnosticDetail)
                remaining = ""
                break
            }

            let callEnd = remaining.index(brace, offsetBy: split.object.count)
            let callText = String(remaining[..<callEnd])
            if let call = parser.parse(content: callText, tools: tools)
                ?? recoveryScanner?.recoverCompletePayload(callText)
            {
                let accepted = appendToolCall(call, rawText: callText)
                collectRecoveryEvents(acceptedCandidates: [accepted])
            } else {
                let reason = classifyCompletePayload(callText)
                appendRejectedToolCall(
                    reason: reason,
                    rawText: callText,
                    detail: reason.diagnosticDetail)
            }
            remaining = split.trailing
        }

        toolCallBuffer = ""
        state = .normal

        if !remaining.isEmpty {
            recordEOSResidualOutputs(remaining)
        }
        _ = drainToolCalls()
        _ = drainRejectedToolCalls()
        return drainOrderedOutputs()
    }

    private func processLFM2EOSOutputs() -> [Output]? {
        guard
            state == .collectingToolCall || state == .potentialToolCall
                || state == .collectingJSONToolCall,
            !toolCallBuffer.isEmpty,
            let startTag = parser.startTag
        else { return nil }

        var remaining = toolCallBuffer

        while let startRange = remaining.range(of: startTag) {
            let responsePrefix = String(remaining[..<startRange.lowerBound])
            let callStart = startRange.upperBound
            recordEOSResidualOutputs(responsePrefix)
            guard let callEnd = balancedBracketEnd(in: remaining, from: callStart) else {
                appendRejectedToolCall(
                    reason: .incompleteOutput,
                    rawText: String(remaining[startRange.lowerBound...]),
                    detail: RejectedToolCall.Reason.incompleteOutput.diagnosticDetail)
                remaining = ""
                break
            }

            let callText = String(remaining[startRange.lowerBound ... callEnd])
            if let call = parser.parse(content: callText, tools: tools) {
                appendToolCall(call, rawText: callText)
            } else {
                let reason = classifyCompletePayload(callText)
                appendRejectedToolCall(
                    reason: reason,
                    rawText: callText,
                    detail: reason.diagnosticDetail)
            }
            remaining = String(remaining[remaining.index(after: callEnd)...])
        }

        toolCallBuffer = ""
        state = .normal

        if !remaining.isEmpty {
            recordEOSResidualOutputs(remaining)
        }
        _ = drainToolCalls()
        _ = drainRejectedToolCalls()
        return drainOrderedOutputs()
    }

    /// End of the bracketed call list beginning at `start`, ignoring brackets
    /// that appear inside quoted argument values.
    private func balancedBracketEnd(in text: String, from start: String.Index) -> String.Index? {
        let tail = text[start...]
        guard let open = Self.listScanner.firstTopLevelIndex(of: "[", in: tail) else { return nil }
        return Self.listScanner.endOfGroup(in: tail, openedAt: open)
    }

    private func recordEOSResidualOutputs(_ text: String) {
        guard let startTag = parser.startTag,
            let attempt = protocolMarkerAttempt(in: text, startTag: startTag),
            let range = text.range(of: attempt)
        else {
            recordResponse(sanitizeEOSResidual(text))
            return
        }

        recordResponse(sanitizeEOSResidual(String(text[..<range.lowerBound])))
        appendRejectedToolCall(
            reason: .malformedSyntax,
            rawText: attempt,
            detail: RejectedToolCall.Reason.malformedSyntax.diagnosticDetail)
        recordEOSResidualOutputs(String(text[range.upperBound...]))
    }

    private static let listScanner = StructuredTextScanner(quotes: ["'", "\""])

    /// Process chunk for tagged formats.
    private func processTaggedChunk(_ chunk: String) -> String? {
        guard let startTag = parser.startTag,
            let startChar = startTagFirstChar
        else {
            return chunk
        }

        let startMode =
            state == .normal
            ? taggedStartMode(in: chunk, startChar: startChar)
            : .none
        guard startMode != .none || state != .normal else {
            recordResponse(chunk)
            return chunk
        }

        toolCallBuffer += chunk
        var leadingToken: String?
        var leadingTokenWasRecorded = false
        var enteredCollectingThisChunk = false

        switch state {
        case .normal:
            if startMode == .bareJSON {
                // Fallback for models that sporadically emit bare JSON tool calls.
                state = .collectingJSONToolCall

                leadingToken = separateToken(
                    from: &toolCallBuffer,
                    separator: String(jsonObjectScanner.startCharacter),
                    returnLeading: true
                )

                return processCollectingJSONToolCall(
                    startTag: startTag,
                    startChar: startChar,
                    leadingToken: leadingToken
                )
            }

            guard startMode == .tagged else {
                return chunk
            }

            // Change state to potential tagged tool call.
            state = .potentialToolCall

            leadingToken = separateToken(
                from: &toolCallBuffer, separator: String(startChar), returnLeading: true)

            fallthrough

        case .potentialToolCall:
            leadingToken = scanTaggedStart(
                startTag: startTag, startChar: startChar, leadingToken: leadingToken)
            leadingTokenWasRecorded = true
            guard toolCallBuffer.hasPrefix(startTag) else { return leadingToken }
            state = .collectingToolCall
            enteredCollectingThisChunk = true
            fallthrough

        case .collectingToolCall:
            if toolCallBuffer.utf8.count > maximumToolCallBufferByteCount {
                if !leadingTokenWasRecorded { recordResponse(leadingToken ?? "") }
                rejectOversizedNativeBuffer()
                return leadingToken
            }

            guard let endTag = parser.endTag else {
                return leadingToken
            }

            // Only the text this chunk appended can complete the end tag: an
            // earlier occurrence was already in the buffer when the previous
            // chunk was scanned. Scanning the whole buffered call on every
            // chunk is quadratic in the call's length — seconds for a call of
            // ten thousand tokens. The chunk that completes the start tag
            // scans the whole buffer, which then holds at most the start tag
            // and that chunk.
            guard
                enteredCollectingThisChunk
                    || ToolCallFrameScanner.marker(
                        endTag, mayHaveArrivedIn: toolCallBuffer,
                        appendedByteCount: chunk.utf8.count)
            else { return leadingToken }

            // `<tool_call>` frames close only after a structurally complete
            // payload, so a literal close marker inside a JSON string argument
            // cannot truncate the frame and expose its suffix as new input.
            // Other dialects keep the first textual close their parsers use.
            let frameEnd =
                usesStructuralToolCallFrame
                ? ToolCallFrameScanner.frameEnd(in: toolCallBuffer)
                : toolCallBuffer.range(of: endTag).map(\.upperBound)

            if let frameEnd {
                let bufferedToolCall = String(toolCallBuffer[..<frameEnd])
                let trailingToken = String(toolCallBuffer[frameEnd...])

                // Parse the tool call using the parser.
                if let toolCall = parser.parse(content: bufferedToolCall, tools: tools) {
                    if !leadingTokenWasRecorded {
                        recordResponse(leadingToken ?? "")
                    }
                    appendToolCall(toolCall, rawText: bufferedToolCall)
                    state = .normal
                    toolCallBuffer = ""

                    // If trailing content may contain another tool call, recurse.
                    if tokenCouldContainToolStart(trailingToken, startChar: startChar) {
                        return combine(leadingToken, processChunk(trailingToken))
                    }

                    // Otherwise, return trailing text if non-empty.
                    let trailingText = trailingToken.isEmpty ? nil : trailingToken
                    if let trailingText { recordResponse(trailingText) }
                    return combine(leadingToken, trailingText)
                }

                // The native parser owns its advertised syntax. Only after it
                // declines a complete payload do we try the cross-dialect
                // healer, preserving the native path and its performance.
                if let toolCall = recoveryScanner?.recoverCompletePayload(bufferedToolCall) {
                    if !leadingTokenWasRecorded {
                        recordResponse(leadingToken ?? "")
                    }
                    let accepted = appendToolCall(toolCall, rawText: bufferedToolCall)
                    collectRecoveryEvents(acceptedCandidates: [accepted])
                    state = .normal
                    toolCallBuffer = ""

                    if tokenCouldContainToolStart(trailingToken, startChar: startChar) {
                        return combine(leadingToken, processChunk(trailingToken))
                    }
                    if !trailingToken.isEmpty { recordResponse(trailingToken) }
                    return combine(leadingToken, trailingToken.isEmpty ? nil : trailingToken)
                }

                // A complete tagged payload is unambiguously intended as a tool
                // call. Report it rather than leaking protocol text as response.
                state = .normal
                toolCallBuffer = ""
                if !leadingTokenWasRecorded {
                    recordResponse(leadingToken ?? "")
                }
                let reason = classifyCompletePayload(bufferedToolCall)
                appendRejectedToolCall(
                    reason: reason,
                    rawText: bufferedToolCall,
                    detail: reason.diagnosticDetail)
                if tokenCouldContainToolStart(trailingToken, startChar: startChar) {
                    return combine(leadingToken, processChunk(trailingToken))
                }
                if !trailingToken.isEmpty { recordResponse(trailingToken) }
                return combine(leadingToken, trailingToken.isEmpty ? nil : trailingToken)
            }

            return leadingToken

        case .collectingJSONToolCall:
            return processCollectingJSONToolCall(
                startTag: startTag,
                startChar: startChar,
                leadingToken: leadingToken
            )

        case .quarantiningOversizedToolCall:
            return nil
        }
    }

    private func scanTaggedStart(
        startTag: String, startChar: Character, leadingToken: String?
    ) -> String? {
        let buffer = toolCallBuffer
        var candidate = buffer.startIndex
        var responseStart = candidate
        var response = leadingToken ?? ""
        var rejectedMarker = false
        recordResponse(response)

        func emitText(until end: String.Index) {
            let text = String(buffer[responseStart ..< end])
            recordResponse(sanitizingProtocol: text)
            response += rejectedMarker ? stripProtocolSpans(from: text) : text
        }

        // A disproven opener only rules out that candidate, not the remaining chunk.
        while candidate < buffer.endIndex {
            let suffix = buffer[candidate...]
            if suffix.hasPrefix(startTag) || startTag.hasPrefix(suffix) {
                emitText(until: candidate)
                toolCallBuffer = String(suffix)
                return response.isEmpty ? nil : response
            }

            let next =
                buffer[buffer.index(after: candidate)...].firstIndex(of: startChar)
                ?? buffer.endIndex
            if let attempt = protocolMarkerAttempt(
                in: String(buffer[candidate ..< next]), startTag: startTag)
            {
                emitText(until: candidate)
                appendRejectedToolCall(
                    reason: .malformedSyntax,
                    rawText: attempt,
                    detail: RejectedToolCall.Reason.malformedSyntax.diagnosticDetail)
                rejectedMarker = true
                responseStart = buffer.index(candidate, offsetBy: attempt.count)
            }
            candidate = next
        }

        emitText(until: buffer.endIndex)
        toolCallBuffer = ""
        state = .normal
        return response.isEmpty ? nil : response
    }

    private func processCollectingJSONToolCall(
        startTag: String,
        startChar: Character,
        leadingToken: String?
    ) -> String? {
        if toolCallBuffer.count > maxJSONFallbackBufferLength {
            // Safety valve: flush pathological unmatched JSON-like buffers as text.
            state = .normal
            let buffered = toolCallBuffer
            toolCallBuffer = ""
            let response = (leadingToken ?? "") + buffered
            recordResponse(sanitizingProtocol: response)
            return response
        }

        switch jsonObjectScanner.evaluatePrefix(in: toolCallBuffer) {
        case .invalidObject:
            state = .normal
            let buffered = toolCallBuffer
            toolCallBuffer = ""
            // vLLM-style recovery: if a tagged tool call exists later, retry tagged parsing.
            if buffered.contains(startTag) {
                recordResponse(leadingToken ?? "")
                return combine(leadingToken, processChunk(buffered))
            }
            let response = (leadingToken ?? "") + buffered
            recordResponse(sanitizingProtocol: response)
            return response
        case .needsMore, .validObject:
            break
        }

        guard let split = jsonObjectScanner.splitLeadingObject(from: toolCallBuffer) else {
            // Continue buffering until a complete top-level JSON object is available.
            recordResponse(leadingToken ?? "")
            return leadingToken?.isEmpty ?? true ? nil : leadingToken
        }

        let jsonCandidate = split.object
        let trailingToken = split.trailing
        recordResponse(leadingToken ?? "")

        if let toolCall = parser.parse(content: jsonCandidate, tools: tools) {
            appendToolCall(toolCall, rawText: jsonCandidate)

            state = .normal
            toolCallBuffer = ""

            if trailingToken.isEmpty {
                return leadingToken?.isEmpty ?? true ? nil : leadingToken
            }

            if tokenCouldContainToolStart(trailingToken, startChar: startChar) {
                return combine(leadingToken, processChunk(trailingToken))
            }

            recordResponse(trailingToken)
            return combine(leadingToken, trailingToken)
        }

        // Bare JSON remains response text unless it carries clear tool-call
        // intent. This avoids classifying ordinary JSON as malformed protocol.
        let rejected = rejectBareJSONPayloadIfNeeded(jsonCandidate)
        state = .normal
        toolCallBuffer = ""
        if tokenCouldContainToolStart(trailingToken, startChar: startChar) {
            if !rejected {
                recordResponse(jsonCandidate)
            }
            return combine(
                leadingToken,
                combine(rejected ? nil : jsonCandidate, processChunk(trailingToken)))
        }
        let response = (rejected ? "" : jsonCandidate) + trailingToken
        recordResponse(response)
        return combine(leadingToken, response)
    }

    private func taggedStartMode(
        in chunk: String,
        startChar: Character
    ) -> TaggedStartMode {
        let taggedStartIndex = chunk.firstIndex(of: startChar)
        let jsonStartIndex =
            supportsBareJSONFallback
            ? chunk.firstIndex(of: jsonObjectScanner.startCharacter)
            : nil

        switch (taggedStartIndex, jsonStartIndex) {
        case (nil, nil):
            return .none
        case (.some, nil):
            return .tagged
        case (nil, .some):
            return .bareJSON
        case (.some(let tagged), .some(let json)):
            if json >= tagged {
                return .tagged
            }

            // If the earlier `{` cannot begin a JSON object, prefer tagged parsing.
            if case .invalidObject = jsonObjectScanner.evaluatePrefix(in: chunk, from: json) {
                return .tagged
            }

            return .bareJSON
        }
    }

    private func tokenCouldContainToolStart(_ token: String, startChar: Character) -> Bool {
        token.contains(startChar)
            || (supportsBareJSONFallback && token.contains(jsonObjectScanner.startCharacter))
    }

    private func combine(_ first: String?, _ second: String?) -> String? {
        let merged = (first ?? "") + (second ?? "")
        return merged.isEmpty ? nil : merged
    }

    private func appendToolCalls(_ calls: [ToolCall], rawText: String) -> [Bool] {
        calls.map { appendToolCall($0, rawText: rawText) }
    }

    @discardableResult
    private func appendToolCall(_ call: ToolCall, rawText: String) -> Bool {
        guard allowedToolNames?.contains(call.function.name) ?? true else {
            appendRejectedToolCall(
                reason: .undeclaredTool,
                rawText: rawText,
                toolName: call.function.name,
                callID: call.id,
                detail: RejectedToolCall.Reason.undeclaredTool.diagnosticDetail)
            return false
        }

        let call = ToolArgumentNormalization.normalize(call, tools: tools)
        if validationPolicy == .strict,
            case .invalid(let violations) = ToolSchemaValidator.validate(
                arguments: call.function.arguments,
                forToolNamed: call.function.name,
                in: tools)
        {
            appendRejectedToolCall(
                reason: .invalidArguments,
                rawText: rawText,
                toolName: call.function.name,
                callID: call.id,
                detail: ToolSchemaValidator.describe(violations))
            return false
        }

        let normalized = normalizedToolCall(call)
        toolCalls.append(normalized)
        if orderedOutputEnabled {
            orderedOutputQueue.append(.toolCall(normalized))
        }
        return true
    }

    private func appendRejectedToolCall(
        reason: RejectedToolCall.Reason,
        rawText: String,
        toolName: String? = nil,
        callID: String? = nil,
        detail: String? = nil
    ) {
        let rejection = RejectedToolCall(
            reason: reason,
            format: format,
            toolName: toolName,
            callID: callID,
            rawText: rawText,
            detail: detail)
        rejectedToolCalls.append(rejection)
        rejectedToolCallCount += 1
        if orderedOutputEnabled {
            orderedOutputQueue.append(.rejectedToolCall(rejection))
        }
    }

    private func rejectionReasonForResidual(
        _ text: String,
        state: State,
        explicitInlineMarker: Bool
    ) -> RejectedToolCall.Reason? {
        switch state {
        case .normal:
            return nil
        case .potentialToolCall:
            guard let startTag = parser.startTag,
                protocolMarkerAttempt(in: text, startTag: startTag) != nil
            else { return nil }
            return partialMatch(buffer: text, tag: startTag)
                ? .incompleteOutput : .malformedSyntax
        case .collectingToolCall:
            if isInlineFormat {
                guard explicitInlineMarker || inspectJSONToolIntent(text) != nil else {
                    return nil
                }
                if jsonObjectScanner.splitLeadingObject(from: text) == nil {
                    return .incompleteOutput
                }
                return classifyCompletePayload(text)
            }
            if let endTag = parser.endTag, text.contains(endTag) {
                return classifyCompletePayload(text)
            }
            return .incompleteOutput
        case .collectingJSONToolCall:
            guard inspectJSONToolIntent(text) != nil else { return nil }
            if jsonObjectScanner.splitLeadingObject(from: text) == nil {
                return .incompleteOutput
            }
            return classifyCompletePayload(text)
        case .quarantiningOversizedToolCall:
            return .resourceLimitExceeded
        }
    }

    private func rejectOversizedNativeBuffer() {
        let raw = toolCallBuffer
        toolCallBuffer = ""
        state = .quarantiningOversizedToolCall
        hasExplicitInlineMarker = false
        appendRejectedToolCall(
            reason: .resourceLimitExceeded,
            rawText: raw,
            detail: RejectedToolCall.Reason.resourceLimitExceeded.diagnosticDetail)
    }

    private func rejectInlinePayloadIfNeeded(
        _ text: String, explicitMarker: Bool
    ) -> Bool {
        guard explicitMarker || inspectJSONToolIntent(text) != nil else { return false }
        let inspection = inspectJSONToolIntent(text)
        let reason = inspection?.reason ?? classifyCompletePayload(text)
        appendRejectedToolCall(
            reason: reason,
            rawText: text,
            toolName: inspection?.toolName,
            callID: inspection?.callID,
            detail: reason.diagnosticDetail)
        return true
    }

    private func rejectBareJSONPayloadIfNeeded(_ text: String) -> Bool {
        guard let inspection = inspectJSONToolIntent(text) else { return false }
        appendRejectedToolCall(
            reason: inspection.reason,
            rawText: text,
            toolName: inspection.toolName,
            callID: inspection.callID,
            detail: inspection.reason.diagnosticDetail)
        return true
    }

    private func classifyCompletePayload(_ text: String) -> RejectedToolCall.Reason {
        if let inspection = inspectJSONToolIntent(text) {
            return inspection.reason
        }
        if text.range(of: #"<function\s*=\s*>"#, options: .regularExpression) != nil {
            return .missingToolName
        }
        return .malformedSyntax
    }

    private struct JSONToolIntent {
        let reason: RejectedToolCall.Reason
        let toolName: String?
        let callID: String?
    }

    /// Identifies JSON as tool protocol only when it has tool-specific keys.
    /// Ordinary JSON remains response text.
    private func inspectJSONToolIntent(_ rawText: String) -> JSONToolIntent? {
        var text =
            rawText
            .replacingOccurrences(of: "<|python_tag|>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let startTag = parser.startTag, let range = text.range(of: startTag) {
            text = String(text[range.upperBound...])
        }
        if let endTag = parser.endTag, let range = text.range(of: endTag) {
            text = String(text[..<range.lowerBound])
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)

        guard let root = GeneratedJSON.object(from: Data(text.utf8)) as? [String: Any] else {
            let hasToolKeys =
                text.contains("\"name\"")
                && (text.contains("\"arguments\"") || text.contains("\"parameters\""))
            return hasToolKeys
                ? JSONToolIntent(reason: .malformedSyntax, toolName: nil, callID: nil)
                : nil
        }

        let call = (root["function"] as? [String: Any]) ?? root
        let name = call["name"] as? String
        let callID = (root["id"] as? String) ?? (call["id"] as? String)
        let argumentValue = call["arguments"] ?? call["parameters"]
        let hasArgumentKey = call.keys.contains("arguments") || call.keys.contains("parameters")

        guard name != nil || hasArgumentKey else { return nil }
        guard let name, !name.isEmpty else {
            return JSONToolIntent(
                reason: .missingToolName, toolName: nil, callID: callID)
        }
        guard hasArgumentKey else {
            // A name by itself is common in ordinary JSON and is not enough to
            // infer a bare tool call. Explicit tagged formats are classified by
            // `classifyCompletePayload` instead.
            return nil
        }

        let argumentsAreValid: Bool
        if argumentValue is [String: Any] {
            argumentsAreValid = true
        } else if let string = argumentValue as? String,
            GeneratedJSON.object(from: Data(string.utf8)) is [String: Any]
        {
            argumentsAreValid = true
        } else {
            argumentsAreValid = false
        }

        return JSONToolIntent(
            reason: argumentsAreValid ? .malformedSyntax : .invalidArguments,
            toolName: name,
            callID: callID)
    }

    private func protocolMarkerAttempt(in text: String, startTag: String) -> String? {
        guard let first = startTag.first, let start = text.firstIndex(of: first) else {
            return nil
        }
        let suffix = text[start...]
        let matchCount = zip(suffix, startTag).prefix { $0 == $1 }.count
        guard matchCount >= nearCompleteMatchLength(for: startTag) else { return nil }
        let end =
            suffix.firstIndex(of: ">")
            .map { text.index(after: $0) }
            ?? suffix.firstIndex(of: "]").map { text.index(after: $0) }
            ?? text.endIndex
        return String(text[start ..< end])
    }

    private func cleanInlineLeading(_ text: String) -> String {
        text.replacingOccurrences(of: "<|python_tag|>", with: "")
    }

    private func normalizedToolCall(_ call: ToolCall) -> ToolCall {
        if let id = call.id, !id.isEmpty, emittedToolCallIDs.insert(id).inserted {
            return call
        }

        return ToolCall(function: call.function, id: generateToolCallID())
    }

    private func generateToolCallID() -> String {
        while true {
            let id = format.generateToolCallID()
            if emittedToolCallIDs.insert(id).inserted {
                return id
            }
        }
    }

    /// Separates a token from a string buffer based on a separator
    /// - Parameters:
    ///   - buffer: The string buffer to modify
    ///   - separator: The separator string to search for
    ///   - returnLeading: If true, returns text before separator; if false, returns text after
    /// - Returns: The separated token, or nil if separator not found
    private func separateToken(from buffer: inout String, separator: String, returnLeading: Bool)
        -> String?
    {
        guard let range = buffer.range(of: separator) else { return nil }

        let token: String
        if returnLeading {
            token = String(buffer[..<range.lowerBound])
            buffer = String(buffer[range.lowerBound...])
        } else {
            token = String(buffer[range.upperBound...])
            buffer = String(buffer[..<range.upperBound])
        }

        return token
    }

    private func partialMatch(buffer: String, tag: String) -> Bool {
        for (tagIndex, bufferIndex) in zip(tag.indices, buffer.indices) {
            if buffer[bufferIndex] != tag[tagIndex] {
                return false
            }
        }

        return true
    }

    // MARK: - Frame state machine

    /// Ordered visible text and call events for one chunk. Without streaming
    /// options the text is exactly `processChunk`'s and complete calls still
    /// accumulate in `toolCalls`.
    public func processChunkSegments(_ chunk: String) -> [ToolCallStreamSegment] {
        guard usesFrameEngine else {
            return processChunk(chunk).map { [.text($0)] } ?? []
        }
        // GLM5 never streams calls; it keeps its response-wide validation.
        if glm5Stream != nil {
            return frameChunk(chunk).map { [.text($0)] } ?? []
        }
        if isInlineFormat {
            return frameInlineChunk(chunk).map { [.text($0)] } ?? []
        }
        var segments: [ToolCallStreamSegment] = []
        frameTaggedChunk(chunk, into: &segments)
        return segments
    }

    package var supportsGemmaFrameAtLimit: Bool {
        (format == .gemma || format == .gemma4) && !strictGemma
    }

    /// Settle only a recognized Gemma frame at the output limit. A plain-text
    /// suffix still belongs to the ordinary EOS path. Whole calls already in
    /// toolCalls or already streamed remain in their original order.
    package func finishGemmaFrameAtLimit() -> [ToolCallStreamSegment]? {
        guard supportsGemmaFrameAtLimit, let gemma = parser as? GemmaFunctionParser else {
            return nil
        }
        if state == .potentialToolCall {
            // Keep ordinary text such as a comparison ending in a less-than sign.
            guard toolCallBuffer.hasPrefix("<|") || toolCallBuffer.hasPrefix("<start_"),
                parser.acceptedStartTags.contains(where: { $0.hasPrefix(toolCallBuffer) })
            else { return nil }
            // A held proper prefix of a start tag (`<|`, `<|tool_c`,
            // `<start_`) opened no frame either: Gemma 4 writes its call start
            // as one special token, so the prefix is the answer's own text. It
            // leaves as text and is no failed call (`GemmaHeldStartAtLimit`).
            if GemmaHeldStartAtLimit.isEnabled {
                let held = toolCallBuffer
                resetFrame()
                return [.text(held)]
            }
        } else if state != .collectingToolCall {
            return nil
        }

        defer { resetFrame() }
        var segments: [ToolCallStreamSegment] = []
        var remaining = toolCallBuffer[...]
        while !remaining.isEmpty {
            guard let call = gemma.popCallAtLimit(&remaining, tools: tools) else {
                segments.append(.callFailed(.unterminated))
                break
            }
            completeCall(call, failedBuffer: toolCallBuffer, into: &segments)
        }
        return segments
    }

    /// End of generation for the segment API. An exposed call completes from
    /// the EOS parse (formats whose end tag is a stop token) or fails:
    /// `unterminated` when nothing parses, `diverged` when the parse
    /// disagrees with the exposed prefix. An unexposed buffer yields its
    /// calls, or itself as text when nothing parses
    /// (`frameEOS(returnBufferedText: true)`).
    ///
    /// The EOS parse completes a call if and only if its payload closed:
    /// `</function>` for the Qwen XML payload, the call object for the JSON
    /// dialect (`.qwen35`, `.nemotron`, `.json`; pinned per format by
    /// `ToolParserFixesTests.eosCompletesACallIffItsPayloadClosed`). So at a
    /// token limit, `.callCompleted` or `.call` here is a complete call (only
    /// its end tag was cut), and `.callFailed(.unterminated)` or the frame as
    /// `.text` is a call cut inside its arguments. `remainingArguments` is the
    /// argument JSON's closing, as at a closed frame, never repaired markup.
    /// A cut inside the end tag itself (`</function>\n</tool_`) is dropped
    /// before the parse (`ToolParserFixes`). `.mimoV2` completes no call here.
    public func processEOSSegments() -> [ToolCallStreamSegment] {
        guard usesFrameEngine else {
            return processEOS(returnBufferedText: true).map { [.text($0)] } ?? []
        }
        guard streaming != nil else {
            return frameEOS(returnBufferedText: true).map { [.text($0)] } ?? []
        }
        guard state == .collectingToolCall || state == .potentialToolCall,
            !toolCallBuffer.isEmpty
        else {
            _ = frameEOS(returnBufferedText: false)
            return []
        }
        if let held = releaseHeldStartTag() { return [.text(held)] }
        var segments: [ToolCallStreamSegment] = []
        let payloadEnd = payloadEndAtEOS()
        if state == .collectingToolCall, callStream != nil {
            feedRemainingPayload(upTo: payloadEnd, into: &segments)
            finishCallStream(into: &segments)
        }
        let parsed = frameParseEOS(String(toolCallBuffer[..<payloadEnd]))
        if parsed.isEmpty { frameParseFailures += 1 }
        if let stream = callStream, stream.exposed {
            if parsed.count == 1, let call = parsed.first,
                call.function.name == stream.streamer.name,
                let remainder = stream.streamer.remainder(completing: call.function)
            {
                segments.append(.callCompleted(call: call, remainingArguments: remainder))
            } else {
                segments.append(.callFailed(parsed.isEmpty ? .unterminated : .diverged))
            }
        } else {
            segments += parsed.map { .call($0) }
            if parsed.isEmpty { segments.append(.text(toolCallBuffer)) }
        }
        toolCallBuffer = ""
        state = .normal
        activeEndTags = nil
        qwenFrameScanner = nil
        gemmaFrameScanner = nil
        flintFrameScanner = nil
        endTagScanTail = nil
        callStream = nil
        return segments
    }

    /// Frame state machine entry for `processChunk`.
    private func frameChunk(_ chunk: String) -> String? {
        if let glm5Stream {
            let text = glm5Stream.processChunk(chunk)
            frameParseFailures = glm5Stream.failures
            return text
        }
        if isInlineFormat {
            return frameInlineChunk(chunk)
        }
        var segments: [ToolCallStreamSegment] = []
        frameTaggedChunk(chunk, into: &segments)
        return Self.visibleText(of: segments)
    }

    /// Frame state machine entry for `processEOS`.
    private func frameEOS(returnBufferedText: Bool) -> String? {
        if let glm5Stream {
            let result = glm5Stream.finish()
            toolCalls.append(contentsOf: result.calls)
            frameParseFailures = glm5Stream.failures
            return returnBufferedText ? result.text : nil
        }
        guard state == .collectingToolCall || state == .potentialToolCall else { return nil }
        guard !toolCallBuffer.isEmpty else {
            resetFrame()
            return nil
        }
        if let held = releaseHeldStartTag() {
            return returnBufferedText ? held : nil
        }

        let parsed = frameParseEOS(String(toolCallBuffer[..<payloadEndAtEOS()]))
        toolCalls.append(contentsOf: parsed)
        if parsed.isEmpty { frameParseFailures += 1 }

        let buffered = toolCallBuffer
        resetFrame()

        if returnBufferedText && parsed.isEmpty {
            return buffered
        }
        return nil
    }

    /// At the end of generation, a held proper prefix of a start tag (`<`,
    /// `<tool_c`) opened no frame: it is text, not a frame that failed to
    /// parse. Returns it and resets the frame; nil when a frame is open.
    private func releaseHeldStartTag() -> String? {
        guard state == .potentialToolCall else { return nil }
        let held = toolCallBuffer
        resetFrame()
        return held
    }

    private func resetFrame() {
        toolCallBuffer = ""
        state = .normal
        activeEndTags = nil
        qwenFrameScanner = nil
        gemmaFrameScanner = nil
        flintFrameScanner = nil
        endTagScanTail = nil
        callStream = nil
    }

    /// Ordered outputs from the frame state machine. A frame that does not
    /// parse stays visible text here too.
    private func frameChunkOutputs(_ chunk: String) -> [Output] {
        if glm5Stream != nil || isInlineFormat {
            return frameOutputs(frameChunk(chunk).map { [.text($0)] } ?? [])
        }
        var segments: [ToolCallStreamSegment] = []
        frameTaggedChunk(chunk, into: &segments)
        return frameOutputs(segments)
    }

    private func frameEOSOutputs() -> [Output] {
        frameOutputs(frameEOS(returnBufferedText: true).map { [.text($0)] } ?? [])
    }

    /// Maps segments to outputs. Calls still in `toolCalls` (inline, GLM5
    /// and end-of-sequence calls) follow the text they came after.
    private func frameOutputs(_ segments: [ToolCallStreamSegment]) -> [Output] {
        var outputs: [Output] = []
        for segment in segments {
            switch segment {
            case .text(let text):
                if !text.isEmpty { outputs.append(.response(text)) }
            case .call(let call), .callCompleted(let call, _):
                outputs.append(.toolCall(call))
            case .callStarted, .callArguments, .callFailed:
                break
            }
        }
        outputs += drainToolCalls().map { .toolCall($0) }
        return outputs
    }

    /// Complete calls become segments when the caller orders its outputs.
    private var emitsCallSegments: Bool {
        streaming != nil || orderedOutputEnabled
    }

    private func frameParse(_ content: String) -> ToolCall? {
        guard let call = parser.parse(content: content, tools: tools) else { return nil }
        return frameAccepts(call) ? call : nil
    }

    /// Every call of one closed frame: one for most formats, while LFM2 lists
    /// all of a turn's calls in one frame.
    private func frameParseCalls(_ content: String) -> [ToolCall] {
        parser.parseFrame(content: content, tools: tools).filter { frameAccepts($0) }
    }

    private func frameParseEOS(_ content: String) -> [ToolCall] {
        parser.parseEOS(content, tools: tools).filter { frameAccepts($0) }
    }

    /// The frame state machine refuses a JSON frame that names an undeclared
    /// tool, so the frame comes back as text.
    private func frameAccepts(_ call: ToolCall) -> Bool {
        !(parser is JSONToolCallParser) || isDeclaredTool(call.function.name, tools: tools)
    }

    /// Process chunk for inline formats (no wrapper tags).
    ///
    /// Uses brace counting to detect when output looks like a JSON tool call.
    /// While braces are unbalanced the content is buffered (returns `nil`)
    /// so partial JSON is never leaked to the UI.
    private func frameInlineChunk(_ chunk: String) -> String? {
        switch state {
        case .normal:
            // Check if this chunk starts what looks like a JSON tool call
            if let braceIndex = chunk.firstIndex(of: "{") {
                let leading = String(chunk[..<braceIndex])
                let jsonPart = String(chunk[braceIndex...])
                toolCallBuffer = jsonPart
                state = .collectingToolCall

                if let toolCall = frameParse(toolCallBuffer) {
                    toolCalls.append(toolCall)
                    toolCallBuffer = ""
                    state = .normal
                    return leading.isEmpty ? nil : leading
                }

                // Still collecting — check if braces are balanced (would mean parse
                // failed on complete JSON, so it's not a tool call)
                if jsonBracesBalanced(toolCallBuffer) {
                    frameParseFailures += 1
                    state = .normal
                    let buffer = toolCallBuffer
                    toolCallBuffer = ""
                    return leading + buffer
                }

                return leading.isEmpty ? nil : leading
            }

            // No brace seen — pass through as regular text
            return chunk

        case .potentialToolCall, .collectingToolCall, .collectingJSONToolCall:
            toolCallBuffer += chunk

            if let toolCall = frameParse(toolCallBuffer) {
                toolCalls.append(toolCall)
                toolCallBuffer = ""
                state = .normal
                return nil
            }

            // If braces are balanced but parse failed, this isn't a tool call — flush
            if jsonBracesBalanced(toolCallBuffer) {
                frameParseFailures += 1
                state = .normal
                let buffer = toolCallBuffer
                toolCallBuffer = ""
                return buffer
            }

            // Still collecting
            return nil

        case .quarantiningOversizedToolCall:
            return nil
        }
    }

    /// Check whether open/close braces are balanced in the string.
    ///
    /// String-aware: braces inside a JSON string value (and escaped quotes) are
    /// ignored, so streaming content like `{"path": "a}b"` is not treated as a
    /// complete object the moment the in-string `}` arrives. A naive counter
    /// would prematurely flush partial JSON and corrupt the tool call. The
    /// result also requires the scanner to not end mid-string. (Upstream 1335fb5
    /// inString/isEscaped scanner, re-derived for our multi-tag processor.)
    private func jsonBracesBalanced(_ text: String) -> Bool {
        var depth = 0
        var inString = false
        var isEscaped = false
        for ch in text {
            if isEscaped {
                isEscaped = false
                continue
            }
            if ch == "\\" {
                if inString { isEscaped = true }
                continue
            }
            if ch == "\"" {
                inString.toggle()
                continue
            }
            if inString { continue }
            if ch == "{" {
                depth += 1
            } else if ch == "}" {
                depth -= 1
            }
        }
        return depth == 0 && !inString
    }

    /// Legacy `processChunk` text: nil exactly when no text segment exists.
    private static func visibleText(of segments: [ToolCallStreamSegment]) -> String? {
        var text: String?
        for case .text(let piece) in segments { text = (text ?? "") + piece }
        return text
    }

    /// Process chunk for tagged formats. Text segments concatenate to the
    /// historical visible text; call segments appear only in streaming mode.
    private func frameTaggedChunk(_ chunk: String, into segments: inout [ToolCallStreamSegment]) {
        var rest = frameTaggedPiece(chunk, into: &segments)
        // What follows a closed call may hold the next one: one pass per call.
        while let piece = rest {
            var trailing: [ToolCallStreamSegment] = []
            rest = frameTaggedPiece(piece, into: &trailing)
            segments += trailing.filter { segment in
                if case .text(let text) = segment { return !text.isEmpty }
                return true
            }
        }
    }

    /// Processes `chunk` up to the end of the first call it closes; the text behind that call
    /// when another one may start in it, else nil.
    private func frameTaggedPiece(
        _ chunk: String, into segments: inout [ToolCallStreamSegment]
    ) -> String? {
        let startTags = parser.acceptedStartTags
        var endTags = activeEndTags ?? parser.acceptedEndTags

        guard !startTags.isEmpty else {
            segments.append(.text(chunk))
            return nil
        }

        guard
            (state == .normal && mayHoldStartTag(chunk))
                || state != .normal
        else {
            segments.append(.text(chunk))
            return nil
        }

        // An earlier chunk ended in what may be the start of a start tag.
        let resumesHeldStart = state == .potentialToolCall && ToolParserFixes.isEnabled
        toolCallBuffer += chunk
        var leadingToken: String?
        // Qwen and Flint frames (and every streamed format) keep visible text
        // that precedes a still-open frame in the same chunk; so do the other
        // Qwen XML formats, `.json` and Gemma (`ToolParserFixes`).
        let keepsLeadingText =
            qwenStructuredFrames || flintFrames || format == .lfm2 || format == .dsml
            || streaming != nil
            || (ToolParserFixes.isEnabled && Self.keepsTextBeforeAnOpenFrame.contains(format))

        switch state {
        case .normal:
            // Change state to potential tool call
            state = .potentialToolCall

            leadingToken = separateLeadingText(beforeFirstOf: startTags)
            // A start tag split across chunks: hold its partial start and
            // separate the text before it, as the single-tag processor did by
            // splitting at the tag's first character. Without this, text
            // before a split tag in the same chunk hides the tag.
            if leadingToken == nil {
                leadingToken = separatePartialStart(startTags)
            }

            fallthrough
        case .potentialToolCall:
            if let startTag = framePartialMatch(buffer: toolCallBuffer, tags: startTags) {
                if bufferStarts(with: startTag) {
                    activeEndTags = parser.endTags(forStartTag: startTag)
                    endTags = activeEndTags!
                    state = .collectingToolCall
                    beginCallStream(startTag: startTag)
                    fallthrough
                } else {
                    // Text before a partial start tag is never part of the
                    // tag, so it is visible now in every format.
                    appendText(leadingToken, to: &segments)
                    return nil
                }
            } else if resumesHeldStart {
                // The held text was not a start tag after all. Only its first
                // character is certainly text: a frame may start anywhere
                // after it, in the held text or in this chunk, so the rest
                // is scanned again.
                state = .normal
                let buffer = toolCallBuffer
                toolCallBuffer = ""
                let (first, rest) = splittingFirst(of: buffer)
                segments.append(.text(first))
                if !rest.isEmpty { frameTaggedChunk(rest, into: &segments) }
                return nil
            } else {
                // No start tag, whole or split at the end, in this chunk.
                state = .normal
                let buffer = toolCallBuffer
                toolCallBuffer = ""
                segments.append(.text((leadingToken ?? "") + buffer))
                return nil
            }
        case .collectingToolCall:
            guard !endTags.isEmpty else {
                return nil
            }

            if let endRange = completedEndRange(endTags, appendedChunk: chunk) {
                appendText(leadingToken, to: &segments)
                // Separate the trailing token
                let trailingToken: String? = String(toolCallBuffer[endRange.upperBound...])
                if callStream != nil {
                    feedRemainingPayload(upTo: endRange.lowerBound, into: &segments)
                }
                toolCallBuffer = String(toolCallBuffer[..<endRange.upperBound])

                // Parse every call in the completed frame (one for most
                // formats; LFM2 lists all of a turn's calls in one frame).
                let failedBuffer = toolCallBuffer
                let parsedCalls = frameParseCalls(toolCallBuffer)
                if parsedCalls.isEmpty {
                    completeCall(nil, failedBuffer: failedBuffer, into: &segments)
                }
                for parsedCall in parsedCalls {
                    completeCall(parsedCall, failedBuffer: failedBuffer, into: &segments)
                }

                state = .normal
                activeEndTags = nil
                qwenFrameScanner = nil
                gemmaFrameScanner = nil
                flintFrameScanner = nil
                endTagScanTail = nil
                toolCallBuffer = ""

                // If the token contains the start character, there may be more tool calls to come
                if let trailingToken, mayHoldStartTag(trailingToken) { return trailingToken }
                appendText(trailingToken, to: &segments)
            } else {
                if keepsLeadingText { appendText(leadingToken, to: &segments) }
                feedCallStream(chunk: chunk, endTags: endTags, into: &segments)
            }

        case .collectingJSONToolCall, .quarantiningOversizedToolCall:
            return nil
        }
        return nil
    }

    private func appendText(_ text: String?, to segments: inout [ToolCallStreamSegment]) {
        if let text, !text.isEmpty { segments.append(.text(text)) }
    }

    /// Records a closed frame: the historical call/text fallback, a whole
    /// call in streaming mode, or the completion of an exposed call checked
    /// against everything already exposed.
    private func completeCall(
        _ parsedCall: ToolCall?, failedBuffer: String, into segments: inout [ToolCallStreamSegment]
    ) {
        defer { callStream = nil }
        if parsedCall == nil { frameParseFailures += 1 }
        guard let stream = callStream, stream.exposed else {
            if let parsedCall {
                if !emitsCallSegments {
                    toolCalls.append(parsedCall)
                } else {
                    segments.append(.call(parsedCall))
                }
            } else {
                // Historical auto output may be malformed. Returning the
                // exact withheld buffer as text is a visible, typed-safe
                // degradation; silently dropping it produced empty 200s.
                segments.append(.text(failedBuffer))
            }
            return
        }
        guard let parsedCall else {
            segments.append(.callFailed(.malformed))
            return
        }
        guard parsedCall.function.name == stream.streamer.name,
            let remainder = stream.streamer.remainder(completing: parsedCall.function)
        else {
            segments.append(.callFailed(.diverged))
            return
        }
        segments.append(.callCompleted(call: parsedCall, remainingArguments: remainder))
    }

    // MARK: - Call exposure

    private func beginCallStream(startTag: String) {
        callStream = nil
        guard streaming != nil,
            let streamer = makeToolCallArgumentStreamer(
                format: format, tools: tools, startTag: startTag)
        else { return }
        callStream = CallStream(streamer: streamer, startTagScalars: startTag.unicodeScalars.count)
    }

    /// Feeds an open frame's new payload, withholding a tail that may begin
    /// one of `endTags` so the streamer never sees closing markup.
    private func feedCallStream(
        chunk: String, endTags: [String], into segments: inout [ToolCallStreamSegment]
    ) {
        guard let stream = callStream, !stream.declined else { return }
        var text = stream.pending
        if stream.primed {
            text.append(contentsOf: chunk.unicodeScalars)
        } else {
            let scalars = toolCallBuffer.unicodeScalars
            text.append(
                contentsOf: scalars[
                    scalars.index(scalars.startIndex, offsetBy: stream.startTagScalars)...])
        }
        let held = Self.endTagPrefixLength(of: text, endTags: endTags)
        let split = text.index(text.endIndex, offsetBy: -held)
        stream.pending = String.UnicodeScalarView(text[split...])
        feed(Substring(text[..<split]), into: &segments)
    }

    /// Feeds the whole unfed payload before `end` (the closing tag, or the
    /// end of the buffer at EOS), including any withheld tail.
    private func feedRemainingPayload(
        upTo end: String.Index, into segments: inout [ToolCallStreamSegment]
    ) {
        guard let stream = callStream, !stream.declined else { return }
        let scalars = toolCallBuffer.unicodeScalars
        let start = scalars.index(
            scalars.startIndex, offsetBy: stream.startTagScalars + stream.fedScalars)
        stream.pending = String.UnicodeScalarView()
        guard start < end else { return }
        feed(Substring(scalars[start ..< end]), into: &segments)
    }

    /// The end of generation: arguments the streamer held back for more
    /// input and the final payload now decides (`ToolCallArgumentStreamer.finish`).
    private func finishCallStream(into segments: inout [ToolCallStreamSegment]) {
        guard let stream = callStream, !stream.declined else { return }
        let fragment = stream.streamer.finish()
        if stream.exposed, !fragment.isEmpty {
            segments.append(.callArguments(fragment))
        }
    }

    private func feed(_ text: Substring, into segments: inout [ToolCallStreamSegment]) {
        guard let stream = callStream, let streaming else { return }
        stream.primed = true
        stream.fedScalars += text.unicodeScalars.count
        let fragment = stream.streamer.append(String(text))
        if !stream.exposed {
            if let name = stream.streamer.name {
                if streaming.exposesName(name) {
                    stream.exposed = true
                    segments.append(.callStarted(name: name))
                } else {
                    stream.declined = true
                }
            } else if stream.streamer.abandoned {
                stream.declined = true
            }
        }
        if stream.exposed, !fragment.isEmpty {
            segments.append(.callArguments(fragment))
        }
    }

    /// Length of the longest suffix of `text` that is a proper prefix of an
    /// end tag.
    private static func endTagPrefixLength(of text: String.UnicodeScalarView, endTags: [String])
        -> Int
    {
        let tags = endTags.map { Array($0.unicodeScalars) }
        let tail = Array(text.suffix(max(0, (tags.map(\.count).max() ?? 1) - 1)))
        for length in stride(from: tail.count, to: 0, by: -1) {
            let suffix = tail[(tail.count - length)...]
            if tags.contains(where: { $0.count > length && $0.starts(with: suffix) }) {
                return length
            }
        }
        return 0
    }

    /// Preserve visible prefix text while retaining only a split opening
    /// marker (Qwen and Flint frames and every streamed format). Other
    /// parsers keep their existing start-tag behavior.
    private func separatePartialStart(_ tags: [String]) -> String? {
        if findsTagsByScalar {
            let scalars = toolCallBuffer.unicodeScalars
            let maximum = min(scalars.count, (tags.map(\.unicodeScalars.count).max() ?? 1) - 1)
            guard maximum > 0 else { return nil }
            for count in (1 ... maximum).reversed() {
                let split = scalars.index(scalars.endIndex, offsetBy: -count)
                let suffix = scalars[split...]
                guard tags.contains(where: { $0.unicodeScalars.starts(with: suffix) }) else {
                    continue
                }
                let leading = String(toolCallBuffer[..<split])
                toolCallBuffer = String(toolCallBuffer[split...])
                return leading.isEmpty ? nil : leading
            }
            return nil
        }
        let maximum = min(toolCallBuffer.count, (tags.map(\.count).max() ?? 1) - 1)
        guard maximum > 0 else { return nil }
        for count in (1 ... maximum).reversed() {
            let suffix = String(toolCallBuffer.suffix(count))
            guard tags.contains(where: { $0.hasPrefix(suffix) }) else { continue }
            let split = toolCallBuffer.index(toolCallBuffer.endIndex, offsetBy: -count)
            let leading = String(toolCallBuffer[..<split])
            toolCallBuffer = suffix
            return leading.isEmpty ? nil : leading
        }
        return nil
    }

    private func completedEndRange(_ endTags: [String], appendedChunk: String) -> Range<
        String.Index
    >? {
        if flintFrames, let start = parser.startTag, let end = parser.endTag {
            let input = flintFrameScanner == nil ? droppingStartTag(start) : appendedChunk[...]
            var scanner = flintFrameScanner ?? FlintToolFrameScanner(tools: tools)
            let scalars = input.unicodeScalars
            for index in scalars.indices where scanner.consume(scalars[index]) {
                let remaining = scalars.distance(
                    from: scalars.index(after: index), to: scalars.endIndex)
                let upper = toolCallBuffer.unicodeScalars.index(
                    toolCallBuffer.unicodeScalars.endIndex, offsetBy: -remaining)
                flintFrameScanner = nil
                return toolCallBuffer.unicodeScalars.index(
                    upper, offsetBy: -end.unicodeScalars.count) ..< upper
            }
            flintFrameScanner = scanner
            return nil
        }
        if strictGemma, let start = parser.startTag, let end = parser.endTag {
            let input = gemmaFrameScanner == nil ? droppingStartTag(start) : appendedChunk[...]
            var scanner = gemmaFrameScanner ?? GemmaToolFrameScanner()
            let scalars = input.unicodeScalars
            for index in scalars.indices {
                if scanner.consume(scalars[index]) {
                    let remaining = scalars.distance(
                        from: scalars.index(after: index), to: scalars.endIndex)
                    let upper = toolCallBuffer.unicodeScalars.index(
                        toolCallBuffer.unicodeScalars.endIndex, offsetBy: -remaining)
                    gemmaFrameScanner = scanner
                    return toolCallBuffer.unicodeScalars.index(
                        upper, offsetBy: -end.unicodeScalars.count) ..< upper
                }
            }
            gemmaFrameScanner = scanner
            return nil
        }
        if qwenStructuredFrames, let start = parser.startTag, let end = parser.endTag {
            // The first pass includes any split opening wrapper. Subsequent
            // passes scan only newly appended characters, never the entire
            // growing payload (which would make one-token chunks quadratic).
            let input = qwenFrameScanner == nil ? droppingStartTag(start) : appendedChunk[...]
            var scanner =
                qwenFrameScanner
                ?? Qwen35ToolFrameScanner(
                    endTag: end, startTag: start, valueClose: qwenFramesCloseValuesByRule)
            let scalars = input.unicodeScalars
            for index in scalars.indices {
                if scanner.consume(scalars[index]) {
                    let remaining = scalars.distance(
                        from: scalars.index(after: index), to: scalars.endIndex)
                    let upper = toolCallBuffer.unicodeScalars.index(
                        toolCallBuffer.unicodeScalars.endIndex, offsetBy: -remaining)
                    qwenFrameScanner = scanner
                    if scanner.endedAtNextStart {
                        // A start tag past a stray `</parameter>` ended the
                        // frame: no end tag, and the start tag opens the next.
                        let next = toolCallBuffer.unicodeScalars.index(
                            upper, offsetBy: -start.unicodeScalars.count)
                        return next ..< next
                    }
                    return toolCallBuffer.unicodeScalars.index(
                        upper, offsetBy: -end.unicodeScalars.count) ..< upper
                }
            }
            qwenFrameScanner = scanner
            return nil
        }
        // The first pass searches the whole buffer, as before. Later passes
        // search only the appended chunk and the unmatched tail before it,
        // the only place a new end tag can complete; rescanning the growing
        // payload every chunk made long calls quadratic.
        let window: String
        if let tail = endTagScanTail {
            var scalars = tail
            scalars.append(contentsOf: appendedChunk.unicodeScalars)
            window = String(scalars)
        } else {
            window = toolCallBuffer
        }
        guard let separator = firstTag(in: window, among: endTags),
            let match = tagRange(of: separator, in: window)
        else {
            let longest = endTags.map(\.unicodeScalars.count).max() ?? 1
            endTagScanTail = String.UnicodeScalarView(window.unicodeScalars.suffix(longest - 1))
            return nil
        }
        // The window is a suffix of the buffer: map the match by its distance
        // from the end.
        let fromEnd = window.unicodeScalars.distance(
            from: match.lowerBound, to: window.unicodeScalars.endIndex)
        let scalars = toolCallBuffer.unicodeScalars
        let lower = scalars.index(scalars.endIndex, offsetBy: -fromEnd)
        return lower ..< scalars.index(lower, offsetBy: separator.unicodeScalars.count)
    }

    // MARK: - Tag search (frame engine)

    /// Formats that, with `ToolParserFixes`, also keep the text before a frame
    /// that stays open past its chunk when calls are not streamed (it was
    /// dropped). The Qwen and Flint frames and every streamed format always
    /// keep it.
    private static let keepsTextBeforeAnOpenFrame: Set<ToolCallFormat> = [
        .nemotron, .xmlFunction, .json, .gemma, .gemma4, .lfm2, .dsml, .glm4, .minimaxM2, .atem,
        .gptOSS,
        .kimiK2,
    ]

    /// The frame engine finds its tags by Unicode scalar (`ToolParserFixes`).
    /// A `Character` merges a Prepend scalar (U+0600…) with the `<` after it
    /// and a combining mark with the `>` before it, which hid a frame start
    /// (C3) or a close (C4) from a `Character` search; the call was lost and
    /// its markup reached the answer. Tags are matched as scalar (UTF-8)
    /// sequences, and every step after a match is taken on the scalar view,
    /// so a split inside a `Character` stays where the tag is. Off, the
    /// `Character` search returns.
    private var findsTagsByScalar: Bool { ToolParserFixes.isEnabled }

    /// Whether `text` holds the first character of an accepted start tag.
    private func mayHoldStartTag(_ text: String) -> Bool {
        guard findsTagsByScalar else {
            return startTagFirstChars.contains(where: { text.contains($0) })
        }
        let firsts = Set(parser.acceptedStartTags.compactMap(\.unicodeScalars.first))
        return text.unicodeScalars.contains { firsts.contains($0) }
    }

    /// The first occurrence of `tag` in `text`.
    private func tagRange(of tag: String, in text: String) -> Range<String.Index>? {
        guard findsTagsByScalar else { return text.range(of: tag) }
        return QwenXMLPayloadScanner.scalarRange(of: tag, in: text[...], from: text.startIndex)
    }

    /// The tag among `tags` that occurs first in `text`.
    private func firstTag(in text: String, among tags: [String]) -> String? {
        guard findsTagsByScalar else { return firstSeparator(in: text, separators: tags) }
        var match: (lower: String.Index, tag: String)?
        for tag in tags {
            guard let range = tagRange(of: tag, in: text) else { continue }
            if match == nil || range.lowerBound < match!.lower { match = (range.lowerBound, tag) }
        }
        return match?.tag
    }

    /// Splits the text before the first of `tags` off `toolCallBuffer`
    /// (empty when the buffer starts with it); nil when none occurs.
    private func separateLeadingText(beforeFirstOf tags: [String]) -> String? {
        guard findsTagsByScalar else {
            return separateToken(from: &toolCallBuffer, separators: tags, returnLeading: true)
        }
        guard let tag = firstTag(in: toolCallBuffer, among: tags),
            let range = tagRange(of: tag, in: toolCallBuffer)
        else { return nil }
        let leading = String(toolCallBuffer[..<range.lowerBound])
        toolCallBuffer = String(toolCallBuffer[range.lowerBound...])
        return leading
    }

    /// The first tag `buffer` agrees with as far as both go.
    private func framePartialMatch(buffer: String, tags: [String]) -> String? {
        guard findsTagsByScalar else { return partialMatch(buffer: buffer, tags: tags) }
        return tags.first { tag in
            zip(tag.unicodeScalars, buffer.unicodeScalars).allSatisfy { $0 == $1 }
        }
    }

    private func bufferStarts(with tag: String) -> Bool {
        guard findsTagsByScalar else { return toolCallBuffer.starts(with: tag) }
        return toolCallBuffer.unicodeScalars.starts(with: tag.unicodeScalars)
    }

    /// `toolCallBuffer` after its opening `start` tag.
    private func droppingStartTag(_ start: String) -> Substring {
        guard findsTagsByScalar else { return toolCallBuffer.dropFirst(start.count) }
        let scalars = toolCallBuffer.unicodeScalars
        let end =
            scalars.index(
                scalars.startIndex, offsetBy: start.unicodeScalars.count,
                limitedBy: scalars.endIndex)
            ?? scalars.endIndex
        return toolCallBuffer[end...]
    }

    /// Where the frame's payload ends at the end of generation: before a
    /// trailing partial end tag (a proper prefix of one, by scalar), when
    /// generation stopped inside the end tag (`</function>\n</tool_`); the
    /// buffer's end otherwise, or with `ToolParserFixes` off. The EOS parse
    /// still needs the payload's own close (`</function>`, the JSON call
    /// object), so dropping it never completes a call cut in its arguments.
    private func payloadEndAtEOS() -> String.Index {
        guard ToolParserFixes.isEnabled, state == .collectingToolCall else {
            return toolCallBuffer.endIndex
        }
        let scalars = toolCallBuffer.unicodeScalars
        let held = Self.endTagPrefixLength(
            of: scalars, endTags: activeEndTags ?? parser.acceptedEndTags)
        return scalars.index(scalars.endIndex, offsetBy: -held)
    }

    /// The first unit of `text` that is certainly not a tag start, and the rest.
    private func splittingFirst(of text: String) -> (first: String, rest: String) {
        guard findsTagsByScalar else { return (String(text.prefix(1)), String(text.dropFirst())) }
        let scalars = text.unicodeScalars
        guard let first = scalars.indices.first else { return ("", "") }
        let next = scalars.index(after: first)
        return (String(text[..<next]), String(text[next...]))
    }

    private func separateToken(
        from buffer: inout String, separators: [String], returnLeading: Bool
    ) -> String? {
        guard let separator = firstSeparator(in: buffer, separators: separators) else {
            return nil
        }
        return separateToken(from: &buffer, separator: separator, returnLeading: returnLeading)
    }

    private func partialMatch(buffer: String, tags: [String]) -> String? {
        tags.first { partialMatch(buffer: buffer, tag: $0) }
    }

    private func firstSeparator(in buffer: String, separators: [String]) -> String? {
        var match: (range: Range<String.Index>, separator: String)?
        for separator in separators {
            guard let range = buffer.range(of: separator) else { continue }
            if match == nil || range.lowerBound < match!.range.lowerBound {
                match = (range, separator)
            }
        }
        return match?.separator
    }
}

struct JSONLeadingObjectScanner {
    enum PrefixState {
        case needsMore
        case validObject
        case invalidObject
    }

    let startCharacter: Character

    func evaluatePrefix(in buffer: String) -> PrefixState {
        guard let start = buffer.firstIndex(where: { !$0.isWhitespace }) else {
            return .invalidObject
        }
        return evaluatePrefix(in: buffer, from: start)
    }

    func evaluatePrefix(in buffer: String, from start: String.Index) -> PrefixState {
        var openingIndex = start
        while openingIndex < buffer.endIndex, buffer[openingIndex].isWhitespace {
            openingIndex = buffer.index(after: openingIndex)
        }

        guard openingIndex < buffer.endIndex, buffer[openingIndex] == startCharacter else {
            return .invalidObject
        }

        var index = buffer.index(after: openingIndex)
        while index < buffer.endIndex, buffer[index].isWhitespace {
            index = buffer.index(after: index)
        }

        guard index < buffer.endIndex else {
            return .needsMore
        }

        let firstToken = buffer[index]
        if firstToken == "\"" || firstToken == "}" {
            return .validObject
        }

        return .invalidObject
    }

    /// Splits a buffer that starts with optional whitespace + startCharacter into:
    /// 1) the first complete top-level JSON object
    /// 2) trailing remainder after that object
    func splitLeadingObject(from buffer: String) -> (object: String, trailing: String)? {
        if ToolParserFixes.isEnabled { return scalarSplitLeadingObject(from: buffer) }
        guard let start = buffer.firstIndex(where: { !$0.isWhitespace }),
            buffer[start] == startCharacter
        else { return nil }

        var depth = 0
        var inString = false
        var isEscaped = false

        var index = start
        while index < buffer.endIndex {
            let character = buffer[index]

            if inString {
                if isEscaped {
                    isEscaped = false
                } else if character == "\\" {
                    isEscaped = true
                } else if character == "\"" {
                    inString = false
                }
            } else {
                switch character {
                case "\"":
                    inString = true
                case "{":
                    depth += 1
                case "}":
                    depth -= 1
                    if depth == 0 {
                        let object = String(buffer[start ... index])
                        let trailingStart = buffer.index(after: index)
                        let trailing =
                            trailingStart < buffer.endIndex
                            ? String(buffer[trailingStart...])
                            : ""
                        return (object, trailing)
                    }
                default:
                    break
                }
            }

            index = buffer.index(after: index)
        }

        return nil
    }

    /// `splitLeadingObject` by Unicode scalar (`ToolParserFixes`): a
    /// `Character` joins a quote with a combining mark, ZWJ or VS16 after it
    /// (a string value starting with one) and a Prepend scalar with a quote or
    /// brace after it, which hid the string's or object's bounds.
    private func scalarSplitLeadingObject(from buffer: String) -> (
        object: String, trailing: String
    )? {
        let scalars = buffer.unicodeScalars
        guard let opening = startCharacter.unicodeScalars.first,
            let start = scalars.firstIndex(where: { !$0.properties.isWhitespace }),
            scalars[start] == opening
        else { return nil }

        var depth = 0
        var inString = false
        var isEscaped = false
        var index = start
        while index < scalars.endIndex {
            let scalar = scalars[index]
            if inString {
                if isEscaped {
                    isEscaped = false
                } else if scalar == "\\" {
                    isEscaped = true
                } else if scalar == "\"" {
                    inString = false
                }
            } else {
                switch scalar {
                case "\"":
                    inString = true
                case "{":
                    depth += 1
                case "}":
                    depth -= 1
                    if depth == 0 {
                        let after = scalars.index(after: index)
                        return (String(buffer[start ..< after]), String(buffer[after...]))
                    }
                default:
                    break
                }
            }
            index = scalars.index(after: index)
        }
        return nil
    }
}
