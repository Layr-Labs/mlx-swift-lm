// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public enum MLXOpenAIServiceError: Error, LocalizedError, Equatable {
    case responseNotFound(String)
    case embeddingsNotConfigured
    case invalidResponseFormatOutput(String)
    case multipleToolCallsNotAllowed
    /// A `response_format` completion that stopped at `max_tokens` before its
    /// answer was complete: a reasoning model can spend the whole budget
    /// thinking. Not a malformed answer; fixed text that names no request
    /// content.
    case responseFormatCutOffByMaxTokens

    public var errorDescription: String? {
        switch self {
        case .responseNotFound(let id):
            return "Response '\(id)' was not found"
        case .embeddingsNotConfigured:
            return
                "Embeddings require an embedding model engine; this server instance was started without one."
        case .invalidResponseFormatOutput(let message):
            return "Generated output did not satisfy response_format: \(message)"
        case .responseFormatCutOffByMaxTokens:
            return
                "The output was cut off by max_tokens before the structured (response_format) answer was "
                + "complete. Raise max_tokens or lower the reasoning effort, and retry."
        case .multipleToolCallsNotAllowed:
            return
                "Generated output contained multiple tool calls while parallel_tool_calls was false"
        }
    }
}

public struct MLXOpenAIService: Sendable {
    // Fallback creation of this process's local catalog representation, not a
    // claim about a model artifact's training or publication date.
    private static let modelCatalogCreatedAt = Int(Date().timeIntervalSince1970)

    private struct CollectedChatOutput: Sendable {
        var content: String = ""
        var logprobs = ChatLogprobsBuffer()
        var nativeReasoning: String = ""
        var hasNativeChannels = false
        var toolCalls: [OpenAIToolCall] = []
        var usage: OpenAIUsage?
        var finishReason = "stop"
        /// The output as the Responses stream splits it into items
        /// (`ResponsesGenerationOrder`, `ResponsesIncompleteItem`).
        var segments = CollectedSegments()
    }

    private let engine: any MLXServerEngine
    private let embeddingEngine: (any MLXEmbeddingServerEngine)?
    private let responseStore: InMemoryResponseStore
    private let metrics: ServerMetrics
    private let defaultReasoningParser: ReasoningParserFormat?
    private let idProvider: @Sendable (String) -> String

    public init(
        engine: any MLXServerEngine,
        embeddingEngine: (any MLXEmbeddingServerEngine)? = nil,
        responseStore: InMemoryResponseStore = .init(),
        metrics: ServerMetrics = .init(),
        defaultReasoningParser: ReasoningParserFormat? = nil,
        idProvider: @escaping @Sendable (String) -> String = { prefix in
            "\(prefix)_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))"
        }
    ) {
        self.engine = engine
        self.embeddingEngine = embeddingEngine
        self.responseStore = responseStore
        self.metrics = metrics
        self.defaultReasoningParser = defaultReasoningParser
        self.idProvider = idProvider
    }

    public func availableModels() async throws -> OpenAIModelListResponse {
        await metrics.recordOtherRequest()
        var models = try await engine.availableModels()
        if let embeddingEngine {
            models.append(contentsOf: try await embeddingEngine.availableModels())
        }
        return .init(
            data: models.map { model in
                var listed = model
                if listed.created == nil { listed.created = Self.modelCatalogCreatedAt }
                return listed
            })
    }

    public func createChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> OpenAIChatCompletionResponse {
        await metrics.recordChatRequest()
        do {
            let output = try await collectChatOutput(request: request)
            let response = try chatCompletionResponse(request: request, output: output)
            await metrics.recordUsage(response.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func streamChatCompletionFrames(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<String, Error> {
        try await streamChatCompletionFrames(request: request, frameGenerationErrors: false)
    }

    /// A relay that already streams to its client can report a final format
    /// miss instead of interrupting delivered output. Collectors omit the hook.
    public func streamChatCompletionFrames(
        request: OpenAIChatCompletionRequest,
        frameGenerationErrors: Bool,
        onCommittedFormatFailure: (@Sendable (ResponseFormatFailureRule) -> Void)? = nil
    ) async throws -> AsyncThrowingStream<String, Error> {
        await metrics.recordChatRequest()
        var generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        // Chat streams relay calls as OpenAI `tool_calls` fragments while they
        // are generated; the other surfaces still receive complete calls.
        generationRequest.streamToolCallDeltas = true
        let responseFormat = generationRequest.responseFormat
        let stream = try await engine.streamChatCompletion(request: generationRequest)
        let id = idProvider("chatcmpl")
        let created = Int(Date().timeIntervalSince1970)
        let includeUsage = request.streamOptions?.includeUsage == true

        return AsyncThrowingStream { continuation in
            let task = Task {
                var usage: OpenAIUsage?
                var finishReason = "stop"
                var nextToolCallIndex = 0
                var structuredText: String? = responseFormat?.requiresJSONOutput == true ? "" : nil
                var emittedReasoning = false
                var logprobs = ChatLogprobsBuffer()
                // Engine delta index -> wire index, and calls not yet completed.
                var streamedToolCallIndices: [Int: Int] = [:]
                var openStreamedToolCalls: Set<Int> = []
                var reasoningParser = StreamingReasoningParser(
                    format: request.reasoningParser ?? defaultReasoningParser ?? .none
                )
                do {
                    continuation.yield(
                        try ServerSentEventEncoder.encode(
                            OpenAIChatCompletionChunk(
                                id: id,
                                model: request.model,
                                choices: [
                                    .init(
                                        index: 0,
                                        delta: .init(
                                            role: "assistant",
                                            content: nil,
                                            reasoningContent: nil,
                                            toolCalls: nil
                                        ),
                                        finishReason: nil
                                    )
                                ],
                                usage: nil,
                                created: created
                            )
                        )
                    )

                    func emitParsed(_ parsed: ParsedReasoning) throws {
                        structuredText?.append(parsed.content)
                        if parsed.reasoningContent?.isEmpty == false { emittedReasoning = true }
                        let content = parsed.content.isEmpty ? nil : parsed.content
                        guard content != nil || parsed.reasoningContent != nil else { return }
                        continuation.yield(
                            try ServerSentEventEncoder.encode(
                                OpenAIChatCompletionChunk(
                                    id: id,
                                    model: request.model,
                                    choices: [
                                        .init(
                                            index: 0,
                                            delta: .init(
                                                role: nil,
                                                content: content,
                                                reasoningContent: parsed.reasoningContent,
                                                toolCalls: nil
                                            ),
                                            finishReason: nil,
                                            logprobs: content == nil ? nil : logprobs.take()
                                        )
                                    ],
                                    usage: nil,
                                    created: created
                                )
                            )
                        )
                    }
                    func emitToolCall(_ toolCall: OpenAIToolCallDelta) throws {
                        continuation.yield(
                            try ServerSentEventEncoder.encode(
                                OpenAIChatCompletionChunk(
                                    id: id,
                                    model: request.model,
                                    choices: [
                                        .init(
                                            index: 0,
                                            delta: .init(
                                                role: nil,
                                                content: nil,
                                                reasoningContent: nil,
                                                toolCalls: [toolCall]
                                            ),
                                            finishReason: nil
                                        )
                                    ],
                                    usage: nil,
                                    created: created
                                )
                            )
                        )
                    }
                    for try await event in stream {
                        switch event {
                        case .logprobs(let entries):
                            logprobs.append(entries)
                        case .content(let text):
                            for parsed in reasoningParser.parse(text) {
                                try emitParsed(parsed)
                            }
                        case .parsed(let parsed):
                            try emitParsed(parsed)
                        case .toolCall(let toolCall):
                            if request.parallelToolCalls == false,
                                nextToolCallIndex > 0
                            {
                                throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                            }
                            finishReason = "tool_calls"
                            let openAIToolCall = try OpenAIToolCall(
                                toolCall: toolCall,
                                id: idProvider("call"),
                                index: nextToolCallIndex
                            )
                            nextToolCallIndex += 1
                            try emitToolCall(OpenAIToolCallDelta(openAIToolCall))
                        case .toolCallDelta(let delta):
                            if let name = delta.name {
                                if request.parallelToolCalls == false,
                                    nextToolCallIndex > 0
                                {
                                    throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                                }
                                finishReason = "tool_calls"
                                streamedToolCallIndices[delta.index] = nextToolCallIndex
                                openStreamedToolCalls.insert(delta.index)
                                try emitToolCall(
                                    .init(
                                        index: nextToolCallIndex, id: idProvider("call"),
                                        type: "function",
                                        function: .init(name: name, arguments: delta.arguments)))
                                nextToolCallIndex += 1
                            } else if let wireIndex = streamedToolCallIndices[delta.index],
                                !delta.arguments.isEmpty
                            {
                                try emitToolCall(
                                    .init(
                                        index: wireIndex,
                                        function: .init(arguments: delta.arguments)))
                            }
                            if delta.completed != nil {
                                openStreamedToolCalls.remove(delta.index)
                            }
                        case .info(let info):
                            usage = .init(
                                promptTokens: info.promptTokens,
                                completionTokens: info.completionTokens,
                                cachedPromptTokens: info.cachedPromptTokens
                            )
                            // A call cut off by the token limit keeps the
                            // engine's reason ("length"), as in OpenAI streams.
                            if finishReason != "tool_calls" || !openStreamedToolCalls.isEmpty
                                || info.truncatedToolCall
                            {
                                finishReason = info.stopReason
                            }
                        }
                    }

                    for parsed in reasoningParser.finish() {
                        try emitParsed(parsed)
                    }
                    // A token cut ends the stream with its partial text and usage.
                    if finishReason != "length", let structuredText {
                        do {
                            try OpenAIResponseFormatSupport.validateAssistantText(
                                structuredText, for: responseFormat,
                                hasToolCalls: nextToolCallIndex > 0)
                        } catch MLXOpenAIServiceError.invalidResponseFormatOutput(let reason) {
                            guard let onCommittedFormatFailure,
                                !structuredText.isEmpty || emittedReasoning || nextToolCallIndex > 0
                            else { throw MLXOpenAIServiceError.invalidResponseFormatOutput(reason) }
                            onCommittedFormatFailure(.init(reason: reason, text: structuredText))
                        }
                    }

                    continuation.yield(
                        try ServerSentEventEncoder.encode(
                            OpenAIChatCompletionChunk(
                                id: id,
                                model: request.model,
                                choices: [
                                    .init(
                                        index: 0,
                                        delta: .init(
                                            role: nil,
                                            content: nil,
                                            reasoningContent: nil,
                                            toolCalls: nil
                                        ),
                                        finishReason: finishReason
                                    )
                                ],
                                usage: includeUsage ? usage : nil,
                                created: created
                            )
                        )
                    )
                    await metrics.recordUsage(usage)
                    continuation.yield(ServerSentEventEncoder.done)
                    continuation.finish()
                } catch {
                    await metrics.recordError()
                    // Direct service clients retain the throwing contract.
                    // HTTP callers have committed headers and need a complete
                    // error event, not an abruptly truncated transfer. Consumer
                    // cancellation still propagates without a terminal frame.
                    guard frameGenerationErrors, !Task.isCancelled,
                        !(error is CancellationError)
                    else {
                        continuation.finish(throwing: error)
                        return
                    }
                    do {
                        continuation.yield(
                            try ChatStreamFailure.encode(
                                error, id: id, model: request.model, created: created,
                                usage: includeUsage ? usage : nil))
                        await metrics.recordUsage(usage)
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    public func streamResponseFrames(
        request: OpenAIResponseRequest
    ) async throws -> AsyncThrowingStream<String, Error> {
        await metrics.recordResponseRequest()
        let generationRequest = try OpenAIRequestValidation.preparedRequest(
            request.chatCompletionRequest)
        let stream = try await engine.streamChatCompletion(request: generationRequest)
        return AsyncThrowingStream { continuation in
            let task = Task {
                var writer = ResponsesStreamWriter(
                    request: request, responseFormat: generationRequest.responseFormat,
                    idProvider: idProvider)
                var parser = StreamingReasoningParser(
                    format: request.reasoning?.parser ?? defaultReasoningParser ?? .none)
                do {
                    try writer.start()
                    for frame in writer.takeFrames() { continuation.yield(frame) }
                    for try await event in stream {
                        try Task.checkCancellation()
                        switch event {
                        case .logprobs: break
                        case .content(let text):
                            for parsed in parser.parse(text) { try writer.append(parsed) }
                        case .parsed(let parsed):
                            try writer.append(parsed)
                        case .toolCall(let call):
                            for parsed in parser.finish() { try writer.append(parsed) }
                            try writer.append(call)
                        case .toolCallDelta(let delta):
                            // Not requested on this surface; keep whole calls.
                            if let call = delta.completed {
                                for parsed in parser.finish() { try writer.append(parsed) }
                                try writer.append(call)
                            }
                        case .info(let info):
                            writer.update(info)
                        }
                        for frame in writer.takeFrames() { continuation.yield(frame) }
                    }
                    try Task.checkCancellation()
                    for parsed in parser.finish() { try writer.append(parsed) }
                    let response = try writer.finish()
                    if request.store != false { await responseStore.save(response) }
                    if let usage = response.usage { await metrics.recordUsage(usage.chatUsage) }
                    for frame in writer.takeFrames() { continuation.yield(frame) }
                    continuation.finish()
                } catch {
                    await metrics.recordError()
                    if Task.isCancelled {
                        continuation.finish(throwing: CancellationError())
                        return
                    }
                    do {
                        let response = try writer.fail(error)
                        if request.store != false,
                            generationRequest.responseFormat?.requiresJSONOutput != true
                        {
                            await responseStore.save(response)
                        }
                        for frame in writer.takeFrames() { continuation.yield(frame) }
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func createResponse(request: OpenAIResponseRequest) async throws -> OpenAIResponse {
        await metrics.recordResponseRequest()
        do {
            let output = try await collectChatOutput(request: request.chatCompletionRequest)
            let response = try responseObject(request: request, output: output)
            if request.store != false {
                await responseStore.save(response)
            }
            await metrics.recordUsage(output.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func retrieveResponse(id: String) async throws -> OpenAIResponse {
        guard let response = await responseStore.get(id: id) else {
            throw MLXOpenAIServiceError.responseNotFound(id)
        }
        return response
    }

    public func cancelResponse(id: String) async throws -> OpenAIResponse {
        guard let response = await responseStore.cancel(id: id) else {
            throw MLXOpenAIServiceError.responseNotFound(id)
        }
        return response
    }

    public func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        await metrics.recordOtherRequest()
        return try await engine.tokenize(request)
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        await metrics.recordOtherRequest()
        return try await engine.detokenize(request)
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        await metrics.recordOtherRequest()
        return try await engine.applyTemplate(request)
    }

    public func createEmbedding(
        request: OpenAIEmbeddingRequest
    ) async throws -> OpenAIEmbeddingResponse {
        await metrics.recordOtherRequest()
        guard let embeddingEngine else {
            await metrics.recordError()
            throw MLXOpenAIServiceError.embeddingsNotConfigured
        }
        do {
            let response = try await embeddingEngine.createEmbedding(request: request)
            await metrics.recordUsage(response.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func metricsSnapshot() async -> ServerMetricsSnapshot {
        await metrics.snapshot()
    }

    public func prometheusMetrics() async -> String {
        await metrics.prometheusText()
    }

    private func collectChatOutput(
        request: OpenAIChatCompletionRequest
    ) async throws -> CollectedChatOutput {
        let generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        let stream = try await engine.streamChatCompletion(request: generationRequest)
        var output = CollectedChatOutput()
        // Entries a stream of this output would carry (`CollectedLogprobs`).
        var logprobGate = CollectedLogprobGate(
            format: request.reasoningParser ?? defaultReasoningParser ?? .none)
        var segmentProbe = StreamingReasoningParser(
            format: request.reasoningParser ?? defaultReasoningParser ?? .none)

        for try await event in stream {
            switch event {
            case .logprobs(let entries):
                logprobGate.entries(entries, into: &output.logprobs)
            case .content(let text):
                output.content += text
                logprobGate.content(text, into: &output.logprobs)
                for parsed in segmentProbe.parse(text) { output.segments.note(parsed) }
            case .parsed(let parsed):
                output.hasNativeChannels = true
                output.content += parsed.content
                output.nativeReasoning += parsed.reasoningContent ?? ""
                logprobGate.parsed(parsed, into: &output.logprobs)
                output.segments.note(parsed)
            case .toolCall(let toolCall):
                if request.parallelToolCalls == false,
                    !output.toolCalls.isEmpty
                {
                    throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                }
                output.toolCalls.append(
                    try OpenAIToolCall(toolCall: toolCall, id: idProvider("call"))
                )
                output.finishReason = "tool_calls"
                // The Responses stream flushes its parser before a call, then writes the call.
                for parsed in segmentProbe.finish() { output.segments.note(parsed) }
                output.segments.noteCall(output.toolCalls.count - 1)
            case .toolCallDelta(let delta):
                // Not requested on this surface; keep whole calls.
                guard let toolCall = delta.completed else { continue }
                if request.parallelToolCalls == false,
                    !output.toolCalls.isEmpty
                {
                    throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                }
                output.toolCalls.append(
                    try OpenAIToolCall(toolCall: toolCall, id: idProvider("call"))
                )
                output.finishReason = "tool_calls"
                // The Responses stream flushes its parser before a call, then writes the call.
                for parsed in segmentProbe.finish() { output.segments.note(parsed) }
                output.segments.noteCall(output.toolCalls.count - 1)
            case .info(let info):
                output.usage = .init(
                    promptTokens: info.promptTokens,
                    completionTokens: info.completionTokens,
                    cachedPromptTokens: info.cachedPromptTokens
                )
                if output.finishReason != "tool_calls" || info.truncatedToolCall {
                    output.finishReason = info.stopReason
                }
            }
        }
        logprobGate.finish(into: &output.logprobs)
        for parsed in segmentProbe.finish() { output.segments.note(parsed) }

        return output
    }

    private func chatCompletionResponse(
        request: OpenAIChatCompletionRequest,
        output: CollectedChatOutput
    ) throws -> OpenAIChatCompletionResponse {
        let parsed =
            output.hasNativeChannels
            ? ParsedReasoning(
                content: output.content,
                reasoningContent: output.nativeReasoning.isEmpty ? nil : output.nativeReasoning)
            : ReasoningParser(format: request.reasoningParser ?? defaultReasoningParser ?? .none)
                .parse(output.content)
        var content = parsed.content
        if output.finishReason == "length" {
            // Collected Chat historically returns a whole candidate or a cutoff error.
            if output.toolCalls.isEmpty {
                do {
                    content = try OpenAIResponseFormatSupport.normalizedContent(
                        content, for: request.responseFormat)
                } catch is MLXOpenAIServiceError {
                    throw MLXOpenAIServiceError.responseFormatCutOffByMaxTokens
                }
            }
        } else {
            try OpenAIResponseFormatSupport.validateAssistantText(
                content, for: request.responseFormat, hasToolCalls: !output.toolCalls.isEmpty)
        }
        let message = OpenAIChatMessage(
            role: .assistant,
            content: .text(content),
            toolCalls: output.toolCalls.isEmpty ? nil : output.toolCalls,
            reasoningContent: parsed.reasoningContent
        )

        return .init(
            id: idProvider("chatcmpl"),
            model: request.model,
            choices: [
                .init(
                    index: 0, message: message, finishReason: output.finishReason,
                    logprobs: output.logprobs.entries.isEmpty
                        ? nil : .init(content: output.logprobs.entries))
            ],
            usage: output.usage ?? .init(promptTokens: 0, completionTokens: 0)
        )
    }

    private func responseObject(
        request: OpenAIResponseRequest,
        output: CollectedChatOutput
    ) throws -> OpenAIResponse {
        let parsed =
            output.hasNativeChannels
            ? ParsedReasoning(
                content: output.content,
                reasoningContent: output.nativeReasoning.isEmpty ? nil : output.nativeReasoning)
            : ReasoningParser(format: request.reasoning?.parser ?? defaultReasoningParser ?? .none)
                .parse(output.content)
        var outputItems: [OpenAIResponseOutputItem] = []
        var outputText = parsed.content
        if ResponsesGenerationOrder.isEnabled {
            // The stream's items, in generation order (`ResponsesGenerationOrder`).
            outputText = ""
            for segment in output.segments.segments {
                switch segment {
                case .reasoning(let text):
                    outputItems.append(.reasoning(id: idProvider("rs"), text: text))
                case .content(let text):
                    outputItems.append(.message(id: idProvider("msg"), text: text))
                    outputText += text
                case .call(let index):
                    outputItems.append(
                        .functionCall(id: idProvider("fc"), toolCall: output.toolCalls[index]))
                }
            }
        } else {
            if let reasoningContent = parsed.reasoningContent, !reasoningContent.isEmpty {
                outputItems.append(.reasoning(id: idProvider("rs"), text: reasoningContent))
            }
            if !parsed.content.isEmpty {
                outputItems.append(.message(id: idProvider("msg"), text: parsed.content))
            }
            for toolCall in output.toolCalls {
                outputItems.append(.functionCall(id: idProvider("fc"), toolCall: toolCall))
            }
        }

        let incomplete =
            ["length", "content_filter"].contains(output.finishReason)
        if !incomplete {
            try OpenAIResponseFormatSupport.validateAssistantText(
                outputText, for: request.chatCompletionRequest.responseFormat,
                hasToolCalls: !output.toolCalls.isEmpty)
        }
        // The item holding the text the budget cut is `incomplete`, as streamed (`ResponsesIncompleteItem`).
        if incomplete, ResponsesIncompleteItem.isEnabled {
            let cutType: String? =
                switch output.segments.last {
                case .reasoning: "reasoning"
                case .content: "message"
                case .call, .none: nil
                }
            if let cutType, let index = outputItems.lastIndex(where: { $0.type == cutType }) {
                outputItems[index].status = .incomplete
            }
        }
        var response = OpenAIResponse(
            id: idProvider("resp"),
            status: incomplete ? .incomplete : .completed,
            model: request.model,
            output: outputItems,
            outputText: outputText,
            usage: output.usage.map(OpenAIResponseUsage.init(chatUsage:)),
            metadata: request.metadata,
            incompleteDetails: incomplete
                ? .init(
                    reason: output.finishReason == "length"
                        ? "max_output_tokens" : output.finishReason) : nil
        )
        response.setToolConfiguration(from: request)
        return response
    }
}
