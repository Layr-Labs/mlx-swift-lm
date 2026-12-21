import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import Testing

@testable import MLXLMServer

@Suite("Responses wire format and tool history")
struct OpenAIResponsesCompatibilityTests {
    @Test func standardToolsNamedChoiceAndNonReasoningHistoryReachChatUnchanged() throws {
        let arguments = #"{"text":"a \\\"quote\\\" and \\\\ café 雪"}"#
        let data = try JSONSerialization.data(withJSONObject: [
            "model": "qwen4-test", "reasoning": ["effort": "none"],
            "tools": [["type": "function", "name": "record", "parameters": ["type": "object"]]],
            "tool_choice": ["type": "function", "name": "record"],
            "input": [
                ["role": "user", "content": [["type": "input_text", "text": "record this"]]],
                [
                    "type": "function_call", "call_id": "call_a", "name": "record",
                    "arguments": arguments,
                ],
                [
                    "type": "function_call", "call_id": "call_b", "name": "record",
                    "arguments": "{}",
                ],
                ["type": "function_call_output", "call_id": "call_a", "output": "first result"],
                [
                    "type": "function_call_output", "call_id": "call_b",
                    "output": [["type": "input_text", "text": "second result"]],
                ],
                [
                    "type": "message", "role": "assistant",
                    "content": [["type": "output_text", "text": "recorded"]],
                ],
            ],
        ])
        let request = try JSONDecoder().decode(OpenAIResponseRequest.self, from: data)
        let chat = request.chatCompletionRequest
        #expect(chat.reasoning?.effort == "none")
        #expect(chat.tools?.first?.function.name == "record")
        #expect(chat.toolChoice == .function(name: "record"))
        #expect(chat.messages.count == 5)
        #expect(chat.messages[0].textContent == "record this")
        #expect(chat.messages[1].toolCalls?.map(\.id) == ["call_a", "call_b"])
        #expect(chat.messages[1].toolCalls?.first?.function.arguments == arguments)
        #expect(chat.messages[2].role == .tool && chat.messages[2].toolCallID == "call_a")
        #expect(chat.messages[3].textContent == "second result")
        #expect(chat.messages[4].textContent == "recorded")
        let decoded = try JSONDecoder().decode(
            OpenAIResponseRequest.self, from: JSONEncoder().encode(request))
        #expect(decoded == request)
    }

    @Test func chatShapedHistoryStillDecodesAndUnknownItemsFail() throws {
        let legacy =
            #"{"model":"m","input":[{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"record","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"ok"}]}"#
        let request = try JSONDecoder().decode(OpenAIResponseRequest.self, from: Data(legacy.utf8))
        #expect(request.chatCompletionRequest.messages[0].toolCalls?.first?.id == "c")
        for item in [
            #"{"type":"function_call","name":"f","arguments":"{}"}"#,
            #"{"type":"function_call","call_id":"c","name":"f","arguments":{}}"#,
            #"{"type":"function_call_output","call_id":"","output":"ok"}"#,
            #"{"type":"unknown","role":"user","content":"do not silently drop"}"#,
        ] {
            let data = Data("{\"model\":\"m\",\"input\":[\(item)]}".utf8)
            #expect(throws: DecodingError.self) {
                try JSONDecoder().decode(OpenAIResponseRequest.self, from: data)
            }
        }
    }

    @Test func nonReasoningToolStreamsResponsesEventsAndStoresSameFinalObject() async throws {
        let value = #"literal "quotes" \ and <think>data</think> 雪"#
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .toolCall(
                    .init(function: .init(name: "record", arguments: ["text": .string(value)]))),
                .info(info(prompt: 41, output: 12)),
            ]))
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("record"),
            reasoning: .init(effort: "none"), stream: true)
        let frames = try await collect(service.streamResponseFrames(request: request))
        let events = try decode(frames)
        let types = events.compactMap { $0["type"] as? String }
        #expect(
            types == [
                "response.created", "response.in_progress", "response.output_item.added",
                "response.function_call_arguments.delta", "response.function_call_arguments.done",
                "response.output_item.done", "response.completed",
            ])
        #expect(events.compactMap { $0["sequence_number"] as? Int } == Array(events.indices))
        #expect(!frames.joined().contains("chat.completion.chunk"))
        #expect(!frames.joined().contains("[DONE]"))
        let response = try finalResponse(events)
        #expect(response.output.map(\.type) == ["function_call"])
        let call = try #require(response.output.first)
        let args = try #require(call.arguments)
        #expect(
            try JSONDecoder().decode([String: String].self, from: Data(args.utf8)) == [
                "text": value
            ])
        #expect(response.usage?.inputTokens == 41 && response.usage?.outputTokens == 12)
        #expect(try await service.retrieveResponse(id: response.id) == response)
        #expect(events[2]["output_index"] as? Int == 0)
        #expect((events[2]["item"] as? [String: Any])?["call_id"] as? String == call.callID)
    }

    @Test func streamAndCollectionPreserveNativeChannelsWithoutReparsing() async throws {
        let source: [MLXServerGenerationEvent] = [
            .parsed(.init(content: "", reasoningContent: "private thought")),
            .parsed(.init(content: "literal <think>visible</think>", reasoningContent: nil)),
            .info(info(prompt: 10, output: 4)),
        ]
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: source), defaultReasoningParser: .qwen3)
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("hello"), stream: true, store: false)
        let events = try decode(await collect(service.streamResponseFrames(request: request)))
        let streamed = try finalResponse(events)
        let collected = try await service.createResponse(request: request)
        #expect(streamed.outputText == collected.outputText)
        #expect(streamed.output.map(\.type) == collected.output.map(\.type))
        #expect(streamed.output.first?.summary == collected.output.first?.summary)
        #expect(streamed.output.last?.content == collected.output.last?.content)
        #expect(streamed.outputText == "literal <think>visible</think>")
        #expect(
            events.contains { $0["type"] as? String == "response.reasoning_summary_text.delta" })
        #expect(events.contains { $0["type"] as? String == "response.output_text.delta" })
        await #expect(throws: MLXOpenAIServiceError.responseNotFound(streamed.id)) {
            try await service.retrieveResponse(id: streamed.id)
        }
    }

    @Test func lengthIsIncompleteInStreamingAndCollection() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .parsed(.init(content: "partial", reasoningContent: nil)),
                .info(info(prompt: 7, output: 1, stop: "length")),
            ]))
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("hello"), stream: true)
        let events = try decode(await collect(service.streamResponseFrames(request: request)))
        let streamed = try finalResponse(events)
        let collected = try await service.createResponse(request: request)
        #expect(events.last?["type"] as? String == "response.incomplete")
        #expect(events.filter { $0["type"] as? String == "response.incomplete" }.count == 1)
        #expect(!events.contains { $0["type"] as? String == "response.completed" })
        #expect(streamed.status == .incomplete && collected.status == .incomplete)
        #expect(streamed.incompleteDetails?.reason == "max_output_tokens")
        #expect(streamed.incompleteDetails == collected.incompleteDetails)
    }

    @Test(arguments: ["", #"{"city":"Sa"#, #"{"city":"SF"}"#, "```json\n{}\n```"])
    func structuredTokenCutsPreservePartialChannels(_ text: String) async throws {
        let thought = "checking the city"
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .parsed(.init(content: "", reasoningContent: thought)),
                .parsed(.init(content: text, reasoningContent: nil)),
                .info(info(prompt: 7, output: 3, stop: "length")),
            ]))
        var request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("return JSON"),
            text: .init(format: .init(type: .jsonObject)))
        let collected = try await service.createResponse(request: request)
        let chat = request.chatCompletionRequest
        if text.isEmpty || text == #"{"city":"Sa"# {
            await #expect(throws: MLXOpenAIServiceError.responseFormatCutOffByMaxTokens) {
                try await service.createChatCompletion(request: chat)
            }
        } else {
            let result = try await service.createChatCompletion(request: chat)
            #expect(result.choices.first?.finishReason == "length")
            let expected = text.hasPrefix("```") ? "{}" : text
            #expect(result.choices.first?.message.content == .text(expected))
        }

        request.stream = true
        let events = try decode(await collect(service.streamResponseFrames(request: request)))
        #expect(events.last?["type"] as? String == "response.incomplete")
        for response in [collected, try finalResponse(events)] {
            #expect(response.status == .incomplete)
            #expect(response.incompleteDetails?.reason == "max_output_tokens")
            #expect(response.outputText == text)
            #expect(response.output.first?.summary?.first?.text == thought)
            #expect(response.usage?.outputTokens == 3)
        }

        var streaming = request.chatCompletionRequest
        streaming.streamOptions = .init(includeUsage: true)
        let frames = try await collect(service.streamChatCompletionFrames(request: streaming))
        #expect(frames.last == ServerSentEventEncoder.done)
        let chunks = try decode(Array(frames.dropLast()))
        let choices = chunks.flatMap { $0["choices"] as? [[String: Any]] ?? [] }
        let deltas = choices.compactMap { $0["delta"] as? [String: Any] }
        #expect(deltas.compactMap { $0["content"] as? String }.joined() == text)
        #expect(deltas.compactMap { $0["reasoning_content"] as? String }.joined() == thought)
        #expect(choices.compactMap { $0["finish_reason"] as? String } == ["length"])
        let usage = try #require(chunks.last?["usage"] as? [String: Any])
        #expect(usage["prompt_tokens"] as? Int == 7)
        #expect(usage["completion_tokens"] as? Int == 3)
    }

    @Test func toolFreeChatStopChecksOnlyRequestedJSONAfterContent() async throws {
        let text = "```json\n{}\n```"
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .parsed(.init(content: "", reasoningContent: "thinking")),
                .parsed(.init(content: text, reasoningContent: nil)),
                .info(info(prompt: 7, output: 3, stop: "stop")),
            ]))
        var chat = OpenAIResponseRequest(model: "qwen3.5-35b-a3b", input: .text("hi"))
            .chatCompletionRequest
        chat.stream = true
        chat.streamOptions = .init(includeUsage: true)
        for format: OpenAIResponseFormat? in [nil, .text(), .jsonObject()] {
            chat.responseFormat = format
            var frames: [String] = []
            do {
                for try await frame in try await service.streamChatCompletionFrames(request: chat) {
                    frames.append(frame)
                }
                #expect(format?.requiresJSONOutput != true)
                #expect(frames.last == ServerSentEventEncoder.done)
            } catch MLXOpenAIServiceError.invalidResponseFormatOutput {
                #expect(format?.requiresJSONOutput == true)
                #expect(frames.last != ServerSentEventEncoder.done)
            }
            #expect(frames.joined().contains("```json"))
        }
    }

    @Test func committedFormatMissPreservesStopAndUsageOnlyForStreamingClients() async throws {
        var chat = OpenAIResponseRequest(model: "qwen3.5-35b-a3b", input: .text("hi"))
            .chatCompletionRequest
        chat.stream = true  // The provider forces this even for a collecting client.
        chat.maxTokens = 4096
        chat.streamOptions = .init(includeUsage: true)
        chat.responseFormat = .jsonSchema(
            .init(strict: true, schema: .object(["required": .array([.string("private_key")])])))
        for stop in ["stop", "length"] {
            let service = MLXOpenAIService(
                engine: ResponsesScriptedEngine(events: [
                    .parsed(.init(content: "{", reasoningContent: nil)),
                    .parsed(.init(content: "}", reasoningContent: nil)),
                    .info(info(prompt: 7, output: 3, stop: stop)),
                ]))
            let (reports, sink) = AsyncStream<ResponseFormatFailureRule>.makeStream()
            let frames = try await collect(
                service.streamChatCompletionFrames(
                    request: chat, frameGenerationErrors: false,
                    onCommittedFormatFailure: { sink.yield($0) }))
            sink.finish()
            var rules: [ResponseFormatFailureRule] = []
            for await rule in reports { rules.append(rule) }
            #expect(rules == (stop == "stop" ? [.required] : []))
            #expect(frames.last == ServerSentEventEncoder.done)
            #expect(!frames.joined().contains("private_key"))
            let chunks = try decode(Array(frames.dropLast()))
            let choices = chunks.flatMap { $0["choices"] as? [[String: Any]] ?? [] }
            let deltas = choices.compactMap { $0["delta"] as? [String: Any] }
            #expect(deltas.compactMap { $0["content"] as? String }.joined() == "{}")
            #expect(choices.compactMap { $0["finish_reason"] as? String } == [stop])
            let usage = try #require(chunks.last?["usage"] as? [String: Any])
            #expect(usage["completion_tokens"] as? Int == 3)
            if stop == "stop" {
                await #expect(throws: MLXOpenAIServiceError.self) {
                    try await collect(service.streamChatCompletionFrames(request: chat))
                }
            }
        }
    }

    @Test func rolePreambleAloneDoesNotCommitAnAnswer() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [.info(info(prompt: 7, output: 0))]))
        let chat = OpenAIChatCompletionRequest(
            model: "m", messages: [.init(role: .user, content: .text("hi"))],
            responseFormat: .jsonObject())
        await #expect(throws: MLXOpenAIServiceError.self) {
            try await collect(
                service.streamChatCompletionFrames(
                    request: chat, frameGenerationErrors: false,
                    onCommittedFormatFailure: { _ in Issue.record("no output was emitted") }))
        }
    }

    @Test func toolFreeChatStopHonorsNullableProperties() async throws {
        let text = #"{"city":null}"#
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .parsed(.init(content: "", reasoningContent: "thinking")),
                .parsed(.init(content: text, reasoningContent: nil)),
                .info(info(prompt: 7, output: 3, stop: "stop")),
            ]))
        var chat = OpenAIResponseRequest(model: "qwen3.5-35b-a3b", input: .text("hi"))
            .chatCompletionRequest
        chat.stream = true
        chat.maxTokens = 4096
        chat.streamOptions = .init(includeUsage: true)
        for nullable in [false, true] {
            chat.responseFormat = .jsonSchema(
                .init(
                    strict: true,
                    schema: .object([
                        "type": .string("object"), "required": .array([.string("city")]),
                        "properties": .object([
                            "city": .object([
                                "type": .string("string"), "nullable": .bool(nullable),
                            ])
                        ]),
                    ])))
            let stream = try await service.streamChatCompletionFrames(request: chat)
            if !nullable {
                await #expect(throws: MLXOpenAIServiceError.self) { try await collect(stream) }
                continue
            }
            let frames = try await collect(stream)
            #expect(frames.last == ServerSentEventEncoder.done)
            let chunks = try decode(Array(frames.dropLast()))
            let choices = chunks.flatMap { $0["choices"] as? [[String: Any]] ?? [] }
            let deltas = choices.compactMap { $0["delta"] as? [String: Any] }
            #expect(deltas.compactMap { $0["content"] as? String }.joined() == text)
            #expect(choices.compactMap { $0["finish_reason"] as? String } == ["stop"])
            let usage = try #require(chunks.last?["usage"] as? [String: Any])
            #expect(usage["completion_tokens"] as? Int == 3)
        }
    }

    @Test func nullableDoesNotOverrideFiniteValues() {
        for restriction: [String: JSONValue] in [
            ["enum": .array([.string("SF")])], ["const": .string("SF")],
        ] {
            var schema = restriction
            schema["type"] = .string("string")
            schema["nullable"] = .bool(true)
            #expect(throws: MLXOpenAIServiceError.self) {
                try OpenAIResponseFormatSupport.validateAssistantText(
                    "null", for: .jsonSchema(.init(schema: .object(schema))), hasToolCalls: false)
            }
        }
    }

    @Test func nativeNonReasoningTextIsDeliveredBeforeGenerationFinishes() async throws {
        let (source, upstream) = AsyncThrowingStream<MLXServerGenerationEvent, Error>.makeStream()
        defer { upstream.finish() }
        let service = MLXOpenAIService(
            engine: ResponsesHeldEngine(source: source), defaultReasoningParser: .qwen3)
        let frames = try await service.streamResponseFrames(
            request: .init(
                model: "m", input: .text("hi"),
                reasoning: .init(effort: "none"), stream: true))
        upstream.yield(.parsed(.init(content: "hello", reasoningContent: nil)))
        let observed = await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                do {
                    for try await frame in frames {
                        if frame.hasPrefix("event: response.output_text.delta\n") { return true }
                    }
                } catch {}
                return false
            }
            group.addTask {
                try? await Task.sleep(for: .seconds(2))
                return false
            }
            let observed = await group.next() ?? false
            group.cancelAll()
            return observed
        }
        #expect(observed, "non-reasoning content must stream before the engine reaches EOF")
    }

    @Test func splitReasoningThenParallelToolsHasStableOrderedItems() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .content("<thi"), .content("nk>think once</think>"),
                .toolCall(.init(function: .init(name: "a", arguments: [:]))),
                .toolCall(.init(function: .init(name: "b", arguments: [:]))),
                .info(info(prompt: 5, output: 3)),
            ]), defaultReasoningParser: .qwen3)
        let events = try decode(
            await collect(
                service.streamResponseFrames(
                    request: .init(model: "m", input: .text("hi"), stream: true))))
        let response = try finalResponse(events)
        #expect(response.output.map(\.type) == ["reasoning", "function_call", "function_call"])
        #expect(response.output.first?.summary?.first?.text == "think once")
        #expect(response.output.compactMap(\.name) == ["a", "b"])
        #expect(Set(response.output.compactMap(\.callID)).count == 2)
        let added = events.filter { $0["type"] as? String == "response.output_item.added" }
        #expect(added.compactMap { $0["output_index"] as? Int } == [0, 1, 2])
        #expect(response.outputText.isEmpty)

        // Clients replay the emitted items before appending tool results.
        // The next prompt must retain one assistant turn with its reasoning
        // and both calls, rather than inserting a reasoning-only turn.
        var replay = try #require(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(response.output))
                as? [[String: Any]])
        for callID in response.output.compactMap(\.callID) {
            replay.append(["type": "function_call_output", "call_id": callID, "output": "ok"])
        }
        let replayData = try JSONSerialization.data(withJSONObject: ["model": "m", "input": replay])
        let replayRequest = try JSONDecoder().decode(OpenAIResponseRequest.self, from: replayData)
        let messages = replayRequest.chatCompletionRequest.messages
        #expect(messages.map(\.role) == [.assistant, .tool, .tool])
        #expect(messages.first?.reasoningContent == "think once")
        #expect(messages.first?.toolCalls?.map(\.id) == response.output.compactMap(\.callID))
        #expect(messages.first?.toolCalls?.map(\.function.name) == ["a", "b"])
        #expect(
            messages.filter { $0.role == .tool }.map(\.toolCallID)
                == response.output.compactMap(\.callID))
    }

    @Test func cancelledResponseConsumptionTerminatesTheUpstreamStream() async throws {
        let (source, upstream) = AsyncThrowingStream<MLXServerGenerationEvent, Error>.makeStream()
        let (terminations, notify) = AsyncStream<Bool>.makeStream()
        upstream.onTermination = { reason in
            if case .cancelled = reason { notify.yield(true) } else { notify.yield(false) }
            notify.finish()
        }
        defer {
            upstream.finish()
            notify.finish()
        }
        let service = MLXOpenAIService(engine: ResponsesHeldEngine(source: source))
        let frames = try await service.streamResponseFrames(
            request: .init(model: "m", input: .text("hi"), stream: true))
        let consumer = Task {
            do { for try await _ in frames {} } catch {}
        }
        upstream.yield(.parsed(.init(content: "first", reasoningContent: nil)))
        consumer.cancel()
        await consumer.value
        let cancelled = await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                for await cancelled in terminations { return cancelled }
                return false
            }
            group.addTask {
                try? await Task.sleep(for: .seconds(2))
                return false
            }
            let observed = await group.next() ?? false
            group.cancelAll()
            return observed
        }
        #expect(
            cancelled, "consumer cancellation must reach the engine stream's termination handler")
    }

    @Test func generationFailureHasFailedTerminalAndNoSuccessOrPrivateErrorText() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(
                events: [
                    .parsed(.init(content: "partial", reasoningContent: nil))
                ], failure: true))
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("hello"), stream: true)
        let frames = try await collect(service.streamResponseFrames(request: request))
        let events = try decode(frames)
        #expect(events.last?["type"] as? String == "response.failed")
        #expect(events.filter { $0["type"] as? String == "response.failed" }.count == 1)
        #expect(!frames.joined().contains("response.completed"))
        #expect(!frames.joined().contains("private-fixture-error"))
        let response = try finalResponse(events)
        #expect(response.status == .failed)
        #expect(response.output.first?.status == .incomplete)
        #expect(response.error?.code == "server_error")
    }

    @Test func parallelCallViolationDoesNotFinishSuccessfully() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .toolCall(.init(function: .init(name: "a", arguments: [:]))),
                .toolCall(.init(function: .init(name: "b", arguments: [:]))),
            ]))
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("hello"), parallelToolCalls: false, stream: true)
        let events = try decode(await collect(service.streamResponseFrames(request: request)))
        let response = try finalResponse(events)
        #expect(response.status == .failed)
        #expect(response.error?.code == "tool_noncompliance")
        #expect(response.output.compactMap(\.name) == ["a"])
    }

    @Test func responseRouteUsesResponsesEventsWhileChatRouteKeepsChatEvents() async throws {
        let service = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .parsed(.init(content: "hello", reasoningContent: nil)),
                .info(info(prompt: 3, output: 1)),
            ]))
        let app = MLXServerApplication.buildApplication(
            service: service, host: "127.0.0.1", port: 8080)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/responses", method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(
                    string:
                        #"{"model":"m","input":"hi","stream":true,"reasoning":{"effort":"none"}}"#)
            ) { response in
                #expect(response.status == .ok)
                let body = String(buffer: response.body)
                #expect(body.contains("event: response.output_text.delta"))
                #expect(body.contains("event: response.completed"))
                #expect(!body.contains("chat.completion.chunk"))
            }
            try await client.execute(
                uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(
                    string:
                        #"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#)
            ) { response in
                #expect(response.status == .ok)
                let body = String(buffer: response.body)
                #expect(body.contains("chat.completion.chunk"))
                #expect(body.contains("data: [DONE]"))
                #expect(!body.contains("event: response."))
            }
        }
    }

    @Test func collectedStructuredOutputFailuresReturnOpenAIErrors() async throws {
        let chat =
            #"{"model":"m","messages":[{"role":"user","content":"hi"}],"#
            + #""response_format":{"type":"json_object"}}"#
        let responses =
            #"{"model":"m","input":"hi","text":{"format":{"type":"json_schema","#
            + #""name":"city","schema":{"type":"object","additionalProperties":false,"#
            + #""properties":{"city":{"type":"string"}}}}}}"#
        for (uri, body, output, stop) in [
            ("/v1/chat/completions", chat, "private-output", "stop"),
            ("/v1/chat/completions/batch", "[\(chat)]", "private-output", "stop"),
            ("/v1/responses", responses, #"{"private-output":true}"#, "stop"),
            ("/v1/chat/completions", chat, "private-output", "length"),
        ] {
            let service = MLXOpenAIService(
                engine: ResponsesScriptedEngine(events: [
                    .content(output), .info(info(prompt: 3, output: 1, stop: stop)),
                ]))
            let app = MLXServerApplication.buildApplication(
                service: service, host: "127.0.0.1", port: 8080)
            try await app.test(.router) { client in
                try await client.execute(
                    uri: uri, method: .post, headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { response in
                    #expect(response.status.code == 422)
                    #expect(response.headers[.contentType] == "application/json")
                    let text = String(buffer: response.body)
                    #expect(!text.contains("private-output"))
                    let payload = try JSONDecoder().decode(
                        OpenAIErrorResponse.self, from: Data(text.utf8)
                    ).error
                    #expect(payload.type == "invalid_request_error")
                    let code = stop == "length" ? "client_error" : "tool_noncompliance"
                    #expect(payload.code == code)
                    #expect(payload.message.contains("response_format"))
                    let detail = stop == "length" ? "max_tokens" : "did not satisfy"
                    #expect(payload.message.contains(detail))
                }
            }
        }
    }

    @Test func responsesTextFormatRejectsNonConformingCollectedAndStreamedOutput() async throws {
        let malformed: [MLXServerGenerationEvent] = [
            .content("not json"),
            .info(info(prompt: 4, output: 2)),
        ]
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("return json"),
            text: .init(format: .init(type: .jsonObject)))
        let collected = MLXOpenAIService(engine: ResponsesScriptedEngine(events: malformed))
        await #expect(
            throws: MLXOpenAIServiceError.invalidResponseFormatOutput(
                "model output was not valid JSON")
        ) {
            try await collected.createResponse(request: request)
        }

        var streamRequest = request
        streamRequest.stream = true
        let streamed = MLXOpenAIService(engine: ResponsesScriptedEngine(events: malformed))
        let frames = try await collect(streamed.streamResponseFrames(request: streamRequest))
        let events = try decode(frames)
        #expect(events.last?["type"] as? String == "response.failed")
        #expect(!frames.joined().contains("response.completed"))
        let failed = try finalResponse(events)
        #expect(failed.status == .failed)
        #expect(failed.error?.code == "tool_noncompliance")
    }

    @Test(arguments: [false, true])
    func structuredAssistantTextIsCheckedOnAllFourPaths(withCall: Bool) async throws {
        let object = #"{"city":"San Francisco"}"#
        // Inside the object, `deep` reaches `JSONValue.maximumDecodingDepth` (64); `tooDeep` passes it.
        let deep = String(repeating: "[", count: 63) + "1" + String(repeating: "]", count: 63)
        let tooDeep = "[" + deep + "]"
        for format in [
            OpenAIResponseTextFormat(type: .jsonObject),
            .init(
                type: .jsonSchema, name: "city",
                schema: .object([
                    "type": .string("object"), "required": .array([.string("city")]),
                ])),
        ] {
            let request = OpenAIResponseRequest(
                model: "qwen4-test", input: .text("return json"), text: .init(format: format))
            var streaming = request
            streaming.stream = true
            for (text, valid) in [
                (" \n" + object + "\t", true), ("```json\n" + object + "\n```", false),
                (object + " trailing junk", false), ("Here: " + object, false),
                ("{}", format.type == .jsonObject), ("", withCall),
                (#"{"city":1,}"#, false), (#"{"city":[1,]}"#, false),
                ("{\"city\":[{\"x\":1, \r\n}]}", false), ("{\"city\":[[1,\t ]]}", false),
                (#"{"city":/* comment */1}"#, false), ("// comment\n" + object, false),
                (#"{"city":NaN}"#, false), (#"{"city":Infinity}"#, false),
                (#"{"city":-Infinity}"#, false), ("{'city':1}", false), ("{city:1}", false),
                ("\u{FEFF}" + object, false),
                ("{\"city\":\(deep)}", true), ("{\"city\":\(tooDeep)}", false),
                (#"{"city":[-1.25e+2,3E-7]}"#, true),
                (#"{"city":"\u96EA\uD83D\uDE00"}"#, true),
                (#"{"city":[1,"\",} ,] \\ // /* */"]}"#, true),
            ] {
                var script: [MLXServerGenerationEvent] = [
                    .parsed(.init(content: String(text.prefix(1)), reasoningContent: "not JSON")),
                    .parsed(.init(content: String(text.dropFirst()), reasoningContent: nil)),
                ]
                if withCall {
                    script.append(.toolCall(.init(function: .init(name: "record", arguments: [:]))))
                }
                script.append(.info(info(prompt: 4, output: 4)))
                let service = MLXOpenAIService(engine: ResponsesScriptedEngine(events: script))
                let chat = request.chatCompletionRequest
                if valid {
                    let completion = try await service.createChatCompletion(request: chat)
                    #expect(completion.choices.first?.message.content == .text(text))
                    let response = try await service.createResponse(request: request)
                    #expect(response.status == .completed && response.outputText == text)
                } else {
                    await #expect(throws: MLXOpenAIServiceError.self) {
                        try await service.createChatCompletion(request: chat)
                    }
                    await #expect(throws: MLXOpenAIServiceError.self) {
                        try await service.createResponse(request: request)
                    }
                }

                let chunks = try await collect(
                    service.streamChatCompletionFrames(
                        request: streaming.chatCompletionRequest, frameGenerationErrors: true))
                #expect((chunks.last == ServerSentEventEncoder.done) == valid)
                let chatEvents = try decode(chunks.filter { $0 != ServerSentEventEncoder.done })
                let finishes = chatEvents.compactMap {
                    ($0["choices"] as? [[String: Any]])?.first?["finish_reason"] as? String
                }
                #expect(finishes == [valid ? (withCall ? "tool_calls" : "stop") : "error"])
                #expect((chatEvents.last?["error"] != nil) == !valid)

                let frames = try await collect(service.streamResponseFrames(request: streaming))
                let events = try decode(frames)
                let result = try finalResponse(events)
                if valid {
                    #expect(result.status == .completed && result.outputText == text)
                    #expect(try await service.retrieveResponse(id: result.id) == result)
                } else {
                    #expect(events.last?["type"] as? String == "response.failed")
                    #expect(!frames.joined().contains("response.completed"))
                    await #expect(throws: MLXOpenAIServiceError.responseNotFound(result.id)) {
                        try await service.retrieveResponse(id: result.id)
                    }
                }
            }
        }
    }

    @Test func responsesTextFormatKeepsIncompleteAndCalls() async throws {
        let request = OpenAIResponseRequest(
            model: "qwen4-test", input: .text("return json"),
            text: .init(format: .init(type: .jsonObject)))
        let cut = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .content("{\"city\":\"San"),
                .info(info(prompt: 4, output: 2, stop: "length")),
            ]))
        let incomplete = try await cut.createResponse(request: request)
        #expect(incomplete.status == .incomplete)
        #expect(incomplete.incompleteDetails?.reason == "max_output_tokens")
        #expect(incomplete.outputText == "{\"city\":\"San")

        let calls = MLXOpenAIService(
            engine: ResponsesScriptedEngine(events: [
                .toolCall(
                    .init(function: .init(name: "record", arguments: ["city": .string("SF")]))),
                .info(info(prompt: 4, output: 3)),
            ]))
        let toolResponse = try await calls.createResponse(request: request)
        #expect(toolResponse.status == .completed)
        #expect(toolResponse.output.map(\.type) == ["function_call"])
        #expect(toolResponse.outputText.isEmpty)
    }

    private func info(prompt: Int, output: Int, stop: String = "stop") -> ServerGenerationInfo {
        .init(
            promptTokens: prompt, completionTokens: output, promptTime: 0.1, generationTime: 0.1,
            stopReason: stop)
    }

    private func collect(_ stream: AsyncThrowingStream<String, Error>) async throws -> [String] {
        var frames: [String] = []
        for try await frame in stream { frames.append(frame) }
        return frames
    }

    private func decode(_ frames: [String]) throws -> [[String: Any]] {
        try frames.map { frame in
            let line = try #require(frame.split(separator: "\n").first { $0.hasPrefix("data: ") })
            return try #require(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
        }
    }

    private func finalResponse(_ events: [[String: Any]]) throws -> OpenAIResponse {
        let object = try #require(events.last?["response"] as? [String: Any])
        return try JSONDecoder().decode(
            OpenAIResponse.self, from: JSONSerialization.data(withJSONObject: object))
    }
}

private struct ResponsesScriptedEngine: MLXServerEngine {
    var events: [MLXServerGenerationEvent]
    var failure = false
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "qwen4-test")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        AsyncThrowingStream { continuation in
            for event in events { continuation.yield(event) }
            if failure {
                continuation.finish(throwing: FixtureFailure())
            } else {
                continuation.finish()
            }
        }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: []) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(text: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
    private struct FixtureFailure: Error, CustomStringConvertible {
        var description: String { "private-fixture-error" }
    }
}

private struct ResponsesHeldEngine: MLXServerEngine {
    let source: AsyncThrowingStream<MLXServerGenerationEvent, Error>
    func availableModels() async throws -> [MLXServerModel] { [] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    { source }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: []) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(text: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
}
