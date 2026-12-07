// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// `.toolCallDelta` rendering: OpenAI `tool_calls` fragments on chat streams,
    /// whole calls on every other surface.
    @Suite
    struct ToolCallDeltaStreamingTests {
        private static let call = ToolCall(
            function: .init(
                name: "get_weather",
                arguments: ["location": .string("Paris"), "unit": .string("celsius")]))

        private static let streamedCall: [MLXServerGenerationEvent] = [
            .toolCallDelta(.init(index: 0, name: "get_weather")),
            .toolCallDelta(.init(index: 0, arguments: #"{"location":"Pa"#)),
            .toolCallDelta(.init(index: 0, arguments: #"ris","unit":"celsius"}"#, completed: call)),
        ]

        private static func info(_ stopReason: String = "stop") -> MLXServerGenerationEvent {
            .info(
                .init(
                    promptTokens: 9, completionTokens: 12, promptTime: 0, generationTime: 0,
                    stopReason: stopReason))
        }

        private static func request(parallelToolCalls: Bool? = nil) -> OpenAIChatCompletionRequest {
            .init(
                model: "local-model", messages: [.init(role: .user, content: .text("weather?"))],
                parallelToolCalls: parallelToolCalls, stream: true,
                streamOptions: .init(includeUsage: true))
        }

        private static func chunks(_ frames: [String]) throws -> [OpenAIChatCompletionChunk] {
            try frames.compactMap { frame in
                guard frame.hasPrefix("data: "), !frame.contains("[DONE]") else { return nil }
                let payload = frame.dropFirst("data: ".count).trimmingCharacters(
                    in: .whitespacesAndNewlines)
                return try JSONDecoder().decode(
                    OpenAIChatCompletionChunk.self, from: Data(payload.utf8))
            }
        }

        private static func frames(
            _ events: [MLXServerGenerationEvent], request: OpenAIChatCompletionRequest = request()
        ) async throws -> (frames: [String], engine: RecordingEngine) {
            let engine = RecordingEngine(events: events)
            var frames: [String] = []
            for try await frame in try await MLXOpenAIService(engine: engine)
                .streamChatCompletionFrames(request: request)
            {
                frames.append(frame)
            }
            return (frames, engine)
        }

        @Test("chat streams request deltas and render OpenAI fragments")
        func chatStreamRendersFragments() async throws {
            let (frames, engine) = try await Self.frames(Self.streamedCall + [Self.info()])
            #expect(await engine.lastRequest?.streamToolCallDeltas == true)
            let deltas = try Self.chunks(frames).flatMap {
                $0.choices.flatMap { $0.delta.toolCalls ?? [] }
            }
            #expect(deltas.count == 3)
            let first = try #require(deltas.first)
            #expect(first.index == 0)
            #expect(first.type == "function")
            #expect(first.id?.hasPrefix("call_") == true)
            #expect(first.function == .init(name: "get_weather", arguments: ""))
            // Continuations carry only the wire index and an arguments fragment.
            for delta in deltas.dropFirst() {
                #expect(
                    delta.index == 0 && delta.id == nil && delta.type == nil
                        && delta.function?.name == nil)
            }
            let arguments = deltas.compactMap { $0.function?.arguments }.joined()
            #expect(
                try JSONDecoder().decode([String: JSONValue].self, from: Data(arguments.utf8))
                    == Self.call.function.arguments)
            #expect(frames.contains { $0.contains(#""finish_reason":"tool_calls""#) })
            // The wire omits absent fields instead of sending nulls.
            let continuation = try #require(frames.first { $0.contains(#""arguments":"ris"#) })
            #expect(
                !continuation.contains("call_") && !continuation.contains("\"name\"")
                    && !continuation.contains("null"))
        }

        @Test("streamed and whole calls share one wire index sequence")
        func mixedCallsKeepDistinctIndices() async throws {
            let (frames, _) = try await Self.frames(
                Self.streamedCall + [.toolCall(Self.call)]
                    + Self.streamedCall.map { event in
                        guard case .toolCallDelta(var delta) = event else { return event }
                        delta.index = 1
                        return .toolCallDelta(delta)
                    } + [Self.info()])
            let deltas = try Self.chunks(frames).flatMap {
                $0.choices.flatMap { $0.delta.toolCalls ?? [] }
            }
            #expect(deltas.filter { $0.id != nil }.map(\.index) == [0, 1, 2])
            #expect(Set(deltas.compactMap(\.id)).count == 3)
        }

        @Test("a call cut off by the token limit finishes with length")
        func truncatedStreamedCallKeepsLength() async throws {
            let (frames, _) = try await Self.frames(
                Array(Self.streamedCall.prefix(2)) + [Self.info("length")])
            #expect(frames.contains { $0.contains(#""finish_reason":"length""#) })
        }

        @Test("parallel_tool_calls false rejects a second streamed call")
        func parallelToolCallsFalseRejectsSecondCall() async throws {
            let second = MLXServerGenerationEvent.toolCallDelta(
                .init(index: 1, name: "get_weather"))
            await #expect(throws: MLXOpenAIServiceError.multipleToolCallsNotAllowed) {
                _ = try await Self.frames(
                    Self.streamedCall + [second, Self.info()],
                    request: Self.request(parallelToolCalls: false))
            }
        }

        @Test("collected and Responses surfaces keep whole calls")
        func nonChatSurfacesUseCompletedCalls() async throws {
            let events = Self.streamedCall + [Self.info()]
            let response = try await MLXOpenAIService(engine: RecordingEngine(events: events))
                .createChatCompletion(request: Self.request())
            let calls = try #require(response.choices.first?.message.toolCalls)
            #expect(calls.map(\.function.name) == ["get_weather"])
            #expect(
                try JSONDecoder().decode(
                    [String: JSONValue].self, from: Data(calls[0].function.arguments.utf8))
                    == Self.call.function.arguments)
            #expect(response.choices.first?.finishReason == "tool_calls")

            let engine = RecordingEngine(events: events)
            let responseRequest = try JSONDecoder().decode(
                OpenAIResponseRequest.self,
                from: Data(#"{"model":"local-model","input":"hi","stream":true}"#.utf8))
            var frames: [String] = []
            for try await frame in try await MLXOpenAIService(engine: engine).streamResponseFrames(
                request: responseRequest)
            {
                frames.append(frame)
            }
            #expect(await engine.lastRequest?.streamToolCallDeltas == false)
            #expect(frames.contains { $0.contains("response.function_call_arguments.delta") })
            #expect(frames.contains { $0.contains(#""name":"get_weather""#) })
        }

        private static func exactCall(escaped: Bool) throws -> ToolCall {
            let names =
                escaped
                ? try JSONDecoder().decode(
                    [String].self, from: Data(#"["K","\u212a","\u00e9","e\u0301"]"#.utf8))
                : ["K", "K", "é", "e\u{301}"]
            let values: [JSONValue] = [.int(1), .string("two"), .bool(true), .null]
            return try ToolCall(
                function: .init(
                    name: "f",
                    argumentPairs: zip(names, values).map { .init(name: $0, value: $1) }),
                id: "id")
        }

        // Compare bytes. A Swift String or Dictionary assertion would hide the regression.
        private static let expected = Data(
            "{\"K\":1,\"K\":\"two\",\"é\":true,\"e\u{301}\":null}".utf8)

        @Test(arguments: [false, true])
        func exactCallWireSurfaces(escaped: Bool) async throws {
            let call = try Self.exactCall(escaped: escaped)
            let json = String(decoding: Self.expected, as: UTF8.self)
            let split = json.index(after: json.startIndex)
            let fragments: [MLXServerGenerationEvent] = [
                .toolCallDelta(.init(index: 0, name: "f", arguments: String(json[..<split]))),
                .toolCallDelta(.init(index: 0, arguments: String(json[split...]), completed: call)),
            ]
            for calls in [[.toolCall(call)], fragments] {
                let events = calls + [Self.info()]
                let (frames, _) = try await Self.frames(events)
                let chunks = try Self.chunks(frames)
                let streamed = chunks.flatMap { $0.choices }.flatMap { $0.delta.toolCalls ?? [] }
                    .compactMap { $0.function?.arguments }.joined()
                #expect(Data(streamed.utf8) == Self.expected)
                #expect(chunks.flatMap { $0.choices }.compactMap(\.finishReason) == ["tool_calls"])

                let service = MLXOpenAIService(engine: RecordingEngine(events: events))
                let chat = try await service.createChatCompletion(request: Self.request())
                let wire = try #require(chat.choices.first?.message.toolCalls?.first)
                #expect(Data(wire.function.arguments.utf8) == Self.expected)
                #expect(chat.choices.first?.finishReason == "tool_calls")

                let req = try JSONDecoder().decode(
                    OpenAIResponseRequest.self,
                    from: Data(#"{"model":"local-model","input":"hi"}"#.utf8))
                let response = try await service.createResponse(request: req)
                let stored = try await service.retrieveResponse(id: response.id)
                #expect(
                    stored.output.compactMap(\.arguments).map { Data($0.utf8) } == [Self.expected])
                var arguments: [String] = []
                for try await frame in try await service.streamResponseFrames(request: req) {
                    for line in frame.components(separatedBy: "\n") where line.hasPrefix("data: ") {
                        let object =
                            try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8))
                            as? [String: Any]
                        if object?["type"] as? String == "response.function_call_arguments.delta",
                            let fragment = object?["delta"] as? String
                        {
                            arguments.append(fragment)
                        }
                    }
                }
                #expect(Data(arguments.joined().utf8) == Self.expected)
            }
        }

        @Test func wireHistoryRetainsExactJSONOnRendererOptIn() throws {
            for raw in [
                String(decoding: Self.expected, as: UTF8.self), #"{"\u004B":1,"\u212a":2}"#,
                #"{"x":1,"\u0078":2}"#, #"{"normal":1}"#, #"{"n":1e400}"#,
            ] {
                let chat = OpenAIChatMessage(
                    role: .assistant, content: .null,
                    toolCalls: [.init(id: "id", function: .init(name: "f", arguments: raw))])
                let input = try JSONSerialization.data(withJSONObject: [
                    "model": "local",
                    "input": [
                        ["type": "function_call", "call_id": "id", "name": "f", "arguments": raw]
                    ],
                ])
                let replay = try JSONDecoder().decode(OpenAIResponseRequest.self, from: input)
                let assistant = try #require(replay.chatCompletionRequest.messages.first)
                for message in [chat, assistant] {
                    for exact in [false, true] {
                        let fields = message.templateMessage(preservingArgumentJSON: exact)
                        let entries = try #require(
                            fields["tool_calls"] as? [[String: any Sendable]])
                        let function = try #require(
                            entries.first?["function"] as? [String: any Sendable])
                        if raw.contains("1e400") {
                            #expect(function["arguments"] as? String == raw)
                        } else {
                            #expect(function["arguments"] is [String: any Sendable])
                        }
                        #expect(
                            (function["arguments_json"] as? String).map { Data($0.utf8) }
                                == (exact ? Data(raw.utf8) : nil))
                    }
                }
            }
        }

        @Test func archiveDiscriminatorAndModelParserKeepLegacyMeaning() throws {
            let pairs = #""argumentPairs":[{"name":"x","value":2}]"#
            let legacy = #"{"name":"f","arguments":{"x":1},"# + pairs + "}"
            let flagged = String(legacy.dropLast()) + #","argumentEncoding":"scalarPairsV1"}"#
            let parser = JSONToolCallParser(startTag: "<tool>", endTag: "</tool>")
            // Model output never brings its own pairs: the parser reads
            // `arguments` (in written order with `DARKBLOOM_TOOL_PARSER_FIXES`
            // and `DARKBLOOM_TOOL_ARGUMENT_ORDER` on), never `argumentPairs`.
            let expectedPairs: [ToolCall.ArgumentPair]? =
                ToolParserFixes.enabledInProcess && ToolArgumentOrder.enabledInProcess
                ? [ToolCall.ArgumentPair(name: "x", value: .int(1))] : nil
            for raw in [legacy, flagged] {
                let model = try #require(parser.parse(content: raw, tools: nil))
                #expect(model.function.argumentPairs == expectedPairs)
                #expect(model.function.arguments == ["x": .int(1)])
            }
            let old = try JSONDecoder().decode(ToolCall.Function.self, from: Data(legacy.utf8))
            #expect(old.argumentPairs == nil)
            #expect(old.arguments == ["x": .int(1)])
            for raw in [
                flagged,
                #"{"name":"f","arguments":{"x":1,"\u0078":2},"argumentEncoding":"scalarPairsV1","argumentPairs":[{"name":"x","value":1}]}"#,
                #"{"name":"f","arguments":{},"argumentEncoding":"scalarPairsV1"}"#,
                #"{"name":"f","arguments":{"K":1},"argumentEncoding":"scalarPairsV1","argumentPairs":[{"name":"K","value":1}]}"#,
            ] {
                #expect(throws: DecodingError.self) {
                    try JSONDecoder().decode(ToolCall.Function.self, from: Data(raw.utf8))
                }
            }
        }

        @Test func pairedArchivePreservesNumericKindsAndSignedZero() throws {
            let pairs: [ToolCall.ArgumentPair] = [
                .init(name: "K", value: .double(1.0)),
                .init(name: "K", value: .double(-0.0)),
                .init(name: "nested", value: .array([.int(1), .object(["n": .double(-0.0)])])),
            ]
            let function = try ToolCall.Function(name: "f", argumentPairs: pairs)
            let data = try JSONEncoder().encode(function)
            let restored = try JSONDecoder().decode(ToolCall.Function.self, from: data)
            #expect(restored.argumentPairs == pairs)
            let values = try #require(restored.argumentPairs)
            guard case .double(let zero) = values[1].value else {
                Issue.record("Lost the parsed double")
                return
            }
            #expect(zero.bitPattern == (-0.0 as Double).bitPattern)
            #expect(try restored.encodedArguments() == function.encodedArguments())
        }

        @Test func pairedAndLegacyArchives() throws {
            let call = try Self.exactCall(escaped: false)
            let archive = try JSONEncoder().encode(call)
            let copy = try JSONDecoder().decode(ToolCall.self, from: archive)
            #expect(try copy.function.encodedArguments() == Self.expected)
            #expect(copy.function.arguments.count == 2)
            #expect(copy.function.arguments["K"] == .int(1))
            #expect(call == copy)
            let keys = try #require(copy.function.argumentPairs).map {
                ToolCall.ArgumentPair(name: $0.name, value: .null)
            }
            #expect(Set(keys).count == 4)

            let legacy = Data(#"{"arguments":{"x":1},"name":"f"}"#.utf8)
            let old = try JSONDecoder().decode(ToolCall.Function.self, from: legacy)
            #expect(old.argumentPairs == nil)
            #expect(try JSONEncoder.openAIServer.encode(old) == legacy)
            #expect(old == ToolCall.Function(name: "f", arguments: ["x": 1 as any Sendable]))
            #expect(try old.encodedArguments() == Data(#"{"x":1}"#.utf8))
        }

        @Test func forkPreservesStructuredAndRenderedHistory() async throws {
            struct ObservingProcessor: UserInputProcessor {
                func prepare(input: UserInput) async throws -> LMInput {
                    guard case .chat(let messages) = input.prompt else { throw StubModelError() }
                    let message = try #require(messages.first { $0.role == .assistant })
                    let call = try #require(message.tool?.calls?.first)
                    #expect(
                        try call.function.encodedArguments() == ToolCallDeltaStreamingTests.expected
                    )
                    let generator = DefaultMessageGenerator()
                    var rendered = generator.generate(message: message)
                    let legacy = try #require(rendered["tool_calls"] as? [[String: any Sendable]])
                    let legacyFunction = try #require(
                        legacy.first?["function"] as? [String: any Sendable])
                    #expect(legacyFunction["arguments_json"] == nil)
                    generator.addToolMetadata(
                        to: &rendered, for: message, preservingArgumentJSON: true)
                    let entries = try #require(rendered["tool_calls"] as? [[String: any Sendable]])
                    let function = try #require(
                        entries.first?["function"] as? [String: any Sendable])
                    #expect(
                        (function["arguments_json"] as? String).map { Data($0.utf8) }
                            == ToolCallDeltaStreamingTests.expected)
                    throw ProcessorReached()
                }
            }
            let context = ModelContext(
                configuration: .init(id: "test/stub"), model: StubLanguageModel(),
                processor: ObservingProcessor(), tokenizer: ScalarTokenizer())
            let history = [
                Chat.Message.assistant("", toolCalls: [try Self.exactCall(escaped: true)])
            ]
            let session = ChatSession(context, history: history)
            let branch = await session.fork()
            await #expect(throws: ProcessorReached.self) {
                _ = try await branch.respond(to: "follow up")
            }
        }

        @Test("a whole call encodes exactly as before as a delta entry")
        func wholeCallEncodingIsUnchanged() throws {
            let call = OpenAIToolCall(
                id: "call_1", function: .init(name: "f", arguments: #"{"a":1}"#), index: 0)
            let encoder = JSONEncoder.openAIServer
            #expect(try encoder.encode(OpenAIToolCallDelta(call)) == encoder.encode(call))
            let partial = try JSONDecoder().decode(
                OpenAIToolCallDelta.self,
                from: Data(#"{"index":0,"function":{"arguments":"{\"a\""}}"#.utf8))
            #expect(partial == .init(index: 0, function: .init(arguments: #"{"a""#)))
        }
    }
}

private actor RecordingEngine: MLXServerEngine {
    private let events: [MLXServerGenerationEvent]
    private(set) var lastRequest: OpenAIChatCompletionRequest?

    init(events: [MLXServerGenerationEvent]) { self.events = events }

    func availableModels() async throws -> [MLXServerModel] { [.init(id: "local-model")] }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        lastRequest = request
        let events = self.events
        return AsyncThrowingStream { continuation in
            for event in events { continuation.yield(event) }
            continuation.finish()
        }
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: []) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(text: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
}
