import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// A streamed failure reports the class the collected response reports for
    /// the same error (`StreamFailureClass`, `DARKBLOOM_STREAM_FAILURE_CLASS`).
    /// Output that breaks the request's own contract is `invalid_request_error` /
    /// `tool_noncompliance` (a 422 when collected), and so is an engine error that
    /// declares that class (`StreamFailureClassifying`). Everything else stays
    /// `server_error`.
    @Suite("Streamed failures carry the collected response's error class")
    struct StreamFailureClassTests {
        struct Unsupported: Error {}
        struct EngineFault: Error {}
        /// An engine's own error with a declared class, as a provider's refusal of
        /// a call that breaks its schema.
        struct Declared: Error, StreamFailureClassifying {
            let streamFailureClass: StreamFailureClass.Declared?
        }

        struct FailingEngine: MLXServerEngine {
            let events: [MLXServerGenerationEvent]
            let failure: (any Error & Sendable)?

            func availableModels() async throws -> [MLXServerModel] { [] }
            func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
                -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
            {
                let (events, failure) = (events, failure)
                return AsyncThrowingStream { continuation in
                    for event in events { continuation.yield(event) }
                    continuation.finish(throwing: failure)
                }
            }
            func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
                throw Unsupported()
            }
            func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
                throw Unsupported()
            }
            func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
                throw Unsupported()
            }
        }

        enum Failure: String, CaseIterable, Sendable {
            case responseFormat, parallelCalls, engine
            /// Declares `.outputNoncompliance`, after the role chunk alone (F33: a held call refused).
            case declared
            /// Declares another closed class after some content.
            case declaredOther
            /// Declares a code that is not a closed token: ignored.
            case declaredUnsafe
            /// Conforms but declares nil (another case of the same error type): the default.
            case declaredNone
        }

        static func engine(_ failure: Failure) -> FailingEngine {
            switch failure {
            case .responseFormat:
                return FailingEngine(
                    events: [.content("{\"a\":")],
                    failure: MLXOpenAIServiceError.invalidResponseFormatOutput(
                        "Qwen content is not a single JSON value"))
            case .parallelCalls:
                let call = ToolCall(function: .init(name: "lookup", arguments: [:]))
                return FailingEngine(events: [.toolCall(call), .toolCall(call)], failure: nil)
            case .engine:
                return FailingEngine(events: [.content("partial")], failure: EngineFault())
            case .declared:
                return FailingEngine(
                    events: [], failure: Declared(streamFailureClass: .outputNoncompliance))
            case .declaredOther:
                return FailingEngine(
                    events: [.content("partial")],
                    failure: Declared(
                        streamFailureClass: .init(type: .serverError, code: "capacity_busy")))
            case .declaredUnsafe:
                return FailingEngine(
                    events: [],
                    failure: Declared(
                        streamFailureClass: .init(
                            type: .invalidRequestError, code: "lookup: city must match ^[A-Z]")))
            case .declaredNone:
                return FailingEngine(
                    events: [.content("partial")], failure: Declared(streamFailureClass: nil))
            }
        }

        static func expected(_ failure: Failure, enabled: Bool) -> (type: String, code: String) {
            switch (failure, enabled) {
            case (.responseFormat, true), (.parallelCalls, true), (.declared, true):
                return ("invalid_request_error", "tool_noncompliance")
            case (.parallelCalls, false): return ("server_error", "tool_noncompliance")
            case (.declaredOther, true): return ("server_error", "capacity_busy")
            default: return ("server_error", "server_error")
            }
        }

        static func chatFailure(_ failure: Failure) async throws -> [String: Any] {
            let body =
                #"{"model":"fixture","messages":[{"role":"user","content":"hi"}],"stream":true,"#
                + #""parallel_tool_calls":false,"response_format":{"type":"json_object"}}"#
            let request = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(body.utf8))
            let service = MLXOpenAIService(engine: engine(failure))
            var frames: [String] = []
            for try await frame in try await service.streamChatCompletionFrames(
                request: request, frameGenerationErrors: true)
            {
                frames.append(frame)
            }
            #expect(!frames.contains(ServerSentEventEncoder.done), "a failure is not a completion")
            let last = try #require(frames.last)
            let object = try #require(
                try JSONSerialization.jsonObject(with: Data(last.dropFirst(6).dropLast(2).utf8))
                    as? [String: Any])
            let choices = try #require(object["choices"] as? [[String: Any]])
            #expect(choices.first?["finish_reason"] as? String == "error")
            return try #require(object["error"] as? [String: Any])
        }

        static func responsesFailureCode(_ failure: Failure) async throws -> String? {
            let request = OpenAIResponseRequest(
                model: "fixture", input: .text("hi"), parallelToolCalls: false, stream: true)
            let service = MLXOpenAIService(engine: engine(failure))
            var failed: [String: Any]?
            for try await frame in try await service.streamResponseFrames(request: request) {
                guard frame.hasPrefix("event: response.failed\n"),
                    let data = frame.split(separator: "\n").first(where: { $0.hasPrefix("data: ") })
                else { continue }
                failed =
                    try JSONSerialization.jsonObject(with: Data(data.dropFirst(6).utf8))
                    as? [String: Any]
            }
            let response = try #require(failed?["response"] as? [String: Any])
            return (response["error"] as? [String: Any])?["code"] as? String
        }

        @Test(arguments: Failure.allCases, [true, false])
        func theChatFailureFrameCarriesTheCollectedClass(failure: Failure, enabled: Bool)
            async throws
        {
            let error = try await StreamFailureClass.$override.withValue(enabled) {
                try await Self.chatFailure(failure)
            }
            let expected = Self.expected(failure, enabled: enabled)
            #expect(error["type"] as? String == expected.type)
            #expect(error["code"] as? String == expected.code)
            #expect(
                error["message"] as? String == "Response generation failed",
                "never the engine's text")
        }

        @Test(arguments: Failure.allCases, [true, false])
        func theResponsesFailureCarriesTheCollectedCode(failure: Failure, enabled: Bool)
            async throws
        {
            let code = try await StreamFailureClass.$override.withValue(enabled) {
                try await Self.responsesFailureCode(failure)
            }
            #expect(code == Self.expected(failure, enabled: enabled).code)
        }

        /// A declared code reaches a frame only as a closed token, never as text
        /// that could hold request data.
        @Test func aDeclaredCodeMustBeAClosedToken() {
            for code in [
                "tool_noncompliance", "schema_format", "a", "x9_",
                String(repeating: "a", count: 64),
            ] {
                #expect(StreamFailureClass.isClosedToken(code), "\(code)")
            }
            for code in [
                "", "Tool_noncompliance", "9lives", "_lead", "has space", "has-dash", "colon:",
                "dot.ted", "é",
                "tool_noncompliance\n", String(repeating: "a", count: 65),
            ] {
                #expect(!StreamFailureClass.isClosedToken(code), "\(code.debugDescription)")
            }
        }

        /// An error that declares nothing keeps its class; MLXOpenAIServiceError's
        /// own classes are not overridden.
        @Test func undeclaredErrorsKeepTheirClass() {
            StreamFailureClass.$override.withValue(true) {
                #expect(StreamFailureClass.declared(by: EngineFault()) == nil)
                #expect(StreamFailureClass.code(for: EngineFault()) == "server_error")
                #expect(StreamFailureClass.type(for: EngineFault()) == "server_error")
                let format = MLXOpenAIServiceError.invalidResponseFormatOutput("x")
                #expect(StreamFailureClass.code(for: format) == "tool_noncompliance")
                #expect(StreamFailureClass.type(for: format) == "invalid_request_error")
            }
        }

        @Test func theSwitchIsOnUnlessSetOff() {
            let key = StreamFailureClass.environmentKey
            #expect(key == "DARKBLOOM_STREAM_FAILURE_CLASS")
            for (raw, on) in [
                (nil, true), ("", true), ("1", true), ("on", true), ("0", false), (" Off ", false),
                ("false", false), ("NO", false),
            ] as [(String?, Bool)] {
                #expect(
                    StreamFailureClass.enabled(in: raw.map { [key: $0] } ?? [:]) == on,
                    "\(raw ?? "unset")")
            }
        }
    }
}
