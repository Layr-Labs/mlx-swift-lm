import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// Every way a chat completion can end, served collected and streamed: a
    /// stop, the token limit, whole calls, calls streamed as fragments, a call cut
    /// by the limit (streamed or never exposed), calls followed by a limit stop,
    /// a second call under `parallel_tool_calls: false`, an engine failure
    /// mid-stream, and an engine that ends without its info event. The stream
    /// closes with exactly one `finish_reason` from OpenRouter's set (never
    /// `content_filter`), the one the collected response reports. Fragments
    /// reassemble into the collected calls. Usage rides the terminal frame once,
    /// with `total_tokens` = prompt + completion. A failure is one error frame with
    /// nothing after it, or a throw, and the collected response throws the same
    /// error.
    @Suite("Chat completions: one finish_reason and one usage on every finish path")
    struct ChatFinishPathFuzzTests {
        struct Unsupported: Error {}
        struct EngineFault: Error, Equatable {}

        struct ScriptEngine: MLXServerEngine {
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

        struct SplitMix: RandomNumberGenerator {
            var state: UInt64
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }

        enum Path: String, CaseIterable, Sendable {
            case stop, length, reasoningCut, wholeCalls, streamedCalls, textThenCall,
                streamedCallCut
            case wholeCallsThenCutFrame, callsThenLimit, secondCallRefused, engineFailure,
                responseFormatFailure
            case noInfo
        }

        static let edges = [
            "plain", "caf\u{E9}", "cafe\u{301}", "\u{65E5}\u{672C}", "\u{1F469}\u{200D}\u{1F4BB}",
            "\u{2028}", "\r\n", "\"q\"", "\\", "</", "\u{10FFFF}", " ",
        ]

        struct Scenario: Sendable {
            var seed: UInt64
            var path: Path
            var parser: String?
            var includeUsage: Bool
            var parallel: Bool
            var events: [MLXServerGenerationEvent]
            var failure: (any Error & Sendable)?
            /// The finish both paths report; nil when both fail.
            var finish: String?
            /// The calls the collected response returns.
            var calls: [ToolCall]
            var hasInfo: Bool
        }

        static func info(_ reason: String, _ truncated: Bool) -> ServerGenerationInfo {
            var info = ServerGenerationInfo(
                promptTokens: 11, completionTokens: 7, promptTime: 0, generationTime: 0,
                stopReason: reason)
            info.truncatedToolCall = truncated
            return info
        }

        static func scenario(_ seed: UInt64) -> Scenario {
            var rng = SplitMix(state: seed)
            func pick<T>(_ xs: [T]) -> T { xs[Int.random(in: 0 ..< xs.count, using: &rng)] }
            func words(_ n: Int) -> String { (0 ..< n).map { _ in pick(edges) }.joined() }
            func call(_ i: Int) -> ToolCall {
                ToolCall(
                    function: .init(
                        name: pick(["lookup", "set_value", "f_\(i)"]),
                        arguments: ["q": .string(words(2)), "n": .int(i), "ok": .bool(i % 2 == 0)]))
            }
            /// The call as streamed fragments: name, its arguments JSON cut at any scalar, then (unless cut) completed.
            func fragments(_ call: ToolCall, index: Int, completes: Bool)
                -> [MLXServerGenerationEvent]
            {
                let json = String(
                    decoding: try! JSONEncoder().encode(call.function.arguments), as: UTF8.self)
                let scalars = Array(json.unicodeScalars)
                var cuts = Set(
                    (0 ..< Int.random(in: 0 ... 4, using: &rng)).map { _ in
                        Int.random(in: 0 ... scalars.count, using: &rng)
                    })
                cuts.insert(scalars.count)
                var events: [MLXServerGenerationEvent] = [
                    .toolCallDelta(.init(index: index, name: call.function.name))
                ]
                var start = 0
                for cut in cuts.sorted() where cut > start {
                    var piece = ""
                    piece.unicodeScalars.append(contentsOf: scalars[start ..< cut])
                    events.append(.toolCallDelta(.init(index: index, arguments: piece)))
                    start = cut
                }
                if completes {
                    events.append(.toolCallDelta(.init(index: index, completed: call)))
                } else {
                    events.removeLast(Int.random(in: 0 ... 1, using: &rng))
                }  // cut anywhere in the arguments
                return events
            }
            let path = Path.allCases[Int(seed % UInt64(Path.allCases.count))]
            let parser = path == .reasoningCut ? "qwen3" : pick(["qwen3", nil] as [String?])
            let text = words(Int.random(in: 0 ... 3, using: &rng))
            let count = Int.random(in: 1 ... 3, using: &rng)
            let calls = (0 ..< count).map(call)
            var events: [MLXServerGenerationEvent] = []
            var failure: (any Error & Sendable)? = nil
            var finish: String?
            var returned: [ToolCall] = []
            var parallel = true
            var hasInfo = true
            switch path {
            case .stop, .length:
                events = text.isEmpty ? [] : [.content(text)]
                finish = path.rawValue
                events.append(.info(info(path.rawValue, false)))
            case .reasoningCut:
                events = [.content("<think>" + words(3))]
                finish = "length"
                events.append(.info(info("length", false)))
            case .wholeCalls:
                events = calls.map { .toolCall($0) }
                returned = calls
                finish = "tool_calls"
                events.append(.info(info("stop", false)))
            case .streamedCalls:
                events = calls.enumerated().flatMap { fragments($1, index: $0, completes: true) }
                returned = calls
                finish = "tool_calls"
                events.append(.info(info("stop", false)))
            case .textThenCall:
                events = [.content(text + "x")] + fragments(calls[0], index: 0, completes: true)
                returned = [calls[0]]
                finish = "tool_calls"
                events.append(.info(info("stop", false)))
            case .streamedCallCut:
                let whole = Array(calls.dropLast())
                events =
                    whole.enumerated().flatMap { fragments($1, index: $0, completes: true) }
                    + fragments(calls[count - 1], index: count - 1, completes: false)
                returned = whole
                finish = "length"
                events.append(.info(info("length", true)))
            case .wholeCallsThenCutFrame:
                events = calls.map { .toolCall($0) }
                returned = calls
                finish = "length"
                events.append(.info(info("length", true)))
            case .callsThenLimit:
                events = calls.map { .toolCall($0) }
                returned = calls
                finish = "tool_calls"
                events.append(.info(info("length", false)))
            case .secondCallRefused:
                parallel = false
                events = [.toolCall(calls[0]), .toolCall(call(9))]
                failure = nil
                events.append(.info(info("stop", false)))
            case .engineFailure:
                events = text.isEmpty ? [.content("x")] : [.content(text)]
                failure = EngineFault()
                hasInfo = false
            case .responseFormatFailure:
                events = [.content("{\"a\":")]
                failure = MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "not a single JSON value")
                hasInfo = false
            case .noInfo:
                events = text.isEmpty ? [] : [.content(text)]
                finish = "stop"
                hasInfo = false
            }
            return Scenario(
                seed: seed, path: path, parser: parser, includeUsage: Bool.random(using: &rng),
                parallel: parallel, events: events, failure: failure,
                finish: path == .secondCallRefused || failure != nil ? nil : finish,
                calls: returned,
                hasInfo: hasInfo)
        }

        static func request(_ s: Scenario, stream: Bool) throws -> OpenAIChatCompletionRequest {
            var body = #"{"model":"fixture","messages":[{"role":"user","content":"hi"}]"#
            if let parser = s.parser { body += #","reasoning_parser":"\#(parser)""# }
            if !s.parallel { body += #","parallel_tool_calls":false"# }
            if stream {
                body += #","stream":true,"stream_options":{"include_usage":\#(s.includeUsage)}"#
            }
            return try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data((body + "}").utf8))
        }

        /// Arguments as JSON objects, compared by code point (Foundation's literal string equality).
        static func arguments(_ text: String) -> NSDictionary? {
            (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? NSDictionary
        }

        struct WireCall {
            var id: String?
            var name: String?
            var arguments = ""
        }

        static let seeds: [UInt64] = Array(1 ... 520)

        @Test(arguments: seeds)
        func everyFinishPathEndsOnceAndAgrees(seed: UInt64) async throws {
            let s = Self.scenario(seed)
            let note = Comment(rawValue: "seed \(seed) \(s.path.rawValue)")

            // Collected.
            let collected = MLXOpenAIService(
                engine: ScriptEngine(events: s.events, failure: s.failure))
            var response: OpenAIChatCompletionResponse?
            var collectedError: (any Error)?
            do {
                response = try await collected.createChatCompletion(
                    request: Self.request(s, stream: false))
            } catch { collectedError = error }

            // Streamed with framed errors (the local API); then unframed (the coordinator path).
            let service = MLXOpenAIService(
                engine: ScriptEngine(events: s.events, failure: s.failure))
            var frames: [String] = []
            for try await frame in try await service.streamChatCompletionFrames(
                request: Self.request(s, stream: true), frameGenerationErrors: true)
            {
                frames.append(frame)
            }
            var thrown: (any Error)?
            do {
                let unframed = MLXOpenAIService(
                    engine: ScriptEngine(events: s.events, failure: s.failure))
                for try await _ in try await unframed.streamChatCompletionFrames(
                    request: Self.request(s, stream: true))
                {}
            } catch { thrown = error }

            var finishes: [String] = []
            var usages: [(Int, [String: Any])] = []
            var calls: [Int: WireCall] = [:]
            var errorFrames: [Int] = []
            var content = ""
            for (index, frame) in frames.enumerated() where frame != ServerSentEventEncoder.done {
                #expect(frame.hasPrefix("data: ") && frame.hasSuffix("\n\n"), note)
                let object = try #require(
                    try JSONSerialization.jsonObject(
                        with: Data(frame.dropFirst(6).dropLast(2).utf8))
                        as? [String: Any])
                if object["error"] != nil { errorFrames.append(index) }
                if let usage = object["usage"] as? [String: Any] { usages.append((index, usage)) }
                for choice in object["choices"] as? [[String: Any]] ?? [] {
                    if let finish = choice["finish_reason"] as? String { finishes.append(finish) }
                    let delta = choice["delta"] as? [String: Any] ?? [:]
                    content += delta["content"] as? String ?? ""
                    for fragment in delta["tool_calls"] as? [[String: Any]] ?? [] {
                        let wire = try #require(fragment["index"] as? Int, note)
                        let function = fragment["function"] as? [String: Any] ?? [:]
                        var call = calls[wire] ?? WireCall()
                        if let id = fragment["id"] as? String {
                            #expect(
                                call.id == nil, "an id only on a call's first fragment; \(note)")
                            #expect(fragment["type"] as? String == "function", note)
                            call.id = id
                            call.name = function["name"] as? String
                        }
                        #expect(call.id != nil, "a call's first fragment carries its id; \(note)")
                        call.arguments += function["arguments"] as? String ?? ""
                        calls[wire] = call
                    }
                }
            }
            #expect(finishes.count == 1, "one finish_reason, got \(finishes); \(note)")
            #expect(finishes.allSatisfy(["stop", "length", "tool_calls", "error"].contains), note)
            #expect(Set(calls.keys) == Set(0 ..< calls.count), "wire indices run 0..<n; \(note)")
            #expect(
                Set(calls.values.compactMap(\.id)).count == calls.count,
                "call ids are unique; \(note)")

            if let expected = s.finish {
                // Completed.
                #expect(collectedError == nil && thrown == nil, note)
                #expect(errorFrames.isEmpty && frames.last == ServerSentEventEncoder.done, note)
                #expect(finishes == [expected], note)
                let choice = try #require(response?.choices.first, note)
                #expect(choice.finishReason == expected, note)
                let returned = choice.message.toolCalls ?? []
                #expect(returned.map(\.function.name) == s.calls.map(\.function.name), note)
                for (index, call) in returned.enumerated() {
                    let wire = try #require(calls[index], note)
                    #expect(wire.name == call.function.name, note)
                    #expect(
                        Self.arguments(wire.arguments) == Self.arguments(call.function.arguments),
                        note)
                    let truth = String(
                        decoding: try JSONEncoder().encode(s.calls[index].function.arguments),
                        as: UTF8.self)
                    #expect(Self.arguments(call.function.arguments) == Self.arguments(truth), note)
                }
                // A call cut by the limit streamed its fragments; the collected response returns only whole calls.
                if s.path == .streamedCallCut {
                    #expect(calls.count == s.calls.count + 1, note)
                } else {
                    #expect(calls.count == returned.count, note)
                }

                // Usage: once, on the terminal frame, consistent; the collected response always carries one.
                let usage = try #require(response?.usage, note)
                if s.hasInfo {
                    #expect(
                        usage.promptTokens == 11 && usage.completionTokens == 7
                            && usage.totalTokens == 18, note)
                } else {
                    // No info event: the collected response reports zeros, the stream no usage at all.
                    #expect(usage.promptTokens == 0 && usage.completionTokens == 0, note)
                }
                if s.includeUsage && s.hasInfo {
                    #expect(
                        usages.count == 1 && usages.first?.0 == frames.count - 2,
                        "usage on the terminal frame; \(note)")
                    let streamed = try #require(usages.first?.1, note)
                    #expect(
                        streamed["prompt_tokens"] as? Int == 11
                            && streamed["completion_tokens"] as? Int == 7, note)
                    #expect(streamed["total_tokens"] as? Int == 18, note)
                } else {
                    #expect(usages.isEmpty, note)
                }
            } else {
                // Failed: one error frame, last, no [DONE]; unframed, the stream throws; collected, the same error.
                #expect(finishes == ["error"], note)
                #expect(errorFrames == [frames.count - 1], "the error frame is last; \(note)")
                #expect(!frames.contains(ServerSentEventEncoder.done), note)
                #expect(thrown != nil && collectedError != nil, note)
                #expect(
                    String(describing: thrown.map { type(of: $0) })
                        == String(describing: collectedError.map { type(of: $0) }),
                    note)
                #expect(usages.isEmpty, "no info arrived, so no usage; \(note)")
            }
        }
    }
}
