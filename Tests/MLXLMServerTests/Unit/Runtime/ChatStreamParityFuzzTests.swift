import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// One scripted engine output served twice: collected (`createChatCompletion`)
    /// and streamed (`streamChatCompletionFrames`, the frames the provider relays
    /// to the coordinator). The streamed frames must parse, close with one
    /// `finish_reason` and `[DONE]`, and add up to the collected response: the
    /// same content, reasoning, finish reason and usage. Raw `.content` arrives in
    /// chunks cut at any scalar, including inside think markers, combining
    /// sequences and emoji ZWJ sequences.
    ///
    /// Two differences are kept by decision, on the collected path only (the
    /// provider's local API; OpenRouter traffic is streamed), and are pinned
    /// exactly:
    /// - SDK-P2: the one-shot think-tag `ReasoningParser` trims content and
    ///   reasoning (`trimmedForReasoning`), e.g. the line feeds after `</think>`;
    /// - SDK-P1: a `response_format` JSON answer is then normalized and checked
    ///   (`OpenAIResponseFormatSupport.normalizedContent`: trimmed, unfenced, the
    ///   first balanced value), a repair for unconstrained models; what it
    ///   refuses is an error.
    @Suite("Chat completions: streamed frames add up to the collected response")
    struct ChatStreamParityFuzzTests {
        struct Unsupported: Error {}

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

        static let edges = [
            "plain", "caf\u{E9}", "cafe\u{301}", "\u{65E5}\u{672C}", "\u{1F469}\u{200D}\u{1F4BB}",
            "\u{1F1FA}\u{1F1F8}",
            "a\u{FE0F}", "\u{2028}", "\r\n", "\t", "\"q\"", "\\", "</", "<thin", "think>",
            "\u{10FFFF}",
            " ",
        ]

        /// What the script means: reasoning, then the answer.
        struct Scenario: CustomTestStringConvertible, Sendable {
            var seed: UInt64
            var parser: String?
            var native: Bool
            var format: String?
            var includeUsage: Bool
            var reasoning: String
            var answer: String
            var stopReason: String
            var events: [MLXServerGenerationEvent]
            var testDescription: String { "seed \(seed)" }
        }

        static func scenario(_ seed: UInt64) -> Scenario {
            var rng = SplitMix(state: seed)
            func pick<T>(_ xs: [T]) -> T { xs[Int.random(in: 0 ..< xs.count, using: &rng)] }
            /// Edge words that never spell a whole think marker, so the intended split is unambiguous.
            func words(_ n: Int) -> String {
                while true {
                    let text = (0 ..< n).map { _ in pick(edges) }.joined()
                    if !text.contains("<think>"), !text.contains("</think>") { return text }
                }
            }
            let parser = pick(["qwen3", "deepseek_r1", nil] as [String?])
            let native = Int.random(in: 0 ..< 4, using: &rng) == 0
            let format = pick([
                nil, nil, #"{"type":"json_object"}"#,
                #"{"type":"json_schema","json_schema":{"name":"o","schema":{"type":"object"}}}"#,
            ])
            let reasoning =
                parser == nil && !native
                ? "" : (Bool.random(using: &rng) ? words(Int.random(in: 1 ... 4, using: &rng)) : "")
            let value =
                "{\"k\":" + String(decoding: try! JSONEncoder().encode(words(3)), as: UTF8.self)
                + "}"
            let answer: String
            if format != nil {
                answer = pick([
                    value, "\n\n" + value, "```json\n" + value + "\n```", "Sure: " + value,
                    words(2),
                ])
            } else {
                answer = words(Int.random(in: 0 ... 5, using: &rng))
            }
            let stopReason = pick(["stop", "stop", "length"])
            var events: [MLXServerGenerationEvent] = []
            if native {
                if !reasoning.isEmpty {
                    events.append(.parsed(.init(content: "", reasoningContent: reasoning)))
                }
                events.append(.parsed(.init(content: answer, reasoningContent: nil)))
            } else {
                let text = (reasoning.isEmpty ? "" : "<think>" + reasoning + "</think>") + answer
                let scalars = Array(text.unicodeScalars)
                var cuts = Set(
                    (0 ..< Int.random(in: 0 ... 6, using: &rng)).map { _ in
                        Int.random(in: 0 ... max(0, scalars.count), using: &rng)
                    })
                cuts.insert(scalars.count)
                var start = 0
                for cut in cuts.sorted() where cut > start {
                    var chunk = ""
                    chunk.unicodeScalars.append(contentsOf: scalars[start ..< cut])
                    events.append(.content(chunk))
                    start = cut
                }
            }
            events.append(
                .info(
                    .init(
                        promptTokens: 5, completionTokens: 9, promptTime: 0, generationTime: 0,
                        stopReason: stopReason)))
            return Scenario(
                seed: seed, parser: parser, native: native, format: format,
                includeUsage: Bool.random(using: &rng), reasoning: reasoning, answer: answer,
                stopReason: stopReason, events: events)
        }

        static func request(_ s: Scenario, stream: Bool) throws -> OpenAIChatCompletionRequest {
            var body = #"{"model":"fixture","messages":[{"role":"user","content":"hi"}]"#
            if let parser = s.parser { body += #","reasoning_parser":"\#(parser)""# }
            if let format = s.format { body += #","response_format":"# + format }
            if stream {
                body += #","stream":true,"stream_options":{"include_usage":\#(s.includeUsage)}"#
            }
            return try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data((body + "}").utf8))
        }

        struct Served: Equatable {
            var content = ""
            var reasoning = ""
            var finish: String?
            var promptTokens: Int?
            var completionTokens: Int?
            var failed = false
        }

        static func collected(_ s: Scenario) async throws -> Served {
            let service = MLXOpenAIService(engine: ScriptEngine(events: s.events, failure: nil))
            guard
                let response = try? await service.createChatCompletion(
                    request: try request(s, stream: false))
            else {
                return Served(failed: true)
            }
            let object =
                try JSONSerialization.jsonObject(with: JSONEncoder().encode(response))
                as! [String: Any]
            let choice = (object["choices"] as! [[String: Any]])[0]
            let message = choice["message"] as! [String: Any]
            let usage = object["usage"] as? [String: Any]
            return Served(
                content: message["content"] as? String ?? "",
                reasoning: message["reasoning_content"] as? String ?? "",
                finish: choice["finish_reason"] as? String,
                promptTokens: usage?["prompt_tokens"] as? Int,
                completionTokens: usage?["completion_tokens"] as? Int)
        }

        static func streamed(_ s: Scenario) async throws -> Served {
            let service = MLXOpenAIService(engine: ScriptEngine(events: s.events, failure: nil))
            var frames: [String] = []
            for try await frame in try await service.streamChatCompletionFrames(
                request: request(s, stream: true))
            {
                frames.append(frame)
            }
            #expect(
                frames.last == ServerSentEventEncoder.done,
                "seed \(s.seed): [DONE] closes the stream")
            var served = Served()
            var finishes: [String] = []
            for (index, frame) in frames.dropLast().enumerated() {
                #expect(
                    frame.hasPrefix("data: ") && frame.hasSuffix("\n\n"),
                    "seed \(s.seed): frame \(index) framing")
                let json = frame.dropFirst(6).dropLast(2)
                let object = try #require(
                    try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
                for choice in object["choices"] as? [[String: Any]] ?? [] {
                    let delta = choice["delta"] as? [String: Any] ?? [:]
                    served.content += delta["content"] as? String ?? ""
                    served.reasoning += delta["reasoning_content"] as? String ?? ""
                    if let finish = choice["finish_reason"] as? String { finishes.append(finish) }
                }
                if let usage = object["usage"] as? [String: Any] {
                    #expect(served.promptTokens == nil, "seed \(s.seed): one usage object")
                    #expect(index == frames.count - 2, "seed \(s.seed): usage rides the last frame")
                    served.promptTokens = usage["prompt_tokens"] as? Int
                    served.completionTokens = usage["completion_tokens"] as? Int
                }
            }
            #expect(finishes.count == 1, "seed \(s.seed): one finish_reason, got \(finishes)")
            served.finish = finishes.last
            return served
        }

        static let seeds: [UInt64] = Array(1 ... 400)

        @Test(arguments: seeds)
        func streamedFramesAddUpToTheCollectedResponse(seed: UInt64) async throws {
            let s = Self.scenario(seed)
            let plain = try await Self.collected(s)
            let stream = try await Self.streamed(s)
            #expect(stream.finish == s.stopReason)
            if s.includeUsage {
                #expect(stream.promptTokens == 5 && stream.completionTokens == 9)
            } else {
                #expect(stream.promptTokens == nil)
            }
            // The one-shot think-tag parser trims; no parser, or native channels, keep the text as streamed.
            let trims = !s.native && s.parser != nil
            func collectedText(_ text: String) -> String {
                trims ? text.trimmingCharacters(in: .whitespacesAndNewlines) : text
            }
            let trimmedContent = collectedText(stream.content)
            if let format = try Self.request(s, stream: false).responseFormat,
                format.requiresJSONOutput
            {
                // SDK-P1 (by decision): the collected answer is the normalized stream, or refused.
                if let normalized = try? OpenAIResponseFormatSupport.normalizedContent(
                    trimmedContent, for: format)
                {
                    #expect(
                        !plain.failed && plain.content == normalized,
                        "seed \(s.seed): \(plain.content.debugDescription)")
                } else {
                    #expect(
                        plain.failed,
                        "seed \(s.seed): the collected path refuses what it cannot normalize")
                }
            } else {
                #expect(!plain.failed)
                // SDK-P2 (by decision): the collected path trims.
                #expect(plain.content == trimmedContent, "seed \(s.seed): content")
            }
            if !plain.failed {
                #expect(plain.finish == stream.finish)
                #expect(
                    plain.reasoning == collectedText(stream.reasoning), "seed \(s.seed): reasoning")
            }
            // What the script meant reaches the client, scalar for scalar.
            #expect(
                stream.reasoning == s.reasoning,
                "seed \(s.seed): reasoning \(stream.reasoning.debugDescription) vs \(s.reasoning.debugDescription)"
            )
            #expect(
                stream.content == s.answer,
                "seed \(s.seed): content \(stream.content.debugDescription) vs \(s.answer.debugDescription)"
            )
        }
    }
}
