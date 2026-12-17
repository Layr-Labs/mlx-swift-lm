import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// Logprob entries served collected and streamed. Engines emit each token's
    /// entries before its text. The scripts cut multi-byte characters across
    /// chunks, put reasoning (native channels) and tool calls between content, and
    /// may end with entries no content follows (a stop token). The stream attaches
    /// to each content chunk exactly the entries since the previous one (the
    /// pinned rule; reasoning and tool entries included, `EventBoundLogprobsTests`)
    /// and drops the rest. Every frame is valid JSON. The collected entries are the
    /// streamed ones, in order (`CollectedLogprobs`, on by default). With
    /// `DARKBLOOM_COLLECTED_LOGPROBS_AS_STREAMED` off, the collected path also
    /// keeps the entries no content follows (SDK-L1, the earlier behaviour).
    @Suite("Chat logprobs: streamed entries are the collected ones")
    struct ChatLogprobsParityFuzzTests {
        struct Unsupported: Error {}

        struct ScriptEngine: MLXServerEngine {
            let events: [MLXServerGenerationEvent]
            func availableModels() async throws -> [MLXServerModel] { [] }
            func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
                -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
            {
                let events = events
                return AsyncThrowingStream { continuation in
                    for event in events { continuation.yield(event) }
                    continuation.finish()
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
            "\u{2028}", "\r\n", "\"q\"", "\\", "\u{10FFFF}", " ", "\u{0}",
        ]

        static func entry(_ token: String, _ n: Int) -> OpenAITokenLogprob {
            let bytes = Array(token.utf8).map(Int.init)
            return .init(
                token: token, logprob: -Float(n) / 8, bytes: bytes,
                topLogprobs: [
                    .init(token: token, logprob: -Float(n) / 8, bytes: bytes),
                    .init(token: "\u{FFFD}", logprob: -9, bytes: [239, 191, 189]),
                ])
        }

        struct Script {
            var events: [MLXServerGenerationEvent] = []
            /// Per content chunk, the entries the stream attaches to it.
            var attached: [[OpenAITokenLogprob]] = []
            var trailing: [OpenAITokenLogprob] = []
        }

        static func script(_ seed: UInt64) -> Script {
            var rng = SplitMix(state: seed)
            func pick<T>(_ xs: [T]) -> T { xs[Int.random(in: 0 ..< xs.count, using: &rng)] }
            var script = Script()
            var pending: [OpenAITokenLogprob] = []
            var n = 0
            func entries(for text: String) -> [OpenAITokenLogprob] {
                // One entry per scalar run, as a tokenizer cuts: whole scalars, never more than the chunk.
                let scalars = Array(text.unicodeScalars)
                var out: [OpenAITokenLogprob] = []
                var start = 0
                while start < scalars.count {
                    let end = min(scalars.count, start + Int.random(in: 1 ... 3, using: &rng))
                    var token = ""
                    token.unicodeScalars.append(contentsOf: scalars[start ..< end])
                    n += 1
                    out.append(entry(token, n))
                    start = end
                }
                return out
            }
            for _ in 0 ..< Int.random(in: 1 ... 6, using: &rng) {
                switch Int.random(in: 0 ..< 5, using: &rng) {
                case 0:
                    let thought = pick(edges)
                    let made = entries(for: thought)
                    script.events += [
                        .logprobs(made), .parsed(.init(content: "", reasoningContent: thought)),
                    ]
                    pending += made
                case 1:
                    let made = entries(for: "<tool_call>")
                    script.events += [
                        .logprobs(made),
                        .toolCall(
                            .init(
                                function: .init(
                                    name: "lookup", arguments: ["q": .string(pick(edges))]))
                        ),
                    ]
                    pending += made
                default:
                    let text = (0 ..< Int.random(in: 1 ... 3, using: &rng)).map { _ in pick(edges) }
                        .joined()
                    let made = entries(for: text)
                    script.events += [.logprobs(made), .content(text)]
                    script.attached.append(pending + made)
                    pending = []
                }
            }
            if Bool.random(using: &rng) {
                n += 1
                let stop = entry("<|im_end|>", n)
                script.events.append(.logprobs([stop]))
                pending.append(stop)
            }
            script.trailing = pending
            script.events.append(
                .info(
                    .init(
                        promptTokens: 3, completionTokens: n, promptTime: 0, generationTime: 0,
                        stopReason: "stop")))
            return script
        }

        @Test func theSwitchIsOnUnlessSetOff() {
            let key = CollectedLogprobs.environmentKey
            #expect(key == "DARKBLOOM_COLLECTED_LOGPROBS_AS_STREAMED")
            for (raw, on) in [
                (nil, true), ("", true), ("1", true), ("on", true), ("0", false), (" Off ", false),
                ("false", false), ("NO", false),
            ] as [(String?, Bool)] {
                #expect(
                    CollectedLogprobs.enabled(in: raw.map { [key: $0] } ?? [:]) == on,
                    "\(raw ?? "unset")")
            }
        }

        static let seeds: [UInt64] = Array(1 ... 400)

        @Test(arguments: seeds)
        func streamedEntriesAreTheCollectedOnes(seed: UInt64) async throws {
            let script = Self.script(seed)
            let body =
                #"{"model":"fixture","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2"#
            let collectedRequest = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data((body + "}").utf8))
            let streamRequest = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data((body + #","stream":true}"#).utf8))

            func collected(asStreamed: Bool) async throws -> [OpenAITokenLogprob] {
                try await CollectedLogprobs.$override.withValue(asStreamed) {
                    try await MLXOpenAIService(engine: ScriptEngine(events: script.events))
                        .createChatCompletion(request: collectedRequest)
                }.choices.first?.logprobs?.content ?? []
            }
            let asStreamed = try await collected(asStreamed: true)
            let everyEntry = try await collected(asStreamed: false)
            var attached: [[OpenAITokenLogprob]] = []
            for try await frame in try await MLXOpenAIService(
                engine: ScriptEngine(events: script.events)
            )
            .streamChatCompletionFrames(request: streamRequest)
            where frame != ServerSentEventEncoder.done {
                let chunk = try JSONDecoder().decode(
                    OpenAIChatCompletionChunk.self, from: Data(frame.dropFirst(6).dropLast(2).utf8))
                for choice in chunk.choices {
                    if choice.delta.content != nil {
                        attached.append(choice.logprobs?.content ?? [])
                    } else {
                        #expect(
                            choice.logprobs == nil, "entries ride content chunks only; seed \(seed)"
                        )
                    }
                }
            }
            #expect(attached == script.attached, "seed \(seed)")
            let streamed = attached.flatMap { $0 }
            #expect(
                asStreamed == streamed,
                "seed \(seed): collected \(asStreamed.count), streamed \(streamed.count)")
            #expect(
                everyEntry == streamed + script.trailing,
                "seed \(seed): switch off keeps the trailing entries")
        }
    }
}
