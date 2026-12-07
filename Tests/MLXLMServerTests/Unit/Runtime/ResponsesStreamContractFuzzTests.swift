import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// The Responses stream (`streamResponseFrames`) against the published event
    /// contract (OpenAI's Responses streaming events; Open Responses 2026-04-24,
    /// "Streaming HTTP Responses" and "Items are streamable"):
    /// - every frame is `event:` + `data:`, and the event name is the body's `type`;
    /// - `sequence_number` counts 0, 1, 2, …;
    /// - `response.created` and `response.in_progress` come first, and exactly one
    ///   terminal event (`response.completed`, `.incomplete` or `.failed`) comes last;
    /// - each item opens with `response.output_item.added` (`id`, `type`,
    ///   `status: in_progress`; `role` for a message, `name` for a call). Text
    ///   rides a content (or summary) part: part added, deltas, text done, part
    ///   done. The item closes with `response.output_item.done`, and nothing of an
    ///   item follows its done;
    /// - every event of an item carries its `item_id` and `output_index`, which
    ///   count the items in order;
    /// - the deltas add up to the done text, the done part, the done item and the
    ///   terminal response's item; `output_text` is the message text;
    /// - the streamed text and calls are what the script meant;
    /// - the collected response (`createResponse`) has the same status,
    ///   `output_text`, usage, reasoning and message text, and calls in order.
    /// - RS-1 (`ResponsesIncompleteItem`, on by default): the item the token limit
    ///   cut closes `incomplete`, the last item of an `incomplete` response
    ///   (Open Responses), streamed and collected; off, every item closes
    ///   `completed`, as before.
    /// - RS-2 (`ResponsesGenerationOrder`, on by default): the collected response
    ///   lists the streamed items in generation order (OpenAI's); off, it
    ///   regroups them (reasoning, one message, calls), as before.
    @Suite("Responses stream: the published event contract")
    struct ResponsesStreamContractFuzzTests {
        struct Unsupported: Error {}
        struct EngineFault: Error {}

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
            "\u{2028}", "\r\n", "\"q\"", "\\", "\u{10FFFF}", " ", "</",
        ]

        /// What the script means, in generation order.
        enum Piece: Equatable {
            case reasoning(String)
            case text(String)
            case call(name: String, arguments: String)
        }

        struct Scenario {
            var events: [MLXServerGenerationEvent] = []
            var failure: (any Error & Sendable)?
            var parallel = true
            var pieces: [Piece] = []
            var stopReason = "stop"
            var truncated = false
            /// Expected terminal: completed, incomplete or failed.
            var terminal = "response.completed"
        }

        static func scenario(_ seed: UInt64) -> Scenario {
            var rng = SplitMix(state: seed)
            func pick<T>(_ xs: [T]) -> T { xs[Int.random(in: 0 ..< xs.count, using: &rng)] }
            func words() -> String {
                (0 ..< Int.random(in: 1 ... 3, using: &rng)).map { _ in pick(edges) }.joined()
            }
            func cut(_ text: String) -> [String] {
                let scalars = Array(text.unicodeScalars)
                var cuts = Set(
                    (0 ..< Int.random(in: 0 ... 3, using: &rng)).map { _ in
                        Int.random(in: 0 ... scalars.count, using: &rng)
                    })
                cuts.insert(scalars.count)
                var out: [String] = []
                var start = 0
                for c in cuts.sorted() where c > start {
                    var piece = ""
                    piece.unicodeScalars.append(contentsOf: scalars[start ..< c])
                    out.append(piece)
                    start = c
                }
                return out
            }
            var s = Scenario()
            var calls = 0
            for _ in 0 ..< Int.random(in: 0 ... 5, using: &rng) {
                switch Int.random(in: 0 ..< 6, using: &rng) {
                case 0:
                    let thought = words()
                    s.events += cut(thought).map {
                        .parsed(.init(content: "", reasoningContent: $0))
                    }
                    s.pieces.append(.reasoning(thought))
                case 1, 2, 3:
                    let text = words()
                    s.events += cut(text).map { .content($0) }
                    s.pieces.append(.text(text))
                default:
                    let call = ToolCall(
                        function: .init(
                            name: pick(["lookup", "f_\(calls)"]),
                            arguments: ["q": .string(words()), "n": .int(calls)]))
                    if Bool.random(using: &rng) {
                        s.events.append(.toolCall(call))
                    } else {
                        let json = String(
                            decoding: try! JSONEncoder().encode(call.function.arguments),
                            as: UTF8.self)
                        s.events.append(
                            .toolCallDelta(.init(index: calls, name: call.function.name)))
                        s.events += cut(json).map {
                            .toolCallDelta(.init(index: calls, arguments: $0))
                        }
                        s.events.append(.toolCallDelta(.init(index: calls, completed: call)))
                    }
                    let wire = try! OpenAIToolCall(toolCall: call, id: "x")
                    s.pieces.append(
                        .call(name: call.function.name, arguments: wire.function.arguments))
                    calls += 1
                }
            }
            switch Int.random(in: 0 ..< 8, using: &rng) {
            case 0:
                // The limit after whole calls (none cut) still completes, as chat's `tool_calls`.
                s.stopReason = "length"
                s.terminal = calls == 0 ? "response.incomplete" : "response.completed"
            case 1:
                s.failure = EngineFault()
                s.terminal = "response.failed"
            case 2 where calls >= 2:
                s.parallel = false
                s.terminal = "response.failed"
            default:
                break
            }
            if s.failure == nil {
                s.events.append(
                    .info(
                        .init(
                            promptTokens: 4, completionTokens: 6, promptTime: 0, generationTime: 0,
                            stopReason: s.stopReason)))
            }
            return s
        }

        /// Adjacent pieces of one kind are one item; calls are one item each.
        static func items(_ pieces: [Piece]) -> [Piece] {
            var out: [Piece] = []
            for piece in pieces {
                switch (out.last, piece) {
                case (.reasoning(let a)?, .reasoning(let b)): out[out.count - 1] = .reasoning(a + b)
                case (.text(let a)?, .text(let b)): out[out.count - 1] = .text(a + b)
                default: out.append(piece)
                }
            }
            return out
        }

        struct Event {
            var type: String
            var body: [String: Any]
        }

        /// The stream's frames and the collected response, with `ResponsesIncompleteItem` and
        /// `ResponsesGenerationOrder` set.
        static func serve(_ s: Scenario, incompleteItem: Bool, generationOrder: Bool = true)
            async throws
            -> (frames: [String], plain: OpenAIResponse?)
        {
            try await ResponsesGenerationOrder.$override.withValue(generationOrder) {
                try await ResponsesIncompleteItem.$override.withValue(incompleteItem) {
                    let request = OpenAIResponseRequest(
                        model: "fixture", input: .text("hi"),
                        parallelToolCalls: s.parallel ? nil : false, stream: true, store: false)
                    var frames: [String] = []
                    for try await frame in try await MLXOpenAIService(
                        engine: ScriptEngine(events: s.events, failure: s.failure)
                    )
                    .streamResponseFrames(request: request) {
                        frames.append(frame)
                    }
                    let plainRequest = OpenAIResponseRequest(
                        model: "fixture", input: .text("hi"),
                        parallelToolCalls: s.parallel ? nil : false, store: false)
                    let plain = try? await MLXOpenAIService(
                        engine: ScriptEngine(events: s.events, failure: s.failure)
                    )
                    .createResponse(request: plainRequest)
                    return (frames, plain)
                }
            }
        }

        static func pieces(_ response: OpenAIResponse) -> [Piece] {
            response.output.map { item in
                switch item.type {
                case "reasoning": .reasoning(item.summary?.first?.text ?? "")
                case "message": .text(item.content?.first?.text ?? "")
                default: .call(name: item.name ?? "", arguments: item.arguments ?? "")
                }
            }
        }

        static func body(_ frame: String) -> [String: Any]? {
            let lines = frame.split(separator: "\n", omittingEmptySubsequences: false)
            guard lines.count >= 2 else { return nil }
            return try? JSONSerialization.jsonObject(with: Data(lines[1].dropFirst(6).utf8))
                as? [String: Any]
        }

        static let seeds: [UInt64] = Array(1 ... 500)

        @Test(arguments: seeds)
        func theStreamKeepsTheContract(seed: UInt64) async throws {
            let s = Self.scenario(seed)
            let note = Comment(rawValue: "seed \(seed)")
            let (frames, plain) = try await Self.serve(s, incompleteItem: true)
            var events: [Event] = []
            for frame in frames {
                let lines = frame.split(separator: "\n", omittingEmptySubsequences: false)
                #expect(
                    lines.count == 4 && lines[0].hasPrefix("event: ")
                        && lines[1].hasPrefix("data: ")
                        && lines[2].isEmpty && lines[3].isEmpty, "frame shape; \(note)")
                guard lines.count >= 2 else { continue }
                let name = String(lines[0].dropFirst(7))
                let body = try #require(
                    try JSONSerialization.jsonObject(with: Data(lines[1].dropFirst(6).utf8))
                        as? [String: Any])
                #expect(body["type"] as? String == name, "event name is the body's type; \(note)")
                events.append(Event(type: name, body: body))
            }
            #expect(
                events.map { $0.body["sequence_number"] as? Int }
                    == Array(0 ..< events.count).map { $0 }, note)
            #expect(
                events.prefix(2).map(\.type) == ["response.created", "response.in_progress"], note)
            let terminals = ["response.completed", "response.incomplete", "response.failed"]
            #expect(events.filter { terminals.contains($0.type) }.map(\.type) == [s.terminal], note)
            #expect(events.last?.type == s.terminal, note)

            // Item lifecycles.
            struct Open {
                var id: String
                var type: String
                var index: Int
                var text = ""
                var doneText: String?
                var partText: String?
                var phase = 0
            }
            var open: Open?
            var done: [[String: Any]] = []
            for event in events.dropFirst(2) where !terminals.contains(event.type) {
                let b = event.body
                switch event.type {
                case "response.output_item.added":
                    #expect(open == nil, "one item open at a time; \(note)")
                    let item = try #require(b["item"] as? [String: Any], note)
                    #expect(
                        b["output_index"] as? Int == done.count,
                        "output_index counts items; \(note)")
                    #expect(
                        item["status"] as? String == "in_progress" && item["id"] is String, note)
                    let type = item["type"] as? String ?? ""
                    if type == "message" { #expect(item["role"] as? String == "assistant", note) }
                    if type == "function_call" {
                        #expect(!(item["name"] as? String ?? "").isEmpty, note)
                    }
                    open = Open(id: item["id"] as? String ?? "", type: type, index: done.count)
                case "response.output_item.done":
                    let item = try #require(b["item"] as? [String: Any], note)
                    let current = try #require(open, "done without an open item; \(note)")
                    #expect(
                        item["id"] as? String == current.id
                            && b["output_index"] as? Int == current.index, note)
                    if current.type == "function_call" {
                        #expect(
                            current.doneText == current.text
                                && item["arguments"] as? String == current.text, note)
                    } else {
                        #expect(
                            current.doneText == current.text && current.partText == current.text,
                            note)
                        let parts =
                            (item[current.type == "message" ? "content" : "summary"]
                                as? [[String: Any]])
                            ?? []
                        #expect(parts.map { $0["text"] as? String } == [current.text], note)
                    }
                    done.append(item)
                    open = nil
                default:
                    let current = try #require(open, "\(event.type) outside an item; \(note)")
                    #expect(
                        b["item_id"] as? String == current.id
                            && b["output_index"] as? Int == current.index, note)
                    switch event.type {
                    case "response.content_part.added", "response.reasoning_summary_part.added":
                        #expect(current.phase == 0, note)
                        open?.phase = 1
                    case "response.output_text.delta", "response.reasoning_summary_text.delta",
                        "response.function_call_arguments.delta":
                        #expect(current.type == "function_call" || current.phase == 1, note)
                        open?.text += b["delta"] as? String ?? ""
                    case "response.output_text.done", "response.reasoning_summary_text.done":
                        #expect(current.phase == 1, note)
                        open?.phase = 2
                        open?.doneText = b["text"] as? String
                    case "response.function_call_arguments.done":
                        open?.doneText = b["arguments"] as? String
                    case "response.content_part.done", "response.reasoning_summary_part.done":
                        #expect(current.phase == 2, note)
                        open?.phase = 3
                        open?.partText = (b["part"] as? [String: Any])?["text"] as? String
                    default:
                        Issue.record("unexpected event \(event.type); \(note)")
                    }
                }
            }

            // The terminal response holds the done items, in order.
            let response = try #require(events.last?.body["response"] as? [String: Any], note)
            let output = response["output"] as? [[String: Any]] ?? []
            let doneIDs = done.compactMap { $0["id"] as? String }
            #expect(
                Array(output.compactMap { $0["id"] as? String }.prefix(doneIDs.count)) == doneIDs,
                note)
            let messages = output.filter { $0["type"] as? String == "message" }
                .compactMap { ($0["content"] as? [[String: Any]])?.first?["text"] as? String }
            #expect(response["output_text"] as? String == messages.joined(), note)

            if s.terminal == "response.failed" {
                #expect(
                    response["status"] as? String == "failed" && response["error"] is [String: Any],
                    note)
                #expect(plain == nil, "the collected response fails too; \(note)")
                return
            }
            // What the script meant, item for item.
            var streamed: [Piece] = []
            for item in done {
                switch item["type"] as? String {
                case "reasoning":
                    streamed.append(
                        .reasoning(
                            ((item["summary"] as? [[String: Any]])?.first?["text"] as? String) ?? ""
                        ))
                case "message":
                    streamed.append(
                        .text(
                            ((item["content"] as? [[String: Any]])?.first?["text"] as? String) ?? ""
                        ))
                default:
                    streamed.append(
                        .call(
                            name: item["name"] as? String ?? "",
                            arguments: item["arguments"] as? String ?? ""))
                }
            }
            #expect(streamed == Self.items(s.pieces), note)
            #expect(
                response["status"] as? String
                    == (s.terminal == "response.incomplete" ? "incomplete" : "completed"), note)
            // RS-1 (`ResponsesIncompleteItem`): the item the limit cut is `incomplete`, the last one; the rest completed.
            if s.terminal == "response.incomplete", let last = done.last {
                #expect(last["status"] as? String == "incomplete", note)
                #expect(done.dropLast().allSatisfy { $0["status"] as? String == "completed" }, note)
                #expect(
                    output.map { $0["status"] as? String } == done.map { $0["status"] as? String },
                    note
                )
            }
            if s.terminal == "response.completed" {
                #expect(done.allSatisfy { $0["status"] as? String == "completed" }, note)
            }

            // Collected: the same status, text, reasoning, calls and usage.
            let collected = try #require(plain, note)
            let collectedObject = try #require(
                try JSONSerialization.jsonObject(with: JSONEncoder().encode(collected))
                    as? [String: Any], note)
            #expect(collectedObject["status"] as? String == response["status"] as? String, note)
            #expect(
                collectedObject["output_text"] as? String == response["output_text"] as? String,
                note)
            let streamedUsage = response["usage"] as? [String: Any]
            let collectedUsage = collectedObject["usage"] as? [String: Any]
            #expect(
                streamedUsage?["input_tokens"] as? Int == collectedUsage?["input_tokens"] as? Int
                    && streamedUsage?["output_tokens"] as? Int == collectedUsage?["output_tokens"]
                        as? Int,
                note)
            var collectedItems: [Piece] = []
            for item in collectedObject["output"] as? [[String: Any]] ?? [] {
                switch item["type"] as? String {
                case "reasoning":
                    collectedItems.append(
                        .reasoning(
                            ((item["summary"] as? [[String: Any]])?.first?["text"] as? String) ?? ""
                        ))
                case "message":
                    collectedItems.append(
                        .text(
                            ((item["content"] as? [[String: Any]])?.first?["text"] as? String) ?? ""
                        ))
                default:
                    collectedItems.append(
                        .call(
                            name: item["name"] as? String ?? "",
                            arguments: item["arguments"] as? String ?? ""))
                }
            }
            func merged(_ items: [Piece], _ kind: (Piece) -> String?) -> String {
                items.compactMap(kind).joined()
            }
            let reasoningText: (Piece) -> String? = {
                if case .reasoning(let t) = $0 { t } else { nil }
            }
            let messageText: (Piece) -> String? = { if case .text(let t) = $0 { t } else { nil } }
            #expect(merged(collectedItems, reasoningText) == merged(streamed, reasoningText), note)
            #expect(merged(collectedItems, messageText) == merged(streamed, messageText), note)
            #expect(
                collectedItems.filter { if case .call = $0 { true } else { false } }
                    == streamed.filter { if case .call = $0 { true } else { false } }, note)
            // RS-1, collected: the item of the cut text's kind is `incomplete`, every other item completed.
            let collectedOutput = collectedObject["output"] as? [[String: Any]] ?? []
            let cutIndex =
                s.terminal == "response.incomplete"
                ? done.last.flatMap { last in
                    collectedOutput.lastIndex { $0["type"] as? String == last["type"] as? String }
                }
                : nil
            #expect(
                collectedOutput.enumerated().map { $0.element["status"] as? String }
                    == collectedOutput.indices.map { $0 == cutIndex ? "incomplete" : "completed" },
                note
            )
            // RS-2 (`ResponsesGenerationOrder`): the collected items are the streamed ones, in generation order.
            #expect(collectedItems == streamed, note)
        }

        /// `DARKBLOOM_RESPONSES_GENERATION_ORDER` off: the collected response regroups its items (all reasoning,
        /// all answer text, then the calls), as before; the stream is unchanged.
        @Test(arguments: seeds)
        func theSwitchOffRegroupsTheCollectedItems(seed: UInt64) async throws {
            let s = Self.scenario(seed)
            guard s.terminal != "response.failed" else { return }
            let (frames, plain) = try await Self.serve(
                s, incompleteItem: true, generationOrder: false)
            let (onFrames, _) = try await Self.serve(s, incompleteItem: true, generationOrder: true)
            #expect(
                frames.count == onFrames.count,
                "the stream does not depend on the switch; seed \(seed)"
            )
            let collected = try #require(plain)
            let meant = Self.items(s.pieces)
            var regrouped: [Piece] = []
            let reasoning = meant.compactMap { if case .reasoning(let t) = $0 { t } else { nil } }
                .joined()
            let text = meant.compactMap { if case .text(let t) = $0 { t } else { nil } }.joined()
            if !reasoning.isEmpty { regrouped.append(.reasoning(reasoning)) }
            if !text.isEmpty { regrouped.append(.text(text)) }
            regrouped += meant.filter { if case .call = $0 { true } else { false } }
            #expect(Self.pieces(collected) == regrouped, "seed \(seed)")
            #expect(collected.outputText == text, "seed \(seed)")
        }

        @Test func theGenerationOrderSwitchIsOnUnlessSetOff() {
            let key = ResponsesGenerationOrder.environmentKey
            #expect(key == "DARKBLOOM_RESPONSES_GENERATION_ORDER")
            for (raw, on) in [
                (nil, true), ("", true), ("1", true), ("on", true), ("0", false), (" Off ", false),
                ("false", false), ("NO", false),
            ] as [(String?, Bool)] {
                #expect(
                    ResponsesGenerationOrder.enabled(in: raw.map { [key: $0] } ?? [:]) == on,
                    "\(raw ?? "unset")")
            }
        }

        /// `DARKBLOOM_RESPONSES_INCOMPLETE_ITEM` off: every item closes `completed`, streamed and collected, as before.
        @Test(arguments: seeds)
        func theSwitchOffClosesEveryItemCompleted(seed: UInt64) async throws {
            let s = Self.scenario(seed)
            guard s.terminal == "response.incomplete" else { return }
            let (frames, plain) = try await Self.serve(s, incompleteItem: false)
            let bodies = frames.compactMap(Self.body)
            let doneItems = bodies.filter { $0["type"] as? String == "response.output_item.done" }
                .compactMap { $0["item"] as? [String: Any] }
            #expect(doneItems.allSatisfy { $0["status"] as? String == "completed" }, "seed \(seed)")
            let terminal = try #require(bodies.last?["response"] as? [String: Any])
            #expect(terminal["status"] as? String == "incomplete")
            #expect(
                (terminal["output"] as? [[String: Any]] ?? []).allSatisfy {
                    $0["status"] as? String == "completed"
                })
            let collected = try #require(plain)
            #expect(
                collected.status == .incomplete
                    && collected.output.allSatisfy { $0.status == .completed })
        }

        @Test func theSwitchIsOnUnlessSetOff() {
            let key = ResponsesIncompleteItem.environmentKey
            #expect(key == "DARKBLOOM_RESPONSES_INCOMPLETE_ITEM")
            for (raw, on) in [
                (nil, true), ("", true), ("1", true), ("on", true), ("0", false), (" Off ", false),
                ("false", false), ("NO", false),
            ] as [(String?, Bool)] {
                #expect(
                    ResponsesIncompleteItem.enabled(in: raw.map { [key: $0] } ?? [:]) == on,
                    "\(raw ?? "unset")")
            }
        }
    }
}
