import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// `CBv2EngineLoopConfig.promptRoom`: an engine that gives room starts no prompt
/// piece while another engine's prompt waits for its first token, within its
/// limits, goes on writing, and gives the same answers.
@Suite("CBv2 room for another engine's prompt", .serialized)
struct CBv2PromptRoomTests {
    private static let ms: UInt64 = 1_000_000

    // MARK: - Limits

    @Test func aPromptAsksFromItsArrivalUntilItsFirstTokenOrTheLimit() {
        let room = CBv2PromptRoom()
        let (gemma, qwen) = (NSObject(), NSObject())
        let (asking, giving) = (ObjectIdentifier(gemma), ObjectIdentifier(qwen))
        let limit = 200 * Self.ms
        #expect(!room.asks(until: limit, now: 0, besides: giving))
        room.publish(100 * Self.ms, of: asking)
        #expect(room.asks(until: limit, now: 299 * Self.ms, besides: giving))
        #expect(!room.asks(until: limit, now: 300 * Self.ms, besides: giving))
        #expect(!room.asks(until: limit, now: 150 * Self.ms, besides: asking))
        // A later prompt of the same engine asks for itself.
        room.publish(250 * Self.ms, of: asking)
        #expect(room.asks(until: limit, now: 449 * Self.ms, besides: giving))
        room.publish(nil, of: asking)
        #expect(!room.asks(until: limit, now: 260 * Self.ms, besides: giving))
    }

    @Test func aRequestCountsForAMomentAfterItsEnd() {
        let room = CBv2PromptRoom()
        let (gemma, qwen) = (NSObject(), NSObject())
        let (announcing, listening) = (ObjectIdentifier(gemma), ObjectIdentifier(qwen))
        #expect(!room.hasRequests(besides: listening, now: 0))
        // An engine that never had a request has nothing to linger.
        room.publish(hasRequests: false, of: announcing, now: 0)
        #expect(!room.hasRequests(besides: listening, now: 1))
        room.publish(hasRequests: true, of: announcing, now: 1_000 * Self.ms)
        #expect(room.hasRequests(besides: listening, now: 9_000 * Self.ms))
        #expect(!room.hasRequests(besides: announcing, now: 9_000 * Self.ms))
        // The idle loop reports again and again; the first time counts.
        for now in [10_000, 10_100, 10_400] as [UInt64] {
            room.publish(hasRequests: false, of: announcing, now: now * Self.ms)
        }
        #expect(room.hasRequests(besides: listening, now: 10_499 * Self.ms))
        #expect(!room.hasRequests(besides: listening, now: 10_500 * Self.ms))
        room.publish(hasRequests: true, of: announcing, now: 11_000 * Self.ms)
        room.remove(announcing)
        #expect(!room.hasRequests(besides: listening, now: 11_000 * Self.ms))
    }

    @Test func anEngineAnnouncesItsRequestsWhileItHasAny() async throws {
        let (announcer, listener) = (GatedModel(closed: true), NSObject())
        let engine = try engine(announcer, .none, announces: true)
        let id = ObjectIdentifier(listener)
        // Other suites' engines don't announce.
        #expect(!CBv2PromptRoom.shared.hasRequests(besides: id))
        let answer = Answer(try engine.submit(request(9, prompt: 20, tokens: 4)))
        try await wait("the prompt starts") { announcer.hasPromptAtTheGate }
        #expect(CBv2PromptRoom.shared.hasRequests(besides: id))
        announcer.open()
        try await wait("the answer ends") { answer.done }
        try await wait("the engine is idle") { !CBv2PromptRoom.shared.hasRequests(besides: id) }
        await engine.shutdown()
        #expect(answer.tokens.count == 4)
    }

    @Test func aPromptGivesAtMostItsLimitHoweverOftenItIsAsked() throws {
        let scheduler = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 8,
                maxWaiting: 4, enablePrefixCache: false))
        let row = try scheduler.enqueue(request(1, prompt: 24, tokens: 2))
        func plan(_ asked: Bool, at now: UInt64) -> (tokens: [Int], began: Int) {
            let (plan, began) = scheduler.plan(
                givingRoom: asked, limit: 400 * Self.ms, now: now * Self.ms)
            #expect(!row.isPaused)
            return (plan.assignments.map(\.numTokens), began)
        }
        #expect(plan(true, at: 1_000) == ([], 1))
        #expect(plan(true, at: 1_100) == ([], 0))
        // Asked no more after 150 ms: the first piece, cut where it always is.
        #expect(plan(false, at: 1_150) == ([8], 0))
        // 249 more are within the limit of 400, 250 aren't.
        #expect(plan(true, at: 1_200) == ([], 1))
        #expect(plan(true, at: 1_449) == ([], 0))
        #expect(plan(true, at: 1_450) == ([8], 0))
        #expect(plan(true, at: 1_460).tokens == [8])
        #expect(row.roomGivenNanos == 400 * Self.ms)
    }

    @Test func aRowPausedByItsConsumerStaysPaused() throws {
        let scheduler = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 8,
                maxWaiting: 4, enablePrefixCache: false))
        let row = try scheduler.enqueue(request(1, prompt: 24, tokens: 2))
        row.isBackpressured = true
        let (plan, began) = scheduler.plan(givingRoom: true, limit: 400 * Self.ms, now: Self.ms)
        #expect(plan.assignments.isEmpty && began == 0 && row.isPaused)
        #expect(row.roomSinceNanos == nil)
    }

    // MARK: - Two engines

    /// A tiny model whose prompt pieces wait while `gate` is closed.
    private final class GatedModel: CBv2SteppableModel, @unchecked Sendable {
        let inner = TinyTestModel.make(seed: 0x4B1D, headDim: 64, fullAttentionOnly: true)
        private let condition = NSCondition()
        private var isClosed: Bool
        private var arrived = false

        init(closed: Bool) {
            isClosed = closed
            inner.update(
                parameters: ModuleParameters.unflattened(
                    inner.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(inner)
        }

        var hasPromptAtTheGate: Bool { condition.withLock { arrived } }

        func open() {
            condition.withLock {
                isClosed = false
                condition.broadcast()
            }
        }

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            if tokens.dim(1) > 1 {
                condition.withLock {
                    arrived = true
                    while isClosed { condition.wait() }
                }
            }
            return inner.forward(tokens: tokens, caches: caches)
        }
    }

    private func request(_ id: UInt64, prompt: Int, tokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: (0 ..< prompt).map { 1 + ($0 * 7 + Int(id)) % 13 },
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: tokens,
            prefixCacheEnabled: false)
    }

    private func engine(
        _ model: GatedModel, _ role: CBv2PromptRoomRole, announces: Bool = false
    ) throws -> EngineV2 {
        let kinds = model.inner.layerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 1 << 26, dtype: .bfloat16, maxPrefillChunk: 8,
                segmentSizeBytes: 1 << 18))
        var loop = CBv2EngineLoopConfig()
        loop.promptRoom = role
        loop.announcesRequests = announces
        return EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(fallbackSeed: 0x4B1C),
            schedulerConfig: .init(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 8,
                maxWaiting: 8, enablePrefixCache: false),
            loopConfig: loop)
    }

    private final class Answer: @unchecked Sendable {
        private let lock = NSLock()
        private var found: [Int] = []
        private var isDone = false
        var tokens: [Int] { lock.withLock { found } }
        var done: Bool { lock.withLock { isDone } }

        init(_ stream: AsyncStream<CBv2Event>) {
            Task {
                for await event in stream {
                    switch event {
                    case .delta(_, let tokens, _): lock.withLock { found += tokens }
                    case .finished: lock.withLock { isDone = true }
                    }
                }
            }
        }
    }

    private func wait(_ what: Comment, for condition: () -> Bool) async throws {
        for _ in 0 ..< 10_000 {
            if condition() { return }
            try await Task.sleep(nanoseconds: 2 * Self.ms)
        }
        Issue.record(what)
        throw CancellationError()
    }

    /// One run beside an engine whose prompt is stuck at the gate: an answer that
    /// is being written, then a second prompt. Returns both answers and whether
    /// the second got its first token with the gate still closed.
    private func run(role: CBv2PromptRoomRole, asks: Bool, opensGate: Bool) async throws -> (
        answers: [[Int]], beforeTheGate: Bool, held: UInt64
    ) {
        func counted() -> UInt64 { CBv2WayCounts.bySize(.promptRoom).values.reduce(0, +) }
        let before = counted()
        let (other, model) = (GatedModel(closed: true), GatedModel(closed: false))
        let asking = try engine(other, asks ? .asks : .none)
        let giving = try engine(model, role)
        let writing = Answer(try giving.submit(request(1, prompt: 5, tokens: 400)))
        try await wait("the first answer begins") { writing.tokens.count >= 3 }
        let stuck = Answer(try asking.submit(request(2, prompt: 20, tokens: 2)))
        try await wait("the other engine's prompt starts") { other.hasPromptAtTheGate }
        let second = Answer(try giving.submit(request(3, prompt: 20, tokens: 6)))
        let mark = writing.tokens.count
        if opensGate {
            // The answer goes on; the prompt waits.
            try await wait("the answer goes on") { writing.tokens.count >= mark + 30 }
        } else {
            try await wait("the second prompt is read") { !second.tokens.isEmpty }
        }
        let beforeTheGate = !second.tokens.isEmpty
        #expect(stuck.tokens.isEmpty)
        other.open()
        try await wait("everything finishes") { writing.done && stuck.done && second.done }
        await asking.shutdown()
        await giving.shutdown()
        #expect(stuck.tokens.count == 2)
        return ([writing.tokens, second.tokens], beforeTheGate, counted() - before)
    }

    @Test func aPromptWaitsForTheOtherEnginesWhileItsAnswersGoOn() async throws {
        let plain = try await run(role: .none, asks: true, opensGate: false)
        #expect(plain.beforeTheGate && plain.held == 0)
        let long = CBv2PromptRoomRole.gives(nanos: 20_000 * Self.ms)
        let given = try await run(role: long, asks: true, opensGate: true)
        #expect(!given.beforeTheGate && given.held == 1)
        #expect(given.answers == plain.answers)
        #expect(plain.answers.map(\.count) == [400, 6])
    }

    @Test func theLimitEndsTheWaitAndNobodyAskingCostsNothing() async throws {
        let short = CBv2PromptRoomRole.gives(nanos: 20 * Self.ms)
        let limited = try await run(role: short, asks: true, opensGate: false)
        #expect(limited.beforeTheGate && limited.held == 1)
        let alone = try await run(role: short, asks: false, opensGate: false)
        #expect(alone.beforeTheGate && alone.held == 0)
        #expect(limited.answers == alone.answers)
    }
}
