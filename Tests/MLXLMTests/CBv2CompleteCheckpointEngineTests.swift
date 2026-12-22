import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class CheckpointPublicationGate: @unchecked Sendable {
    let entered = DispatchSemaphore(value: 0)
    let resume = DispatchSemaphore(value: 0)
    func waitUntilEntered() -> Bool { entered.wait(timeout: .now() + 10) == .success }
    func block() {
        entered.signal()
        _ = resume.wait(timeout: .now() + 10)
    }
}

/// Encoded-byte stand-in for a durable store. It deliberately never keeps MLX
/// arrays; reopening copies only manifests/bytes to simulate provider restart.
final class CompleteCheckpointFixtureStore: CBv2CompletePrefixCache, @unchecked Sendable {
    struct Chunk: Sendable {
        let tensor: Int
        let offset: Int
        let bytes: Data
    }
    struct Archive: Sendable {
        let manifest: CBv2CompleteCheckpointManifest
        let chunks: [Chunk]
    }
    let identity = CBv2CompleteCheckpointIdentity(
        modelAggregateHash: "tiny-qwen", promptContractID: "same-template",
        buildID: "same-build", numericsFingerprint: "native-fp32")
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "test.complete-checkpoint-store")
    private var archives: [Archive]
    private var tickets: [CBv2RequestID: CBv2StagedCompleteCheckpoint] = [:]
    private var closed = false
    private var releases = 0
    private var disarmedAt: [Int] = []
    private var donationFailures: [String] = []
    let maximumPosition: Int
    /// The store's manifest bound. Like the provider's envelope, `donate`
    /// refuses a manifest whose storage encoding (sorted keys, slashes
    /// unescaped) is larger.
    let maximumManifestBytes: Int
    let segmentBytes: Int
    let gate: CheckpointPublicationGate?
    let completionGate: CheckpointPublicationGate?
    /// Blocks the engine queue inside the FIRST capture's policy probe, so a
    /// test can queue company before the donor's next range is planned.
    let admissionGate: CheckpointPublicationGate?
    private var admissionGateArmed: Bool

    init(
        archives: [Archive] = [], maximumPosition: Int = .max,
        gate: CheckpointPublicationGate? = nil,
        admissionGate: CheckpointPublicationGate? = nil, segmentBytes: Int = 64,
        completionGate: CheckpointPublicationGate? = nil,
        maximumManifestBytes: Int = CBv2CompleteCheckpointManifest.maximumEncodedBytes
    ) {
        self.archives = archives
        self.maximumPosition = maximumPosition
        self.maximumManifestBytes = maximumManifestBytes
        self.segmentBytes = segmentBytes
        self.gate = gate
        self.completionGate = completionGate
        self.admissionGate = admissionGate
        admissionGateArmed = admissionGate != nil
    }
    var saved: [Archive] {
        lock.lock()
        defer { lock.unlock() }
        return archives
    }
    var releaseCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return releases
    }
    /// Errors a donation swallowed (the archive is then simply missing), e.g.
    /// a `segmentBytes` above `CBv2CompleteCheckpointManifest.maximumSegmentBytes`.
    var donationErrors: [String] {
        lock.lock()
        defer { lock.unlock() }
        return donationFailures
    }
    /// Positions reported by `recordRecurrentCaptureDisarmed(packedAt:)`, in order.
    var recurrentCaptureDisarmedPackedAt: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return disarmedAt
    }
    func acceptsCheckpoint(position: Int, packedBytes: Int) -> Bool {
        lock.lock()
        let blocks = admissionGateArmed
        admissionGateArmed = false
        lock.unlock()
        if blocks { admissionGate?.block() }
        return position <= maximumPosition
    }
    func recordRecurrentCaptureDisarmed(packedAt position: Int) {
        lock.lock()
        disarmedAt.append(position)
        lock.unlock()
    }

    func takeStaged(
        requestID: CBv2RequestID, tokens: [Int], cacheSalt: String?, maximumSequenceLength: Int
    ) -> CBv2StagedCompleteCheckpoint? {
        lock.lock()
        defer { lock.unlock() }
        return tickets.removeValue(forKey: requestID)
    }

    func stage(engine: EngineV2, request: CBv2Request) throws -> Bool {
        guard let receipt = request.prefixCacheReceiptID else { return false }
        let matching = saved.filter {
            $0.manifest.cacheSalt == request.checkpointCacheSalt
                && $0.manifest.position < request.promptTokens.count
                && $0.manifest.prefixTokens.elementsEqual(
                    request.promptTokens.prefix($0.manifest.position))
        }.max { $0.manifest.position < $1.manifest.position }
        guard let matching else { return false }
        let plan = try engine.planCompleteCheckpointImport(
            manifest: matching.manifest, request: request)
        let sink = try plan.allocate { [self] in
            lock.lock()
            releases += 1
            lock.unlock()
        }
        defer { sink.close() }
        for chunk in matching.chunks {
            try sink.appendSegment(
                tensorIndex: chunk.tensor, byteOffset: chunk.offset, data: chunk.bytes)
        }
        let ready = try sink.finish()
        lock.lock()
        tickets[receipt] = ready
        lock.unlock()
        return true
    }

    func donate(
        _ source: CBv2CompleteCheckpointExport, requestID: CBv2RequestID?, tokens: [Int],
        cacheSalt: String?, completion: @escaping @Sendable ([Int]) -> Void
    ) {
        queue.async { [self, source] in
            gate?.block()
            lock.lock()
            let cancelled = closed
            lock.unlock()
            guard !cancelled else {
                source.close()
                completion([])
                return
            }
            do {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
                guard try encoder.encode(source.manifest).count <= maximumManifestBytes else {
                    throw CBv2CompleteCheckpointError.invalidManifest
                }
                var chunks: [Chunk] = []
                for (index, tensor) in source.manifest.tensors.enumerated() {
                    var offset = 0
                    while offset < tensor.byteCount {
                        let data = try source.readSegment(
                            tensorIndex: index, byteOffset: offset, maximumBytes: segmentBytes)
                        chunks.append(.init(tensor: index, offset: offset, bytes: data))
                        offset += data.count
                    }
                }
                // The archive is a caller-owned encoded store, not a retained
                // native manifest value. Round-trip the wire form so reopening
                // cannot carry an old engine's host-metadata permit.
                let manifest = try JSONDecoder().decode(
                    CBv2CompleteCheckpointManifest.self,
                    from: JSONEncoder().encode(source.manifest))
                source.close()
                lock.lock()
                let commit = !closed
                if commit { archives.append(.init(manifest: manifest, chunks: chunks)) }
                lock.unlock()
                // Completion can deliver the consumer terminal while this
                // callback still owns the source's host manifest permit.
                withExtendedLifetime(source) {
                    completion(commit ? [source.manifest.position] : [])
                    completionGate?.block()
                }
            } catch {
                lock.lock()
                donationFailures.append("position \(source.manifest.position): \(error)")
                lock.unlock()
                source.close()
                completion([])
            }
        }
    }

    /// Call only after the request terminal. GPU/request retirement precedes
    /// terminal delivery, while closed export manifests stay charged until the
    /// final callback aliases leave both publication queues.
    func finishPublicationCallbacks(engine: EngineV2) {
        queue.sync {}
        engine.completeCheckpointCapture?.queue.sync {}
    }

    func close() {
        lock.lock()
        closed = true
        let old = Array(tickets.values)
        tickets.removeAll()
        lock.unlock()
        old.forEach { $0.close() }
        gate?.resume.signal()
    }
}

/// Geometry records seen by the loop's test observer, engine-queue writes.
final class RecurrentGeometryObservations: @unchecked Sendable {
    struct Record {
        let range: Range<Int>
        let cap: Int
        let packed: Bool
        let outcome: String
    }
    private let lock = NSLock()
    private var records: [Record] = []
    func append(range: Range<Int>, cap: Int, packed: Bool = false, outcome: String) {
        lock.lock()
        records.append(.init(range: range, cap: cap, packed: packed, outcome: outcome))
        lock.unlock()
    }
    var snapshot: [Record] {
        lock.lock()
        defer { lock.unlock() }
        return records
    }
}

private func waitForSignal(_ semaphore: DispatchSemaphore, seconds: Double) -> Bool {
    semaphore.wait(timeout: .now() + seconds) == .success
}

private final class CompleteCheckpointReceiptLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(CBv2RequestID, [Int])] = []
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }
    func append(_ id: CBv2RequestID, _ positions: [Int]) {
        lock.lock()
        entries.append((id, positions))
        lock.unlock()
    }
    var positions: [[Int]] {
        lock.lock()
        defer { lock.unlock() }
        return entries.map(\.1)
    }
}

final class CBv2CompleteCheckpointEngineTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }
    /// `stripe` mirrors production: a solo text request prefills in
    /// `2 * chunk` stripes until company arrives, then in plain chunks.
    private func engine(
        _ store: CompleteCheckpointFixtureStore,
        model: CompleteCheckpointFixtureModel = CompleteCheckpointFixtureModel(),
        stripe: Bool = false, maxConcurrentRequests: Int = 1,
        captureBoundaryMinimumTokens: Int? = nil, sampler: CBv2StepSampler = CBv2GreedySampler()
    ) -> (EngineV2, CBv2ContiguousKVBackend) {
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let largest = stripe ? 2 * chunk : chunk
        var scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: maxConcurrentRequests, maxBatchedTokensPerStep: largest,
            prefillChunkSize: chunk, soloPrefillStripeTokens: stripe ? largest : nil,
            maxWaiting: 4, enablePrefixCache: true)
        scheduler.demandedCaptureBoundaryMinimumTokens = captureBoundaryMinimumTokens
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: sampler,
            schedulerConfig: scheduler,
            admissionConfig: .init(watermarkFraction: 0), completePrefixCache: store)
        return (engine, backend)
    }

    private func positions(_ store: CompleteCheckpointFixtureStore, salt: String = "tenant")
        -> [Int]
    {
        store.saved.filter { $0.manifest.cacheSalt == salt }.map(\.manifest.position)
    }

    /// Recurrent donors run `CBv2CheckpointRetention` on their chunk ends: the
    /// first, the deepest chunk end at or below the coordinator's hint, and
    /// the rolling latest, published deepest first. A target already held by
    /// the first or deepest endpoint needs no additional copy.
    func testRecurrentDonorKeepsFirstForkTargetAndDeepestFromTheHint() async throws {
        let prompt = Array(repeating: 1, count: 6 * chunk + 1)
        for (hint, expected) in [
            (nil, [6 * chunk, chunk]),
            (0, [6 * chunk, chunk]),
            (4 * chunk + 5, [6 * chunk, 4 * chunk, chunk]),
            (5 * chunk + 1, [6 * chunk, 5 * chunk, chunk]),
            (chunk / 2, [6 * chunk, chunk]),
            (chunk, [6 * chunk, chunk]),
        ] as [(Int?, [Int])] {
            let store = CompleteCheckpointFixtureStore()
            let (engine, backend) = engine(store)
            let result = await cbv2SchedCollect(
                try engine.submit(
                    CBv2Request(
                        id: .init(21), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                        prefixCacheReceiptID: .init(1021), prefixCheckpointTargetTokens: hint)))
            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(positions(store), expected, "hint \(String(describing: hint))")
            XCTAssertEqual(
                store.saved.map(\.manifest.chunkSize),
                Array(repeating: chunk, count: expected.count))
            XCTAssertEqual(backend.bytesReserved, 0)
            store.finishPublicationCallbacks(engine: engine)
            XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
            XCTAssertTrue(
                store.recurrentCaptureDisarmedPackedAt.isEmpty,
                "a solo prompt's ragged tail is a geometry disarm, never reported")
            await engine.shutdown()
        }
    }

    /// A prompt ending exactly on a boundary never stages that terminal
    /// checkpoint on the durable path: export refuses `position ==
    /// tokens.count`, so it could only have displaced the real deepest
    /// interior boundary (the loop skips it; the resident bank keeps its
    /// endpoint, see `CBv2RecurrentStateTests`). The final interior endpoint
    /// remains eligible even when it also serves the demanded fork.
    func testRecurrentPromptEndingOnABoundaryPublishesTheLastInteriorOne() async throws {
        for (length, hint, expected) in [
            (3 * chunk, 2 * chunk, [2 * chunk, chunk]),
            (3 * chunk, nil, [2 * chunk, chunk]),
            (6 * chunk, 4 * chunk, [5 * chunk, 4 * chunk, chunk]),
            (6 * chunk, 3 * chunk, [5 * chunk, 3 * chunk, chunk]),
        ] as [(Int, Int?, [Int])] {
            let store = CompleteCheckpointFixtureStore()
            let (engine, backend) = engine(store)
            let result = await cbv2SchedCollect(
                try engine.submit(
                    CBv2Request(
                        id: .init(23), promptTokens: Array(repeating: 1, count: length),
                        maxTokens: 2,
                        cacheSalt: "tenant", prefixCacheReceiptID: .init(1023),
                        prefixCheckpointTargetTokens: hint)))
            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(
                positions(store), expected, "length \(length) hint \(String(describing: hint))")
            XCTAssertFalse(
                store.saved.contains { $0.manifest.position == length },
                "the prompt end must never reach the store")
            XCTAssertEqual(backend.bytesReserved, 0)
            store.finishPublicationCallbacks(engine: engine)
            XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
            await engine.shutdown()
        }
    }

    func testAdjacentDemandedForkRestoresAfterRestartWithADivergentSuffix() async throws {
        let donorTokens = (0 ..< 6 * chunk + 1).map { ($0 * 5) % 7 }
        let shared = 5 * chunk + 3
        let forkTokens = Array(donorTokens.prefix(shared)) + Array(repeating: 11, count: chunk)
        let store = CompleteCheckpointFixtureStore()
        let (donor, _) = engine(store)
        _ = await cbv2SchedCollect(
            try donor.submit(
                .init(
                    id: .init(71), promptTokens: donorTokens,
                    maxTokens: 3, cacheSalt: "tenant", prefixCacheReceiptID: .init(1071),
                    prefixCheckpointTargetTokens: shared)))
        XCTAssertEqual(positions(store), [6 * chunk, 5 * chunk, chunk])
        store.finishPublicationCallbacks(engine: donor)
        await donor.shutdown()

        let reopened = CompleteCheckpointFixtureStore(archives: store.saved)
        let (warmEngine, warmBackend) = engine(reopened)
        let request = CBv2Request(
            id: .init(72), promptTokens: forkTokens, maxTokens: 4,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1072))
        XCTAssertTrue(try reopened.stage(engine: warmEngine, request: request))
        let warm = await cbv2SchedCollect(try warmEngine.submit(request))
        XCTAssertEqual(
            warm.usage?.prefixCachePrefillTokensSaved, 5 * chunk,
            "the deeper donor endpoint differs after the shared fork and cannot replace it")
        XCTAssertEqual(warm.usage?.prefixCacheReplayTokens, 0)
        reopened.finishPublicationCallbacks(engine: warmEngine)
        XCTAssertEqual(warmBackend.bytesReserved, 0)
        XCTAssertEqual(warmEngine.admissionForTesting.bytesReserved, 0)
        await warmEngine.shutdown()

        let (coldEngine, _) = engine(CompleteCheckpointFixtureStore())
        let cold = await cbv2SchedCollect(try coldEngine.submit(request))
        XCTAssertEqual(warm.tokens, cold.tokens)
        await coldEngine.shutdown()
    }

    /// An adopter restored at `M` recaptures nothing at or below `M`: no
    /// first, and a fork target only when the hint names one above `M`.
    func testRecurrentAdopterCapturesOnlyAboveItsRestoredBoundary() async throws {
        let prompt = Array(repeating: 1, count: 8 * chunk + 1)
        let donorStore = CompleteCheckpointFixtureStore()
        let (donor, donorBackend) = engine(donorStore)
        let cold = await cbv2SchedCollect(
            try donor.submit(
                CBv2Request(
                    id: .init(31), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1031), prefixCheckpointTargetTokens: 4 * chunk)))
        XCTAssertEqual(cold.finishReason, .length)
        XCTAssertEqual(positions(donorStore), [8 * chunk, 4 * chunk, chunk])
        XCTAssertEqual(donorBackend.bytesReserved, 0)
        await donor.shutdown()

        for (hint, expected) in [
            (6 * chunk + 3, [8 * chunk, 6 * chunk]), (nil, [8 * chunk]),
            (4 * chunk, [8 * chunk]), (2 * chunk, [8 * chunk]),
        ] as [(Int?, [Int])] {
            let reopened = CompleteCheckpointFixtureStore(
                archives: donorStore.saved.filter { $0.manifest.position == 4 * chunk })
            let (adopter, adopterBackend) = engine(reopened)
            let warmRequest = CBv2Request(
                id: .init(32), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                prefixCacheReceiptID: .init(1032), prefixCheckpointTargetTokens: hint)
            XCTAssertTrue(try reopened.stage(engine: adopter, request: warmRequest))
            let warm = await cbv2SchedCollect(try adopter.submit(warmRequest))
            XCTAssertEqual(warm.tokens, cold.tokens)
            XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, 4 * chunk)
            XCTAssertEqual(
                positions(reopened).filter { $0 != 4 * chunk }, expected,
                "hint \(String(describing: hint))")
            XCTAssertEqual(adopterBackend.bytesReserved, 0)
            reopened.finishPublicationCallbacks(engine: adopter)
            XCTAssertEqual(adopter.admissionForTesting.bytesReserved, 0)
            await adopter.shutdown()
        }
    }

    /// The donor's first range is a solo `2c` stripe; company arrives while
    /// that boundary is being captured, so the later ranges are plain `c`
    /// chunks. Capture is chunk-agnostic: every aligned chunk end after the
    /// switch is a boundary, the cap change disarms nothing, and the store
    /// hears of no disarm: the fixture cannot pack, so no range ran packed.
    func testCapChangeMidPromptKeepsCapturingAndNeverReportsADisarm() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(admissionGate: gate)
        let (engine, backend) = engine(store, stripe: true, maxConcurrentRequests: 2)
        let prompt = (0 ..< 6 * chunk + 1).map { ($0 * 5) % 7 }
        let observed = RecurrentGeometryObservations()
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.recurrentGeometryObserverForTesting = {
                id, range, cap, _, phase, outcome in
                guard id == .init(41), phase == "record" else { return }
                observed.append(range: range, cap: cap ?? -1, outcome: outcome)
            }
        }
        let stream = try engine.submit(
            CBv2Request(
                id: .init(41), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                prefixCacheReceiptID: .init(1041), prefixCheckpointTargetTokens: 4 * chunk + 1))
        let collected = Task { await cbv2SchedCollect(stream) }
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "the first stripe boundary reached the store's policy probe")
        let companyStream = try engine.submit(
            CBv2Request(
                id: .init(42), promptTokens: [3, 1, 4], maxTokens: 2, cacheSalt: "other"))
        let company = Task { await cbv2SchedCollect(companyStream) }
        gate.resume.signal()
        let donor = await collected.value
        let companyResult = await company.value
        XCTAssertEqual(donor.finishReason, .length)
        XCTAssertEqual(companyResult.tokens.count, 2)
        let records = observed.snapshot.filter { $0.range.upperBound <= prompt.count }
        let caps = Set(records.map(\.cap))
        XCTAssertTrue(
            caps.contains(2 * chunk) && caps.contains(chunk),
            "the donor must have prefilled under both the stripe and plain chunks: \(records)")
        XCTAssertFalse(
            records.contains { $0.outcome == "disarm" }, "no prompt range disarmed: \(records)")
        // Every aligned range end is a boundary, whatever chunk produced it;
        // the chained successor of the first stripe may itself have been
        // planned as a stripe before the company was visible.
        let captured = records.filter { $0.outcome == "capture" }.map(\.range.upperBound)
        XCTAssertEqual(
            captured, records.map(\.range.upperBound).filter { $0 % chunk == 0 },
            "every aligned range end is a boundary: \(records)")
        XCTAssertTrue(captured.contains(6 * chunk) && captured.count >= 4, "\(captured)")
        XCTAssertTrue(
            store.recurrentCaptureDisarmedPackedAt.isEmpty,
            "a cap change is no disarm and nothing ran packed: \(store.recurrentCaptureDisarmedPackedAt)"
        )
        // Retention over the boundaries that landed, replayed: the first,
        // the deepest at or below the hint, the deepest; deepest first.
        var replay = CBv2CheckpointRetention(
            stride: nil, hintTokens: 4 * chunk + 1)
        for position in captured { _ = replay.commit(position) }
        XCTAssertEqual(positions(store), replay.publication)
        // 4c lands whether the second range was the chained stripe or two
        // plain chunks, and sits two chunks below the deepest.
        XCTAssertEqual(positions(store), [6 * chunk, 4 * chunk, 2 * chunk])
        let capByEnd = Dictionary(
            records.map { ($0.range.upperBound, $0.cap) }, uniquingKeysWith: { _, new in new })
        XCTAssertEqual(
            store.saved.map(\.manifest.chunkSize),
            store.saved.map { capByEnd[$0.manifest.position] ?? -1 },
            "each manifest records the chunk that ended at its boundary")
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()

        // The deepest restores exactly on a fresh engine, under ordinary
        // scheduling (the solo stripe), not the donor's mixed geometry.
        let reopened = CompleteCheckpointFixtureStore(
            archives: store.saved.filter { $0.manifest.position == 6 * chunk })
        let (second, secondBackend) = self.engine(reopened, stripe: true)
        let warmRequest = CBv2Request(
            id: .init(43), promptTokens: prompt, maxTokens: 3,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1043))
        XCTAssertTrue(try reopened.stage(engine: second, request: warmRequest))
        let warm = await cbv2SchedCollect(try second.submit(warmRequest))
        XCTAssertEqual(warm.tokens, donor.tokens)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, 6 * chunk)
        XCTAssertEqual(secondBackend.bytesReserved, 0)
        reopened.finishPublicationCallbacks(engine: second)
        XCTAssertEqual(second.admissionForTesting.bytesReserved, 0)
        await second.shutdown()
    }

    /// GLM's geometry in miniature: the prefill chunk and a decoding
    /// neighbour share one step budget, so every donor range is `c - 1`
    /// tokens and no range end is aligned. Without the capture-boundary
    /// partition the donor captures nothing; with it the donor ends ranges on
    /// its fork target and its deepest aligned boundary, publishes both, and
    /// the deepest restores on a fresh engine to the donor's own tokens.
    func testDonorBesideADecodingRequestCapturesItsDemandedBoundaries() async throws {
        let prompt = (0 ..< 6 * chunk + 1).map { ($0 * 3) % 7 }
        let boundaryAlignment = try XCTUnwrap(CBv2SchedulerConfig.demandedBoundaryAlignment)
        let latest = (prompt.count - 1) / boundaryAlignment * boundaryAlignment
        let target = 4 * chunk / boundaryAlignment * boundaryAlignment
        var donorTokens: [Int] = []
        for enabled in [false, true] {
            let store = CompleteCheckpointFixtureStore()
            let (engine, backend) = engine(
                store, maxConcurrentRequests: 2,
                captureBoundaryMinimumTokens: enabled ? boundaryAlignment : nil)
            let observed = RecurrentGeometryObservations()
            engine.loopForTesting.onEngineQueueSync {
                engine.loopForTesting.recurrentGeometryObserverForTesting = {
                    id, range, cap, _, phase, outcome in
                    guard id == .init(62), phase == "record" else { return }
                    observed.append(range: range, cap: cap ?? -1, outcome: outcome)
                }
            }
            let neighbourStream = try engine.submit(
                CBv2Request(
                    id: .init(61), promptTokens: [3], maxTokens: 6 * chunk, cacheSalt: "other",
                    prefixCacheEnabled: false))
            let decoding = CheckpointPublicationGate()
            let neighbour = Task { () -> Int in
                var tokens = 0
                for await event in neighbourStream {
                    if case .delta(_, let emitted, _) = event {
                        if tokens == 0 { decoding.entered.signal() }
                        tokens += emitted.count
                    }
                    if case .finished = event { break }
                }
                return tokens
            }
            let started = await Task.detached { decoding.waitUntilEntered() }.value
            XCTAssertTrue(started, "the neighbour decodes before the donor arrives")
            let donor = await cbv2SchedCollect(
                try engine.submit(
                    CBv2Request(
                        id: .init(62), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                        prefixCacheReceiptID: .init(1062),
                        prefixCheckpointTargetTokens: 4 * chunk)))
            XCTAssertEqual(donor.finishReason, .length)
            engine.cancel(.init(61))
            _ = await neighbour.value
            let prefill = observed.snapshot.filter { $0.range.upperBound <= prompt.count }
            XCTAssertTrue(
                prefill.allSatisfy { $0.range.count < chunk },
                "every donor range shared the budget with the decoding neighbour: \(prefill)")
            let captured = prefill.filter { $0.outcome == "capture" }.map(\.range.upperBound)
            if enabled {
                XCTAssertEqual(captured, [target, latest], "\(prefill)")
                XCTAssertEqual(positions(store), [latest, target])
                donorTokens = donor.tokens
            } else {
                XCTAssertEqual(captured, [], "\(prefill)")
                XCTAssertEqual(positions(store), [])
            }
            XCTAssertEqual(backend.bytesReserved, 0)
            store.finishPublicationCallbacks(engine: engine)
            XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
            await engine.shutdown()
            if enabled {
                let reopened = CompleteCheckpointFixtureStore(
                    archives: store.saved.filter { $0.manifest.position == latest })
                let (second, secondBackend) = self.engine(reopened)
                let warmRequest = CBv2Request(
                    id: .init(63), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1063))
                XCTAssertTrue(try reopened.stage(engine: second, request: warmRequest))
                let warm = await cbv2SchedCollect(try second.submit(warmRequest))
                XCTAssertEqual(warm.tokens, donorTokens)
                XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, latest)
                XCTAssertEqual(secondBackend.bytesReserved, 0)
                reopened.finishPublicationCallbacks(engine: second)
                await second.shutdown()
            }
        }
    }

    /// A local caller's request has no cache scope. Beside a decoding request
    /// its ranges end on its deepest aligned boundary as a scoped donor's do,
    /// the store keeps that boundary under the cache-level salt, and a fresh
    /// engine restores it for an unscoped follow-up, which then decodes the
    /// donor's own tokens.
    func testUnscopedDonorBesideADecodingRequestCapturesItsLatestBoundary() async throws {
        let prompt = (0 ..< 6 * chunk + 1).map { ($0 * 3) % 7 }
        let boundaryAlignment = try XCTUnwrap(CBv2SchedulerConfig.demandedBoundaryAlignment)
        let latest = (prompt.count - 1) / boundaryAlignment * boundaryAlignment
        func unscopedPositions(_ store: CompleteCheckpointFixtureStore) -> [Int] {
            store.saved.filter { $0.manifest.cacheSalt == nil }.map(\.manifest.position)
        }
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(
            store, maxConcurrentRequests: 2, captureBoundaryMinimumTokens: boundaryAlignment)
        let neighbourStream = try engine.submit(
            CBv2Request(
                id: .init(71), promptTokens: [3], maxTokens: 6 * chunk, cacheSalt: "other",
                prefixCacheEnabled: false))
        let decoding = CheckpointPublicationGate()
        let neighbour = Task { () -> Int in
            var tokens = 0
            for await event in neighbourStream {
                if case .delta(_, let emitted, _) = event {
                    if tokens == 0 { decoding.entered.signal() }
                    tokens += emitted.count
                }
                if case .finished = event { break }
            }
            return tokens
        }
        let started = await Task.detached { decoding.waitUntilEntered() }.value
        XCTAssertTrue(started, "the neighbour decodes before the donor arrives")
        let donor = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(72), promptTokens: prompt, maxTokens: 3,
                    prefixCacheReceiptID: .init(1072))))
        XCTAssertEqual(donor.finishReason, .length)
        engine.cancel(.init(71))
        _ = await neighbour.value
        XCTAssertEqual(unscopedPositions(store), [latest])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()

        let reopened = CompleteCheckpointFixtureStore(
            archives: store.saved.filter { $0.manifest.position == latest })
        let (second, secondBackend) = self.engine(reopened)
        let warmRequest = CBv2Request(
            id: .init(73), promptTokens: prompt, maxTokens: 3, prefixCacheReceiptID: .init(1073))
        XCTAssertTrue(try reopened.stage(engine: second, request: warmRequest))
        let warm = await cbv2SchedCollect(try second.submit(warmRequest))
        XCTAssertEqual(warm.tokens, donor.tokens)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, latest)
        XCTAssertEqual(secondBackend.bytesReserved, 0)
        reopened.finishPublicationCallbacks(engine: second)
        await second.shutdown()
    }

    /// The donor's first range is the solo `2c` stripe; company with three
    /// full chunks of its own arrives while that boundary is being captured,
    /// so a later donor chunk runs in a packed cohort beside a company chunk
    /// of the same length. Packing disarms the donor for the rest of its
    /// prompt and the store hears of it exactly once, at the packed range's
    /// start. The cap changes on either side of it (stripe to chunk before,
    /// chunk back to stripe once the company leaves) report nothing, and no
    /// boundary above the disarm is published. The company opts out of the
    /// prefix cache, so it is no donor and the report is the donor's alone.
    func testPackedCohortDisarmsRecurrentCaptureOnceAndCapChangesReportNothing() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(admissionGate: gate)
        let (engine, backend) = engine(
            store, model: PackableCompleteCheckpointFixtureModel(), stripe: true,
            maxConcurrentRequests: 2)
        XCTAssertTrue(engine.packedPrefillActivity().isSupported)
        let prompt = (0 ..< 12 * chunk + 1).map { ($0 * 5) % 7 }
        let observed = RecurrentGeometryObservations()
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.recurrentGeometryObserverForTesting = {
                id, range, cap, packed, phase, outcome in
                guard id == .init(61), phase == "record" else { return }
                observed.append(range: range, cap: cap ?? -1, packed: packed, outcome: outcome)
            }
        }
        let stream = try engine.submit(
            CBv2Request(
                id: .init(61), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                prefixCacheReceiptID: .init(1061), prefixCheckpointTargetTokens: 8 * chunk + 1))
        let collected = Task { await cbv2SchedCollect(stream) }
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "the first stripe boundary reached the store's policy probe")
        let companyStream = try engine.submit(
            CBv2Request(
                id: .init(62), promptTokens: (0 ..< 3 * chunk + 1).map { ($0 * 3) % 5 },
                maxTokens: 2,
                cacheSalt: "other", prefixCacheEnabled: false))
        let company = Task { await cbv2SchedCollect(companyStream) }
        gate.resume.signal()
        let donor = await collected.value
        let companyResult = await company.value
        XCTAssertEqual(donor.finishReason, .length)
        XCTAssertEqual(companyResult.tokens.count, 2)
        XCTAssertTrue(
            engine.packedPrefillActivity().didExecute, "a company chunk packed beside the donor's")
        let records = observed.snapshot.filter { $0.range.upperBound <= prompt.count }
        guard let firstPacked = records.first(where: { $0.packed }) else {
            return XCTFail("no donor range ran packed: \(records)")
        }
        XCTAssertEqual(firstPacked.outcome, "disarm")
        XCTAssertEqual(
            store.recurrentCaptureDisarmedPackedAt, [firstPacked.range.lowerBound],
            "one report per request, at the packed range's start: \(records)")
        let before = records.filter { $0.range.upperBound <= firstPacked.range.lowerBound }
        let after = records.filter { $0.range.lowerBound >= firstPacked.range.upperBound }
        XCTAssertTrue(
            before.contains { $0.cap == 2 * chunk } && firstPacked.cap == chunk,
            "the donor left the stripe for plain chunks before packing: \(records)")
        XCTAssertTrue(
            after.contains { $0.cap == 2 * chunk },
            "the stripe resumed once the company left, a later cap change: \(records)")
        XCTAssertTrue(
            after.allSatisfy { $0.outcome == "disarm" },
            "the disarm holds for the rest of the prompt")
        XCTAssertFalse(
            positions(store).isEmpty, "the first stripe boundary was captured before the disarm")
        XCTAssertTrue(
            positions(store).allSatisfy { $0 <= firstPacked.range.lowerBound },
            "nothing above the disarm is captured: \(positions(store))")
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// Mixed partitions in miniature, without company: an adopter restored
    /// at `2c` resumes under the `2c` solo stripe over a prompt whose donor
    /// ran plain `c` chunks, is not held to the donor's chunk size, captures
    /// at its own aligned range ends above the restore point, and matches
    /// the cold run token for token.
    func testAdopterResumesUnderADifferentChunkAndCapturesAlignedEnds() async throws {
        let prompt = Array(repeating: 1, count: 6 * chunk + 1)
        let donorStore = CompleteCheckpointFixtureStore()
        let (donor, donorBackend) = engine(donorStore)
        let cold = await cbv2SchedCollect(
            try donor.submit(
                CBv2Request(
                    id: .init(51), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1051), prefixCheckpointTargetTokens: 2 * chunk)))
        XCTAssertEqual(positions(donorStore), [6 * chunk, 2 * chunk, chunk])
        XCTAssertEqual(donorStore.saved.map(\.manifest.chunkSize), [chunk, chunk, chunk])
        XCTAssertEqual(donorBackend.bytesReserved, 0)
        await donor.shutdown()

        let reopened = CompleteCheckpointFixtureStore(
            archives: donorStore.saved.filter { $0.manifest.position == 2 * chunk })
        let (adopter, adopterBackend) = engine(reopened, stripe: true)
        let observed = RecurrentGeometryObservations()
        var forcedChunk: Int?? = nil
        adopter.loopForTesting.onEngineQueueSync {
            adopter.loopForTesting.recurrentGeometryObserverForTesting = {
                [unowned adopter] id, range, cap, _, phase, outcome in
                guard phase == "record" else { return }
                observed.append(range: range, cap: cap ?? -1, outcome: outcome)
                if forcedChunk == nil {
                    forcedChunk = .some(
                        adopter.loopForTesting.scheduler.record(for: id)?.prefixReusePlan?
                            .recurrentChunkSize)
                }
            }
        }
        let warmRequest = CBv2Request(
            id: .init(52), promptTokens: prompt, maxTokens: 3, cacheSalt: "tenant",
            prefixCacheReceiptID: .init(1052), prefixCheckpointTargetTokens: 4 * chunk + 3)
        XCTAssertTrue(try reopened.stage(engine: adopter, request: warmRequest))
        let warm = await cbv2SchedCollect(try adopter.submit(warmRequest))
        XCTAssertEqual(warm.tokens, cold.tokens)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, 2 * chunk)
        XCTAssertEqual(
            forcedChunk, .some(nil),
            "a complete-checkpoint adopter is not held to the donor's chunk size")
        let prefill = observed.snapshot.filter { $0.range.upperBound <= prompt.count }
        XCTAssertTrue(
            prefill.contains { $0.cap == 2 * chunk },
            "the adopter resumed on the solo stripe: \(prefill)")
        XCTAssertEqual(
            prefill.filter { $0.outcome == "capture" }.map(\.range.upperBound),
            [4 * chunk, 6 * chunk])
        // Above the restore point only: the deepest at or below the hint (4c)
        // and the deepest, each recording the chunk that ended there.
        XCTAssertEqual(positions(reopened).filter { $0 != 2 * chunk }, [6 * chunk, 4 * chunk])
        XCTAssertEqual(
            reopened.saved.filter { $0.manifest.position > 2 * chunk }.map(\.manifest.chunkSize),
            [2 * chunk, 2 * chunk])
        XCTAssertEqual(adopterBackend.bytesReserved, 0)
        reopened.finishPublicationCallbacks(engine: adopter)
        XCTAssertEqual(adopter.admissionForTesting.bytesReserved, 0)
        await adopter.shutdown()
    }

    func testCompleteCacheSkipsRecurrentSpecReadsUntilEligibleCapture() async throws {
        let store = CompleteCheckpointFixtureStore()
        let model = CompleteCheckpointFixtureModel()
        let (engine, _) = engine(store, model: model)

        let decodeOnly = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(5), promptTokens: [1, 2, 3], maxTokens: 6,
                    cacheSalt: "tenant", prefixCacheReceiptID: .init(1005))))
        XCTAssertEqual(decodeOnly.finishReason, .length)
        XCTAssertTrue(store.saved.isEmpty)
        let readsAfterDecode = model.recurrentSpecReads
        let emptyFinalize = CBv2InFlightStep(
            assignments: [], participants: [], sampledRows: [], sampledTokens: nil,
            evalTargets: [], wallStartedNanos: 0)
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.captureRecurrentCheckpoints(emptyFinalize)
        }
        XCTAssertEqual(
            model.recurrentSpecReads, readsAfterDecode,
            "finalization without eligible checkpoint geometry must not probe recurrent spec")

        let capture = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(6), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 2,
                    cacheSalt: "tenant", prefixCacheReceiptID: .init(1006))))
        XCTAssertEqual(capture.finishReason, .length)
        XCTAssertEqual(store.saved.map(\.manifest.position), [chunk])
        await engine.shutdown()
    }

    func testTerminalLeavesRetainedExportMetadataChargedUntilCallbackReturns() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(completionGate: gate)
        let (engine, backend) = engine(store)
        defer { gate.resume.signal() }
        let request = CBv2Request(
            id: .init(12), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1012))
        let stream = try engine.submit(request)
        let collection = Task { await cbv2SchedCollect(stream) }
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "the completed store callback still retains its closed source")
        let result = await collection.value
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(positions(store), [chunk])
        XCTAssertEqual(backend.bytesReserved, 0, "terminal fences GPU/request retirement")
        let metadataBytes = try CBv2CheckpointManifestMemory.reservationBytes(
            position: chunk,
            includeTokenByteTopologies: engine.completeCheckpointCodec?.emitsTokenByteTopologies
                == true)
        XCTAssertEqual(
            engine.admissionForTesting.bytesReserved, metadataBytes,
            "a live export manifest must retain its host-memory permit after close")
        gate.resume.signal()
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    private func earlyTerminalRequest(_ id: UInt64, receipt: UInt64) -> CBv2Request {
        var request = CBv2Request(
            id: .init(id), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(receipt))
        request.terminalPrecedesCheckpointPublication = true
        return request
    }

    /// Resolves once `retirement` completes; `retired.wait` then tells whether it has.
    private func observeRetirement(_ retirement: CBv2RequestRetirement) -> DispatchSemaphore {
        let retired = DispatchSemaphore(value: 0)
        Task.detached {
            await retirement.wait()
            retired.signal()
        }
        return retired
    }

    private func signalled(_ semaphore: DispatchSemaphore, within seconds: Double) async -> Bool {
        await Task.detached { waitForSignal(semaphore, seconds: seconds) }.value
    }

    func testTerminalPrecedesPublicationWhenRequestedButOwnershipWaits() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        defer { gate.resume.signal() }
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        let request = earlyTerminalRequest(13, receipt: 1013)
        let submitted = try engine.submitWithRetirement(request)
        let retired = observeRetirement(submitted.retirement)
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "publication is blocked inside the store")
        // The consumer finishes while the checkpoint is still being written.
        // Without the opt-in this times out: the terminal waits for the store.
        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 3)
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertEqual(receipts.count, 0)
        // Ownership did not move: rows stay charged and the ID stays fenced.
        XCTAssertGreaterThan(backend.bytesReserved, 0)
        XCTAssertGreaterThan(engine.admissionForTesting.bytesReserved, 0)
        let early = await signalled(retired, within: 0.3)
        XCTAssertFalse(early, "retirement waits for publication")
        XCTAssertThrowsError(
            try engine.submit(
                .init(
                    id: request.id, promptTokens: request.promptTokens, maxTokens: 1,
                    prefixCacheReceiptID: .init(2013))))
        gate.resume.signal()
        let acknowledged = await signalled(retired, within: 10)
        XCTAssertTrue(acknowledged)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(positions(store), [chunk])
        XCTAssertEqual(receipts.positions, [[chunk]])
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        // The fence lifts at retirement, not before.
        let reused = await cbv2SchedCollect(
            try engine.submit(
                .init(id: request.id, promptTokens: [2, 3], maxTokens: 1)))
        XCTAssertEqual(reused.finishReason, .length)
        await engine.shutdown()
    }

    /// The default, and an opt-in without a retirement handle, keep the
    /// terminal after the durable write.
    func testTerminalStillFollowsPublicationByDefaultAndWithoutARetirementHandle() async throws {
        for optIn in [false, true] {
            let gate = CheckpointPublicationGate()
            let store = CompleteCheckpointFixtureStore(gate: gate)
            let (engine, _) = engine(store)
            defer { gate.resume.signal() }
            var request = earlyTerminalRequest(14, receipt: 1014)
            request.terminalPrecedesCheckpointPublication = optIn
            let stream =
                try optIn ? engine.submit(request) : engine.submitWithRetirement(request).events
            let finished = DispatchSemaphore(value: 0)
            let collection = Task { () -> CBv2SchedCollected in
                let result = await cbv2SchedCollect(stream)
                finished.signal()
                return result
            }
            let entered = await Task.detached { gate.waitUntilEntered() }.value
            XCTAssertTrue(entered)
            let early = await signalled(finished, within: 0.3)
            XCTAssertFalse(early, "the terminal waits for publication (opt-in \(optIn))")
            gate.resume.signal()
            let result = await collection.value
            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(positions(store), [chunk], "the terminal follows the durable write")
            store.finishPublicationCallbacks(engine: engine)
            await engine.shutdown()
        }
    }

    func testCancellationAfterAnEarlyTerminalReleasesOwnershipOnce() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        defer { gate.resume.signal() }
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        let request = earlyTerminalRequest(15, receipt: 1015)
        let submitted = try engine.submitWithRetirement(request)
        let retired = observeRetirement(submitted.retirement)
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 3)
        XCTAssertEqual(result.finishReason, .length)
        // A client disconnect after its terminal: nothing left to cancel, and
        // the publication still owns the rows.
        engine.cancel(request.id)
        engine.cancel(request.id)
        let early = await signalled(retired, within: 0.3)
        XCTAssertFalse(early)
        XCTAssertGreaterThan(backend.bytesReserved, 0)
        gate.resume.signal()
        let acknowledged = await signalled(retired, within: 10)
        XCTAssertTrue(acknowledged)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        XCTAssertEqual(receipts.positions, [[chunk]])
        // Released exactly once: a second request of the same ID charges and
        // returns the ledgers to zero again.
        gate.resume.signal()
        let again = try engine.submitWithRetirement(earlyTerminalRequest(15, receipt: 2015))
        let repeated = await cbv2SchedCollect(again.events)
        XCTAssertEqual(repeated.finishReason, .length)
        await again.retirement.wait()
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    func testPublicationFailureAfterAnEarlyTerminalReleasesOwnershipOnce() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        defer { gate.resume.signal() }
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        let request = earlyTerminalRequest(16, receipt: 1016)
        let submitted = try engine.submitWithRetirement(request)
        let retired = observeRetirement(submitted.retirement)
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 3)
        XCTAssertEqual(result.finishReason, .length, "the client already has its answer")
        // The store fails the write: completion([]) after the terminal.
        store.close()
        let acknowledged = await signalled(retired, within: 10)
        XCTAssertTrue(acknowledged)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertTrue(receipts.positions.allSatisfy(\.isEmpty), "a failed write publishes nothing")
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    func testFollowUpBeforePublicationRunsColdAndIdentical() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        defer {
            gate.resume.signal()
            gate.resume.signal()
        }
        var donor = earlyTerminalRequest(17, receipt: 1017)
        donor.maxTokens = 3
        let first = try engine.submitWithRetirement(donor)
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let cold = await cbv2SchedCollect(first.events, timeoutSeconds: 3)
        XCTAssertEqual(cold.finishReason, .length)
        // The follow-up arrives while the donor's checkpoint is still being
        // written: nothing to stage, so it computes the whole prompt.
        var followUp = earlyTerminalRequest(18, receipt: 1018)
        followUp.maxTokens = 3
        XCTAssertFalse(try store.stage(engine: engine, request: followUp))
        let second = try engine.submitWithRetirement(followUp)
        let early = await cbv2SchedCollect(second.events, timeoutSeconds: 3)
        XCTAssertEqual(early.finishReason, .length)
        XCTAssertEqual(early.usage?.prefixCachePrefillTokensSaved ?? 0, 0)
        XCTAssertEqual(early.tokens, cold.tokens)
        gate.resume.signal()
        gate.resume.signal()
        await first.retirement.wait()
        await second.retirement.wait()
        store.finishPublicationCallbacks(engine: engine)
        // After publication the same prompt is a hit with the same output.
        var later = earlyTerminalRequest(19, receipt: 1019)
        later.maxTokens = 3
        XCTAssertTrue(try store.stage(engine: engine, request: later))
        let third = try engine.submitWithRetirement(later)
        gate.resume.signal()
        let warm = await cbv2SchedCollect(third.events)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, chunk)
        XCTAssertEqual(warm.tokens, cold.tokens)
        await third.retirement.wait()
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// An identical seeded request that arrives while the first one's
    /// checkpoint is still being written has its own engine ID and draws the
    /// same tokens: those the engine ID itself drew when it was the stream.
    func testIdenticalSeededRequestDuringPublicationDrawsTheSameTokens() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store, sampler: CBv2DefaultSampler(fallbackSeed: 5))
        defer { for _ in 0 ..< 5 { gate.resume.signal() } }
        func seeded(_ id: UInt64, stream: UInt64?) -> CBv2Request {
            var request = earlyTerminalRequest(id, receipt: 1000 + id)
            request.maxTokens = 24
            request.sampling = .init(temperature: 20, seed: 42)
            request.sampling.randomStream = stream
            return request
        }
        let first = try engine.submitWithRetirement(seeded(31, stream: 77))
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let answer = await cbv2SchedCollect(first.events, timeoutSeconds: 3)
        XCTAssertEqual(answer.tokens.count, 24)
        XCTAssertGreaterThan(Set(answer.tokens).count, 4, "the draws are random")
        var retirements = [first.retirement]
        for (id, stream, same) in [
            (32, 77, true), (77, nil, true), (33, 78, false), (34, nil, false),
        ] as [(UInt64, UInt64?, Bool)] {
            let next = try engine.submitWithRetirement(seeded(id, stream: stream))
            retirements.append(next.retirement)
            let result = await cbv2SchedCollect(next.events, timeoutSeconds: 3)
            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(result.tokens == answer.tokens, same, "engine ID \(id)")
        }
        XCTAssertTrue(store.saved.isEmpty, "every answer came before the first save ended")
        for _ in retirements { gate.resume.signal() }
        for retirement in retirements { await retirement.wait() }
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(Set(positions(store)), [chunk])
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        // The saved entry gives the same draws as the cold prompt.
        let later = seeded(35, stream: 77)
        XCTAssertTrue(try store.stage(engine: engine, request: later))
        let warm = try engine.submitWithRetirement(later)
        gate.resume.signal()
        let restored = await cbv2SchedCollect(warm.events)
        XCTAssertEqual(restored.usage?.prefixCachePrefillTokensSaved, chunk)
        XCTAssertEqual(restored.tokens, answer.tokens)
        await warm.retirement.wait()
        await engine.shutdown()
    }

    /// Beside an answered request that is still being saved, a small request
    /// is served at once; one that needs some of the memory the save still
    /// reads waits until the save ends.
    func testMemoryOfASaveAfterItsTerminalIsNotLentOut() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let capacity = 64 << 20
        let (engine, backend) = engine(store, maxConcurrentRequests: 3)
        defer { gate.resume.signal() }
        // Reserves its whole output limit and stops at its first token.
        func request(_ id: UInt64, maxTokens: Int) -> CBv2Request {
            var request = earlyTerminalRequest(id, receipt: 1000 + id)
            request.maxTokens = maxTokens
            request.stopTokens = Set(0 ..< 16)
            return request
        }
        let output = 100_000
        let saving = try engine.submitWithRetirement(request(41, maxTokens: output))
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let answer = await cbv2SchedCollect(saving.events, timeoutSeconds: 3)
        XCTAssertEqual(answer.finishReason, .stop)
        let held = backend.bytesReserved
        XCTAssertGreaterThan(held, output)

        var small = request(42, maxTokens: 1)
        small.prefixCacheEnabled = false
        let beside = await cbv2SchedCollect(try engine.submit(small), timeoutSeconds: 3)
        XCTAssertEqual(beside.finishReason, .stop)

        let bytesPerToken = held / (chunk + 1 + output)
        var large = request(
            43, maxTokens: (capacity - held / 2) / bytesPerToken - (chunk + 1))
        large.prefixCacheEnabled = false
        let stream = try engine.submit(large)
        let finished = DispatchSemaphore(value: 0)
        let collection = Task { () -> CBv2SchedCollected in
            let result = await cbv2SchedCollect(stream)
            finished.signal()
            return result
        }
        let early = await signalled(finished, within: 0.5)
        XCTAssertFalse(early, "the save still holds \(held) bytes")
        XCTAssertEqual(backend.bytesReserved, held)
        gate.resume.signal()
        let result = await collection.value
        XCTAssertEqual(result.finishReason, .stop)
        await saving.retirement.wait()
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(positions(store), [chunk], "the entry is whole")
        await engine.shutdown()
        XCTAssertEqual(backend.bytesReserved, 0)
    }

    /// Unloading while an answered request is still being saved drops that
    /// entry whole and returns its memory.
    func testShutdownDuringASaveAfterItsTerminalDropsTheEntryAndItsMemory() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        let saving = try engine.submitWithRetirement(earlyTerminalRequest(51, receipt: 1051))
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        let answer = await cbv2SchedCollect(saving.events, timeoutSeconds: 3)
        XCTAssertEqual(answer.finishReason, .length)
        XCTAssertGreaterThan(backend.bytesReserved, 0)
        await engine.shutdown()
        await saving.retirement.wait()
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertTrue(receipts.positions.allSatisfy(\.isEmpty))
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
    }

    func testInitialReadScratchUsesSlotCeilingAndReleasesExactlyOnce() async throws {
        let (engine, _) = engine(CompleteCheckpointFixtureStore())
        let scratch = CBv2CompleteCheckpointManifest.maximumProviderScratchBytes
        engine.updateKVBytesCapacity(scratch - 1)
        XCTAssertThrowsError(try engine.reserveCompleteCheckpointReadScratch())
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)

        engine.updateKVBytesCapacity(scratch)
        var lease: CBv2CompleteCheckpointIOLease? =
            try engine.reserveCompleteCheckpointReadScratch()
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, scratch)
        XCTAssertEqual(engine.admissionForTesting.transientBytesReserved, scratch)
        XCTAssertThrowsError(try engine.reserveCompleteCheckpointReadScratch())
        lease?.close()
        lease?.close()
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        lease = try engine.reserveCompleteCheckpointReadScratch()
        withExtendedLifetime(lease) {
            XCTAssertEqual(engine.admissionForTesting.bytesReserved, scratch)
        }
        lease = nil
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    func testEncodedCheckpointSurvivesEngineRestartAndLeavesZeroIdleCacheArrays() async throws {
        let store = CompleteCheckpointFixtureStore()
        let (first, firstBackend) = engine(store)
        let request = CBv2Request(
            id: .init(7), promptTokens: Array(repeating: 1, count: 2 * chunk + 1), maxTokens: 3,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1007))
        let cold = await cbv2SchedCollect(try first.submit(request))
        XCTAssertEqual(cold.finishReason, .length)
        // Deepest first, then the first boundary: the same order as a
        // historical donor.
        XCTAssertEqual(store.saved.map(\.manifest.position), [2 * chunk, chunk])
        XCTAssertNil(first.hybridPrefixCache)
        XCTAssertEqual(firstBackend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: first)
        XCTAssertEqual(first.admissionForTesting.bytesReserved, 0)
        await first.shutdown()

        let reopened = CompleteCheckpointFixtureStore(archives: store.saved)
        let (second, secondBackend) = engine(reopened)
        let warmRequest = CBv2Request(
            id: .init(7), promptTokens: request.promptTokens, maxTokens: 3,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(2007))
        XCTAssertTrue(try reopened.stage(engine: second, request: warmRequest))
        let warm = await cbv2SchedCollect(try second.submit(warmRequest))
        XCTAssertEqual(warm.tokens, cold.tokens, "restored recurrent state affects the sampled IDs")
        XCTAssertEqual(warm.usage?.prefixCacheTier, .snapshot)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, 2 * chunk)
        XCTAssertEqual(reopened.saved.count, 2, "inherited-only repeats perform no new writes")
        XCTAssertEqual(reopened.releaseCount, 1)
        XCTAssertEqual(secondBackend.bytesReserved, 0)
        reopened.finishPublicationCallbacks(engine: second)
        XCTAssertEqual(second.admissionForTesting.bytesReserved, 0)
        let foreign = CBv2Request(
            id: .init(8), promptTokens: request.promptTokens, maxTokens: 3,
            cacheSalt: "another-tenant", prefixCacheReceiptID: .init(2008))
        XCTAssertFalse(try reopened.stage(engine: second, request: foreign))
        await second.shutdown()
    }

    func testUnreadableLatestEndpointPreservesDeepestEligibleCheckpoint() async throws {
        let store = CompleteCheckpointFixtureStore(maximumPosition: 2 * chunk)
        let (engine, backend) = engine(store)
        let result = await cbv2SchedCollect(
            try engine.submit(
                .init(
                    id: .init(9), promptTokens: Array(repeating: 1, count: 4 * chunk + 1),
                    maxTokens: 1,
                    prefixCacheReceiptID: .init(1009))))
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(store.saved.map(\.manifest.position), [2 * chunk, chunk])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// A boundary whose manifest the store would refuse is never kept in
    /// place of a shallower one it would write: with the bound between the
    /// manifests of two and three chunks, the donor publishes two chunks
    /// beside its first, instead of a deepest boundary that fails to write
    /// and leaves only the first.
    func testManifestBoundKeepsTheDeepestWritableCheckpoint() async throws {
        let prompt = Array(repeating: 1, count: 4 * chunk + 1)
        func manifestBytes(_ manifest: CBv2CompleteCheckpointManifest) throws -> Int {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            return try encoder.encode(manifest).count
        }
        // Measure the manifest of the first and the deepest boundary.
        let reference = CompleteCheckpointFixtureStore()
        let (referenceEngine, _) = engine(reference)
        _ = await cbv2SchedCollect(
            try referenceEngine.submit(
                .init(
                    id: .init(31), promptTokens: prompt, maxTokens: 1,
                    prefixCacheReceiptID: .init(1031))))
        reference.finishPublicationCallbacks(engine: referenceEngine)
        await referenceEngine.shutdown()
        let measured = try reference.saved.map {
            ($0.manifest.position, try manifestBytes($0.manifest))
        }
        XCTAssertEqual(measured.map { $0.0 }, [4 * chunk, chunk])
        let (first, deepest) = (measured[1].1, measured[0].1)
        // Every prefix token adds about the same bytes here, so halfway
        // between the one- and four-chunk manifests is the size at two and
        // a half chunks: two chunks fit, three do not.
        let bound = first + (deepest - first) / 2

        let store = CompleteCheckpointFixtureStore(maximumManifestBytes: bound)
        let (engine, backend) = engine(store)
        let result = await cbv2SchedCollect(
            try engine.submit(
                .init(
                    id: .init(32), promptTokens: prompt, maxTokens: 1,
                    prefixCacheReceiptID: .init(1032))))
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(store.saved.map(\.manifest.position), [2 * chunk, chunk])
        XCTAssertEqual(store.donationErrors, [])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    func testCancellationAfterCaptureDropsAllPayloadBeforeTerminal() async throws {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(store)
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = 2
        }
        let request = CBv2Request(
            id: .init(10), promptTokens: Array(repeating: 1, count: 3 * chunk + 1), maxTokens: 5,
            prefixCacheReceiptID: .init(1010))
        let stream = try engine.submit(request)
        let captured = await cbv2SchedWait {
            engine.loopForTesting.onEngineQueueSync {
                engine.completeCheckpointCapture?.hasCheckpoints(requestID: request.id) == true
            }
        }
        XCTAssertTrue(captured)
        engine.cancel(request.id)
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = nil
        }
        let result = await cbv2SchedCollect(stream)
        XCTAssertEqual(result.finishReason, .cancelled)
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        XCTAssertEqual(backend.bytesReserved, 0)
        await engine.shutdown()
    }

    /// With `DARKBLOOM_PREFIX_CHECKPOINT_GENERATED` on, decode crossings of
    /// 256-token boundaries stage terminal checkpoints beside prompt retention,
    /// and a natural finish publishes the full confirmed token vector including
    /// the last sampled token: the terminal position is below `tokens.count`,
    /// so export accepts it and the provider's block chain includes its block.
    func testTerminalGeneratedCheckpointPublishesFullConfirmedVectorAndKeepsPromptRetention()
        async throws
    {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(store)
        engine.loopForTesting.onEngineQueueSync {
            engine.completeCheckpointCapture?.terminalGeneratedEnabledOverride = true
        }
        let prompt = Array(repeating: 1, count: 255)
        let request = CBv2Request(
            id: .init(51), promptTokens: prompt, maxTokens: 258, cacheSalt: "tenant",
            prefixCacheReceiptID: .init(1051))
        let result = await cbv2SchedCollect(try engine.submit(request))
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.tokens.count, 258)
        XCTAssertEqual(
            store.saved.map(\.manifest.position), [512, 256, chunk],
            "deepest terminal first, then the previous terminal and prompt retention")
        let deepest = try XCTUnwrap(store.saved.first { $0.manifest.position == 512 })
        XCTAssertEqual(deepest.manifest.prefixTokens.count, 512)
        XCTAssertEqual(
            deepest.manifest.prefixTokens, prompt + Array(result.tokens.prefix(257)),
            "the terminal manifest stores only the fed prefix")
        let promptCheckpoint = try XCTUnwrap(store.saved.first { $0.manifest.position == chunk })
        XCTAssertTrue(promptCheckpoint.manifest.prefixTokens.elementsEqual(prompt.prefix(chunk)))
        XCTAssertEqual(store.donationErrors, [])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// With the switch off the decode boundary past the prompt stages nothing
    /// and only the prompt checkpoint publishes.
    func testTerminalGeneratedCheckpointStaysOffWithTheSwitchOff() async throws {
        try await checkPromptOnlyPublication(override: false)
    }

    func testUnsetTerminalCheckpointSwitchKeepsChainedDecodePromptOnly() async throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment[CBv2TerminalGeneratedCheckpoint.environmentKey]
                != nil)
        try await checkPromptOnlyPublication(override: nil)
    }

    private func checkPromptOnlyPublication(override: Bool?) async throws {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(store)
        let observed = RecurrentGeometryObservations()
        engine.loopForTesting.onEngineQueueSync {
            engine.completeCheckpointCapture?.terminalGeneratedEnabledOverride = override
            engine.loopForTesting.recurrentGeometryObserverForTesting = {
                _, range, cap, _, phase, outcome in
                guard phase == "range", range == 255 ..< 256 else { return }
                observed.append(range: range, cap: cap ?? -1, outcome: outcome)
            }
        }
        let prompt = Array(repeating: 1, count: 255)
        let request = CBv2Request(
            id: .init(52), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheReceiptID: .init(1052))
        let result = await cbv2SchedCollect(try engine.submit(request))
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertGreaterThan(
            engine.loopForTesting.onEngineQueueSync { engine.loopForTesting.chainedStepCount }, 0)
        XCTAssertEqual(observed.snapshot.map(\.cap), [-1], "the chained boundary has no cap")
        XCTAssertEqual(store.saved.map(\.manifest.position), [chunk])
        XCTAssertFalse(store.saved.contains { $0.manifest.position > prompt.count })
        XCTAssertEqual(store.donationErrors, [])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    func testShutdownDrainsBlockedExportAndLateCancellationPreservesGenerationFence() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        let request = CBv2Request(
            id: .init(11), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1,
            prefixCacheReceiptID: .init(1011))
        let stream = try engine.submit(request)
        let collection = Task { await cbv2SchedCollect(stream) }
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered)
        XCTAssertGreaterThan(backend.bytesReserved, 0)
        XCTAssertGreaterThan(engine.admissionForTesting.bytesReserved, 0)
        engine.cancel(request.id)
        XCTAssertThrowsError(
            try engine.submit(
                .init(
                    id: request.id, promptTokens: request.promptTokens, maxTokens: 1,
                    prefixCacheReceiptID: .init(2011))))
        await engine.shutdown()
        let result = await collection.value
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(receipts.count, 0)
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        XCTAssertTrue(engine.loopForTesting.recurrentStates.isEmpty)
        store.close()
    }

    func testManifestFitsFastPathMatchesExactStorageEncodingBoundary() throws {
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 64, kvHeads: 2, queryHeads: 4, modelLayerIndex: 0)
        ]
        let recurrentSpec = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0, convShape: [1, 4, 64], convDType: .bfloat16,
                ssmShape: [1, 2, 16, 16], ssmDType: .float32)
        ])
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: 64 << 20,
            config: .init(watermarkFraction: 0, elementBytes: 2))
        let codec = CBv2CompleteCheckpointCodec(
            identity: .init(
                modelAggregateHash: "model-hash-fixture",
                promptContractID: "prompt-contract/v1",
                buildID: "build-1234",
                numericsFingerprint: "native-bf16"),
            layerKinds: kinds, recurrentSpec: recurrentSpec, kvDTypes: [.bfloat16],
            assistant: nil, admission: admission)

        func makeCapture(maxBytes: Int) -> CBv2CompleteCheckpointCapture {
            let capture = CBv2CompleteCheckpointCapture(
                codec: codec,
                store: CompleteCheckpointFixtureStore(maximumManifestBytes: maxBytes))
            capture.useManifestBounds = true
            return capture
        }

        func exactEncodedBytes(
            position: Int, chunkSize: Int, prefix: CBv2CheckpointManifestPrefix,
            descriptors: [CBv2CheckpointTensorDescriptor],
            mediaIdentity: CBv2HybridPrefixIdentity? = nil, mediaTargetOnly: Bool = false
        ) throws -> Int {
            var manifest = CBv2CompleteCheckpointManifest(
                identity: codec.identity, position: position, chunkSize: chunkSize,
                prefixTokens: Array(prefix.tokens.prefix(position)), cacheSalt: prefix.cacheSalt,
                assistantCodecID: mediaTargetOnly ? nil : codec.assistant?.prefixCheckpointCodecID,
                tensors: descriptors, backendLayout: codec.backendLayout,
                attentionLayers: codec.glm5NextLayout?.attention.layers
                    ?? codec.contiguousLayout?.layers ?? codec.historicalLayout?.layers,
                tokenByteTopologies: try codec.checkpointTokenByteTopologies(
                    descriptors: descriptors, position: position),
                mediaIdentity: mediaIdentity, mediaTargetOnly: mediaTargetOnly,
                glm5NextState: codec.glm5NextLayout?.state(position: position),
                checkpointQuantization: codec.checkpointQuantization,
                checkpointNativeDTypes: codec.checkpointNativeDTypes)
            manifest.historicalPrefillGrid = codec.historicalPrefillGrid
            return try manifest.storageEncoding().count
        }

        // 1. O(1) fast path avoids exact JSON encoding at 1,500 and 32,000 tokens
        // under the default 1 MiB bound, and zero-alloc packed bound avoids
        // encoding at 65,538 and 200,000 tokens.
        let oneMiB = makeCapture(maxBytes: CBv2CompleteCheckpointManifest.maximumEncodedBytes)
        let reference = makeCapture(maxBytes: CBv2CompleteCheckpointManifest.maximumEncodedBytes)
        reference.useManifestBounds = false
        for position in [1_500, 32_000, 65_536, 65_538, 200_000] {
            let tokens = (0 ..< position).map { Int((UInt64($0) &* 2_654_435_761) % 201_024) }
            let prefix = CBv2CheckpointManifestPrefix(tokens: tokens, cacheSalt: "tenant-fixture")
            let descriptors = try codec.tensorDescriptors(position: position)
            XCTAssertTrue(
                reference.manifestFits(
                    position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors))
            XCTAssertTrue(
                oneMiB.manifestFits(
                    position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors),
                "position \(position) should fit 1 MiB")
        }
        XCTAssertEqual(reference.manifestFitsExactEncodeCountForTesting, 5)
        XCTAssertEqual(
            oneMiB.manifestFitsExactEncodeCountForTesting, 0,
            "O(1) / zero-alloc fast path must skip storageEncoding() well under 1 MiB")

        // 2. Exact boundary parity (exact - 1, exact, exact + 1) for both
        // unpacked (with JSON-escaped cacheSalt + mediaIdentity) and packed
        // manifests.
        let escapedSalt = "tenant\"\\\u{0007}\n/scope"
        let media = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0xAB, count: 32))
        for (position, mediaId) in [(2_048, media as CBv2HybridPrefixIdentity?), (65_538, nil)] {
            let tokens = (0 ..< position).map { Int((UInt64($0) &* 2_654_435_761) % 201_024) }
            let prefix = CBv2CheckpointManifestPrefix(tokens: tokens, cacheSalt: escapedSalt)
            let descriptors = try codec.tensorDescriptors(position: position)
            let exact = try exactEncodedBytes(
                position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors,
                mediaIdentity: mediaId)

            let below = makeCapture(maxBytes: exact - 1)
            XCTAssertFalse(
                below.manifestFits(
                    position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors,
                    mediaIdentity: mediaId))
            XCTAssertEqual(below.manifestFitsExactEncodeCountForTesting, 1)

            let atBound = makeCapture(maxBytes: exact)
            XCTAssertTrue(
                atBound.manifestFits(
                    position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors,
                    mediaIdentity: mediaId))
            XCTAssertEqual(atBound.manifestFitsExactEncodeCountForTesting, 1)

            let above = makeCapture(maxBytes: exact + 1)
            XCTAssertTrue(
                above.manifestFits(
                    position: position, chunkSize: 4_096, prefix: prefix, descriptors: descriptors,
                    mediaIdentity: mediaId))
        }

        // 3. Invalid packed tokens (< 0 or > Int32.max) fail closed without
        // encoding, matching CBv2NativeBlockPackedTokens validation.
        let packedPos = CBv2CompleteCheckpointManifest.packedPrefixTokenThreshold + 2
        let packedDescriptors = try codec.tensorDescriptors(position: packedPos)
        for badToken in [-1, Int(Int32.max) + 1] {
            var tokens = Array(repeating: 7, count: packedPos)
            tokens[packedPos - 1] = badToken
            let prefix = CBv2CheckpointManifestPrefix(tokens: tokens, cacheSalt: "tenant")
            let capture = makeCapture(maxBytes: CBv2CompleteCheckpointManifest.maximumEncodedBytes)
            XCTAssertFalse(
                capture.manifestFits(
                    position: packedPos, chunkSize: 4_096, prefix: prefix,
                    descriptors: packedDescriptors))
            XCTAssertEqual(capture.manifestFitsExactEncodeCountForTesting, 0)
        }

        // 4. Nil prefix passes; out-of-range position fails closed.
        let smallDescriptors = try codec.tensorDescriptors(position: 256)
        XCTAssertTrue(
            oneMiB.manifestFits(
                position: 256, chunkSize: 256, prefix: nil, descriptors: smallDescriptors))
        XCTAssertFalse(
            oneMiB.manifestFits(
                position: 512, chunkSize: 256,
                prefix: .init(tokens: Array(repeating: 1, count: 256), cacheSalt: "t"),
                descriptors: smallDescriptors))
    }

    /// Prefill-completion checkpoint publication: a multi-token decoding
    /// request publishes its staged complete checkpoint as soon as prefill
    /// completes (Token 1 confirmed) while still decoding, and `finishRequest`
    /// does not double-publish when decode finishes.
    func testPrefillCompletionPublishesCompleteCheckpointDuringDecodeWithoutDoublePublish()
        async throws
    {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(store)
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        // Prompt has `chunk + 1` tokens (2 prefill steps with chunk size `chunk`),
        // then suspend step execution at step 3 so the request remains live and
        // mid-decode after Token 1 is confirmed.
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = 3
        }
        let request = CBv2Request(
            id: .init(90), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 8,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1090))
        let stream = try engine.submit(request)
        let publishedDuringDecode = await cbv2SchedWait(timeoutSeconds: 5) {
            store.saved.count == 1 && receipts.count == 1
        }
        XCTAssertTrue(
            publishedDuringDecode,
            "complete checkpoint should publish on prefill completion while still decoding")
        XCTAssertEqual(positions(store), [chunk])
        XCTAssertEqual(receipts.positions, [[chunk]])
        XCTAssertEqual(engine.loopForTesting.earlyPrefillPublicationCountForTesting, 1)

        // Resume decode until completion and verify zero double-publish on retire.
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = nil
        }
        let result = await cbv2SchedCollect(stream, timeoutSeconds: 8)
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.tokens.count, 8)
        XCTAssertEqual(store.saved.count, 1, "finishRequest/retire must not double-publish")
        XCTAssertEqual(receipts.count, 1, "publication receipt must fire once")
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// If a short decoding request finishes while its prefill-completion
    /// checkpoint publication is still blocked inside the store, donor KV and
    /// admission reservations remain held until publication completes, then
    /// release cleanly without double-publishing.
    func testPrefillCompletionEarlyPublicationDefersKVReleaseWhenRequestFinishesMidWrite()
        async throws
    {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        let (engine, backend) = engine(store)
        defer { gate.resume.signal() }
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }
        var request = CBv2Request(
            id: .init(91), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 3,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1091))
        request.terminalPrecedesCheckpointPublication = true
        let submitted = try engine.submitWithRetirement(request)
        let retired = observeRetirement(submitted.retirement)
        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "early publication blocked inside store")
        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 5)
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.tokens.count, 3)
        XCTAssertGreaterThan(backend.bytesReserved, 0, "KV stays live while early write runs")
        XCTAssertGreaterThan(
            engine.admissionForTesting.bytesReserved, 0,
            "admission reservation stays held while early write runs")
        let retiredEarly = await signalled(retired, within: 0.25)
        XCTAssertFalse(retiredEarly, "retirement waits for in-flight early publication")
        // Duplicate finish/cancel while early publication holds deferred
        // retirement must preserve the generation fence (ID cannot be reused yet).
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.finishRequest(request.id, reason: .cancelled)
        }
        XCTAssertThrowsError(
            try engine.submit(
                .init(
                    id: request.id, promptTokens: request.promptTokens, maxTokens: 1,
                    prefixCacheReceiptID: .init(2091))),
            "duplicate finish must not drop stream generation fence while early write runs")
        gate.resume.signal()
        let retiredAfter = await signalled(retired, within: 10)
        XCTAssertTrue(retiredAfter)
        XCTAssertEqual(store.saved.count, 1, "zero double-publish on retire")
        XCTAssertEqual(receipts.positions, [[chunk]])
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }

    /// When the engine is already draining (e.g., Autopilot unload), completing
    /// prefill skips early checkpoint publication so no extra publication work
    /// or GPU eval runs during drain.
    func testPrefillCompletionSkipsEarlyPublicationWhileDraining() async throws {
        let store = CompleteCheckpointFixtureStore()
        let (engine, backend) = engine(store)
        // Prompt has `2 * chunk + 1` tokens (3 prefill steps with chunk size
        // `chunk`). Suspend at step 2 so chunk 1 is finalized and staged while
        // the capture is still open, before step 3 confirms Token 1.
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = 2
        }
        let request = CBv2Request(
            id: .init(92), promptTokens: Array(repeating: 1, count: 2 * chunk + 1), maxTokens: 4,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1092))
        let stream = try engine.submit(request)
        let stagedFirstChunk = await cbv2SchedWait(timeoutSeconds: 5) {
            engine.loopForTesting.onEngineQueueSync {
                engine.loopForTesting.stepCount >= 2
                    && engine.completeCheckpointCapture?.hasCheckpoints(requestID: request.id)
                        == true
            }
        }
        XCTAssertTrue(stagedFirstChunk, "chunk 1 checkpoint should be staged before drain begins")

        let shutdownTask = Task { await engine.shutdown() }
        let enteredDrain = await cbv2SchedWait(timeoutSeconds: 5) {
            engine.loopForTesting.onEngineQueueSync { engine.loopForTesting.isDrainingForTesting }
        }
        XCTAssertTrue(enteredDrain)

        // Release step execution so the running request finishes prefill and
        // decodes to completion while draining.
        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.suspendStepExecutionAtCountForTesting = nil
        }
        let result = await cbv2SchedCollect(stream, timeoutSeconds: 8)
        await shutdownTask.value
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.tokens.count, 4)
        XCTAssertEqual(
            engine.loopForTesting.earlyPrefillPublicationCountForTesting, 0,
            "prefill completion must skip early publication while draining")
        XCTAssertTrue(store.saved.isEmpty)
        XCTAssertEqual(backend.bytesReserved, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
    }

    /// Regression test for `[CARBON-P1-1]`: if a decode step hits a paged write
    /// failure (`handlePagedWriteFailure`) while an early prefill-completion
    /// checkpoint export is actively reading donor KV pages, donor physical KV
    /// pages and admission reservations must stay retained until the export
    /// completes, then release cleanly with zero double-release or leak.
    func testPrefillCompletionEarlyPublicationRetainsPagedKVOnDecodeWriteFailure() async throws {
        let gate = CheckpointPublicationGate()
        let store = CompleteCheckpointFixtureStore(gate: gate)
        defer { gate.resume.signal() }

        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 64 << 20, maxPrefillChunk: chunk, nominalMaxSequenceLength: 512,
                segmentSizeBytes: 64 << 10, layerDTypes: [.bfloat16]))
        // Call 1: prefill chunk 1 (`chunk` tokens, stages checkpoint at `chunk`).
        // Call 2: prefill chunk 2 (1 token, `inFlight` when Call 3 chains).
        // Call 3: chained decode step 1 — allows `finalize(step 2)` to confirm
        // Token 1 and launch early publication (blocking inside `store`).
        // Call 4: decode step 2 — injects a paged KV dtype mismatch to trigger
        // `handlePagedWriteFailure` while early publication is blocked inside `store`.
        let model = PagedEarlyPublishFaultModel(failOnCall: 4)
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2GreedySampler(), schedulerConfig: scheduler,
            admissionConfig: .init(watermarkFraction: 0), completePrefixCache: store)
        let receipts = CompleteCheckpointReceiptLog()
        engine.setCompletePrefixPublicationHandler { receipts.append($0, $1) }

        var request = CBv2Request(
            id: .init(93), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 8,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1093))
        request.terminalPrecedesCheckpointPublication = true
        let submitted = try engine.submitWithRetirement(request)
        let retired = observeRetirement(submitted.retirement)

        let entered = await Task.detached { gate.waitUntilEntered() }.value
        XCTAssertTrue(entered, "early publication blocked inside store")

        let result = await cbv2SchedCollect(submitted.events, timeoutSeconds: 8)
        guard case .error(let message) = result.finishReason else {
            XCTFail(
                "expected paged write failure error, got \(String(describing: result.finishReason))"
            )
            gate.resume.signal()
            await engine.shutdown()
            return
        }
        XCTAssertTrue(
            message.contains("paged KV dtype mismatch"),
            "unexpected error reason: \(message)")

        // While the async checkpoint export is still blocked inside `store`,
        // donor paged KV pages and admission reservations MUST remain retained.
        let snapshot = engine.loopForTesting.onEngineQueueSync {
            (
                bytesReserved: backend.bytesReserved,
                bytesInUse: backend.bytesInUse,
                admissionReserved: engine.admissionForTesting.bytesReserved,
                writeFaulted: backend.pool.writeValidation.isFaulted
            )
        }
        XCTAssertGreaterThan(
            snapshot.bytesReserved, 0,
            "donor paged KV reservation must stay held until early export finishes")
        XCTAssertGreaterThan(
            snapshot.bytesInUse, 0,
            "donor physical KV pages must stay allocated while export reads them")
        XCTAssertGreaterThan(
            snapshot.admissionReserved, 0,
            "admission reservation must stay held while early export runs")
        XCTAssertFalse(snapshot.writeFaulted)
        let retiredEarly = await signalled(retired, within: 0.25)
        XCTAssertFalse(retiredEarly, "retirement waits for in-flight early publication")

        // Release the export gate: reading the retained pages succeeds and
        // releases donor KV, admission reservation, and stream ownership cleanly.
        gate.resume.signal()
        let retiredAfter = await signalled(retired, within: 10)
        XCTAssertTrue(retiredAfter)
        XCTAssertEqual(store.saved.count, 1)
        XCTAssertTrue(store.donationErrors.isEmpty, "export errors: \(store.donationErrors)")
        XCTAssertEqual(
            store.saved.first?.manifest.backendLayout,
            CBv2CompleteCheckpointManifest.pagedLayout)
        XCTAssertEqual(receipts.positions, [[chunk]])
        let afterRelease = engine.loopForTesting.onEngineQueueSync {
            (bytesReserved: backend.bytesReserved, bytesInUse: backend.bytesInUse)
        }
        XCTAssertEqual(afterRelease.bytesReserved, 0)
        XCTAssertEqual(afterRelease.bytesInUse, 0)
        store.finishPublicationCallbacks(engine: engine)
        XCTAssertEqual(engine.admissionForTesting.bytesReserved, 0)
        await engine.shutdown()
    }
}

private final class PagedEarlyPublishFaultModel:
    CBv2RecurrentSteppableModel, CBv2CompleteCheckpointKVTypeProviding, @unchecked Sendable
{
    var cbv2Capabilities: CBv2ModelCapabilities {
        var result = CBv2ModelCapabilities.initialRecurrentTarget
        result.supportsPagedKV = true
        result.supportsRecurrentCheckpointReuse = true
        return result
    }
    let cbv2CompleteCheckpointKVDTypes: [DType]? = [.bfloat16]
    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 1, 1], convDType: .float32,
            ssmShape: [1, 1, 1, 1], ssmDType: .float32)
    ])
    var recurrentStateSpec: CBv2RecurrentStateSpec? { spec }
    private let lock = NSLock()
    private var calls = 0
    private let failOnCall: Int

    init(failOnCall: Int) { self.failOnCall = failOnCall }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        preconditionFailure("explicit recurrent state is required")
    }

    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        let fail = lock.withLock {
            calls += 1
            return calls == failOnCall
        }
        let rows = tokens.dim(0)
        let length = tokens.dim(1)
        let q = MLXArray.ones([rows, 1, length, 64], dtype: .float32)
        let k = MLXArray.ones([rows, 1, length, 64], dtype: .bfloat16)
        let v = fail ? k.asType(.float32) : k
        for cache in caches {
            _ = cache.updateAndAttend(queries: q, keys: k, values: v, scale: 0.125, sinks: nil)
        }
        var logitsRows: [MLXArray] = []
        for (row, evaluation) in recurrentState.enumerated() {
            let previous =
                evaluation.inputState(modelLayerIndex: 0)?.ssm
                ?? MLXArray.zeros([1, 1, 1, 1])
            let value = previous.reshaped([]) + sum(tokens[row].asType(.float32))
            try! evaluation.stage(
                modelLayerIndex: 0, conv: value.reshaped([1, 1, 1]),
                ssm: value.reshaped([1, 1, 1, 1]))
            let target = value.asType(.int32) % 16
            let logits = MLX.where(MLXArray(Int32(0) ..< Int32(16)) .== target, 10, -10)
            logitsRows.append(broadcast(logits.reshaped([1, 1, 16]), to: [1, length, 16]))
        }
        return concatenated(logitsRows, axis: 0)
    }
}
