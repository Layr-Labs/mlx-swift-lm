import Foundation
import MLX
import MLXLLM
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

private final class T4MLXV2ZDRSharedMediaFixtureModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.supportsCausalMediaCheckpointReuse = true
        return capabilities
    }
}

final class T4MLXPrefixCacheV2ZDRParityTests: XCTestCase {
    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    override func setUp() {
        super.setUp()
        CBv2PrefixFeatureFlags.resetTestingOverrides()
    }

    override func tearDown() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        super.tearDown()
    }

    // MARK: Media key bounds

    func testMediaKeyBoundsFailClosedAtUInt32Max() {
        let digest = Data(repeating: 0xAB, count: 32)
        XCTAssertNotNil(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: 0))
        XCTAssertNotNil(
            CBv2PrefixMediaKey(
                identityDigest: digest, firstMediaToken: Int(UInt32.max)))
        XCTAssertNil(
            CBv2PrefixMediaKey(
                identityDigest: digest, firstMediaToken: Int(UInt32.max) + 1))
        XCTAssertNil(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: -1))
        XCTAssertNil(
            CBv2PrefixMediaKey(
                identityDigest: Data(count: 31), firstMediaToken: 0))
        XCTAssertNil(
            CBv2PrefixMediaKey(
                identityDigest: Data(count: 33), firstMediaToken: 0))
    }

    func testPrefixMediaBlockKeyRejectsOutOfBandRequestPositions() throws {
        let identity = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0xC1, count: 32))
        var request = CBv2Request(
            id: .init(1), promptTokens: [1, 2, 3, 4], maxTokens: 1, cacheSalt: "tenant",
            multimodal: .init(
                spans: [.init(tokenOffset: 1, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: identity)
        XCTAssertNotNil(request.prefixMediaBlockKey)
        request.positionState = CBv2PositionState(
            promptPositionIds: MLXArray.zeros([1, 1, 4], dtype: .int32), decodeDeltas: [0])
        XCTAssertNil(
            request.prefixMediaBlockKey,
            "request-level out-of-band positions keep media block keys cold")
    }

    // MARK: Tenant salt policy

    func testRequireTenantSaltRefusesBlankCacheSaltsAndLegacyAllowsThem() {
        let blanks: [String?] = [nil, "", " ", " \t\n "]

        func request(
            salt: String?, enabled: Bool = true, memoryOnly: Bool = false
        ) -> CBv2Request {
            CBv2Request(
                id: .init(1), promptTokens: [1, 2], maxTokens: 1, cacheSalt: salt,
                prefixCacheEnabled: enabled, memoryOnly: memoryOnly)
        }

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        for blank in blanks {
            XCTAssertFalse(
                request(salt: blank).allowsSharedPrefixCache,
                "requireTenantSalt must refuse \(String(describing: blank))")
        }
        XCTAssertTrue(
            request(salt: "tenant").allowsSharedPrefixCache,
            "an authenticated tenant salt remains allowed")
        XCTAssertFalse(
            request(salt: "tenant", memoryOnly: true).allowsSharedPrefixCache)
        XCTAssertFalse(
            request(salt: "tenant", enabled: false).allowsSharedPrefixCache)

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        for legacy in blanks {
            XCTAssertTrue(
                request(salt: legacy).allowsSharedPrefixCache,
                "default-off keeps legacy \(String(describing: legacy)) allowed")
        }
        XCTAssertFalse(
            request(salt: "tenant", memoryOnly: true).allowsSharedPrefixCache)
        XCTAssertFalse(
            request(salt: "tenant", enabled: false).allowsSharedPrefixCache)
    }

    // MARK: Hybrid bank helpers

    private func makeBank() -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: 1 << 20, maximumEntries: 4, maximumCheckpointsPerRequest: 2,
                modelID: "m", promptContractID: "t", buildID: "b"))
    }

    private func stageMedia(
        _ bank: CBv2HybridPrefixCache, id: UInt64, position: Int,
        identity: CBv2HybridPrefixIdentity, firstMedia: Int,
        layers: [Int: CBv2RecurrentLayerState]? = nil
    ) {
        let state: [Int: CBv2RecurrentLayerState] =
            layers
            ?? [
                0: .init(
                    conv: MLXArray.zeros([1, 2, 2]),
                    ssm: MLXArray.zeros([1, 1, 2, 2]))
            ]
        let roots = bank.capture(
            requestID: .init(id), position: position, chunkSize: 4, spec: spec,
            layers: state, mediaIdentity: identity, mediaTargetOnly: true,
            mediaSideStateRequired: false, mediaFirstTokenOffset: firstMedia)
        XCTAssertFalse(roots.isEmpty)
        asyncEval(roots)
    }

    private func publishMedia(
        _ bank: CBv2HybridPrefixCache, id: UInt64, tokens: [Int], salt: String?,
        kv: [(keys: MLXArray, values: MLXArray, offset: Int)]? = nil,
        shared: CBv2HybridSharedMediaPrefix? = nil
    ) async {
        var rows: [(keys: MLXArray, values: MLXArray, offset: Int)?] = []
        if let kv {
            for row in kv {
                rows.append((keys: row.keys, values: row.values, offset: row.offset))
            }
        } else {
            let row = MLXArray.zeros([1, 1, tokens.count, 2])
            rows = [(keys: row, values: row, offset: tokens.count)]
        }
        let roots = rows.flatMap { row -> [MLXArray] in
            guard let row else { return [] }
            return [row.keys, row.values]
        }
        asyncEval(roots)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            bank.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: salt,
                kv: rows, backingBytes: 256, sharedMediaPrefix: shared
            ) { done.resume() }
        }
    }

    // MARK: Shared media tenant binding

    func testSharedMediaPrefixTenantBindingAndDefaultMatchMediaIsolation() async throws {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x41, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x42, count: 32))
        let tokens = Array(0 ..< 14)
        let saltA = identityA.binding(cacheSalt: "tenant-a")
        let saltB = identityB.binding(cacheSalt: "tenant-a")
        let bank = makeBank()

        // Mismatched shared tenant-b publication must not expose the donor to
        // tenant-b lookups.
        stageMedia(bank, id: 1, position: 8, identity: identityA, firstMedia: 8)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: saltA,
            shared: CBv2HybridSharedMediaPrefix(cacheSalt: "tenant-b", through: 8))
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: 8))

        // Matching tenant-a publication is visible through tenant-a's shared
        // pre-media index.
        stageMedia(bank, id: 2, position: 8, identity: identityA, firstMedia: 8)
        await publishMedia(
            bank, id: 2, tokens: tokens, salt: saltA,
            shared: CBv2HybridSharedMediaPrefix(cacheSalt: "tenant-a", through: 8))
        let sharedHit = try XCTUnwrap(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-a", through: 8),
                mediaFirstTokenOffset: 8))
        XCTAssertEqual(sharedHit.checkpoint.position, 8)
        bank.endAdoption(pin: sharedHit.pin)

        // Cross-tenant lookup with another tenant salt never resolves the
        // tenant-a donor, even when the shared index is named explicitly.
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-a", through: 8),
                mediaFirstTokenOffset: 8))
        XCTAssertNil(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: 8))

        // A text request using the original tenant salt without matchMedia
        // must not reach the media checkpoint indexed under tenant-a's shared
        // scope.
        XCTAssertNil(
            bank.lookup(tokens: tokens, cacheSalt: "tenant-a", maximumChunkSize: 4))

        // Compatibility: the donor's own bound scope still resolves without
        // matchMedia.
        let boundHit = try XCTUnwrap(
            bank.lookup(tokens: tokens, cacheSalt: saltA, maximumChunkSize: 4))
        XCTAssertEqual(boundHit.checkpoint.position, 8)
        XCTAssertEqual(boundHit.checkpoint.mediaIdentity, identityA)
        bank.endAdoption(pin: boundHit.pin)

        bank.close()
        XCTAssertEqual(bank.stats.retainedBytes, 0)
    }

    func testRequireTenantSaltRejectsBlankSharedMediaPrefixPublicationAndLookup() async throws {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x51, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x52, count: 32))
        let tokens = Array(0 ..< 14)
        let blanks: [String?] = [nil, "", " ", "\n\t "]

        for blank in blanks {
            let saltA = identityA.binding(cacheSalt: blank)
            let saltB = identityB.binding(cacheSalt: blank)

            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
            let strictBank = makeBank()
            stageMedia(strictBank, id: 1, position: 8, identity: identityA, firstMedia: 8)
            await publishMedia(
                strictBank, id: 1, tokens: tokens, salt: saltA,
                shared: .init(cacheSalt: blank, through: 8))
            XCTAssertNil(
                strictBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8),
                "blank shared tenant scope must not be indexed under requireTenantSalt")
            strictBank.close()
            XCTAssertEqual(strictBank.stats.retainedBytes, 0)

            // Default off keeps the legacy blank-scope behavior; turning the
            // flag on must then refuse the lookup even though the donor index
            // already exists.
            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
            let legacyBank = makeBank()
            stageMedia(legacyBank, id: 1, position: 8, identity: identityA, firstMedia: 8)
            await publishMedia(
                legacyBank, id: 1, tokens: tokens, salt: saltA,
                shared: .init(cacheSalt: blank, through: 8))
            let legacyHit = try XCTUnwrap(
                legacyBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8),
                "legacy blank shared scope must stay unchanged while the flag is off")
            XCTAssertEqual(legacyHit.checkpoint.position, 8)
            legacyBank.endAdoption(pin: legacyHit.pin)

            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
            XCTAssertNil(
                legacyBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8),
                "requireTenantSalt must refuse an already-indexed blank shared scope")
            legacyBank.close()
            XCTAssertEqual(legacyBank.stats.retainedBytes, 0)
        }
    }

    // MARK: Shared pre-media restore parity

    func testSharedPreMediaRestoreReturnsExactDonorKVAndRecurrentState() async throws {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x61, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x62, count: 32))
        let donorFirstMedia = 12
        let requestFirstMedia = 10
        let checkpointPosition = 8
        let tokensA = Array(0 ..< 14)
        let tokensB = Array(0 ..< checkpointPosition) + [100, 101, 102, 103, 104, 105]
        let saltA = identityA.binding(cacheSalt: "tenant-a")
        let saltB = identityB.binding(cacheSalt: "tenant-a")
        let sharedA = CBv2HybridSharedMediaPrefix(cacheSalt: "tenant-a", through: 8)

        let donorConvValues: [Float] = [3, -2, 7.5, 11]
        let donorSSMValues: [Float] = [0.5, -1.25, 4, 9]
        let donorConv = MLXArray(donorConvValues).reshaped([1, 2, 2])
        let donorSSM = MLXArray(donorSSMValues).reshaped([1, 1, 2, 2])
        let donorKeysFlat = (0 ..< (tokensA.count * 2)).map { Float($0) + 100 }
        let donorValuesFlat = (0 ..< (tokensA.count * 2)).map { Float($0) * 2 + 500 }
        let keys = MLXArray(donorKeysFlat).reshaped([1, 1, tokensA.count, 2])
        let values = MLXArray(donorValuesFlat).reshaped([1, 1, tokensA.count, 2])
        asyncEval([donorConv, donorSSM, keys, values])

        let bank = makeBank()
        stageMedia(
            bank, id: 1, position: checkpointPosition, identity: identityA,
            firstMedia: donorFirstMedia,
            layers: [0: .init(conv: donorConv, ssm: donorSSM)])
        await publishMedia(
            bank, id: 1, tokens: tokensA, salt: saltA,
            kv: [(keys: keys, values: values, offset: tokensA.count)], shared: sharedA)

        let hit = try XCTUnwrap(
            bank.lookup(
                tokens: tokensB, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia))
        XCTAssertEqual(hit.checkpoint.position, checkpointPosition)
        XCTAssertEqual(hit.checkpoint.mediaIdentity, identityA)
        XCTAssertTrue(hit.checkpoint.mediaTargetOnly)
        XCTAssertLessThanOrEqual(hit.checkpoint.position, donorFirstMedia)
        XCTAssertLessThanOrEqual(hit.checkpoint.position, requestFirstMedia)
        XCTAssertLessThan(hit.checkpoint.position, donorFirstMedia)
        XCTAssertLessThan(hit.checkpoint.position, requestFirstMedia)

        let row = try XCTUnwrap(hit.kvPrefix[0])
        XCTAssertEqual(row.offset, checkpointPosition)
        XCTAssertEqual(row.keys.shape, [1, 1, checkpointPosition, 2])
        XCTAssertEqual(row.values.shape, [1, 1, checkpointPosition, 2])
        XCTAssertEqual(
            row.keys.asArray(Float.self),
            Array(donorKeysFlat.prefix(checkpointPosition * 2)))
        XCTAssertEqual(
            row.values.asArray(Float.self),
            Array(donorValuesFlat.prefix(checkpointPosition * 2)))
        let layer = try XCTUnwrap(hit.checkpoint.layers[0])
        XCTAssertEqual(
            try XCTUnwrap(layer.conv).asArray(Float.self), donorConvValues)
        XCTAssertEqual(
            try XCTUnwrap(layer.ssm).asArray(Float.self), donorSSMValues)
        bank.endAdoption(pin: hit.pin)

        // A different suffix after the exact pre-media prefix still matches
        // the same checkpoint; editing inside the prefix never does.
        let differentSuffix = Array(0 ..< checkpointPosition) + [900, 901, 902, 903, 904, 905]
        let suffixHit = try XCTUnwrap(
            bank.lookup(
                tokens: differentSuffix, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia))
        XCTAssertEqual(suffixHit.checkpoint.position, checkpointPosition)
        bank.endAdoption(pin: suffixHit.pin)
        var editedPrefix = tokensB
        editedPrefix[checkpointPosition - 1] = 999
        XCTAssertNil(
            bank.lookup(
                tokens: editedPrefix, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia))

        // Text requests, other tenants, and requests whose media starts before
        // the checkpoint never see the shared pre-media state.
        XCTAssertNil(
            bank.lookup(tokens: tokensB, cacheSalt: "tenant-a", maximumChunkSize: 4))
        XCTAssertNil(
            bank.lookup(
                tokens: tokensB, cacheSalt: "tenant-a", maximumChunkSize: 4,
                matchMedia: true, sharedMediaPrefix: sharedA, mediaFirstTokenOffset: nil))
        XCTAssertNil(
            bank.lookup(
                tokens: tokensB, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: requestFirstMedia))
        XCTAssertNil(
            bank.lookup(
                tokens: tokensB, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true, sharedMediaPrefix: sharedA,
                mediaFirstTokenOffset: requestFirstMedia))
        XCTAssertNil(
            bank.lookup(
                tokens: tokensB, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: checkpointPosition - 1))

        bank.close()
        XCTAssertEqual(bank.stats.retainedBytes, 0)
    }

    // MARK: Engine-level ZDR matrix

    private func makeHybridEngine(
        _ model: CompleteCheckpointFixtureModel
    ) -> (EngineV2, CBv2ContiguousKVBackend) {
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
                modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build"))
        return (engine, backend)
    }

    func testEngineSharedMediaMemoryOnlyNeverHitsSharedPreMediaCheckpoint() async throws {
        CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        let model = T4MLXV2ZDRSharedMediaFixtureModel()
        let (engine, _) = makeHybridEngine(model)
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let spec = try XCTUnwrap(model.recurrentStateSpec)
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x71, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x72, count: 32))
        let tokens = Array(0 ..< 14)
        let roots = bank.capture(
            requestID: .init(1), position: 8, chunkSize: 4, spec: spec,
            layers: [
                0: .init(
                    conv: MLXArray.zeros([1, 1, 1]),
                    ssm: MLXArray.zeros([1, 1, 1, 1]))
            ],
            mediaIdentity: identityA, mediaTargetOnly: true,
            mediaSideStateRequired: false, mediaFirstTokenOffset: 8)
        XCTAssertFalse(roots.isEmpty)
        asyncEval(roots)
        let row = MLXArray.zeros([1, 1, tokens.count, 1])
        asyncEval(row)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: identityA.binding(cacheSalt: "tenant"),
            kv: [(keys: row, values: row, offset: tokens.count)],
            shared: CBv2HybridSharedMediaPrefix(cacheSalt: "tenant", through: 8))

        let mediaRequest = CBv2Request(
            id: .init(2), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            multimodal: .init(
                spans: [.init(tokenOffset: 8, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: identityB)
        let normalLookup = engine.hybridPrefixLookup(for: mediaRequest, cache: bank)
        XCTAssertEqual(normalLookup.matchedTokens, 8)
        XCTAssertNotNil(normalLookup.adoption)
        if let pin = normalLookup.adoption?.hybridPin { bank.endAdoption(pin: pin) }

        var memoryOnly = mediaRequest
        memoryOnly.memoryOnly = true
        memoryOnly.prefixCacheEnabled = true
        let statsBefore = bank.stats
        let memoryLookup = engine.hybridPrefixLookup(for: memoryOnly, cache: bank)
        XCTAssertEqual(memoryLookup.outcome, .skippedPolicy)
        XCTAssertNil(memoryLookup.adoption)
        XCTAssertEqual(memoryLookup.matchedTokens, 0)
        XCTAssertNil(
            engine.residentPrefixCandidate(for: memoryOnly),
            "memory_only media request must never probe the shared pre-media bank entry")
        XCTAssertEqual(bank.stats, statsBefore)
        await engine.shutdown()
    }

    func testEngineRequireTenantSaltBlankSaltsSkipPolicyAndPublish() async throws {
        let prompt = (0 ..< (chunk + 5)).map { ($0 * 5) % 7 + 1 }

        let (baselineEngine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        let baseline = await cbv2SchedCollect(
            try baselineEngine.submit(
                CBv2Request(
                    id: .init(1), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheEnabled: false)))
        XCTAssertEqual(baseline.finishReason, .length)
        await baselineEngine.shutdown()

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        guard let bank = engine.hybridPrefixCache else {
            XCTFail("expected hybrid prefix cache")
            await engine.shutdown()
            return
        }
        let blanks: [String?] = [nil, "", " ", " \t\n "]
        for (index, blank) in blanks.enumerated() {
            let request = CBv2Request(
                id: .init(UInt64(10 + index)), promptTokens: prompt, maxTokens: 2,
                cacheSalt: blank, prefixCacheEnabled: true)
            XCTAssertNil(
                engine.residentPrefixCandidate(for: request),
                "blank-salt request \(index) must have no hybrid candidate")
            let result = await cbv2SchedCollect(try engine.submit(request))
            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(result.tokens, baseline.tokens)
            let usage = try XCTUnwrap(result.usage)
            XCTAssertEqual(usage.prefixCacheOutcome, .skippedPolicy)
            XCTAssertEqual(usage.prefixCacheHitTokens, 0)
            XCTAssertEqual(usage.prefixCacheMatchedTokens, 0)
            XCTAssertEqual(usage.prefixCachePrefillTokensSaved, 0)
            XCTAssertNil(usage.prefixCacheTier)
        }
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(bank.stats.entries, 0)
        XCTAssertEqual(bank.stats.checkpoints, 0)
        XCTAssertEqual(bank.stats.retainedBytes, 0)
        await engine.shutdown()
    }

    private func makePagedBackendAndRow(
        tokens: Int
    ) throws -> (PagedKVBackend, [CBv2SequenceKV?]) {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: PagedKVPoolConfig(
                pageSize: 8, capacityBytes: 512 << 10, maxPrefillChunk: 8,
                nominalMaxSequenceLength: 128, maxBufferLength: Int.max),
            residentPrefixCache: CBv2PagedPrefixCacheConfig(
                blockSize: 16, promptContractID: "t4-v2-zdr-paged", scopeID: "tenant"))
        try backend.pool.reserve(
            backend.pageNeeds(layerKinds: backend.layerKinds, maxLength: 128))
        let row = PagedSequenceKV(
            pool: backend.pool, kind: kind, groupKey: backend.pool.groupKey(forLayer: 0),
            maxLength: 128,
            reservedPages: PagedKVPool.pageDemand(
                kind: kind, maxLength: 128, config: backend.pool.config))
        for _ in 0 ..< tokens {
            _ = row.prepareDecodeWrite()
        }
        return (backend, [row])
    }

    func testPagedResidentMemoryOnlyRefusedWithSharedMediaFlags() async throws {
        CBv2PrefixFeatureFlags.setTestingOverride(.mediaBlockKeys, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        let tokenCount = 79
        let (backend, state) = try makePagedBackendAndRow(tokens: tokenCount)
        defer { backend.release(state) }
        let kind = try XCTUnwrap(backend.layerKinds.first)
        let model = TinyTestModel.make(seed: 0x7A7A, headDim: 64, fullAttentionOnly: true)
        let engine = EngineV2(
            model: model, layerKinds: [kind], backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: [kind]),
            schedulerConfig: CBv2SchedulerConfig(
                maxBatchedTokensPerStep: 8, prefillChunkSize: 8, maxWaiting: 4,
                enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0))
        let digest = Data(repeating: 0xA7, count: 32)
        let mediaKey = try XCTUnwrap(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: 40))
        let probe = try XCTUnwrap(
            backend.preparePrefixProbe(
                tokens: Array(0 ..< tokenCount), cacheSalt: "tenant", mediaKey: mediaKey))
        XCTAssertEqual(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probe.chainHashes, blockIndices: 0 ..< 4), 4)
        let normal = CBv2Request(
            id: .init(1), promptTokens: Array(0 ..< tokenCount), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheEnabled: true,
            multimodal: .init(
                spans: [.init(tokenOffset: 40, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: try CBv2HybridPrefixIdentity(digest: digest))
        XCTAssertEqual(
            engine.residentPrefixCandidate(for: normal)?.matchedTokens ?? 0, 64,
            "media block keys must be visible to ordinary requests")
        var memoryOnly = normal
        memoryOnly.memoryOnly = true
        memoryOnly.prefixCacheEnabled = true
        XCTAssertNil(
            engine.residentPrefixCandidate(for: memoryOnly),
            "memory_only must stay excluded even with media and shared-media flags on")
        await engine.shutdown()
    }

    func testDiffusionGemmaBlankTenantScopeRefused() throws {
        let cache = DiffusionGemmaResidentPrefixCache(
            configuration: try DiffusionGemmaResidentPrefixConfiguration(
                maximumBytes: 1 << 20, artifactIdentity: "generated",
                templateIdentity: "fixture", numericalProfile: "native-sdpa"),
            chunkSize: 32)
        let blanks: [String?] = [nil, "", "   ", "\n\t "]
        for (index, blank) in blanks.enumerated() {
            let request = CBv2Request(
                id: .init(UInt64(1 + index)), promptTokens: [2, 3, 4], maxTokens: 4,
                cacheSalt: blank, prefixCacheEnabled: true)
            XCTAssertNil(
                try cache.identity(for: request),
                "blank tenant scope must not enter DiffusionGemma's resident cache")
        }
        let normal = CBv2Request(
            id: .init(9), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        XCTAssertNotNil(try cache.identity(for: normal))

        let textConfig = try DiffusionGemmaPagedStateTests().configuration()
        let policy = DiffusionGemmaEnginePolicy(
            configuration: textConfig,
            generation: try .init(maxNewTokens: 4, eosTokenIds: []), eos: [], itemBytes: 4,
            canvasLength: 4, prefillChunkSize: 32, supportsMedia: false,
            prefixRestoreBudget: 1 << 20, pagedMemory: nil)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        let disabled = CBv2Request(
            id: .init(10), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: false)
        let tenant = CBv2Request(
            id: .init(11), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        XCTAssertGreaterThan(
            try policy.reservation(tenant), try policy.reservation(disabled))
        for (index, blank) in blanks.enumerated() {
            let request = CBv2Request(
                id: .init(UInt64(20 + index)), promptTokens: [2, 3, 4], maxTokens: 4,
                cacheSalt: blank, prefixCacheEnabled: true)
            XCTAssertFalse(request.allowsSharedPrefixCache)
            XCTAssertEqual(
                try policy.reservation(request), try policy.reservation(disabled),
                "blank tenant scope must not admit DiffusionGemma's restore budget")
        }
    }
}
