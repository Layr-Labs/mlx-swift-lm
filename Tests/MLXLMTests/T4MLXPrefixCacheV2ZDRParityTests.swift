import Foundation
import MLX
import MLXLLM
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

private final class T4MLXV2ZDRSharedMediaFixtureModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.supportsCausalMediaCheckpointReuse = true
        return capabilities
    }
}

extension T4MLXPrefixCacheV2Tests {
    private var spec: CBv2RecurrentStateSpec {
        CBv2RecurrentStateSpec(layers: [
            .init(
                modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
                ssmShape: [1, 1, 2, 2], ssmDType: .float32)
        ])
    }

    // MARK: Media key bounds

    @Test func testMediaKeyBoundsFailClosedAtUInt32Max() {
        let digest = Data(repeating: 0xAB, count: 32)
        #expect(CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: 0) != nil)
        #expect(
            CBv2PrefixMediaKey(
                identityDigest: digest, firstMediaToken: Int(UInt32.max)) != nil)
        #expect(
            CBv2PrefixMediaKey(
                identityDigest: digest, firstMediaToken: Int(UInt32.max) + 1) == nil)
        #expect(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: -1) == nil)
        #expect(
            CBv2PrefixMediaKey(identityDigest: Data(count: 31), firstMediaToken: 0) == nil)
        #expect(
            CBv2PrefixMediaKey(identityDigest: Data(count: 33), firstMediaToken: 0) == nil)
    }

    @Test func testPrefixMediaBlockKeyRejectsOutOfBandRequestPositions() throws {
        let identity = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0xC1, count: 32))
        var request = CBv2Request(
            id: .init(1), promptTokens: [1, 2, 3, 4], maxTokens: 1, cacheSalt: "tenant",
            multimodal: .init(
                spans: [.init(tokenOffset: 1, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: identity)
        #expect(request.prefixMediaBlockKey != nil)
        request.positionState = CBv2PositionState(
            promptPositionIds: MLXArray.zeros([1, 1, 4], dtype: .int32), decodeDeltas: [0])
        #expect(
            request.prefixMediaBlockKey == nil,
            "request-level out-of-band positions keep media block keys cold")
    }

    // MARK: Tenant salt policy

    @Test func testRequireTenantSaltRefusesBlankCacheSaltsAndLegacyAllowsThem() {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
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
            #expect(
                !request(salt: blank).allowsSharedPrefixCache,
                "requireTenantSalt must refuse \(String(describing: blank))")
        }
        #expect(request(salt: "tenant").allowsSharedPrefixCache)
        #expect(!request(salt: "tenant", memoryOnly: true).allowsSharedPrefixCache)
        #expect(!request(salt: "tenant", enabled: false).allowsSharedPrefixCache)

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        for legacy in blanks {
            #expect(
                request(salt: legacy).allowsSharedPrefixCache,
                "default-off keeps legacy \(String(describing: legacy)) allowed")
        }
        #expect(!request(salt: "tenant", memoryOnly: true).allowsSharedPrefixCache)
        #expect(!request(salt: "tenant", enabled: false).allowsSharedPrefixCache)
    }

    // MARK: Hybrid bank helpers

    private func makeBank(maximumEntries: Int = 4) -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: 1 << 20, maximumEntries: maximumEntries,
                maximumCheckpointsPerRequest: 2, modelID: "m", promptContractID: "t",
                buildID: "b"))
    }

    private func stageMedia(
        _ bank: CBv2HybridPrefixCache, id: UInt64, position: Int,
        identity: CBv2HybridPrefixIdentity, firstMedia: Int,
        layers: [Int: CBv2RecurrentLayerState]? = nil
    ) throws {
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
        try #require(!roots.isEmpty, "media capture must produce evaluation roots")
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

    @Test func testSharedMediaPrefixTenantBindingAndDefaultMatchMediaIsolation() async throws {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x41, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x42, count: 32))
        let tokens = Array(0 ..< 14)
        let saltA = identityA.binding(cacheSalt: "tenant-a")
        let saltB = identityB.binding(cacheSalt: "tenant-a")
        let bank = makeBank()

        // Mismatched shared tenant-b publication must not expose the donor to
        // tenant-b lookups; candidate probes the index directly so deleting
        // the publish-side guard fails this assertion.
        try stageMedia(bank, id: 1, position: 8, identity: identityA, firstMedia: 8)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: saltA,
            shared: .init(cacheSalt: "tenant-b", through: 8))
        #expect(
            bank.candidate(
                tokens: tokens, cacheSalt: "tenant-b", maximumChunkSize: 4,
                mediaIdentity: identityA, mediaTargetOnly: true) == nil)
        #expect(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: 8) == nil)

        // Matching tenant-a publication is visible through tenant-a's shared
        // pre-media index.
        try stageMedia(bank, id: 2, position: 8, identity: identityA, firstMedia: 8)
        await publishMedia(
            bank, id: 2, tokens: tokens, salt: saltA,
            shared: .init(cacheSalt: "tenant-a", through: 8))
        let sharedHit = try #require(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-a", through: 8),
                mediaFirstTokenOffset: 8))
        #expect(sharedHit.checkpoint.position == 8)
        bank.endAdoption(pin: sharedHit.pin)

        // Cross-tenant lookup with another tenant salt never resolves the
        // tenant-a donor, even when the shared index is named explicitly.
        #expect(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-a", through: 8),
                mediaFirstTokenOffset: 8) == nil)
        #expect(
            bank.lookup(
                tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: 8) == nil)

        // A text request using the original tenant salt without matchMedia
        // must not reach the media checkpoint indexed under tenant-a's shared
        // scope.
        #expect(bank.lookup(tokens: tokens, cacheSalt: "tenant-a", maximumChunkSize: 4) == nil)

        // Compatibility: the donor's own bound scope still resolves without
        // matchMedia.
        let boundHit = try #require(
            bank.lookup(tokens: tokens, cacheSalt: saltA, maximumChunkSize: 4))
        #expect(boundHit.checkpoint.position == 8)
        #expect(boundHit.checkpoint.mediaIdentity == identityA)
        bank.endAdoption(pin: boundHit.pin)

        bank.close()
        #expect(bank.stats.retainedBytes == 0)
    }

    @Test func testRequireTenantSaltRejectsBlankSharedMediaPrefixPublicationAndLookup() async throws
    {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x51, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x52, count: 32))
        let tokens = Array(0 ..< 14)
        let blanks: [String?] = [nil, "", " ", "\n\t "]
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }

        for blank in blanks {
            let saltA = identityA.binding(cacheSalt: blank)
            let saltB = identityB.binding(cacheSalt: blank)

            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
            let strictBank = makeBank()
            try stageMedia(strictBank, id: 1, position: 8, identity: identityA, firstMedia: 8)
            await publishMedia(
                strictBank, id: 1, tokens: tokens, salt: saltA,
                shared: .init(cacheSalt: blank, through: 8))
            // Candidate reads the shared index directly: if the publish guard
            // were removed, the blank shared scope would contain the entry.
            #expect(
                strictBank.candidate(
                    tokens: tokens, cacheSalt: blank, maximumChunkSize: 4,
                    mediaIdentity: identityA, mediaTargetOnly: true) == nil,
                "blank shared scope must not be indexed under requireTenantSalt")
            #expect(
                strictBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8) == nil,
                "blank shared tenant scope must not be indexed under requireTenantSalt")
            strictBank.close()
            #expect(strictBank.stats.retainedBytes == 0)

            // Default off keeps the legacy blank-scope behavior; turning the
            // flag on must then refuse the lookup even though the donor index
            // already exists.
            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
            let legacyBank = makeBank()
            try stageMedia(legacyBank, id: 1, position: 8, identity: identityA, firstMedia: 8)
            await publishMedia(
                legacyBank, id: 1, tokens: tokens, salt: saltA,
                shared: .init(cacheSalt: blank, through: 8))
            let legacyHit = try #require(
                legacyBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8),
                "legacy blank shared scope must stay unchanged while the flag is off")
            #expect(legacyHit.checkpoint.position == 8)
            legacyBank.endAdoption(pin: legacyHit.pin)

            CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
            #expect(
                legacyBank.lookup(
                    tokens: tokens, cacheSalt: saltB, maximumChunkSize: 4,
                    mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                    sharedMediaPrefix: .init(cacheSalt: blank, through: 8),
                    mediaFirstTokenOffset: 8) == nil,
                "requireTenantSalt must refuse an already-indexed blank shared scope")
            legacyBank.close()
            #expect(legacyBank.stats.retainedBytes == 0)
        }
    }

    // MARK: Inherited foreign-media pre-image reuse

    @Test func testInheritedForeignMediaPreMediaCheckpointIsRestampedAndReusedAfterDonorEviction()
        async throws
    {
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x71, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x72, count: 32))
        let identityC = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x73, count: 32))
        let tokens = Array(0 ..< 14)
        let bank = makeBank(maximumEntries: 1)
        let sharedA = CBv2HybridSharedMediaPrefix(
            cacheSalt: "tenant", through: 12, mediaIdentity: identityA)

        // Donor A publishes a pre-media checkpoint at 8 (first media token 12).
        try stageMedia(bank, id: 1, position: 8, identity: identityA, firstMedia: 12)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: identityA.binding(cacheSalt: "tenant"),
            shared: sharedA)

        // Requester B (identityB, first media token 10) adopts A's pre-media
        // checkpoint through the shared tenant index.
        let sharedB = CBv2HybridSharedMediaPrefix(
            cacheSalt: "tenant", through: 10, mediaIdentity: identityB)
        let adopted = try #require(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true, sharedMediaPrefix: sharedB, mediaFirstTokenOffset: 10))
        #expect(adopted.checkpoint.position == 8)
        #expect(adopted.checkpoint.mediaIdentity == identityA)
        bank.inheritCheckpoint(
            pin: adopted.pin, checkpoint: adopted.checkpoint, requestID: .init(2))
        bank.endAdoption(pin: adopted.pin)

        // Publishing B under its own scope evicts the unpinned donor A entry
        // (maximumEntries 1) and restamps the inherited pre-media checkpoint
        // into B's scope and target-only media identity.
        await publishMedia(
            bank, id: 2, tokens: tokens, salt: identityB.binding(cacheSalt: "tenant"),
            shared: sharedB)
        #expect(bank.stats.entries == 1)
        #expect(
            bank.candidate(
                tokens: tokens, cacheSalt: identityA.binding(cacheSalt: "tenant"),
                maximumChunkSize: 4, mediaIdentity: identityA, mediaTargetOnly: true) == nil,
            "donor A entry must be evicted")

        // B2 reuses the restamped checkpoint in B's own bound scope.
        let b2 = try #require(
            bank.lookup(
                tokens: tokens, cacheSalt: identityB.binding(cacheSalt: "tenant"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true, sharedMediaPrefix: sharedB, mediaFirstTokenOffset: 10))
        #expect(b2.checkpoint.position == 8)
        #expect(b2.checkpoint.mediaIdentity == identityB)
        #expect(b2.checkpoint.mediaFirstTokenOffset == 10)
        bank.endAdoption(pin: b2.pin)

        // A third same-tenant identity C still shares B's pre-media checkpoint.
        let c = try #require(
            bank.lookup(
                tokens: tokens, cacheSalt: identityC.binding(cacheSalt: "tenant"),
                maximumChunkSize: 4, mediaIdentity: identityC, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(
                    cacheSalt: "tenant", through: 10, mediaIdentity: identityC),
                mediaFirstTokenOffset: 10))
        #expect(c.checkpoint.position == 8)
        bank.endAdoption(pin: c.pin)

        bank.close()
        #expect(bank.stats.retainedBytes == 0)
    }

    // MARK: Shared pre-media restore parity

    @Test func testSharedPreMediaRestoreReturnsExactDonorKVAndRecurrentState() async throws {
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
        try stageMedia(
            bank, id: 1, position: checkpointPosition, identity: identityA,
            firstMedia: donorFirstMedia,
            layers: [0: .init(conv: donorConv, ssm: donorSSM)])
        await publishMedia(
            bank, id: 1, tokens: tokensA, salt: saltA,
            kv: [(keys: keys, values: values, offset: tokensA.count)], shared: sharedA)

        let hit = try #require(
            bank.lookup(
                tokens: tokensB, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia))
        #expect(hit.checkpoint.position == checkpointPosition)
        #expect(hit.checkpoint.mediaIdentity == identityA)
        #expect(hit.checkpoint.mediaTargetOnly)
        #expect(hit.checkpoint.position <= donorFirstMedia)
        #expect(hit.checkpoint.position <= requestFirstMedia)
        #expect(hit.checkpoint.position < donorFirstMedia)
        #expect(hit.checkpoint.position < requestFirstMedia)

        let row = try #require(hit.kvPrefix[0])
        #expect(row.offset == checkpointPosition)
        #expect(row.keys.shape == [1, 1, checkpointPosition, 2])
        #expect(row.values.shape == [1, 1, checkpointPosition, 2])
        #expect(row.keys.asArray(Float.self) == Array(donorKeysFlat.prefix(checkpointPosition * 2)))
        #expect(
            row.values.asArray(Float.self) == Array(donorValuesFlat.prefix(checkpointPosition * 2)))
        let layer = try #require(hit.checkpoint.layers[0])
        let restoredConv = try #require(layer.conv)
        let restoredSSM = try #require(layer.ssm)
        #expect(restoredConv.asArray(Float.self) == donorConvValues)
        #expect(restoredSSM.asArray(Float.self) == donorSSMValues)
        bank.endAdoption(pin: hit.pin)

        // A different suffix after the exact pre-media prefix still matches
        // the same checkpoint; editing inside the prefix never does.
        let differentSuffix = Array(0 ..< checkpointPosition) + [900, 901, 902, 903, 904, 905]
        let suffixHit = try #require(
            bank.lookup(
                tokens: differentSuffix, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia))
        #expect(suffixHit.checkpoint.position == checkpointPosition)
        bank.endAdoption(pin: suffixHit.pin)
        var editedPrefix = tokensB
        editedPrefix[checkpointPosition - 1] = 999
        #expect(
            bank.lookup(
                tokens: editedPrefix, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: requestFirstMedia) == nil)

        // Text requests, other tenants, and requests whose media starts before
        // the checkpoint never see the shared pre-media state.
        #expect(bank.lookup(tokens: tokensB, cacheSalt: "tenant-a", maximumChunkSize: 4) == nil)
        #expect(
            bank.lookup(
                tokens: tokensB, cacheSalt: "tenant-a", maximumChunkSize: 4,
                matchMedia: true, sharedMediaPrefix: sharedA, mediaFirstTokenOffset: nil) == nil)
        #expect(
            bank.lookup(
                tokens: tokensB, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true,
                sharedMediaPrefix: .init(cacheSalt: "tenant-b", through: 8),
                mediaFirstTokenOffset: requestFirstMedia) == nil)
        #expect(
            bank.lookup(
                tokens: tokensB, cacheSalt: identityB.binding(cacheSalt: "tenant-b"),
                maximumChunkSize: 4, mediaIdentity: identityB, mediaTargetOnly: true,
                matchMedia: true, sharedMediaPrefix: sharedA,
                mediaFirstTokenOffset: requestFirstMedia) == nil)
        #expect(
            bank.lookup(
                tokens: tokensB, cacheSalt: saltB, maximumChunkSize: 4,
                mediaIdentity: identityB, mediaTargetOnly: true, matchMedia: true,
                sharedMediaPrefix: sharedA, mediaFirstTokenOffset: checkpointPosition - 1) == nil)

        bank.close()
        #expect(bank.stats.retainedBytes == 0)
    }

    // MARK: Engine-level ZDR matrix

    private func makeHybridEngine(
        _ model: CompleteCheckpointFixtureModel,
        layerKinds: [CBv2LayerKind]? = nil
    ) -> (EngineV2, CBv2ContiguousKVBackend) {
        let kinds =
            layerKinds
            ?? [
                CBv2LayerKind(
                    attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1,
                    modelLayerIndex: 1)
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

    @Test func testEngineSharedMediaMemoryOnlyNeverHitsSharedPreMediaCheckpoint() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        let model = T4MLXV2ZDRSharedMediaFixtureModel()
        let (engine, _) = makeHybridEngine(model)
        let bank = try #require(engine.hybridPrefixCache)
        let modelSpec = try #require(model.recurrentStateSpec)
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x71, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x72, count: 32))
        let tokens = Array(0 ..< 14)
        let roots = bank.capture(
            requestID: .init(1), position: 8, chunkSize: 4, spec: modelSpec,
            layers: [
                0: .init(
                    conv: MLXArray.zeros([1, 1, 1]),
                    ssm: MLXArray.zeros([1, 1, 1, 1]))
            ],
            mediaIdentity: identityA, mediaTargetOnly: true,
            mediaSideStateRequired: false, mediaFirstTokenOffset: 8)
        try #require(!roots.isEmpty)
        asyncEval(roots)
        let row = MLXArray.zeros([1, 1, tokens.count, 1])
        asyncEval(row)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: identityA.binding(cacheSalt: "tenant"),
            kv: [(keys: row, values: row, offset: tokens.count)],
            shared: .init(cacheSalt: "tenant", through: 8, mediaIdentity: identityA))

        let mediaRequest = CBv2Request(
            id: .init(2), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            multimodal: .init(
                spans: [.init(tokenOffset: 8, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: identityB)
        let normalLookup = engine.hybridPrefixLookup(for: mediaRequest, cache: bank)
        #expect(normalLookup.matchedTokens == 8)
        #expect(normalLookup.adoption != nil)
        if let pin = normalLookup.adoption?.hybridPin { bank.endAdoption(pin: pin) }

        var memoryOnly = mediaRequest
        memoryOnly.memoryOnly = true
        memoryOnly.prefixCacheEnabled = true
        let statsBefore = bank.stats
        let memoryLookup = engine.hybridPrefixLookup(for: memoryOnly, cache: bank)
        #expect(memoryLookup.outcome == .skippedPolicy)
        #expect(memoryLookup.adoption == nil)
        #expect(memoryLookup.matchedTokens == 0)
        #expect(
            engine.residentPrefixCandidate(for: memoryOnly) == nil,
            "memory_only media request must never probe the shared pre-media bank entry")
        #expect(bank.stats == statsBefore)
        await engine.shutdown()
    }

    @Test func testSharedMediaPrefixRequiresCausalNoPositionQualification() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, false)
        let model = T4MLXV2ZDRSharedMediaFixtureModel()
        let qsaKinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1,
                modelLayerIndex: 1, qwen4IndexerCompressRatio: 4)
        ]
        let (engine, _) = makeHybridEngine(model, layerKinds: qsaKinds)
        let bank = try #require(engine.hybridPrefixCache)
        let modelSpec = try #require(model.recurrentStateSpec)
        let identityA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x81, count: 32))
        let identityB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x82, count: 32))
        let tokens = Array(0 ..< 14)
        let roots = bank.capture(
            requestID: .init(1), position: 8, chunkSize: 4, spec: modelSpec,
            layers: [
                0: .init(
                    conv: MLXArray.zeros([1, 1, 1]),
                    ssm: MLXArray.zeros([1, 1, 1, 1]))
            ],
            mediaIdentity: identityA, mediaTargetOnly: true,
            mediaSideStateRequired: false, mediaFirstTokenOffset: 12)
        try #require(!roots.isEmpty)
        asyncEval(roots)
        let row = MLXArray.zeros([1, 1, tokens.count, 1])
        asyncEval(row)
        await publishMedia(
            bank, id: 1, tokens: tokens, salt: identityA.binding(cacheSalt: "tenant"),
            kv: [(keys: row, values: row, offset: tokens.count)],
            shared: .init(cacheSalt: "tenant", through: 12, mediaIdentity: identityA))

        var baseRequest = CBv2Request(
            id: .init(2), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
            multimodal: .init(
                spans: [.init(tokenOffset: 10, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: identityB)
        #expect(baseRequest.qualifiesForSharedMediaPrefixReuse)
        var bidirectional = baseRequest
        bidirectional.multimodal?.attention = .bidirectionalSpans
        #expect(!bidirectional.qualifiesForSharedMediaPrefixReuse)
        var mediaPositioned = baseRequest
        mediaPositioned.multimodal?.positionState = CBv2PositionState(
            promptPositionIds: MLXArray.zeros([3, 1, tokens.count], dtype: .int32),
            decodeDeltas: [0])
        #expect(!mediaPositioned.qualifiesForSharedMediaPrefixReuse)
        var deepstack = baseRequest
        deepstack.multimodal?.deepstackEmbeddings = { [[MLXArray.zeros([1, 1, 1])]] }
        #expect(!deepstack.qualifiesForSharedMediaPrefixReuse)

        let plainLookup = engine.hybridPrefixLookup(for: baseRequest, cache: bank)
        #expect(plainLookup.matchedTokens == 8)
        if let pin = plainLookup.adoption?.hybridPin { bank.endAdoption(pin: pin) }

        // A QSA 3-axis positioned media request still passes the exact
        // checkpoint qualification, but cross-identity shared reuse must stay
        // cold because out-of-band positions are not proven media-free.
        var positioned = baseRequest
        positioned.id = .init(3)
        positioned.positionState = CBv2PositionState(
            promptPositionIds: MLXArray.zeros([3, 1, tokens.count], dtype: .int32),
            decodeDeltas: [0])
        #expect(
            positioned.permitsHybridCheckpoint(
                layerKinds: qsaKinds, causalMedia: true),
            "fixture must exercise the QSA fallback admission path")
        #expect(!positioned.qualifiesForSharedMediaPrefixReuse)
        let positionedLookup = engine.hybridPrefixLookup(for: positioned, cache: bank)
        #expect(positionedLookup.matchedTokens == 0)
        #expect(positionedLookup.adoption == nil)
        await engine.shutdown()
    }

    @Test func testEngineRequireTenantSaltBlankSaltsSkipPolicyAndPublish() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let prompt = (0 ..< (chunk + 5)).map { ($0 * 5) % 7 + 1 }

        let (baselineEngine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        let baseline = await cbv2SchedCollect(
            try baselineEngine.submit(
                CBv2Request(
                    id: .init(1), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheEnabled: false)))
        #expect(baseline.finishReason == .length)
        await baselineEngine.shutdown()

        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        let (engine, _) = makeHybridEngine(CompleteCheckpointFixtureModel())
        let bank = try #require(engine.hybridPrefixCache)
        let blanks: [String?] = [nil, "", " ", " \t\n "]
        for (index, blank) in blanks.enumerated() {
            let request = CBv2Request(
                id: .init(UInt64(10 + index)), promptTokens: prompt, maxTokens: 2,
                cacheSalt: blank, prefixCacheEnabled: true)
            #expect(
                engine.residentPrefixCandidate(for: request) == nil,
                "blank-salt request \(index) must have no hybrid candidate")
            let result = await cbv2SchedCollect(try engine.submit(request))
            #expect(result.finishReason == .length)
            #expect(result.tokens == baseline.tokens)
            let usage = try #require(result.usage)
            #expect(usage.prefixCacheOutcome == .skippedPolicy)
            #expect(usage.prefixCacheHitTokens == 0)
            #expect(usage.prefixCacheMatchedTokens == 0)
            #expect(usage.prefixCachePrefillTokensSaved == 0)
            #expect(usage.prefixCacheTier == nil)
        }
        try? await Task.sleep(nanoseconds: 100_000_000)
        #expect(bank.stats.entries == 0)
        #expect(bank.stats.checkpoints == 0)
        #expect(bank.stats.retainedBytes == 0)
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

    @Test func testPagedResidentMemoryOnlyRefusedWithSharedMediaFlags() async throws {
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        CBv2PrefixFeatureFlags.setTestingOverride(.mediaBlockKeys, true)
        CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, true)
        let tokenCount = 79
        let (backend, state) = try makePagedBackendAndRow(tokens: tokenCount)
        defer { backend.release(state) }
        let kind = try #require(backend.layerKinds.first)
        let model = TinyTestModel.make(seed: 0x7A7A, headDim: 64, fullAttentionOnly: true)
        let engine = EngineV2(
            model: model, layerKinds: [kind], backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: [kind]),
            schedulerConfig: CBv2SchedulerConfig(
                maxBatchedTokensPerStep: 8, prefillChunkSize: 8, maxWaiting: 4,
                enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0))
        let digest = Data(repeating: 0xA7, count: 32)
        let mediaKey = try #require(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: 40))
        let probe = try #require(
            backend.preparePrefixProbe(
                tokens: Array(0 ..< tokenCount), cacheSalt: "tenant", mediaKey: mediaKey))
        #expect(
            backend.publishResidentPrefixBlocks(
                state: state, chainHashes: probe.chainHashes, blockIndices: 0 ..< 4) == 4)
        let normal = CBv2Request(
            id: .init(1), promptTokens: Array(0 ..< tokenCount), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheEnabled: true,
            multimodal: .init(
                spans: [.init(tokenOffset: 40, length: 1)], attention: .causal
            ) { [MLXArray.zeros([1, 1, 1])] },
            hybridPrefixIdentity: try CBv2HybridPrefixIdentity(digest: digest))
        #expect(
            (engine.residentPrefixCandidate(for: normal)?.matchedTokens ?? 0) == 64,
            "media block keys must be visible to ordinary requests")
        var memoryOnly = normal
        memoryOnly.memoryOnly = true
        memoryOnly.prefixCacheEnabled = true
        #expect(
            engine.residentPrefixCandidate(for: memoryOnly) == nil,
            "memory_only must stay excluded even with media and shared-media flags on")
        await engine.shutdown()
    }

    @Test func testDiffusionGemmaBlankTenantScopeRefused() throws {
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
            let identity = try cache.identity(for: request)
            #expect(
                identity == nil,
                "DiffusionGemma refuses blank scopes unconditionally (flag off)")
        }
        let normal = CBv2Request(
            id: .init(9), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        let normalIdentity = try cache.identity(for: normal)
        #expect(normalIdentity != nil)

        let textConfig = try DiffusionGemmaPagedStateTests().configuration()
        let policy = DiffusionGemmaEnginePolicy(
            configuration: textConfig,
            generation: try .init(maxNewTokens: 4, eosTokenIds: []), eos: [], itemBytes: 4,
            canvasLength: 4, prefillChunkSize: 32, supportsMedia: false,
            prefixRestoreBudget: 1 << 20, pagedMemory: nil)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let disabled = CBv2Request(
            id: .init(10), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: false)
        let tenant = CBv2Request(
            id: .init(11), promptTokens: [2, 3, 4], maxTokens: 4, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        let tenantReservation = try policy.reservation(tenant)
        let disabledReservation = try policy.reservation(disabled)
        #expect(tenantReservation > disabledReservation)
        for (index, blank) in blanks.enumerated() {
            let request = CBv2Request(
                id: .init(UInt64(20 + index)), promptTokens: [2, 3, 4], maxTokens: 4,
                cacheSalt: blank, prefixCacheEnabled: true)
            #expect(!request.allowsSharedPrefixCache)
            let reservation = try policy.reservation(request)
            #expect(
                reservation == disabledReservation,
                "blank tenant scope must not admit DiffusionGemma's restore budget")
        }
    }
}
