import CryptoKit
import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

private final class T4MLXPartitionDependentFixtureModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.alignsRecurrentCheckpointsToPrefillChunks = true
        return capabilities
    }
}

private final class T4MLXSharedMediaFixtureModel: CompleteCheckpointFixtureModel {
    override var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = super.cbv2Capabilities
        capabilities.supportsCausalMediaCheckpointReuse = true
        return capabilities
    }
}

/// Engine-dispatch witnesses for the injectable prefix-cache feature gates,
/// including the partition-dependent refusal of prompt-end sub-block capture.
final class T4MLXPrefixCacheEngineFlagTests: XCTestCase {
    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    override func tearDown() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        super.tearDown()
    }

    func testFeatureFlagsAreInjectableAndDefaultOff() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        for flag in CBv2PrefixFeatureFlag.allCases {
            XCTAssertFalse(CBv2PrefixFeatureFlags.isEnabled(flag), "\(flag) defaults off")
            CBv2PrefixFeatureFlags.setTestingOverride(flag, true)
            XCTAssertTrue(CBv2PrefixFeatureFlags.isEnabled(flag), "\(flag) test override on")
            CBv2PrefixFeatureFlags.setTestingOverride(flag, false)
            XCTAssertFalse(CBv2PrefixFeatureFlags.isEnabled(flag), "\(flag) test override off")
            CBv2PrefixFeatureFlags.setTestingOverride(flag, nil)
        }
        XCTAssertTrue(
            CBv2Request(
                id: .init(1), promptTokens: [1, 2], maxTokens: 1,
                prefixCacheEnabled: true
            ).allowsSharedPrefixCache,
            "default off keeps legacy nil-salt callers allowed"
        )
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        XCTAssertFalse(
            CBv2Request(
                id: .init(2), promptTokens: [1, 2], maxTokens: 1,
                prefixCacheEnabled: true
            ).allowsSharedPrefixCache,
            "nil salt is refused when the tenant-salt override is on"
        )
        XCTAssertTrue(
            CBv2Request(
                id: .init(3), promptTokens: [1, 2], maxTokens: 1,
                cacheSalt: "tenant", prefixCacheEnabled: true
            ).allowsSharedPrefixCache
        )
        XCTAssertFalse(
            CBv2Request.sharedMediaPrefixEnabled(environment: [:]))
        XCTAssertTrue(
            CBv2Request.sharedMediaPrefixEnabled(
                environment: [CBv2Request.sharedMediaPrefixEnvironmentKey: "1"]))
    }

    func testPromptEndSubBlockIsRefusedForChunkGridModels() {
        let grid = 4
        var gridGeometry = CBv2RecurrentCheckpointGeometry()
        XCTAssertTrue(
            gridGeometry.record(
                range: 0 ..< 4, cap: 4, promptLength: 5, packed: false, chunkGrid: grid))
        let partialCaptured = gridGeometry.record(
            range: 4 ..< 5, cap: 4, promptLength: 5, packed: false, chunkGrid: grid)
        XCTAssertFalse(partialCaptured)
        XCTAssertTrue(gridGeometry.isArmed)
        XCTAssertFalse(
            CBv2RecurrentCheckpointGeometry.shouldCapturePromptEndSubBlock(
                geometry: gridGeometry, range: 4 ..< 5, cap: 4, promptLength: 5,
                chunkGrid: grid, enabled: true, boundaryCaptured: partialCaptured),
            "chunkGrid models never capture a short final partial range at the prompt end"
        )

        var plainGeometry = CBv2RecurrentCheckpointGeometry()
        XCTAssertTrue(
            plainGeometry.record(
                range: 0 ..< 4, cap: 4, promptLength: 5, packed: false, chunkGrid: nil))
        let plainCaptured = plainGeometry.record(
            range: 4 ..< 5, cap: 4, promptLength: 5, packed: false, chunkGrid: nil)
        XCTAssertFalse(plainCaptured)
        XCTAssertTrue(
            CBv2RecurrentCheckpointGeometry.shouldCapturePromptEndSubBlock(
                geometry: plainGeometry, range: 4 ..< 5, cap: 4, promptLength: 5,
                chunkGrid: nil, enabled: true, boundaryCaptured: plainCaptured))
        XCTAssertFalse(
            CBv2RecurrentCheckpointGeometry.shouldCapturePromptEndSubBlock(
                geometry: plainGeometry, range: 4 ..< 5, cap: 4, promptLength: 5,
                chunkGrid: nil, enabled: false, boundaryCaptured: plainCaptured))
    }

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

    private func promptEndMatched(
        _ model: CompleteCheckpointFixtureModel, enabled: Bool
    ) async throws -> Int {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        CBv2PrefixFeatureFlags.setTestingOverride(.recurrentPromptEnd, enabled)
        let (engine, _) = makeHybridEngine(model)
        let prompt = (0 ..< (chunk + 5)).map { ($0 * 5) % 7 + 1 }
        let donor = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(1), promptTokens: prompt, maxTokens: 1, cacheSalt: "tenant")))
        XCTAssertEqual(donor.finishReason, .length)
        let bank = try XCTUnwrap(engine.hybridPrefixCache)
        let published = await cbv2SchedWait { bank.stats.entries >= 1 }
        XCTAssertTrue(published)
        let growing = prompt + [3, 4, 5]
        let request = CBv2Request(
            id: .init(2), promptTokens: growing, maxTokens: 1, cacheSalt: "tenant")
        let lookup = engine.hybridPrefixLookup(for: request, cache: bank)
        if let pin = lookup.adoption?.hybridPin {
            bank.endAdoption(pin: pin)
        }
        await engine.shutdown()
        return lookup.matchedTokens
    }

    func testPromptEndFlagEngineDispatchAndChunkGridSuppression() async throws {
        let plain = CompleteCheckpointFixtureModel()
        let grid = T4MLXPartitionDependentFixtureModel()
        let disabled = try await promptEndMatched(plain, enabled: false)
        let enabled = try await promptEndMatched(plain, enabled: true)
        let gridEnabled = try await promptEndMatched(grid, enabled: true)
        XCTAssertEqual(disabled, chunk)
        XCTAssertEqual(
            enabled, chunk + 5,
            "partition-independent model captures the unaligned prompt end only when enabled")
        XCTAssertEqual(
            gridEnabled, chunk,
            "chunkGrid model never restores a prompt-end sub-block even with the flag on")
    }

    func testSharedMediaPrefixFlagEngineDispatch() async throws {
        func matched(enabled: Bool) async throws -> Int {
            CBv2PrefixFeatureFlags.resetTestingOverrides()
            CBv2PrefixFeatureFlags.setTestingOverride(.sharedMediaPrefix, enabled)
            let model = T4MLXSharedMediaFixtureModel()
            let (engine, _) = makeHybridEngine(model)
            let bank = try XCTUnwrap(engine.hybridPrefixCache)
            let spec = try XCTUnwrap(model.recurrentStateSpec)
            let identityA = try CBv2HybridPrefixIdentity(
                digest: Data(repeating: 0x41, count: 32))
            let identityB = try CBv2HybridPrefixIdentity(
                digest: Data(repeating: 0x42, count: 32))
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
            let shared = CBv2HybridSharedMediaPrefix(cacheSalt: "tenant", through: 8)
            await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
                bank.publish(
                    requestID: .init(1), tokens: tokens,
                    cacheSalt: identityA.binding(cacheSalt: "tenant"),
                    kv: [(keys: row, values: row, offset: tokens.count)],
                    backingBytes: 256, sharedMediaPrefix: shared
                ) { done.resume() }
            }
            let request = CBv2Request(
                id: .init(2), promptTokens: tokens, maxTokens: 1, cacheSalt: "tenant",
                multimodal: .init(
                    spans: [.init(tokenOffset: 8, length: 1)], attention: .causal
                ) { [MLXArray.zeros([1, 1, 1])] },
                hybridPrefixIdentity: identityB)
            let lookup = engine.hybridPrefixLookup(for: request, cache: bank)
            if let pin = lookup.adoption?.hybridPin {
                bank.endAdoption(pin: pin)
            }
            await engine.shutdown()
            return lookup.matchedTokens
        }
        let disabled = try await matched(enabled: false)
        let enabled = try await matched(enabled: true)
        XCTAssertEqual(disabled, 0)
        XCTAssertEqual(
            enabled, 8,
            "enabled shared pre-image sharing must reach the engine lookup path")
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
                blockSize: 16, promptContractID: "t4-engine-media-paged", scopeID: "tenant"))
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

    func testMediaBlockKeysFlagEngineProbeDispatch() throws {
        func matched(enabled: Bool) throws -> Int {
            CBv2PrefixFeatureFlags.resetTestingOverrides()
            CBv2PrefixFeatureFlags.setTestingOverride(.mediaBlockKeys, enabled)
            let tokens = 79
            let (backend, state) = try makePagedBackendAndRow(tokens: tokens)
            defer { backend.release(state) }
            let kind = try XCTUnwrap(backend.layerKinds.first)
            let model = TinyTestModel.make(seed: 0x4D4D, headDim: 64, fullAttentionOnly: true)
            let backendCapabilityKind = kind
            let engine = EngineV2(
                model: model, layerKinds: [backendCapabilityKind], backend: backend,
                cacheProvider: CBv2LayerCacheBank(layerKinds: [backendCapabilityKind]),
                schedulerConfig: CBv2SchedulerConfig(
                    maxBatchedTokensPerStep: 8, prefillChunkSize: 8, maxWaiting: 4,
                    enablePrefixCache: true),
                admissionConfig: .init(watermarkFraction: 0))
            let digest = Data(SHA256.hash(data: Data("engine-paged-image-a".utf8)))
            let mediaKey = try XCTUnwrap(
                CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: 40))
            let probe = try XCTUnwrap(
                backend.preparePrefixProbe(
                    tokens: Array(0 ..< tokens), cacheSalt: "tenant",
                    mediaKey: mediaKey))
            XCTAssertEqual(
                backend.publishResidentPrefixBlocks(
                    state: state, chainHashes: probe.chainHashes, blockIndices: 0 ..< 4), 4)
            let request = CBv2Request(
                id: .init(1), promptTokens: Array(0 ..< tokens), maxTokens: 1,
                cacheSalt: "tenant",
                multimodal: .init(
                    spans: [.init(tokenOffset: 40, length: 1)], attention: .causal
                ) { [MLXArray.zeros([1, 1, 1])] },
                hybridPrefixIdentity: try CBv2HybridPrefixIdentity(digest: digest))
            var memoryOnly = request
            memoryOnly.memoryOnly = true
            XCTAssertNil(
                engine.residentPrefixCandidate(for: memoryOnly),
                "memory-only requests never probe the resident paged prefix index")
            return engine.residentPrefixCandidate(for: request)?.matchedTokens ?? 0
        }
        XCTAssertEqual(try matched(enabled: false), 0)
        XCTAssertEqual(
            try matched(enabled: true), 64,
            "enabled media block keys must dispatch through EngineV2 resident probe")
    }
}
