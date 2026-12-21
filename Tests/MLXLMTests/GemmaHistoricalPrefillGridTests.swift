import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite struct GemmaHistoricalPrefillGridTests {
    @Test func engineSelectsHistoricalGridPolicyOnlyForLosslessWidthOneText() {
        typealias Policy = CBv2CompleteCheckpointCodec.HistoricalPrefillPolicy
        func policy(
            grid: Bool = true, concurrency: Int = 1, mtp: Bool = false,
            checkpoint: Bool = false, pages: Bool = false,
            prefillChunk: Int = 2048, soloStripe: Int? = nil
        ) -> Policy {
            let config = CBv2SchedulerConfig(
                maxConcurrentRequests: concurrency, maxBatchedTokensPerStep: 4096,
                prefillChunkSize: prefillChunk, soloPrefillStripeTokens: soloStripe)
            return Policy.select(
                config, needsGrid: grid, hasMTP: mtp,
                quantizedCheckpoint: checkpoint, quantizedPages: pages)
        }
        #expect(policy() == .fixed(2048))
        #expect(policy(soloStripe: 4096) == .recompute)
        #expect(policy(prefillChunk: 1) == .recompute)
        #expect(policy(concurrency: 0) == .ordinary)
        #expect(policy(concurrency: 2) == .ordinary)
        #expect(policy(mtp: true) == .ordinary)
        #expect(policy(checkpoint: true) == .ordinary)
        #expect(policy(pages: true) == .ordinary)
        #expect(policy(grid: false) == .ordinary)
        #expect(policy(grid: false, concurrency: 2, mtp: true, pages: true) == .ordinary)
    }

    @Test func onlyFixedTextPartitionsCanSkipColdForwards() {
        typealias Policy = CBv2CompleteCheckpointCodec.HistoricalPrefillPolicy
        var config = CBv2SchedulerConfig()
        config.maxConcurrentRequests = 1
        config.prefillChunkSize = 1536
        config.maxBatchedTokensPerStep = 2048
        config.soloPrefillStripeTokens = nil
        #expect(Policy.widthOneText(config) == .fixed(1536))
        config.soloPrefillStripeTokens = 2048
        for limit in [nil, 1] as [Int?] {
            config.maxConcurrentPartialPrefills = limit
            #expect(Policy.widthOneText(config) == .recompute)
        }
        config.soloPrefillStripeTokens = nil
        config.demandedLatestCheckpointMinimumTokens = 1024
        #expect(Policy.widthOneText(config) == .recompute)
    }

    @Test func archiveMustProveTheReadersGrid() throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2),
            CBv2LayerKind(attention: .slidingWindow(17), headDim: 64, kvHeads: 1, queryHeads: 2),
        ]
        let pool = PagedKVPoolConfig(
            capacityBytes: 64 << 20, maxPrefillChunk: chunk,
            segmentSizeBytes: 64 << 10, layerDTypes: [.float16, .float16])
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: pool.capacityBytes,
            config: .init(watermarkFraction: 0, elementBytes: 2),
            residency: CBv2PagedKVResidency(config: pool))
        let codec = CBv2CompleteCheckpointCodec(
            identity: .init(
                modelAggregateHash: "grid-test", promptContractID: "text", buildID: "build",
                numericsFingerprint: "native"),
            layerKinds: kinds, recurrentSpec: nil, kvDTypes: [.float16, .float16],
            assistant: nil, admission: admission, pagedConfig: pool,
            historicalPrefillPolicy: .fixed(2 * chunk))
        func reader(_ policy: CBv2CompleteCheckpointCodec.HistoricalPrefillPolicy)
            -> CBv2CompleteCheckpointCodec
        {
            CBv2CompleteCheckpointCodec(
                identity: codec.identity, layerKinds: kinds, recurrentSpec: nil,
                kvDTypes: [.float16, .float16], assistant: nil, admission: admission,
                pagedConfig: pool, historicalPrefillPolicy: policy)
        }
        let request = CBv2Request(
            id: .init(1), promptTokens: Array(repeating: 3, count: 4 * chunk + 1),
            maxTokens: 2, cacheSalt: "one", prefixCacheReceiptID: .init(1))
        for position in [2 * chunk, 3 * chunk] {
            var manifest = CBv2CompleteCheckpointManifest(
                identity: codec.identity, position: position, chunkSize: chunk,
                prefixTokens: Array(request.promptTokens.prefix(position)), cacheSalt: "one",
                assistantCodecID: nil, tensors: try codec.tensorDescriptors(position: position),
                backendLayout: codec.backendLayout,
                attentionLayers: try #require(codec.historicalLayout).layers)
            for proof in [nil, chunk, 2 * chunk] as [Int?] {
                manifest.historicalPrefillGrid = proof
                let archived = try JSONDecoder().decode(
                    CBv2CompleteCheckpointManifest.self, from: manifest.storageEncoding())
                #expect(archived == manifest)
                var other = manifest
                other.historicalPrefillGrid = (proof ?? 0) + 1
                #expect(other != manifest)
                #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                    try reader(.recompute).plan(manifest: archived, request: request)
                }
                if proof != nil {
                    #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                        try reader(.ordinary).plan(manifest: archived, request: request)
                    }
                }
                if proof == 2 * chunk && position == 2 * chunk {
                    _ = try codec.plan(manifest: archived, request: request)
                } else {
                    #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                        try codec.plan(manifest: archived, request: request)
                    }
                }
            }
        }
        #expect(admission.bytesReserved == 0)
    }
}
