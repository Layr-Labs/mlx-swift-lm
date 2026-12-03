import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite struct GemmaHistoricalPrefillGridTests {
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
            historicalPrefillGrid: 2 * chunk)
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
                #expect(archived.historicalPrefillGrid == proof)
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
