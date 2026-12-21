import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class T4MLXHybridPrefixLookupMediaTests: XCTestCase {
    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private func cache() -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: 4096, maximumEntries: 4, maximumCheckpointsPerRequest: 2,
                modelID: "model", promptContractID: "template", buildID: "test-build"))
    }

    private func stage(
        _ cache: CBv2HybridPrefixCache, id: UInt64, position: Int,
        media: CBv2HybridPrefixIdentity? = nil, mediaTargetOnly: Bool = false
    ) {
        let roots = cache.capture(
            requestID: .init(id), position: position, chunkSize: 4, spec: spec,
            layers: [
                0: .init(conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))
            ],
            mediaIdentity: media, mediaTargetOnly: mediaTargetOnly,
            mediaSideStateRequired: false)
        if !roots.isEmpty { asyncEval(roots) }
    }

    private func publish(
        _ cache: CBv2HybridPrefixCache, id: UInt64, tokens: [Int]
    ) async {
        let row = MLXArray.zeros([1, 1, tokens.count, 2])
        asyncEval(row)
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: "tenant",
                kv: [(keys: row, values: row, offset: tokens.count)], backingBytes: 256
            ) { continuation.resume() }
        }
    }

    func testLookupSelectsOnlyCompatibleMediaCheckpoint() async throws {
        let bank = cache()
        let media = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x51, count: 32))
        let prompt = Array(0 ..< 12)
        let query = Array(0 ..< 8) + [20, 21]
        stage(bank, id: 1, position: 8)
        stage(bank, id: 2, position: 8, media: media, mediaTargetOnly: true)
        await publish(bank, id: 1, tokens: prompt)
        await publish(bank, id: 2, tokens: prompt)

        let mediaHit = try XCTUnwrap(
            bank.lookup(
                tokens: query, cacheSalt: "tenant", maximumChunkSize: 4,
                mediaIdentity: media, mediaTargetOnly: true, matchMedia: true))
        XCTAssertEqual(mediaHit.checkpoint.position, 8)
        XCTAssertEqual(mediaHit.checkpoint.mediaIdentity, media)
        XCTAssertTrue(mediaHit.checkpoint.mediaTargetOnly)
        bank.endAdoption(pin: mediaHit.pin)

        let textHit = try XCTUnwrap(
            bank.lookup(
                tokens: query, cacheSalt: "tenant", maximumChunkSize: 4,
                mediaIdentity: nil, mediaTargetOnly: false, matchMedia: true))
        XCTAssertEqual(textHit.checkpoint.position, 8)
        XCTAssertNil(textHit.checkpoint.mediaIdentity)
        XCTAssertFalse(textHit.checkpoint.mediaTargetOnly)
        bank.endAdoption(pin: textHit.pin)

        bank.close()
        XCTAssertEqual(bank.stats.retainedBytes, 0)
    }
}
