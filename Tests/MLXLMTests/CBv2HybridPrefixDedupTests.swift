import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class CBv2HybridPrefixDedupTests: XCTestCase {
    typealias Row = (keys: MLXArray, values: MLXArray, offset: Int)

    private let spec = CBv2RecurrentStateSpec(layers: [
        .init(
            modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
            ssmShape: [1, 1, 2, 2], ssmDType: .float32)
    ])

    private func cache(bytes: Int = 4096, entries: Int = 4, dedup: Bool) -> CBv2HybridPrefixCache {
        .init(
            config: .init(
                maximumBytes: bytes, maximumEntries: entries,
                maximumCheckpointsPerRequest: 2,
                modelID: "model", promptContractID: "template", buildID: "test-build",
                deduplicateCoveredPublications: dedup))
    }

    @discardableResult
    private func stage(
        _ cache: CBv2HybridPrefixCache, id: UInt64, position: Int, chunkSize: Int = 4,
        mediaIdentity: CBv2HybridPrefixIdentity? = nil, mediaTargetOnly: Bool = false
    ) -> Bool {
        let layers: [Int: CBv2RecurrentLayerState] = [
            0: .init(
                conv: MLXArray.zeros([1, 2, 2]), ssm: MLXArray.zeros([1, 1, 2, 2]))
        ]
        let roots = cache.capture(
            requestID: .init(id), position: position, chunkSize: chunkSize, spec: spec,
            layers: layers, mediaIdentity: mediaIdentity, mediaTargetOnly: mediaTargetOnly,
            mediaSideStateRequired: !mediaTargetOnly)
        if !roots.isEmpty { asyncEval(roots) }
        return !roots.isEmpty
    }

    private func rows(_ count: Int, ones: Bool = false) -> [Row?] {
        let row = ones ? MLXArray.ones([1, 1, count, 2]) : MLXArray.zeros([1, 1, count, 2])
        asyncEval(row)
        return [(keys: row, values: row, offset: count)]
    }

    private func publish(
        _ cache: CBv2HybridPrefixCache, id: UInt64, tokens: [Int], salt: String? = nil,
        backingBytes: Int = 192, rows: [Row?]? = nil, receipt: UInt64? = nil
    ) async -> Int {
        var asked = 0
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(id), tokens: tokens, cacheSalt: salt,
                receiptID: receipt.map(CBv2RequestID.init), backingBytes: backingBytes,
                kv: {
                    asked += 1
                    return rows
                }
            ) { done.resume() }
        }
        return asked
    }

    private final class Receipts: @unchecked Sendable {
        private let lock = NSLock()
        private var recorded: [(CBv2RequestID, [Int])] = []
        func record(_ id: CBv2RequestID, _ positions: [Int]) {
            lock.lock()
            recorded.append((id, positions))
            lock.unlock()
        }
        var snapshot: [(CBv2RequestID, [Int])] {
            lock.lock()
            defer { lock.unlock() }
            return recorded
        }
    }

    func testSwitchOffKeepsEveryColdDuplicatePublicationAndByte() async throws {
        let cache = cache(dedup: false)
        XCTAssertTrue(stage(cache, id: 1, position: 4))
        let first = await publish(
            cache, id: 1, tokens: Array(0 ..< 8), rows: rows(8), receipt: 101)
        XCTAssertEqual(first, 1)
        let firstBytes = cache.stats.retainedBytes
        XCTAssertEqual(cache.stats.entries, 1)
        XCTAssertTrue(stage(cache, id: 2, position: 4))
        let second = await publish(
            cache, id: 2, tokens: Array(0 ..< 8), rows: rows(8), receipt: 102)
        XCTAssertEqual(second, 1)
        XCTAssertEqual(cache.stats.entries, 2)
        XCTAssertEqual(cache.stats.retainedBytes, firstBytes * 2)
        XCTAssertEqual(cache.stats.deduplicatedPublications, 0)
        XCTAssertEqual(cache.stats.deduplicatedBackingBytes, 0)
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }

    func testSwitchOnSkipsCoveredDuplicateBeforeCopyingRows() async throws {
        let cache = cache(dedup: true)
        let receipts = Receipts()
        cache.setPublicationHandler { receipts.record($0, $1) }
        XCTAssertTrue(stage(cache, id: 1, position: 4))
        let first = await publish(
            cache, id: 1, tokens: Array(0 ..< 8), rows: rows(8), receipt: 201)
        XCTAssertEqual(first, 1)
        let keptBytes = cache.stats.retainedBytes
        XCTAssertTrue(stage(cache, id: 2, position: 4))
        let second = await publish(
            cache, id: 2, tokens: Array(0 ..< 8), backingBytes: 192, rows: rows(8, ones: true),
            receipt: 202)
        XCTAssertEqual(second, 0, "a covered duplicate never asks for rows")
        XCTAssertEqual(cache.stats.entries, 1)
        XCTAssertEqual(cache.stats.retainedBytes, keptBytes)
        XCTAssertEqual(cache.stats.deduplicatedPublications, 1)
        XCTAssertEqual(cache.stats.deduplicatedBackingBytes, 192)
        XCTAssertEqual(receipts.snapshot.map(\.0), [.init(201), .init(202)])
        XCTAssertEqual(receipts.snapshot.map(\.1), [[4], [4]])
        let hit = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 8), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(hit.checkpoint.position, 4)
        XCTAssertEqual(
            try XCTUnwrap(hit.kvPrefix[0]).keys.asArray(Float.self).allSatisfy { $0 == 0 }, true,
            "the existing resident KV stays authoritative")
        cache.endAdoption(pin: hit.pin)
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }

    func testExistingDeeperEntryCoversShallowerDuplicate() async throws {
        let cache = cache(dedup: true)
        let receipts = Receipts()
        cache.setPublicationHandler { receipts.record($0, $1) }
        XCTAssertTrue(stage(cache, id: 1, position: 4))
        XCTAssertTrue(stage(cache, id: 1, position: 8))
        let first = await publish(
            cache, id: 1, tokens: Array(0 ..< 12), rows: rows(12), receipt: 301)
        XCTAssertEqual(first, 1)
        let keptBytes = cache.stats.retainedBytes
        XCTAssertEqual(cache.stats.checkpoints, 2)
        XCTAssertTrue(stage(cache, id: 2, position: 4))
        let second = await publish(
            cache, id: 2, tokens: Array(0 ..< 12), rows: rows(12, ones: true), receipt: 302)
        XCTAssertEqual(second, 0)
        XCTAssertEqual(cache.stats.entries, 1)
        XCTAssertEqual(cache.stats.checkpoints, 2)
        XCTAssertEqual(cache.stats.retainedBytes, keptBytes)
        XCTAssertEqual(cache.stats.deduplicatedPublications, 1)
        XCTAssertEqual(receipts.snapshot.last?.1, [4])
        let deeper = try XCTUnwrap(
            cache.lookup(tokens: Array(0 ..< 12), cacheSalt: nil, maximumChunkSize: 4))
        XCTAssertEqual(deeper.checkpoint.position, 8)
        cache.endAdoption(pin: deeper.pin)
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }

    func testUncoveredScopePrefixAndDeeperEndpointStillPublish() async throws {
        let cache = cache(dedup: true)
        XCTAssertTrue(stage(cache, id: 1, position: 4))
        let first = await publish(
            cache, id: 1, tokens: Array(0 ..< 8), salt: "tenant-a", rows: rows(8))
        XCTAssertEqual(first, 1)

        XCTAssertTrue(stage(cache, id: 2, position: 4))
        let divergent = await publish(
            cache, id: 2, tokens: Array(100 ..< 108), salt: "tenant-a", rows: rows(8))
        XCTAssertEqual(divergent, 1)
        XCTAssertTrue(stage(cache, id: 3, position: 4))
        let otherSalt = await publish(
            cache, id: 3, tokens: Array(0 ..< 8), salt: "tenant-b", rows: rows(8))
        XCTAssertEqual(otherSalt, 1)
        XCTAssertEqual(cache.stats.entries, 3)
        XCTAssertEqual(cache.stats.deduplicatedPublications, 0)

        // The existing entry covers only position 4; a donor staging position 8
        // adds an endpoint the resident entry cannot serve, so it publishes.
        XCTAssertTrue(stage(cache, id: 4, position: 4))
        XCTAssertTrue(stage(cache, id: 4, position: 8))
        let deeper = await publish(
            cache, id: 4, tokens: Array(0 ..< 12), salt: "tenant-a", rows: rows(12))
        XCTAssertEqual(deeper, 1)
        XCTAssertEqual(cache.stats.entries, 4)
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }

    func testChunkOrMediaGeometryMismatchStillPublishes() async throws {
        let mediaA = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x71, count: 32))
        let mediaB = try CBv2HybridPrefixIdentity(digest: Data(repeating: 0x72, count: 32))
        let cache = cache(dedup: true)
        XCTAssertTrue(stage(cache, id: 1, position: 8, chunkSize: 8))
        let chunked = await publish(cache, id: 1, tokens: Array(0 ..< 12), rows: rows(12))
        XCTAssertEqual(chunked, 1)
        XCTAssertTrue(stage(cache, id: 2, position: 8, chunkSize: 4))
        let chunkMismatch = await publish(
            cache, id: 2, tokens: Array(0 ..< 12), rows: rows(12))
        XCTAssertEqual(chunkMismatch, 1, "checkpoint chunk geometry is part of the match")

        XCTAssertTrue(
            stage(cache, id: 3, position: 4, mediaIdentity: mediaA, mediaTargetOnly: true))
        let firstMedia = await publish(
            cache, id: 3, tokens: Array(200 ..< 208), salt: "same-salt", rows: rows(8))
        XCTAssertEqual(firstMedia, 1)
        XCTAssertTrue(
            stage(cache, id: 4, position: 4, mediaIdentity: mediaB, mediaTargetOnly: true))
        let secondMedia = await publish(
            cache, id: 4, tokens: Array(200 ..< 208), salt: "same-salt", rows: rows(8))
        XCTAssertEqual(secondMedia, 1, "bound media identity is part of the match")
        XCTAssertEqual(cache.stats.entries, 4)
        XCTAssertEqual(cache.stats.deduplicatedPublications, 0)
        cache.close()
        let drained = await cbv2SchedWait { cache.stats.retainedBytes == 0 }
        XCTAssertTrue(drained)
    }

    func testEnvironmentParserDefaultsOnAndHonorsKillSwitch() {
        for value in [nil, "", "   ", "1", "true", "TRUE", " yes ", "On"] {
            XCTAssertTrue(CBv2HybridPrefixPublicationDedup.parse(value), "value \(value ?? "nil")")
        }
        for value in ["0", "false", "FALSE", " off ", "no", "NO"] {
            XCTAssertFalse(CBv2HybridPrefixPublicationDedup.parse(value), "value \(value)")
        }
        let defaultConfig = CBv2HybridPrefixCacheConfig(
            maximumBytes: 4096, modelID: "model", promptContractID: "template", buildID: "build")
        XCTAssertTrue(defaultConfig.deduplicateCoveredPublications)
    }
}
