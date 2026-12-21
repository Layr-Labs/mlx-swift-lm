// CBv2LongContextAttentionTests.swift
//
// Tests for the opt-in long-context full-history streaming attention
// architecture (DARKBLOOM_CBV2_LONG_CONTEXT_ATTENTION, default off).
//
// Core suite uses CPU only. Runtime suite touches MLX/GPU and skips unless
// DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 (run one suite at a time per crew gates).

import Foundation
import MLX
import Testing
import XCTest

@testable import MLXLMCommon

// MARK: - Pure core tests

@Suite("CBv2 long-context attention core")
struct CBv2LongContextAttentionCoreTests {

    @Test func fullHistoryMatchesParentPastOldWindow() throws {
        try Device.withDefaultDevice(.cpu) {
            try Self.compareWithParent()
        }
    }

    // Drive both real backends through the same dispatch. The only nonzero value
    // is at key 4, which the original trial dropped as early as query 1,028.
    static func compareWithParent() throws {
        let key = CBv2LongContextAttentionArchitecture.environmentKey
        let kind = CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
        for softcap in [nil, Float(2)] {
            let backends = ["0", "1"].map { value in
                CBv2ContiguousKVBackend(config: .init(
                    bytesCapacity: 64 << 20, kvDType: .float32, modelType: "gpt_oss",
                    chipFamily: "applegpu_g17d", environment: [key: value]))
            }
            let states = try backends.map {
                try $0.makeSequenceState(layerKinds: [kind], promptLength: 1028, maxLength: 300_512)
            }
            defer { for (backend, state) in zip(backends, states) { backend.release(state) } }
            let rows = try states.map { try #require($0[0] as? CBv2FullSequenceKV) }
            #expect(!rows[0].streamsFullHistory && rows[1].streamsFullHistory)
            #expect(backends[0].bytesReserved == backends[1].bytesReserved)
            var history = [Float](repeating: 0, count: 1028 * 4)
            history[4 * 4] = 1029
            let prefix = MLXArray(history).reshaped([1, 1, 1028, 4])
            let keys = MLXArray.zeros(prefix.shape, dtype: .float32)
            for row in rows { _ = row.update(keys: keys, values: prefix) }
            for count in [1, 385, 1] {
                let zeros = MLXArray.zeros([1, 1, count, 4], dtype: .float32)
                let outputs = rows.map { row in
                    CBv2AttentionV1.updateAndAttend(
                        rows: [row], kind: kind, queries: zeros, keys: zeros, values: zeros,
                        scale: 0.5, sinks: nil, softcap: softcap)
                }
                #expect(outputs[0].asData(access: .copy).data == outputs[1].asData(access: .copy).data)
                #expect(outputs[1].asArray(Float.self).first! > 0)
                #expect(rows[1].retainedCount == rows[0].absoluteOffset)
            }
            let tail = MLXArray.zeros([1, 1, 300_000 - rows[0].absoluteOffset - 1, 4], dtype: .float32)
            for row in rows { _ = row.update(keys: tail, values: tail) }
            let zero = MLXArray.zeros([1, 1, 1, 4], dtype: .float32)
            let decoded = rows.map { row in
                CBv2AttentionV1.updateAndAttend(
                    rows: [row], kind: kind, queries: zero, keys: zero, values: zero,
                    scale: 0.5, sinks: nil, softcap: softcap)
            }
            #expect(decoded[0].asData(access: .copy).data == decoded[1].asData(access: .copy).data)
            #expect(decoded[1].asArray(Float.self).first! > 0)
            #expect(rows[1].retainedCount == 300_000)
        }
    }

    @Test func blockGroupsPreserveTail() {
        #expect(!CBv2LongContextAttentionPlan.shouldSubmit(completed: 1, remainingQueries: 128))
        #expect(CBv2LongContextAttentionPlan.shouldSubmit(completed: 2, remainingQueries: 1))
        #expect(!CBv2LongContextAttentionPlan.shouldSubmit(completed: 2, remainingQueries: 0))
    }

    @Test func resolverDefaultsOffAndScopesModelAndChip() {
        let key = CBv2LongContextAttentionArchitecture.environmentKey
        #expect(
            CBv2LongContextAttentionArchitecture.resolve(
                modelType: "gpt_oss", chipFamily: "applegpu_g15d", environment: [:]) == nil)
        #expect(
            CBv2LongContextAttentionArchitecture.resolve(
                modelType: "gpt_oss", chipFamily: "applegpu_g15d",
                environment: [key: "off"]) == nil)
        #expect(
            CBv2LongContextAttentionArchitecture.resolve(
                modelType: "qwen4_moe", chipFamily: "applegpu_g15d",
                environment: [key: "1"]) == nil)
        #expect(
            CBv2LongContextAttentionArchitecture.resolve(
                modelType: "gpt_oss", chipFamily: "unknown",
                environment: [key: "1"]) == nil)
        let plan = CBv2LongContextAttentionArchitecture.resolve(
            modelType: "gpt_oss", chipFamily: "applegpu_g17d", environment: [key: "1"])
        #expect(plan != nil)
        #expect(CBv2LongContextAttentionArchitecture.chipFamilyCode(for: "applegpu_g17d") == 17)
        #expect(CBv2LongContextAttentionArchitecture.chipFamilyCode(for: "applegpu_g16s") == 16)
    }

    @Test func rollbackAndUnsupportedModelsKeepFullHistory() throws {
        let key = CBv2LongContextAttentionArchitecture.environmentKey
        for (model, chip, value) in [
            ("qwen4_moe", "applegpu_g17d", "1"), ("gpt_oss", "applegpu_g17d", "0"),
            ("gpt_oss", "applegpu_g17d-invalid", "1"), ("gemma4", "applegpu_g17d", "1"),
        ] {
            let config = CBv2ContiguousBackendConfig(
                bytesCapacity: 1 << 28, modelType: model, chipFamily: chip, environment: [key: value])
            #expect(config.longContextAttention == nil)
            let backend = CBv2ContiguousKVBackend(config: config)
            let rows = try backend.makeSequenceState(
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)],
                promptLength: 300_000, maxLength: 300_512)
            #expect((rows[0] as? CBv2FullSequenceKV)?.streamsFullHistory == false)
            backend.release(rows)
        }
        #expect(CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .full), .init(attention: .slidingWindow(8), hasQwen4Indexer: true),
        ]) == nil)
    }

    @Test func layoutEligibilityFallsBackWhole() {
        let gptoss: [CBv2LongContextLayerDescriptor] = [
            .init(attention: .slidingWindow(128)),
            .init(attention: .full),
            .init(attention: .slidingWindow(128)),
            .init(attention: .full),
        ]
        #expect(CBv2LongContextEligibility.streamingLayerIndices(layerKinds: gptoss) == [1, 3])
        #expect(
            CBv2LongContextEligibility.streamingLayerIndices(
                layerKinds: [.init(attention: .slidingWindow(128))]) == nil)
        #expect(
            CBv2LongContextEligibility.streamingLayerIndices(
                layerKinds: [.init(attention: .full, sharesKVWithLayer: true)]) == nil)
        #expect(
            CBv2LongContextEligibility.streamingLayerIndices(
                layerKinds: [.init(attention: .full, isBidirectional: true)]) == nil)
        #expect(
            CBv2LongContextEligibility.streamingLayerIndices(
                layerKinds: [.init(attention: .full, hasExtraStorage: true)]) == nil)
        #expect(
            CBv2LongContextEligibility.streamingLayerIndices(
                layerKinds: [.init(attention: .full, hasQwen4Indexer: true)]) == nil)
    }

}

// MARK: - MLX / GPU runtime tests (skip unless explicitly assigned)

final class CBv2LongContextAttentionRuntimeTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
    }

    func testFullHistoryMatchesUnmodifiedParentAt300K() throws {
        try CBv2LongContextAttentionCoreTests.compareWithParent()
    }

    private let scale: Float = 0.5

    private func positionCoded(
        from: Int, count: Int, kvHeads: Int = 1, headDim: Int = 4
    ) -> MLXArray {
        let positions = MLXArray((0 ..< count).map { Float(from + $0) }).reshaped([1, 1, count, 1])
        let dims = MLXArray((0 ..< headDim).map { Float($0 + 1) * 0.01 }).reshaped([
            1, 1, 1, headDim,
        ])
        return broadcast(positions + dims, to: [1, kvHeads, count, headDim])
    }

    private func queryValues(
        positions: [Int], headDim: Int = 4
    ) -> MLXArray {
        var values: [Float] = []
        for p in positions {
            for d in 0 ..< headDim {
                values.append(Float(sin(Double(p) * 0.37 + Double(d) * 0.71)))
            }
        }
        return MLXArray(values).reshaped([1, 1, positions.count, headDim])
    }

    private func expectedAttention(
        queries: MLXArray, fullKeys: MLXArray, fullValues: MLXArray,
        queryPositions: [Int], keyPositions: [Int],
        softcap: Float?, sinks: MLXArray? = nil
    ) -> MLXArray {
        let mask = queryPositions.map { query in keyPositions.map { $0 <= query } }
        let flat = mask.flatMap { $0 }
        let mlxMask = MLXArray(flat).reshaped([queryPositions.count, keyPositions.count])
        return PagedAttentionReference.composedAttention(
            queries: queries, keys: fullKeys, values: fullValues, scale: scale,
            boolMask: mlxMask, sinks: sinks, softcap: softcap)
    }

    private func assertClose(_ a: MLXArray, _ b: MLXArray, _ label: String) {
        let diff = abs(a - b).max().item(Float.self)
        XCTAssertLessThanOrEqual(diff, 2e-4, "\(label): max diff \(diff)")
        XCTAssertEqual(a.shape, b.shape, "\(label): shape")
    }

    func testAttentionMatchesFullHistoryReferenceAcrossChunksAndDecode() throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
        for softcap in [nil, Float(2.0)] {
            let row = CBv2FullSequenceKV(
                promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
            var fullKeys: MLXArray?
            var fullValues: MLXArray?
            var offset = 0
            for chunk in [4, 2, 5, 1, 1, 3] {
                let keys = positionCoded(from: offset, count: chunk)
                let values = positionCoded(from: offset + 100, count: chunk)
                let queries = queryValues(positions: Array(offset ..< (offset + chunk)))
                let actual = CBv2AttentionV1.updateAndAttend(
                    rows: [row], kind: kind, queries: queries, keys: keys, values: values,
                    scale: scale, sinks: nil, softcap: softcap)
                eval(actual)
                fullKeys = fullKeys.map { concatenated([$0, keys], axis: 2) } ?? keys
                fullValues = fullValues.map { concatenated([$0, values], axis: 2) } ?? values
                let expected = expectedAttention(
                    queries: queries, fullKeys: fullKeys!, fullValues: fullValues!,
                    queryPositions: Array(offset ..< (offset + chunk)),
                    keyPositions: Array(0 ..< (offset + chunk)),
                    softcap: softcap)
                eval(expected)
                assertClose(
                    actual, expected,
                    "softcap=\(String(describing: softcap)) chunk=\(chunk) offset=\(offset)")
                offset += chunk
            }
            XCTAssertEqual(row.absoluteOffset, offset)
            XCTAssertEqual(row.retainedCount, offset)
        }
    }

    func testLastQueryPrefillUsesWholeHistory() throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
        let row = CBv2FullSequenceKV(
            promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
        _ = CBv2AttentionV1.updateAndAttend(
            rows: [row], kind: kind,
            queries: queryValues(positions: Array(0 ..< 4)),
            keys: positionCoded(from: 0, count: 4),
            values: positionCoded(from: 100, count: 4),
            scale: scale, sinks: nil, softcap: 2.0)
        let chunk = 4
        let start = row.absoluteOffset
        let keys = positionCoded(from: start, count: chunk)
        let values = positionCoded(from: start + 100, count: chunk)
        let queries = queryValues(positions: [start + chunk - 1])
        let actual = CBv2AttentionV1.updateAndAttendLastQuery(
            rows: [row], kind: kind, queries: queries, keys: keys, values: values,
            scale: scale, sinks: nil, softcap: 2.0)
        eval(actual)
        let fullKeys = concatenated([positionCoded(from: 0, count: start), keys], axis: 2)
        let fullValues = concatenated([positionCoded(from: 100, count: start), values], axis: 2)
        let expected = expectedAttention(
            queries: queries, fullKeys: fullKeys, fullValues: fullValues,
            queryPositions: [start + chunk - 1],
            keyPositions: Array(0 ..< (start + chunk)),
            softcap: 2.0)
        eval(expected)
        assertClose(actual, expected, "last query prefill")
    }

    func testSpeculativeStagingRollbackMatchesPlainConfirmedPrefix() throws {
        for rejected in [0, 1, 2, 3] {
            let plain = CBv2FullSequenceKV(
                promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
            let spec = CBv2FullSequenceKV(
                promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
            _ = plain.update(
                keys: positionCoded(from: 0, count: 5), values: positionCoded(from: 100, count: 5))
            _ = spec.update(
                keys: positionCoded(from: 0, count: 5), values: positionCoded(from: 100, count: 5))
            spec.beginSpeculativeWrite()
            _ = spec.update(
                keys: positionCoded(from: 5, count: 4), values: positionCoded(from: 105, count: 4))
            spec.rollback(rejected)
            spec.commitSpeculativeWrite()
            let confirmed = 4 - rejected
            if confirmed > 0 {
                _ = plain.update(
                    keys: positionCoded(from: 5, count: confirmed),
                    values: positionCoded(from: 105, count: confirmed))
            }
            let a = plain.snapshot()
            let b = spec.snapshot()
            XCTAssertEqual(a.offset, b.offset)
            let diff = abs(a.keys - b.keys).max().item(Float.self)
            XCTAssertLessThanOrEqual(diff, 0.0, "rejected=\(rejected) snapshot keys")
            let vdiff = abs(a.values - b.values).max().item(Float.self)
            XCTAssertLessThanOrEqual(vdiff, 0.0, "rejected=\(rejected) snapshot values")
        }
    }

    func testBackendSelectsFullHistoryRowsAndKeepsPrefixReuse() throws {
        let plan = CBv2LongContextAttentionPlan(
            modelType: "gpt_oss", chipFamily: "applegpu_g15d")
        let kinds: [CBv2LayerKind] = [
            CBv2LayerKind(attention: .slidingWindow(4), headDim: 4, kvHeads: 1, queryHeads: 1),
            CBv2LayerKind(
                attention: .full, hasSinks: true, headDim: 4, kvHeads: 1, queryHeads: 1),
            CBv2LayerKind(attention: .slidingWindow(4), headDim: 4, kvHeads: 1, queryHeads: 1),
            CBv2LayerKind(
                attention: .full, hasSinks: true, headDim: 4, kvHeads: 1, queryHeads: 1),
        ]
        let streamingBackend = CBv2ContiguousKVBackend(
            config: CBv2ContiguousBackendConfig(
                bytesCapacity: 8 << 20, kvDType: .float16, longContextAttention: plan))
        XCTAssertEqual(streamingBackend.prefixReuseBackend, .contiguousUnquantized)
        let streamingState = try streamingBackend.makeSequenceState(
            layerKinds: kinds, promptLength: 8, maxLength: 64)
        XCTAssertTrue(streamingState[0] is CBv2WindowedSequenceKV)
        XCTAssertTrue((streamingState[1] as? CBv2FullSequenceKV)?.streamsFullHistory == true)
        XCTAssertTrue(streamingState[2] is CBv2WindowedSequenceKV)
        XCTAssertTrue((streamingState[3] as? CBv2FullSequenceKV)?.streamsFullHistory == true)
        streamingBackend.release(streamingState)

        let parentBackend = CBv2ContiguousKVBackend(
            config: CBv2ContiguousBackendConfig(bytesCapacity: 8 << 20, kvDType: .float16))
        XCTAssertEqual(parentBackend.prefixReuseBackend, .contiguousUnquantized)
        let parentState = try parentBackend.makeSequenceState(
            layerKinds: kinds, promptLength: 8, maxLength: 64)
        XCTAssertTrue(parentState[0] is CBv2WindowedSequenceKV)
        XCTAssertTrue(parentState[1] is CBv2FullSequenceKV)
        XCTAssertTrue(parentState[3] is CBv2FullSequenceKV)
        parentBackend.release(parentState)

        let sharedKinds: [CBv2LayerKind] = [
            CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1),
            CBv2LayerKind(
                attention: .full, sharesKVWithLayer: 0, headDim: 4, kvHeads: 1, queryHeads: 1),
        ]
        let fallbackBackend = CBv2ContiguousKVBackend(
            config: CBv2ContiguousBackendConfig(
                bytesCapacity: 8 << 20, kvDType: .float16, longContextAttention: plan))
        let fallbackState = try fallbackBackend.makeSequenceState(
            layerKinds: sharedKinds, promptLength: 4, maxLength: 32)
        XCTAssertTrue(fallbackState[0] is CBv2FullSequenceKV)
        XCTAssertNil(fallbackState[1])
        fallbackBackend.release(fallbackState)
    }

    func testBatchedDecodeAndPackedPrefillStreamingRows() throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
        let offsets = [4, 6]
        let rows = offsets.map { _ in
            CBv2FullSequenceKV(
                promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
        }
        for (index, length) in offsets.enumerated() {
            _ = rows[index].update(
                keys: positionCoded(from: 0, count: length),
                values: positionCoded(from: 100, count: length))
        }
        // Batched B=2 decode (L=1).
        let decodeKeys = concatenated(
            [
                positionCoded(from: 4, count: 1), positionCoded(from: 6, count: 1),
            ], axis: 0)
        let decodeValues = concatenated(
            [
                positionCoded(from: 104, count: 1), positionCoded(from: 106, count: 1),
            ], axis: 0)
        let decodeQueries = concatenated(
            [
                queryValues(positions: [4]), queryValues(positions: [6]),
            ], axis: 0)
        let decodeOut = CBv2AttentionV1.updateAndAttend(
            rows: rows, kind: kind, queries: decodeQueries, keys: decodeKeys,
            values: decodeValues, scale: scale, sinks: nil, softcap: 2.0)
        eval(decodeOut)
        for (index, length) in offsets.enumerated() {
            let fullKeys = concatenated(
                [positionCoded(from: 0, count: length), positionCoded(from: length, count: 1)],
                axis: 2)
            let fullValues = concatenated(
                [
                    positionCoded(from: 100, count: length),
                    positionCoded(from: 100 + length, count: 1),
                ],
                axis: 2)
            let expected = expectedAttention(
                queries: queryValues(positions: [length]), fullKeys: fullKeys,
                fullValues: fullValues, queryPositions: [length],
                keyPositions: Array(0 ..< (length + 1)), softcap: 2.0)
            eval(expected)
            assertClose(
                decodeOut[index ..< (index + 1)], expected, "batched decode row \(index)")
        }

        // Packed B=2 prefill (L>1).
        let prefillRows = [0, 1].map { _ in
            CBv2FullSequenceKV(
                promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
        }
        for (index, length) in [5, 7].enumerated() {
            _ = prefillRows[index].update(
                keys: positionCoded(from: 0, count: length),
                values: positionCoded(from: 100, count: length))
        }
        let prefillKeys = concatenated(
            [
                positionCoded(from: 5, count: 3), positionCoded(from: 7, count: 3),
            ], axis: 0)
        let prefillValues = concatenated(
            [
                positionCoded(from: 105, count: 3), positionCoded(from: 107, count: 3),
            ], axis: 0)
        let prefillQueries = concatenated(
            [
                queryValues(positions: [5, 6, 7]), queryValues(positions: [7, 8, 9]),
            ], axis: 0)
        let prefillOut = CBv2AttentionV1.updateAndAttend(
            rows: prefillRows, kind: kind, queries: prefillQueries, keys: prefillKeys,
            values: prefillValues, scale: scale, sinks: nil, softcap: 2.0)
        eval(prefillOut)
        for (index, history) in [5, 7].enumerated() {
            let fullKeys = concatenated(
                [positionCoded(from: 0, count: history), positionCoded(from: history, count: 3)],
                axis: 2)
            let fullValues = concatenated(
                [
                    positionCoded(from: 100, count: history),
                    positionCoded(from: 100 + history, count: 3),
                ],
                axis: 2)
            let qPositions = Array(history ..< (history + 3))
            let expected = expectedAttention(
                queries: queryValues(positions: qPositions), fullKeys: fullKeys,
                fullValues: fullValues, queryPositions: qPositions,
                keyPositions: Array(0 ..< (history + 3)), softcap: 2.0)
            eval(expected)
            assertClose(
                prefillOut[index ..< (index + 1)], expected, "packed prefill row \(index)")
        }
    }

    func testSerialQueriesAndLearnedSinksStreaming() throws {
        let kind = CBv2LayerKind(
            attention: .full, hasSinks: true, headDim: 4, kvHeads: 1, queryHeads: 1)
        let row = CBv2FullSequenceKV(
            promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
        _ = row.update(
            keys: positionCoded(from: 0, count: 4),
            values: positionCoded(from: 100, count: 4))
        let keys = positionCoded(from: 4, count: 3)
        let values = positionCoded(from: 104, count: 3)
        let queries = queryValues(positions: [4, 5, 6])
        let sinks = MLXArray([Float(0.25)])
        let actual = CBv2AttentionV1.updateAndAttend(
            rows: [row], kind: kind, queries: queries, keys: keys, values: values,
            scale: scale, sinks: sinks, softcap: 2.0, serializeQueries: true)
        eval(actual)
        let fullKeys = concatenated([positionCoded(from: 0, count: 4), keys], axis: 2)
        let fullValues = concatenated([positionCoded(from: 100, count: 4), values], axis: 2)
        let expected = expectedAttention(
            queries: queries, fullKeys: fullKeys, fullValues: fullValues,
            queryPositions: [4, 5, 6], keyPositions: Array(0 ..< 7),
            softcap: 2.0, sinks: sinks)
        eval(expected)
        assertClose(actual, expected, "serial queries with learned sinks")

        let row2 = CBv2FullSequenceKV(
            promptLength: 0, maxLength: 4096, kvHeads: 1, headDim: 4, valueHeadDim: 4)
        _ = row2.update(
            keys: positionCoded(from: 0, count: 4),
            values: positionCoded(from: 100, count: 4))
        let actualSDPA = CBv2AttentionV1.updateAndAttend(
            rows: [row2], kind: kind, queries: queries, keys: keys, values: values,
            scale: scale, sinks: sinks, softcap: nil)
        eval(actualSDPA)
        let expectedSDPA = expectedAttention(
            queries: queries, fullKeys: fullKeys, fullValues: fullValues,
            queryPositions: [4, 5, 6], keyPositions: Array(0 ..< 7),
            softcap: nil, sinks: sinks)
        eval(expectedSDPA)
        assertClose(actualSDPA, expectedSDPA, "SDPA with learned sinks")
    }
}
