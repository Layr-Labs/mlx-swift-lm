// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// The padded-sinks cache must retain its source array, not only its object
/// identifier: deallocating the source and reusing its address must never
/// serve the previous sinks' bytes for a new array.
@Suite("Paged layer cache sinks source identity", .serialized)
struct PagedLayerCacheSinksTests {
    @Test func cachedSinksRetainSourceAndReplaceOnNewArray() throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: PagedKVPoolConfig(
                capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 64,
                nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20))
        let layer = try #require(backend.makeLayerCaches()[0] as? PagedLayerCache)

        weak var weakSource: MLXArray?
        var first: MLXArray?
        var source: MLXArray? = MLXArray([Float(1), 2, 3]).asType(.bfloat16)
        weakSource = source
        first = layer.preparedSinks(source)
        source = nil

        #expect(weakSource != nil, "cache dropped the source array and left an ABA key")
        #expect(layer.cachedSinksSource != nil)
        let firstArray = try #require(first)
        #expect(firstArray.shape == [8])
        #expect(firstArray.dtype == .float32)
        let firstValues = firstArray.asArray(Float.self)
        #expect(firstValues[0] == 1 && firstValues[1] == 2 && firstValues[2] == 3)
        #expect(firstValues.dropFirst(3).allSatisfy { $0 == 0 })
        #expect(layer.preparedSinks(layer.cachedSinksSource) === firstArray)

        let replacement = MLXArray([Float(9), 8, 7]).asType(.bfloat16)
        let second = try #require(layer.preparedSinks(replacement))
        #expect(second !== firstArray, "new source array reused stale cached sinks")
        #expect(layer.cachedSinksSource === replacement)
        let secondValues = second.asArray(Float.self)
        #expect(secondValues[0] == 9 && secondValues[1] == 8 && secondValues[2] == 7)
        #expect(secondValues.dropFirst(3).allSatisfy { $0 == 0 })
        #expect(layer.preparedSinks(replacement) === second)
    }
}
