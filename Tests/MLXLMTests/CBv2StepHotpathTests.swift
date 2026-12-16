// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon

@Suite("CBv2 step hotpath cache", .serialized)
struct CBv2StepHotpathTests {
    private func withHotpath<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        let previous = CBv2StepHotpath.overrideForTesting
        CBv2StepHotpath.overrideForTesting = enabled
        defer { CBv2StepHotpath.overrideForTesting = previous }
        return try body()
    }

    @Test func switchIsOffUnlessGivenAnOnWord() {
        #expect(CBv2StepHotpath.enabled(environment: ["DARKBLOOM_CBV2_STEP_HOTPATH": "1"]))
        #expect(CBv2StepHotpath.enabled(environment: ["DARKBLOOM_CBV2_STEP_HOTPATH": "true"]))
        #expect(!CBv2StepHotpath.enabled(environment: ["DARKBLOOM_CBV2_STEP_HOTPATH": "0"]))
        #expect(!CBv2StepHotpath.enabled(environment: ["DARKBLOOM_CBV2_STEP_HOTPATH": "off"]))
        #expect(!CBv2StepHotpath.enabled(environment: [:]))
    }

    @Test func cachedPoolMetadataMatchesTheParentDerivation() throws {
        var kinds = [
            CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 8)
        ]
        var shared = kinds[0]
        shared.sharesKVWithLayer = 0
        kinds.append(shared)
        let config = PagedKVPoolConfig(capacityBytes: 1 << 20, maxPrefillChunk: 64)
        let sorted = try withHotpath(false) {
            let parent = try PagedKVPool(layerKinds: kinds, config: config)
            return parent.groups.keys.sorted { $0.sortKey < $1.sortKey }
        }
        let quantized = sorted.contains { $0.quantization != nil }
        for enabled in [false, true] {
            try withHotpath(enabled) {
                let pool = try PagedKVPool(layerKinds: kinds, config: config)
                #expect(pool.groupKeys == sorted)
                if enabled {
                    #expect(pool.orderedGroupKeys == sorted)
                    #expect(pool.orderedGroups.map(\.key) == sorted)
                    #expect(pool.poolHasQuantizedStorage == quantized)
                }
                let backend = try PagedKVBackend(layerKinds: kinds, config: config)
                #expect(backend.usesQuantizedStorage == quantized)
                _ = CBv2PagedWriteBoundary(pool: pool)
            }
        }
    }

    @Test func cachedScalarDimsKeepTheParallelArgMaxPick() throws {
        MLXRandom.seed(0x5A17)
        let logits = MLXRandom.normal([3, 9_001]).asType(.float32)
        let parent = try withHotpath(false) {
            try #require(CBv2ParallelArgMax.pick(logits))
        }
        let cached = try withHotpath(true) {
            try #require(CBv2ParallelArgMax.pick(logits))
        }
        #expect(parent.tokens.asArray(Int32.self) == cached.tokens.asArray(Int32.self))
        #expect(parent.nonFinite.asArray(Int32.self) == cached.nonFinite.asArray(Int32.self))
    }
}
