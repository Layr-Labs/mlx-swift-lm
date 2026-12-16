// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon

@Suite("CBv2 step hotpath cache", .serialized)
struct CBv2StepHotpathTests {
    private func withHotpath<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        try CBv2StepHotpath.$overrideForTesting.withValue(enabled) {
            try body()
        }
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

    @Test func cachedMetadataFallsBackWhenPoolWasBuiltWithSwitchOff() throws {
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 8)
        ]
        let config = PagedKVPoolConfig(capacityBytes: 1 << 20, maxPrefillChunk: 64)
        let pool = try withHotpath(false) {
            try PagedKVPool(layerKinds: kinds, config: config)
        }
        let backend = try withHotpath(false) {
            try PagedKVBackend(layerKinds: kinds, config: config)
        }
        let sorted = pool.groups.keys.sorted { $0.sortKey < $1.sortKey }
        let quantized = sorted.contains { $0.quantization != nil }
        try withHotpath(true) {
            #expect(pool.orderedGroupKeys.isEmpty)
            #expect(pool.groupKeys == sorted)
            #expect(pool.hotpathOrderedGroups.map(\.key) == sorted)
            #expect(pool.hotpathHasQuantizedStorage == quantized)
            #expect(backend.usesQuantizedStorage == quantized)
            let boundary = CBv2PagedWriteBoundary(pool: pool)
            boundary.discardFailedGraphAfterSynchronization()
        }
    }

    @Test func cachedZeroSinksMatchFreshZerosAndAreBounded() throws {
        let small = CBv2StepHotpath.zeroSinkArray(queryHeads: 4)
        let same = CBv2StepHotpath.zeroSinkArray(queryHeads: 4)
        #expect(ObjectIdentifier(small) == ObjectIdentifier(same))
        #expect(small.shape == [8])
        #expect(small.dtype == .float32)
        #expect(small.asArray(Float.self).allSatisfy { $0 == 0 })
        let wide = CBv2StepHotpath.zeroSinkArray(queryHeads: 16)
        #expect(wide.shape == [16])
        #expect(wide.dtype == .float32)
        #expect(wide.asArray(Float.self).allSatisfy { $0 == 0 })
        for heads in 1 ... 40 {
            let zeros = CBv2StepHotpath.zeroSinkArray(queryHeads: heads)
            #expect(zeros.shape == [max(8, heads)])
            #expect(zeros.asArray(Float.self).allSatisfy { $0 == 0 })
        }
    }
}
