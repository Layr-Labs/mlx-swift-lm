// Gemma 4's sliding prompt attention: equal query blocks that share one SDPA
// call must give the bytes of one call per block.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("CBv2 composed query block groups", .serialized)
struct CBv2ComposedBlockGroupTests {
    private let blockSize = 128
    private let headDim = 256

    private func tensor(_ shape: [Int], dtype: DType, seed: UInt64) -> MLXArray {
        var state = seed
        let values: [Float] = (0 ..< shape.reduce(1, *)).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1
            return Float(Int((state >> 32) & 0xffff) - 32_768) / 32_768
        }
        return MLXArray(values).reshaped(shape).asType(dtype)
    }

    private func run(
        window: Int, queryHeads: Int, kvHeads: Int, history: Int, chunks: [Int], dtype: DType,
        grouped: Bool
    ) throws -> (outputs: [MLXArray], calls: Int) {
        let kind = CBv2LayerKind(
            attention: .slidingWindow(window), hasSinks: false, headDim: headDim,
            kvHeads: kvHeads, queryHeads: queryHeads)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 256 << 20, dtype: dtype, maxPrefillChunk: 2048,
                nominalMaxSequenceLength: 8192, segmentSizeBytes: 4 << 20,
                layerDTypes: [dtype]))
        let cache = backend.makeLayerCaches()[0]
        cache.batchesUniformQueryBlocks = grouped
        let state = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 8192, maxLength: 8192)
        defer {
            eval(cache.innerState())
            cache.setRows([])
            backend.release(state)
        }
        let row = try #require(state[0] as? PagedSequenceKV)
        cache.setRows([row])
        var offset = 0
        var outputs: [MLXArray] = []
        for count in (history > 0 ? [history] : []) + chunks {
            let seed = UInt64(offset + count)
            let q = tensor([1, queryHeads, count, headDim], dtype: dtype, seed: seed + 31)
            let k = tensor([1, kvHeads, count, headDim], dtype: dtype, seed: seed + 47)
            let v = tensor([1, kvHeads, count, headDim], dtype: dtype, seed: seed + 59)
            eval(q, k, v)
            let output = cache.updateAndAttend(
                queries: q, keys: k, values: v, scale: 1, sinks: nil)
            eval([output] + cache.innerState())
            #expect(!backend.pool.writeValidation.isFaulted)
            outputs.append(output)
            offset += count
        }
        return (outputs, cache.batchedQueryBlockCallsForTesting)
    }

    @Test(arguments: [(1024, 16, 8), (513, 16, 8), (1024, 8, 8)])
    func groupsMatchSingleBlocks(window: Int, queryHeads: Int, kvHeads: Int) throws {
        try #require(CBv2AttentionV1.queryBlockSize == blockSize)
        let groupsBlocks =
            CBv2AttentionV1.composedBlockGroup > 1 && MiMoV26NAXGatherQMM.naxAvailable
        for (history, chunks) in [
            (0, [2048, 2048]), (0, [2048, 1152]), (1543, [641, 2048]), (2048, [2031]),
            (0, [1031, 777]), (1024, [512, 513]),
        ] {
            let single = try run(
                window: window, queryHeads: queryHeads, kvHeads: kvHeads, history: history,
                chunks: chunks, dtype: .bfloat16, grouped: false)
            let groups = try run(
                window: window, queryHeads: queryHeads, kvHeads: kvHeads, history: history,
                chunks: chunks, dtype: .bfloat16, grouped: true)
            #expect(single.calls == 0)
            #expect((groups.calls > 0) == groupsBlocks)
            for (a, b) in zip(single.outputs, groups.outputs) {
                #expect(a.shape == b.shape)
                let same = a.asData(access: .copy).data == b.asData(access: .copy).data
                #expect(same, "history \(history), chunks \(chunks), \(a.dim(2)) queries")
            }
        }
    }

    @Test func groupsAreOnByDefaultOnlyOnM5Ultra() {
        #expect(CBv2AttentionV1.blockGroup(nil, gpu: "Apple M5 Ultra") == 4)
        #expect(CBv2AttentionV1.blockGroup("0", gpu: "Apple M5 Ultra") == 0)
        for gpu in ["Apple M5 Max", "Apple M5 Pro", "Apple M5", "Apple M3 Ultra", ""] {
            #expect(CBv2AttentionV1.blockGroup(nil, gpu: gpu) == 1, "\(gpu)")
            #expect(CBv2AttentionV1.blockGroup("17", gpu: gpu) == 1, "\(gpu)")
            #expect(CBv2AttentionV1.blockGroup("4", gpu: gpu) == 4, "\(gpu)")
        }
    }

    /// One call per block for shapes MLX does not compute per batch entry with
    /// fixed tiles, or that have not been checked.
    @Test func otherShapesKeepSingleBlocks() throws {
        for (heads, kv, dtype) in [(4, 1, DType.bfloat16), (16, 8, DType.float32)] {
            let result = try run(
                window: 1024, queryHeads: heads, kvHeads: kv, history: 2048, chunks: [2048],
                dtype: dtype, grouped: true)
            #expect(result.calls == 0)
        }
    }
}
