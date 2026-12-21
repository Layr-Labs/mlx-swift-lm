// Copyright © 2026 Eigen Labs.

import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Native three-stream verification head")
struct Qwen4ExpThreePairHeadTests {
    @Test func modelGate() {
        var c = Qwen4ExpTextConfiguration()
        let gpu = "Apple M5 Ultra"
        let arch = "applegpu_g17d"
        c.modelType = "qwen4_moe_text"
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        c.hiddenSize = 2048
        c.hiddenLayers = 40
        c.numExperts = 256
        c.numExpertsPerTok = 8
        c.moeIntermediateSize = 512
        c.sharedExpertIntermediateSize = 512
        #expect(Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        c.modelType = "qwen4_moe"
        #expect(Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: "unknown"))
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
        c.tieWordEmbeddings = true
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        c.tieWordEmbeddings = false
        c.vocabularySize -= 1
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        c.vocabularySize += 1
        c.modelType = "qwen4_exp_text"
        #expect(!Qwen4ExpThreePairHead.matches(c, gpu: gpu, arch: arch))
        #expect(!CBv2ParallelArgMax.DeferredValidVocab().permitsThreePairHead)
    }

    @Test func copyLaneMustBeIdle() {
        let lane = CBv2MTPCopyPrefixScope.Adjacent()
        #expect(Qwen4ExpThreePairHead.idle(nil))
        #expect(Qwen4ExpThreePairHead.idle(lane))
        lane.started = true
        #expect(!Qwen4ExpThreePairHead.idle(lane))
        lane.started = false
        lane.leadWindows = ([1], [2])
        #expect(!Qwen4ExpThreePairHead.idle(lane))
        lane.leadWindows = nil
        lane.extraRoots = [MLXArray(Int32(1))]
        #expect(!Qwen4ExpThreePairHead.idle(lane))
    }

    @Test func overlappingViews() throws {
        let values = (0 ..< 6).flatMap { repeatElement(Float($0), count: 2048) }
        let parent = MLXArray(values, [3, 2, 2048])
        #expect(Qwen4ExpThreePairHead.inputs(parent) == nil)
        let bf = parent.asType(.bfloat16)
        #expect(Qwen4ExpThreePairHead.inputs(bf.reshaped([1, 6, 2048])) == nil)
        #expect(Qwen4ExpThreePairHead.inputs(bf.reshaped([2, 3, 2048])) == nil)
        let (a, b) = try #require(Qwen4ExpThreePairHead.inputs(bf))
        #expect(a.shape == [1, 4, 2048])
        #expect(b.shape == [1, 4, 2048])
        #expect(a.asType(.float32).asArray(Float.self) == Array(values.prefix(8192)))
        #expect(b.asType(.float32).asArray(Float.self) == Array(values.suffix(8192)))
    }

    @Test func oneFlagPerPhysicalPosition() throws {
        let ids = [Int32(21), 13, 5, 8, 0, 248_000]
        let state = MLXArray.zeros([41], dtype: .uint32)
        for mask in 0 ..< 64 {
            let flags = (0 ..< 6).map { Int32((mask >> $0) & 1) }
            let parts = [
                MLXArray(Array(ids.prefix(4))), MLXArray(Array(flags.prefix(4))),
                MLXArray(Array(ids.suffix(4))), MLXArray(Array(flags.suffix(4))), state,
            ]
            let actual = try #require(Qwen4ExpThreePairHead.unpack(parts))
            #expect(actual.tokens.asArray(Int32.self) == ids)
            #expect(actual.flags.asArray(Int32.self) == flags)
        }
        #expect(Qwen4ExpThreePairHead.unpack([]) == nil)
        #expect(Qwen4ExpThreePairHead.unpack(Array(repeating: state, count: 5)) == nil)
    }
}
