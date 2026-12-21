// Copyright © 2026 Eigen Labs.

import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Qwen4 batched top-k block bitmap")
struct Qwen4ExpBlockBitmapTests {
    private typealias Bitmap = Qwen4ExpBlockBitmap

    @Test func limits() {
        let mixed = [512, 8192, 98_304]
        #expect(Bitmap.supports(rows: 3, width: 1, blocks: mixed, partitions: 32))
        #expect(Bitmap.supports(rows: 3, width: 2, blocks: [512, 1024, 8192], partitions: 1))
        #expect(!Bitmap.supports(rows: 3, width: 1, blocks: [512, 1024, 8193], partitions: 1))
        #expect(!Bitmap.supports(rows: 3, width: 2, blocks: [512, 1024, 98_305], partitions: 32))
        #expect(!Bitmap.supports(rows: 3, width: 2, blocks: [511, 1024, 9260], partitions: 5))
        #expect(!Bitmap.supports(rows: 3, width: 3, blocks: mixed, partitions: 32))
        #expect(!Bitmap.supports(rows: 1, width: 1, blocks: [512], partitions: 1))
        #expect(!Bitmap.supports(rows: 3, width: 2, blocks: mixed, partitions: 33))
    }

    @Test func identity() {
        var text = Qwen4ExpTextConfiguration()
        let gpu = "Apple M5 Ultra"
        let arch = "applegpu_g17d"
        text.modelType = "qwen4_moe_text"
        #expect(!Bitmap.matches(text, gpu: gpu, arch: arch))
        text.hiddenSize = 2048
        text.hiddenLayers = 40
        text.numExperts = 256
        text.numExpertsPerTok = 8
        text.moeIntermediateSize = 512
        text.sharedExpertIntermediateSize = 512
        #expect(Bitmap.matches(text, gpu: gpu, arch: arch))
        #expect(!Bitmap.matches(text, gpu: gpu, arch: "unknown"))
        #expect(!Bitmap.matches(text, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
        text.modelType = "qwen4_exp_text"
        #expect(!Bitmap.matches(text, gpu: gpu, arch: arch))
    }

    @Test(arguments: [false, true])
    func generatedSource(merged: Bool) throws {
        let source = try #require(Bitmap.source(merged: merged))
        #expect(!source.contains("qsa_bitonic_sort_512_1024"))
        #expect(!source.contains("out_count"))
        #expect(!source.contains("sel_idx"))
        #expect(source.contains("const uint drop = eq_total - tie_budget;"))
        #expect(source.contains("const uint idx = row_idx[pos];") == merged)
        #expect(source.contains("const uint idx = pos;") != merged)
    }

    @Test(.enabled(if: Device.defaultDevice().deviceType == .gpu
        && Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra"
        && GPU.deviceInfo().architecture == "applegpu_g17d"))
    func exactDeviceOutput() {
        let counts = Bitmap.preCheck()
        #expect(counts.0 == 1)
        #expect(counts.1 == 0)
        #expect(Bitmap.kernel(rows: 3, width: 2, blocks: [513, 5125, 9217], partitions: 5) != nil)
    }
}
