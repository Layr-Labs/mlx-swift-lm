// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXVLM

@Suite("Gemma 4 vision fast path", .serialized)
struct Gemma4VisionFastPathTests {
    /// The head width and pooling of Gemma 4 26B with fewer and narrower blocks.
    private func tower(_ dtype: DType) throws -> Gemma4VisionTower {
        let json = """
            {
                "hidden_size": 144, "intermediate_size": 208, "num_hidden_layers": 3,
                "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 72,
                "rms_norm_eps": 1e-6, "patch_size": 16, "position_embedding_size": 512,
                "default_output_length": 40, "pooling_kernel_size": 3, "standardize": true,
                "rope_parameters": {"rope_theta": 100.0}
            }
            """
        let tower = Gemma4VisionTower(
            try JSONDecoder().decode(Gemma4VisionConfig.self, from: Data(json.utf8)))
        let weights = tower.parameters().flattened().enumerated().map { index, item in
            (
                item.0,
                (MLXRandom.normal(item.1.shape, key: MLXRandom.key(UInt64(index))) * 0.2
                    + (item.1.ndim == 1 ? 1 : 0)).asType(dtype)
            )
        }
        try tower.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(tower)
        return tower
    }

    @Test(
        "Every output bit is the one of the usual path, with and without padding",
        arguments: [DType.bfloat16, .float16, .float32])
    func bitsStayTheSame(dtype: DType) throws {
        let tower = try tower(dtype)
        for (index, (rows, columns)) in [(5, 8), (8, 5), (6, 6), (1, 40), (3, 2), (1, 1)]
            .enumerated()
        {
            let pixels = MLXRandom.uniform(
                low: 0, high: 1, [1 + index % 2, 3, rows * 48, columns * 48],
                key: MLXRandom.key(UInt64(100 + index)))
            let bytes = [false, true].map { fast in
                Gemma4VisionFastPath.$enabledOverride.withValue(fast) {
                    let features = tower(pixels)
                    #expect(features.dtype == dtype && features.shape[1] == 40)
                    return features.asData(access: .copy).data
                }
            }
            #expect(bytes[0] == bytes[1], "\(rows) x \(columns) cells, \(dtype)")
            #expect(Set(bytes[0]).count > 32)
        }
    }

    /// Patches in one type and queries in another: the tables made for the patches do not fit.
    @Test("Queries of another type than the patches take the usual path")
    func mixedTypes() throws {
        let tower = try tower(.bfloat16)
        let wide = tower.parameters().flattened().filter { $0.0.contains("self_attn") }
        #expect(!wide.isEmpty)
        try tower.update(
            parameters: ModuleParameters.unflattened(
                wide.map { ($0.0, $0.1.asType(.float32)) }), verify: [])
        let pixels = MLXRandom.uniform(low: 0, high: 1, [1, 3, 240, 336], key: MLXRandom.key(5))
        let bytes = [false, true].map { fast in
            Gemma4VisionFastPath.$enabledOverride.withValue(fast) {
                tower(pixels).asData(access: .copy).data
            }
        }
        #expect(bytes[0] == bytes[1])
    }

    @Test("Unset, it is on for an M5 Ultra only; the switch decides on every GPU")
    func switchAndDefault() {
        let key = Gemma4VisionFastPath.environmentKey
        #expect(key == "DARKBLOOM_GEMMA_VISION_FAST_PATH")
        func on(_ value: String?, _ gpu: String) -> Bool {
            Gemma4VisionFastPath.isEnabled(
                environment: value.map { [key: $0] } ?? [:], gpu: gpu)
        }
        #expect(on(nil, "applegpu_g17d"))
        for gpu in ["applegpu_g17s", "applegpu_g16d", "applegpu_g17g", ""] {
            #expect(!on(nil, gpu))
        }
        for gpu in ["applegpu_g17d", "applegpu_g15s"] {
            for value in ["1", " On ", "true", "yes"] { #expect(on(value, gpu)) }
            for value in ["0", "off", "", "2"] { #expect(!on(value, gpu)) }
        }
    }
}
