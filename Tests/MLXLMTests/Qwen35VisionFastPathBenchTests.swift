// Copyright © 2026 Eigen Labs.
//
// Lane-only vision-tower benchmark for `DARKBLOOM_QWEN35_VISION_FAST_PATH`.
// Skipped unless DARKBLOOM_RUN_QWEN35_VISION_BENCH=1; run on an assigned
// T3-HW GPU lane, never in ordinary CI shards.

import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen35VisionFastPathBenchTests: XCTestCase {

    private func parseGrids(_ raw: String) -> [THW] {
        raw.split(separator: ";").compactMap { part in
            let fields = part.split(separator: ",").compactMap { Int($0) }
            guard fields.count == 3 else { return nil }
            return THW(fields[0], fields[1], fields[2])
        }
    }

    private func milliseconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) * 1000
            + Double(duration.components.attoseconds) / 1e15
    }

    private func makeConfiguration(
        modelType: String = "qwen3_5", depth: Int
    ) throws -> Qwen3VLConfiguration.VisionConfiguration {
        let object: [String: Any] = [
            "model_type": modelType,
            "depth": depth,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "out_hidden_size": 4096,
            "num_heads": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
        ]
        return try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object))
    }

    func testVisionTowerOffVsOnTiming() throws {
        let environment = ProcessInfo.processInfo.environment
        try XCTSkipUnless(
            environment["DARKBLOOM_RUN_QWEN35_VISION_BENCH"] == "1",
            "Set DARKBLOOM_RUN_QWEN35_VISION_BENCH=1 on an assigned GPU lane")
        let depth = Int(environment["DARKBLOOM_QWEN35_VISION_BENCH_DEPTH"] ?? "") ?? 27
        let reps = max(1, Int(environment["DARKBLOOM_QWEN35_VISION_BENCH_REPS"] ?? "") ?? 7)
        let gridSpec = environment["DARKBLOOM_QWEN35_VISION_BENCH_GRIDS"] ?? "1,80,64"
        let grids = parseGrids(gridSpec)
        XCTAssertFalse(grids.isEmpty, "invalid DARKBLOOM_QWEN35_VISION_BENCH_GRIDS")
        let modelType = environment["DARKBLOOM_QWEN35_VISION_BENCH_MODEL_TYPE"] ?? "qwen3_5"
        let configuration = try makeConfiguration(modelType: modelType, depth: depth)
        let patchWidth =
            3 * configuration.temporalPatchSize * configuration.patchSize * configuration.patchSize
        let rows = grids.reduce(0) { $0 + $1.t * $1.h * $1.w }
        let pixels = MLXRandom.normal([rows, patchWidth], key: MLXRandom.key(101))
        eval(pixels)

        let offModel = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
            let model = Qwen3VLVision.VisionModel(configuration)
            SyntheticModel.randomize(model, seed: 101)
            return model
        }
        let onModel = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            let model = Qwen3VLVision.VisionModel(configuration)
            SyntheticModel.randomize(model, seed: 101)
            return model
        }
        XCTAssertFalse(offModel.fastPathEnabled)
        XCTAssertTrue(onModel.fastPathEnabled)

        func run(_ model: Qwen3VLVision.VisionModel) -> (MLXArray, [MLXArray]) {
            let output = model(pixels, gridTHW: grids)
            eval(output.0)
            if !output.1.isEmpty { eval(output.1) }
            StreamOrDevice.default.stream.synchronize()
            return output
        }

        let offReference = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
            run(offModel)
        }
        let onReference = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            run(onModel)
        }
        let offValues = offReference.0.asArray(Float.self).map(\.bitPattern)
        let onValues = onReference.0.asArray(Float.self).map(\.bitPattern)
        let bitwiseEqual = offValues == onValues

        var offTimes: [Double] = []
        var onTimes: [Double] = []
        for rep in 0 ..< reps {
            if rep.isMultiple(of: 2) {
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
                    offTimes.append(measure { run(offModel) })
                }
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
                    onTimes.append(measure { run(onModel) })
                }
            } else {
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
                    onTimes.append(measure { run(onModel) })
                }
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
                    offTimes.append(measure { run(offModel) })
                }
            }
        }
        offTimes.sort()
        onTimes.sort()
        let offMedian = offTimes[offTimes.count / 2]
        let onMedian = onTimes[onTimes.count / 2]
        let gridValues = grids.map { grid -> [Int] in [grid.t, grid.h, grid.w] }
        let receipt: [String: Any] = [
            "model_type": modelType,
            "depth": depth,
            "grids": gridValues,
            "patches": rows,
            "patch_width": patchWidth,
            "reps": reps,
            "off_median_ms": offMedian,
            "on_median_ms": onMedian,
            "speedup": offMedian / onMedian,
            "bitwise_equal": bitwiseEqual,
            "device": Device.defaultDevice().deviceType.rawValue,
            "note": "synthetic random weights; off/on interleaved same process",
        ]
        let data = try JSONSerialization.data(
            withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
        let text = String(decoding: data, as: UTF8.self)
        if let path = environment["DARKBLOOM_QWEN35_VISION_BENCH_RECEIPT"], !path.isEmpty {
            try data.write(to: URL(fileURLWithPath: path))
        }
        print(text)
        XCTAssertTrue(bitwiseEqual, "fast path must be bit-identical to the parent tower")
        XCTAssertGreaterThan(offMedian, 0)
    }

    private func measure(_ body: () -> Void) -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        body()
        return milliseconds(start.duration(to: clock.now))
    }
}
