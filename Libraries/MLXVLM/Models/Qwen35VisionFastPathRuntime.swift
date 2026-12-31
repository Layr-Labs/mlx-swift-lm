// Copyright © 2026 Eigen Labs.
//
// Runtime side of `DARKBLOOM_QWEN35_VISION_FAST_PATH` (see the pure
// `Qwen35VisionFastPath`). The switch is read once per process, or for a
// Qwen4 tower once per model; with it off or on an unsupported model type/GPU
// family the vision tower runs its parent path unchanged.

import Foundation
import MLX
import MLXLMCommon

enum Qwen35VisionFastPathRuntime {
    /// Read once. With the switch off the GPU architecture is never queried.
    private static let enabledByEnvironment: Bool = {
        guard Qwen35VisionFastPath.enabled(environment: ProcessInfo.processInfo.environment)
        else { return false }
        let family = AffineQuantizedVectors.family(GPU.deviceInfo().architecture)
        return Qwen35VisionFastPath.supportedChipFamilies.contains(family)
    }()

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    /// Tests only: called when the fast path builds its shared rotary table.
    @TaskLocal static var rotaryTableBuiltProbe: (@Sendable () -> Void)?

    static func enabled(forVisionModelType modelType: String) -> Bool {
        if let enabledOverride {
            return enabledOverride
                && Qwen35VisionFastPath.supportedVisionModelTypes.contains(modelType)
        }
        if modelType == Qwen35VisionFastPath.qwen4VisionModelType {
            return Qwen35VisionFastPath.enabled(
                environment: ProcessInfo.processInfo.environment, visionModelType: modelType,
                gpu: GPU.deviceInfo().architecture)
        }
        guard enabledByEnvironment else { return false }
        return Qwen35VisionFastPath.supportedVisionModelTypes.contains(modelType)
    }

    /// One `cos`/`sin` pair, expanded and tiled as the parent
    /// `Qwen3VLVision.applyRotary` does for each block and each of Q/K.
    struct RotaryTable {
        let cosValues: MLXArray
        let sinValues: MLXArray

        init(freqs: MLXArray) {
            var cosVals = cos(freqs)
            var sinVals = sin(freqs)

            cosVals = expandedDimensions(cosVals, axis: 1)
            cosVals = tiled(cosVals, repetitions: [1, 1, 2])
            cosVals = expandedDimensions(cosVals, axis: 0)

            sinVals = expandedDimensions(sinVals, axis: 1)
            sinVals = tiled(sinVals, repetitions: [1, 1, 2])
            sinVals = expandedDimensions(sinVals, axis: 0)

            cosValues = cosVals
            sinValues = sinVals
            Qwen35VisionFastPathRuntime.rotaryTableBuiltProbe?()
        }

        func apply(_ tensor: MLXArray) -> MLXArray {
            let rotated = (tensor * cosValues) + (Qwen3VLVision.rotateHalf(tensor) * sinValues)
            return rotated.asType(tensor.dtype)
        }
    }
}
