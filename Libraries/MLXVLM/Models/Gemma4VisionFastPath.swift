// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// The Gemma 4 vision tower without its repeated and scattered work.
///
/// The usual path computes the cosines and sines of the patch positions again in every block, for
/// the queries and for the keys, and runs a normalization as six or seven GPU operations. This
/// path computes the tables once per image and compiles the element-wise operations around each
/// mean into one. The formulas, their order and their types are those of the usual path, so every
/// output bit is the same.
enum Gemma4VisionFastPath {
    /// `1`, `true`, `yes` or `on` turn it on, any other value off; unset, it is on for an M5 Ultra
    /// only. Without `GEMMA4_` in its name: the provider binds that family to its saved prompts.
    static let environmentKey = "DARKBLOOM_GEMMA_VISION_FAST_PATH"
    static let defaultGPU = "applegpu_g17d"

    static func isEnabled(environment: [String: String], gpu: @autoclosure () -> String) -> Bool {
        guard let raw = environment[environmentKey] else { return gpu() == defaultGPU }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    private static let enabledByEnvironment = isEnabled(
        environment: ProcessInfo.processInfo.environment, gpu: GPU.deviceInfo().architecture)
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// The rotary tables of one image, as `applyMultidimensionalRope` computes them, over the full
    /// head width.
    struct RopeTables {
        private let axes: Int
        private let cosines: MLXArray
        /// With the sign `rotateHalf` gives the values: `(-x) * sin` is `x * (-sin)`, bit for bit.
        private let sines: MLXArray

        init(positions: MLXArray, headDim: Int, base: Float, dtype: DType) {
            axes = positions.dim(-1)
            let half = headDim / (2 * axes)
            let exponents = (2.0 / Float(2 * half)) * MLXArray(0 ..< half).asType(.float32)
            let timescale = pow(base, exponents)
            var cosines = [MLXArray]()
            var sines = [MLXArray]()
            for axis in 0 ..< axes {
                let angles =
                    positions[.ellipsis, axis ..< (axis + 1)].asType(.float32) / timescale
                let (cosine, sine) = (cos(angles).asType(dtype), sin(angles).asType(dtype))
                cosines += [cosine, cosine]
                sines += [-sine, sine]
            }
            self.cosines = expandedDimensions(concatenated(cosines, axis: -1), axis: 2)
            self.sines = expandedDimensions(concatenated(sines, axis: -1), axis: 2)
        }

        /// The usual path casts its tables to the type of the values it turns.
        var dtype: DType { cosines.dtype }

        func rotate(_ x: MLXArray) -> MLXArray {
            let half = x.dim(-1) / (2 * axes)
            let swapped = (0 ..< axes).flatMap { axis in
                [2 * axis + 1, 2 * axis].map { x[.ellipsis, ($0 * half) ..< (($0 + 1) * half)] }
            }
            return Gemma4VisionFastPath.turn(
                [x, cosines, concatenated(swapped, axis: -1), sines])[0]
        }
    }

    static func rmsNorm(_ x: MLXArray, weight: MLXArray?, eps: Float) -> MLXArray {
        let mean = square([x])[0].mean(axis: -1, keepDims: true)
        let inputs = [x, mean, MLXArray(eps)]
        return weight.map { scaleWeighted(inputs + [$0])[0] } ?? scale(inputs)[0]
    }

    private typealias Operation = @Sendable ([MLXArray]) -> [MLXArray]

    private static let turn = compiled { [$0[0] * $0[1] + $0[2] * $0[3]] }

    private static let square = compiled {
        let x = $0[0].asType(.float32)
        return [x * x]
    }

    private static let scale = compiled {
        [($0[0].asType(.float32) * rsqrt($0[1] + $0[2])).asType($0[0].dtype)]
    }

    private static let scaleWeighted = compiled {
        [
            (($0[0].asType(.float32) * rsqrt($0[1] + $0[2])) * $0[3].asType(.float32))
                .asType($0[0].dtype)
        ]
    }

    private static func compiled(_ body: @escaping Operation) -> Operation {
        MLXHardwareInfo.isCompiledDecodeSupported ? compile(shapeless: true, body) : body
    }
}
