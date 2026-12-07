import Foundation
import MLX

@testable import MLXLMCommon

/// Shared helpers for the Qwen4Exp kernel tests.
///
/// The reference of each quantized kernel dequantizes the packed weight to
/// float32 and multiplies in float32. The kernels keep a float32
/// accumulator and round the output once to bfloat16 or float16, so the
/// difference is near one rounding step of the output dtype.
enum Qwen4ExpKernelSupport {

    /// A packed affine weight with seeded random values.
    ///
    /// `shape` is `[outputs, inputs]` or `[experts, outputs, inputs]`. The
    /// values are normal with a standard deviation of `1 / sqrt(inputs)`, so
    /// one output of a product with a unit normal input has a standard
    /// deviation near 1.
    static func packed(
        _ shape: [Int], bits: Int, groupSize: Int, dtype: DType = .bfloat16, seed: UInt64
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let inputs = shape[shape.count - 1]
        let values =
            (MLXRandom.normal(shape, key: MLXRandom.key(seed))
            * Float(1 / Double(inputs).squareRoot())).asType(dtype)
        let (weight, scales, biases) = MLX.quantized(
            values, groupSize: groupSize, bits: bits, mode: .affine)
        let offsets = biases ?? MLXArray.zeros(like: scales)
        eval(weight, scales, offsets)
        return (weight, scales, offsets)
    }

    /// A packed 4-bit, group-64 expert bank `[experts, outputs, inputs]` with
    /// bfloat16 scales and offsets, without a dense float copy. Eight random
    /// experts repeat over the bank (`experts` is a multiple of 8); the
    /// scales differ for every expert. Each weight is `scale * (q - 8)`.
    static func expertBank(
        experts: Int, outputs: Int, inputs: Int, seed: UInt64
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let base = MLXRandom.randInt(
            0 ..< Int32(1 << 30), [8, outputs, inputs / 8], key: MLXRandom.key(seed)
        ).asType(.uint32)
        let weight = tiled(base, repetitions: [experts / 8, 1, 1])
        let scales =
            (abs(MLXRandom.normal([experts, outputs, inputs / 64], key: MLXRandom.key(seed + 1)))
            * Float(0.004) + Float(0.008)).asType(.bfloat16)
        let biases = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
        eval(weight, scales, biases)
        return (weight, scales, biases)
    }

    /// The exact bits of `value`, widened to float32 (bfloat16 and float16
    /// widen exactly).
    static func bitPatterns(_ value: MLXArray) -> [UInt32] {
        value.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    /// FNV-1a 64 of the UTF-8 bytes. The tests pin the Flash-Next kernel
    /// sources with it: MLX compiles a JIT kernel from its source text, so
    /// identical text with identical template values gives the same binary.
    static func fnv1a64(_ text: String) -> UInt64 {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        return hash
    }

    /// The packed weight as float32 values, with float32 scales and biases.
    static func dequantizedFloat32(
        _ weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    ) -> MLXArray {
        dequantized(
            weight, scales: scales.asType(.float32), biases: biases.asType(.float32),
            groupSize: groupSize, bits: bits, mode: .affine)
    }

    /// Seeded unit normal input in `dtype`.
    static func input(_ shape: [Int], dtype: DType = .bfloat16, seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
        eval(x)
        return x
    }

    static func maxAbsDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    }

    /// True when `|actual - expected| <= atol + rtol * |expected|` for each
    /// element.
    static func isClose(
        _ actual: MLXArray, _ expected: MLXArray, atol: Float, rtol: Float
    ) -> Bool {
        let a = actual.asType(.float32)
        let e = expected.asType(.float32)
        return all(abs(a - e) .<= (abs(e) * rtol + atol)).item(Bool.self)
    }

    /// True when `value` is nil. The kernels return nil for inputs outside
    /// their contract.
    static func isNil<T>(_ value: T?) -> Bool {
        value == nil
    }

    static func isEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && all(a .== b).item(Bool.self)
    }

    /// Sets the process environment variables in `values` for the time of
    /// `body`, then restores the old values. `Qwen4ExpEnvironment` keeps a
    /// snapshot, so the snapshot is read again before and after `body`.
    ///
    /// CI runs the tests with `--no-parallel`. The suites that call this
    /// function are also `.serialized`.
    static func withEnvironment<T>(
        _ values: [String: String?], _ body: () throws -> T
    ) rethrows -> T {
        var previous: [String: String?] = [:]
        for (name, value) in values {
            previous.updateValue(ProcessInfo.processInfo.environment[name], forKey: name)
            if let value {
                setenv(name, value, 1)
            } else {
                unsetenv(name)
            }
        }
        Qwen4ExpEnvironment.refresh()
        defer {
            for (name, value) in previous {
                if let value {
                    setenv(name, value, 1)
                } else {
                    unsetenv(name)
                }
            }
            Qwen4ExpEnvironment.refresh()
        }
        return try body()
    }
}
