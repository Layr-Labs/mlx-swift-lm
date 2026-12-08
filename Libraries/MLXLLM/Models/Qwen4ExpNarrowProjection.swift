// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `Qwen4ExpNarrowQMV` for a GDN mixer's `Linear` banks: the affine
/// `QuantizedLinear` checks of `Qwen4ExpAffineQMM.tryMatmul`, then the
/// narrow tile; nil (the caller keeps its route) for anything else.
enum Qwen4ExpNarrowProjection {
    static func quantized(_ linear: Linear)
        -> (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int)?
    {
        guard let quantized = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            let biases = quantized.biases
        else { return nil }
        return (quantized.weight, quantized.scales, biases, quantized.bits, quantized.groupSize)
    }

    static func apply(_ linear: Linear, _ x: MLXArray, role: Qwen4ExpNarrowQMV.Role) -> MLXArray? {
        guard Qwen4ExpAffineQMM.isEnabled(), let bank = quantized(linear) else { return nil }
        return Qwen4ExpNarrowQMV.tryApply(
            x: x, weight: bank.weight, scales: bank.scales, biases: bank.biases, bits: bank.bits,
            groupSize: bank.groupSize, role: role)
    }

    static func preCheck(_ linear: Linear, role: Qwen4ExpNarrowQMV.Role)
        -> (checked: Int, failed: Int)
    {
        guard Qwen4ExpAffineQMM.isEnabled(), let bank = quantized(linear) else { return (0, 0) }
        return Qwen4ExpNarrowQMV.preCheck(
            weight: bank.weight, scales: bank.scales, biases: bank.biases, bits: bank.bits,
            groupSize: bank.groupSize, role: role)
    }
}
