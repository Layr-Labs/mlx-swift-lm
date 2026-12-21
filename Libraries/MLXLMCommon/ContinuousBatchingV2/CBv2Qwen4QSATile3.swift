// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// W=4 QSA tile. The existing MLXLMCommon kernel pads unused projection
/// slots. Only the standard geometry table requires a fourth bank.
/// The caller verifies the complete dense path at load, including index keys.
public enum CBv2Qwen4QSATile3 {
    public static let environmentKey = "DARKBLOOM_QWEN4_QSA_TILE3"

    public static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let outputDims = [8192, 512, 512]
    static func accepts(_ projections: [Qwen4ExpTileProjection]) -> Bool {
        guard projections.count == 3, projections.allSatisfy({ $0.weight.ndim == 2 }),
            projections.map({ $0.weight.dim(0) }) == outputDims
        else { return false }
        for p in projections {
            guard p.bits == 8, p.groupSize == 64, p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.weight.dim(1) == 2048 * p.bits / 32,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.scales.shape == [p.weight.dim(0), 2048 / p.groupSize],
                p.biases.shape == p.scales.shape
            else { return false }
        }
        return true
    }

    public static func project(x: MLXArray, projections: [Qwen4ExpTileProjection]) -> [MLXArray]? {
        guard enabledInProcess, Qwen4ExpTileQMV.enabledInProcess,
            Qwen4ExpTileQMV.qsaFoldEnabledInProcess,
            Qwen4ExpAffineQMV.isEnabled(environment: Qwen4ExpEnvironment.snapshot),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == 2048
        else { return nil }
        let rows = x.size / 2048
        guard rows == 4, let geometry = Qwen4ExpTileQMV.qsaFoldTiles[rows], accepts(projections),
            let ys = Qwen4ExpTileQMV.applyFold(
                x: x, projections: projections, rows: rows, leading: Array(x.shape.dropLast()),
                geometry: geometry)
        else { return nil }
        for _ in 0 ..< 3 { Qwen4ExpAffineQMVInvocation.recordNative() }
        return ys
    }
}
