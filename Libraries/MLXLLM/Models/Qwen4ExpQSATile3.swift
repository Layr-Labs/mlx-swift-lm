// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A dense PR #25 window still writes raw index keys. Return the three tile
/// outputs and the 128-row key-only projection in the usual fourth slot.
enum Qwen4ExpQSATile3 {
    static func packed(_ linears: [Linear], rows: Int) -> [Qwen4ExpMoEDecodeFolds.Packed]? {
        guard linears.count == 3 else { return nil }
        var out: [Qwen4ExpMoEDecodeFolds.Packed] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows) else { return nil }
            out.append(p)
        }
        return out
    }

    static func project(_ x: MLXArray, _ linears: [Linear], key: Linear?) -> [MLXArray]? {
        guard Qwen4ExpQSAProjectionFold.isEnabled, x.shape == [1, 4, 2048],
            let key, let projections = packed(linears, rows: 4),
            let qkv = CBv2Qwen4QSATile3.project(x: x, projections: projections),
            qkv.count == 3
        else { return nil }
        return qkv + [Qwen4ExpAffineQMM.apply(key, x)]
    }

    /// Compare every output bit with the existing four-projection path,
    /// slicing its 640-wide index output exactly as the dense caller does.
    static func preCheck(_ linears: [Linear], index: Linear, key: Linear?) -> Bool {
        guard let key else { return false }
        for seed: UInt64 in [9_315, 9_316] {
            let x = (MLXRandom.normal([1, 4, 2048], key: MLXRandom.key(seed))
                * Float(seed == 9_315 ? 0.5 : 4)).asType(.bfloat16)
            guard let got = project(x, linears, key: key),
                let stock = Qwen4ExpQSAProjectionFold.project(x, linears + [index], tile: true),
                stock.count == 4, stock[3].shape == [1, 4, 640]
            else { return false }
            let wanted = [stock[0], stock[1], stock[2], stock[3][0..., 0..., 512...]]
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got + wanted)
            for (a, b) in zip(got, wanted) {
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == a.dtype else {
                    return false
                }
                let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if differing != 0 { return false }
            }
        }
        return true
    }
}
