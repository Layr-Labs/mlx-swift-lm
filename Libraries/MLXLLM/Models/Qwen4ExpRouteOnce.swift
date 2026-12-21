// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// One SIMD group per 256-logit row before the indexed MoE front, instead
/// of repeating the same route in both SIMD groups of every expert tile.
/// No cross-row dependencies. Opt-in only:
/// `DARKBLOOM_QWEN4_MOE_ROUTE_ONCE=1`; unset excludes this candidate.
enum Qwen4ExpRouteOnce {
    static let enabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_ROUTE_ONCE"] == "1"
    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: [Int: MLXFast.MLXFastKernel.Launch] = [:]

    private static func width(_ logits: MLXArray) -> Int? {
        guard enabled, logits.dtype == .bfloat16, logits.ndim == 3, logits.dim(0) == 1,
            logits.dim(2) == 256, (1 ... 4).contains(logits.dim(1))
        else { return nil }
        return logits.dim(1)
    }

    static func apply(_ logits: MLXArray) -> (ids: MLXArray, scores: MLXArray)? {
        // The indexed front can opt into a separate expert-order experiment.
        // Leave that diagnostic configuration on its original path.
        guard let rows = width(logits),
            !(Qwen4ExpAffineQMV.expertOrderOverride ?? Qwen4ExpAffineQMV.multirowExpertOrder),
            let launch = lock.withLock({ checked[rows] })
        else { return nil }
        let out = launch([logits])
        return out.count == 2 ? (out[0], out[1]) : nil
    }

    /// Check real-bank logits plus exact and BF16-rounded ties. Keep the old
    /// front on unchecked widths, errors or bit mismatches.
    static func preCheck(logits: MLXArray) {
        guard let rows = width(logits), Qwen4ExpFusedRouter.isEnabled,
            Qwen4ExpMoEDecodeFolds.isEnabled, Qwen4ExpMoEDecodeFolds.routerFoldEnabled
        else { return }
        let verified = try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            let launch = kernel.prepare(
                grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16])
            // Expert 0 has the largest logit in row 0, yet its rounded
            // probability ties with every other expert. Remaining rows tie exactly.
            var ties = [Float](repeating: 0, count: rows * 256)
            ties[0] = 0.001
            for probe in [logits, MLXArray(ties).reshaped(logits.shape).asType(.bfloat16)] {
                let out = launch([probe])
                guard out.count == 2, let want = Qwen4ExpFusedRouter.apply(probe) else { return nil }
                let ids = notEqual(out[0], want.expertIDs.reshaped(rows, 8))
                let scores = notEqual(
                    out[1].view(dtype: .uint16),
                    want.routeScores.reshaped(rows, 8).view(dtype: .uint16))
                let errors = ids.asType(.int32).sum() + scores.asType(.int32).sum()
                try fault.check()
                guard errors.size == 1 else { return nil }
                try checkedEval(errors)
                if errors.item(Int.self) != 0 { return nil }
            }
            return launch
        }
        lock.withLock { checked[rows] = verified }
        let result = verified == nil ? "failed, keeping folded front" : "ok"
        FileHandle.standardError.write(Data("[qwen4-route-once] rows=\(rows) \(result)\n".utf8))
    }

    // Same lane assignment and reductions as qwen4FrontRouteSource. Each
    // lane handles four values in each half, with the half reductions then
    // meeting in lanes 0 and 1. Rank only after the BF16 probability cast.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_route_once_bf16",
        inputNames: ["logits"], outputNames: ["ids", "scores"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const device bfloat* in = logits + row * 256 + lane * 4;
            float lo[4], hi[4];
            float m0 = -metal::numeric_limits<float>::max();
            float m1 = -metal::numeric_limits<float>::max();
            for (int i = 0; i < 4; ++i) {
              lo[i] = float(in[i]);
              hi[i] = float(in[128 + i]);
              m0 = m0 < lo[i] ? lo[i] : m0;
              m1 = m1 < hi[i] ? hi[i] : m1;
            }
            m0 = simd_max(m0);
            m1 = simd_max(m1);
            const float m = simd_max(
                lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
            float n0 = 0.0f, n1 = 0.0f;
            for (int i = 0; i < 4; ++i) {
              lo[i] = metal::fast::exp(lo[i] - m);
              n0 += lo[i];
              hi[i] = metal::fast::exp(hi[i] - m);
              n1 += hi[i];
            }
            n0 = simd_sum(n0);
            n1 = simd_sum(n1);
            const float inv = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
            uint keys[8];
            for (uint i = 0; i < 4; ++i) {
              const uint id = lane * 4 + i;
              keys[i] = (as_type<uint>(float(bfloat(lo[i] * inv))) | id) + 1u;
              keys[i + 4] = (as_type<uint>(float(bfloat(hi[i] * inv))) | (id + 128u)) + 1u;
            }
            // Larger id wins a rounded tie. Zero marks removed keys. Lane
            // k keeps slot k's key, so all eight final divisions run together.
            float p[8];
            uint mine = 0u;
            #pragma unroll
            for (int slot = 7; slot >= 0; --slot) {
              uint best = 0u;
              for (int j = 0; j < 8; ++j) best = keys[j] > best ? keys[j] : best;
              const uint winner = simd_max(best);
              const uint w = winner - 1u;
              p[slot] = as_type<float>(w & 0xffff0000u);
              if (lane == uint(slot)) mine = w;
              for (int j = 0; j < 8; ++j) {
                if (keys[j] == winner) keys[j] = 0u;
              }
            }
            bfloat total = bfloat(0.0f);
            for (int k = 0; k < 8; ++k) total = bfloat(float(total) + p[k]);
            if (lane < 8) {
              ids[row * 8 + lane] = mine & 0xffffu;
              scores[row * 8 + lane] = bfloat(as_type<float>(mine & 0xffff0000u) / float(total));
            }
            """,
        ensureRowContiguous: true)
}
