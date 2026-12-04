// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A Gemma 4 attention layer's q, k and v projections of 2 to 8 decode rows as
// one affine quantized matmul over their concatenated output rows. MLX writes
// each output element with the same kernel, from the same weight row, scales,
// biases and input row as the separate projection, so it writes the same bits.
// The fused attention prologue reads the result at row offsets.
//
// Why the kernel is the same (MLX `backend/metal/quantized.cpp`, `QuantizedMatmul::eval_gpu`):
// - Unscoped, `[B, 1, K]` on 2D weights: `non_batched`, M = B. Affine never takes
//   `qmv_mma` (`use_qmv_mma`); split-K NAX needs M >= 8 and its eligibility and K
//   split depend on N; on GPU family 17 `get_qmv_batch_limit` is at least 12. So
//   2 to 7 rows go to `dispatch_qmv`, then `qmv_wide` (K is not 64 or 128). Its
//   name depends on M, not on N, and an output row's sum (`qmv_wide_impl`) reads
//   only that row's weights and the input rows.
// - Scoped, leading weight views: M = 1, batched `qmv`. With N a multiple of 8
//   the kernel has no partial rows, and an output row's sum (`qmv_fast_impl`,
//   `qmv_impl`) reads only that row's weights and its input row.
// A change to these routes in MLX can break this; `Gemma4FusedDecodeQKVTests`
// compares the bits on the 26B geometry.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Gemma4FusedDecodeQKV {
    /// Opt in with `DARKBLOOM_GEMMA4_FUSED_DECODE_QKV=1`. Unset, `0` or any other
    /// value keeps one projection each. Needs the fused attention prologue.
    static let enabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_FUSED_DECODE_QKV"] == "1"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// GPU families whose MLX routes were checked (M5).
    static let verifiedFamilies: Set<Int> = [17]

    /// Unscoped rows that stay on `qmv_wide` whatever the output size.
    static let unscopedRows = 2 ... 7

    /// How MLX multiplies the rows.
    enum Route: Equatable {
        /// Inside `Gemma4BatchDecodeScope`: `Gemma4BatchDecodeProjection.project`.
        case scoped
        /// A plain `[B, 1, K]` call on 2D weights, as single-host decode runs.
        case unscoped
    }

    struct Plan {
        let route: Route
        /// q, k and (unless values reuse the keys) v.
        let sources: [QuantizedLinear]
    }

    /// Nil where the fused matmul is not shown to run the separate projections'
    /// kernel for `x`.
    static func route(_ x: MLXArray) -> Route? {
        guard x.ndim == 3, x.dim(1) == 1, Device.defaultDevice().deviceType == .gpu,
            verifiedFamilies.contains(AffineQuantizedVectors.family())
        else { return nil }
        if Gemma4BatchDecodeProjection.applies(x) { return .scoped }
        guard !Gemma4BatchDecodeProjection.active, unscopedRows.contains(x.dim(0)) else {
            return nil
        }
        return .unscoped
    }

    /// A plan when the switch is on and `linears` (q, k, then v unless values
    /// reuse the keys) are plain affine quantized linears of one packing, with
    /// `outputRows` rows each (multiples of 8), no bias, and constants in the
    /// input's dtype (so neither path casts). Nil keeps today's projections.
    static func plan(_ x: MLXArray, linears: [Linear], outputRows: [Int]) -> Plan? {
        guard isEnabled, (2 ... 3).contains(linears.count), linears.count == outputRows.count,
            let route = Self.route(x)
        else { return nil }
        let width = x.dim(2)
        // K = 64 or 128 takes `qmv_quad`.
        guard width != 64, width != 128 else { return nil }
        var sources: [QuantizedLinear] = []
        for (linear, rows) in zip(linears, outputRows) {
            // Subclasses keep their own forward, as in `Gemma4BatchDecodeProjection.linear`.
            guard type(of: linear) == QuantizedLinear.self,
                let source = linear as? QuantizedLinear,
                source.bias == nil, source.globalScale == nil, source.mode == .affine,
                source.bits == (sources.first ?? source).bits,
                source.groupSize == (sources.first ?? source).groupSize,
                Gemma4BatchDecodeProjection.supports(
                    source.mode, bits: source.bits, groupSize: source.groupSize, input: x,
                    scales: source.scales),
                rows % 8 == 0, source.weight.dtype == .uint32,
                source.weight.shape == [rows, width * source.bits / 32],
                source.scales.shape == [rows, width / source.groupSize],
                source.scales.dtype == x.dtype,
                let biases = source.biases, biases.shape == source.scales.shape,
                biases.dtype == x.dtype
            else { return nil }
            sources.append(source)
        }
        return Plan(route: route, sources: sources)
    }

    /// `[B, 1, sum of the rows]`: the separate projections side by side.
    static func project(_ x: MLXArray, _ weights: Weights.Packed, route: Route) -> MLXArray {
        switch route {
        case .scoped:
            return Gemma4BatchDecodeProjection.project(
                x, weight: weights.weight, scales: weights.scales, biases: weights.biases,
                groupSize: weights.groupSize, bits: weights.bits)
        case .unscoped:
            // `QuantizedLinear.callAsFunction`'s matmul (it casts no constant here).
            return quantizedMM(
                x, weights.weight, scales: weights.scales, biases: weights.biases,
                transpose: true, groupSize: weights.groupSize, bits: weights.bits, mode: .affine)
        }
    }

    /// A layer's concatenated q, k and v weights, built on first use. Not a
    /// module property, so the parameter tree is unchanged; the layer drops
    /// them when an update reaches its projections.
    final class Weights: @unchecked Sendable {
        struct Packed {
            let weight: MLXArray
            let scales: MLXArray
            let biases: MLXArray
            let groupSize: Int
            let bits: Int
        }

        private struct Entry {
            // Retaining the sources prevents identity reuse after replacement.
            let sources: [QuantizedLinear]
            let packed: Packed
        }

        private let lock = NSLock()
        private var entry: Entry?

        var isPrepared: Bool { lock.withLock { entry != nil } }

        func invalidate() {
            let retired = lock.withLock { () -> Entry? in
                defer { entry = nil }
                return entry
            }
            withExtendedLifetime(retired) {}
        }

        /// The concatenation of a plan's sources, built once per set of modules.
        func packed(_ sources: [QuantizedLinear]) -> Packed {
            if let current = lock.withLock({ entry }), current.sources.count == sources.count,
                zip(current.sources, sources).allSatisfy({ $0 === $1 })
            {
                return current.packed
            }
            let weight = concatenated(sources.map(\.weight), axis: 0)
            let scales = concatenated(sources.map(\.scales), axis: 0)
            let biases = concatenated(sources.compactMap(\.biases), axis: 0)
            // Materialized once, so each step reads them as constants.
            eval(weight, scales, biases)
            let packed = Packed(
                weight: weight, scales: scales, biases: biases,
                groupSize: sources[0].groupSize, bits: sources[0].bits)
            let retired = lock.withLock { () -> Entry? in
                defer { entry = Entry(sources: sources, packed: packed) }
                return entry
            }
            withExtendedLifetime(retired) {}
            return packed
        }
    }
}
