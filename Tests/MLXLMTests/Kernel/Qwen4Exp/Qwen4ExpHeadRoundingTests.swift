// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

#if DEBUG
extension KernelTests {
    /// The output head's pair scan drops every tile whose limit is below the best exact logit, so
    /// no limit may lie below an exact logit of its tile. The inputs make the head's bf16 lane
    /// sums round the same way in every lane, which the scan does not see.
    @Suite(.serialized, .enabled(if: Qwen4ExpHCPrefillNax.available))
    struct Qwen4ExpHeadRoundingTests {
        static let n = Qwen4ExpPlaneHead.n
        static let limit = Qwen4ExpReservedTokenMask.reservedIDs.lowerBound
        static let environment = ProcessInfo.processInfo.environment
        /// Rows that win at positive and negative inputs, and the runners-up the scan would keep.
        static let winners = [123_457, 200_003]
        static let rivals = [17, 240_000]

        static func exact(_ head: QuantizedLinear, _ x: MLXArray) -> MLXArray {
            Qwen4ExpMultirowHead.logits(head, x, multiToken: true, tile: true).reshaped([8, n])
        }

        /// `plane_key` of finite bf16 logits `[8, n]`; reserved rows are zero, as in the scan.
        static func keys(_ logits: MLXArray) -> MLXArray {
            let bits = logits.view(dtype: .uint16).asType(.int32)
            let zero = (bits .== 0) .|| (bits .== 32_768)
            let key = which(
                zero, MLXArray(Int32(32_768)),
                which(
                    bits .> 32_768, MLXArray(Int32(65_535)) - bits, bits + MLXArray(Int32(32_768))))
            return which(MLXArray(0 ..< Int32(n)) .< Int32(limit), key, MLXArray(Int32(0)))
        }

        /// Tiles whose limit lies below one of their exact logits.
        static func broken(_ limits: MLXArray, _ keys: MLXArray) -> MLXArray {
            let tiles = keys.reshaped([8, n / 4, 4]).max(axis: -1).transposed()
            return (limits[0 ..< n / 4].asType(.int32) .< tiles).sum()
        }

        /// Random rows, and four of one magnitude, which four bits hold without loss. The winners'
        /// biases are as large as their weights: 5.95 of 108 parts of their logit come from the
        /// rounding of the lane sums. The rivals have no bias and reach 105.9.
        static func madeUpHead() -> QuantizedLinear {
            let high = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(41))
            let low = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(42))
            let weight = high.asType(.uint32) * MLXArray(UInt32(65536)) + low.asType(.uint32)
            let scales =
                (abs(MLXRandom.normal([n, 32], key: MLXRandom.key(43))) * Float(0.002)
                + Float(0.002)).asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-32)).asType(.bfloat16)

            func words(_ codes: [UInt32]) -> MLXArray {
                var out = [UInt32](repeating: 0, count: 384)
                for (i, code) in codes.enumerated() {
                    let bit = 6 * i
                    out[bit / 32] |= code << UInt32(bit % 32)
                    if bit % 32 > 26 { out[bit / 32 + 1] |= code >> UInt32(32 - bit % 32) }
                }
                return MLXArray(out)
            }
            // The first of every four inputs is large: 304 of those 512 columns count in favour.
            let codes: [UInt32] = (0 ..< 2048).map { $0 % 4 == 0 && $0 / 4 >= 304 ? 63 : 0 }
            for (i, sign) in [Float(1), -1].enumerated() {
                weight[winners[i]] = words(codes)
                scales[winners[i]] = MLXArray(converting: [Double(-sign) / 64]).asType(.bfloat16)
                biases[winners[i]] = MLXArray(converting: [Double(sign) * 63 / 128]).asType(
                    .bfloat16)
                weight[rivals[i]] = words([UInt32](repeating: 1, count: 2048))
                scales[rivals[i]] = MLXArray(converting: [Double(sign) * 206 / 2048]).asType(
                    .bfloat16)
                biases[rivals[i]] = MLXArray(converting: [0.0]).asType(.bfloat16)
            }
            eval(weight, scales, biases)
            return QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64, bits: 6,
                mode: .affine)
        }

        /// Every partial sum of `1, d, d, d` lies just above the middle of two bf16 values.
        static func madeUpInputs() -> (x: MLXArray, winners: [Int32], rivals: [Int32]) {
            let d = Float(129) / 32_768
            var values = [Float]()
            for t in 0 ..< 8 {
                let size =
                    (t % 2 == 0 ? Float(1) : -1)
                    * Float(sign: .plus, exponent: t - 4, significand: 1)
                values += (0 ..< 2048).map { ($0 % 4 == 0 ? 1 : d) * size }
            }
            return (
                MLXArray(values, [1, 8, 2048]).asType(.bfloat16),
                (0 ..< 8).map { Int32(winners[$0 % 2]) }, (0 ..< 8).map { Int32(rivals[$0 % 2]) }
            )
        }

        @Test func noLimitLiesBelowAnExactLogit() throws {
            let head = Self.madeUpHead()
            let (x, winners, _) = Self.madeUpInputs()
            let keys = Self.keys(Self.exact(head, x))
            #expect(argMax(keys, axis: -1).asType(.int32).asArray(Int32.self) == winners)
            let screen = try #require(
                Qwen4ExpPlaneHead.pairLimitsForTesting(head, limit: Self.limit))
            let limits = try #require(screen.limits(x[0..., ..<4], x[0..., 4...]))
            #expect(Self.broken(limits, keys).item(Int.self) == 0)
        }

        /// The squares of the loss can vanish there, so the scan must keep every tile.
        @Test func tinyInputsKeepEveryTile() throws {
            let screen = try #require(
                Qwen4ExpPlaneHead.pairLimitsForTesting(Self.madeUpHead(), limit: Self.limit))
            let tiny = MLXArray.full([1, 4, 2048], values: MLXArray(Float(1e-12))).asType(.bfloat16)
            let zero = MLXArray.zeros([1, 4, 2048], dtype: .bfloat16)
            let limits = try #require(screen.limits(tiny, zero))
            #expect(limits[0 ..< (Self.limit + 3) / 4].min().item(Int.self) == 0xffff)
        }

        /// The served path, as a load builds it.
        @Test(.enabled(if: Qwen4ExpPlaneHead.pair8Enabled))
        func pairPicksTheHeadsToken() throws {
            let head = Self.madeUpHead()
            let (x, winners, rivals) = Self.madeUpInputs()
            let labels =
                ["plane head pair8 nax vs 2x4"]
                + ["", " f16", " fp16", " fp16+f16"].map { "plane head v3\($0) rows=4" }
            let table = Qwen4ExpKernelTable(
                choices: Dictionary(uniqueKeysWithValues: labels.map { ($0, true) }), complete: true
            )
            let plane = Qwen4ExpPlaneHead()
            Qwen4ExpKernelTable.$override.withValue(table) {
                plane.prepare(head, limit: Self.limit) {
                    Qwen4ExpMultirowHead.logits(head, $0, multiToken: true, tile: true)
                }
            }
            for draft in [nil, MLXArray(rivals), MLXArray(winners)] {
                let picked = try #require(
                    plane.pickPair8(
                        head, a: contiguous(x[0..., ..<4]), b: contiguous(x[0..., 4...]),
                        limit: Self.limit, seedTokens: draft))
                #expect(
                    concatenated([picked.a.tokens, picked.b.tokens]).asArray(Int32.self) == winners)
            }
        }

        /// The head of the served checkpoint: inputs along what four bits leave out of a row, which
        /// uses up its limit, with the lane sums' rounding searched in the row's favour.
        @Test(.enabled(if: environment["DARKBLOOM_QWEN4_REAL_MODEL"] != nil))
        func servedHeadKeepsItsTokens() throws {
            let head = try Self.servedHead()
            let screen = try #require(
                Qwen4ExpPlaneHead.pairLimitsForTesting(head, limit: Self.limit))
            let halves = MLXArray([0, 0.5, 1, 1.5, 2, 3, 4, 6] as [Float])
            let levels = concatenated([halves, -halves])
            var broken = 0
            var lost = 0
            let rows = 4096
            for start in stride(from: 0, to: rows, by: 32) {
                let ids = MLXArray(
                    (start ..< start + 32).map { Int32($0 * (Self.limit - 1) / (rows - 1)) })
                let biases = try #require(head.biases)[ids].asType(.float32)
                let weights = dequantized(
                    head.weight[ids], scales: head.scales[ids].asType(.float32), biases: biases,
                    groupSize: 64, bits: 6)
                let codes = screen.bank[0][ids].asType(.int32)
                let kept =
                    levels[stacked([codes & 15, codes >> 4], axis: -1).reshaped([32, 2048])]
                    * screen.bank[1][ids].reshaped([32, 1])
                let x = Self.worstInputs(rest: weights - kept, biases: biases, seed: start)
                for at in stride(from: 0, to: 32, by: 8) {
                    let window = x[at ..< at + 8].reshaped([1, 8, 2048])
                    let keys = Self.keys(Self.exact(head, window))
                    let limits = try #require(screen.limits(window[0..., ..<4], window[0..., 4...]))
                    let winner = argMax(keys, axis: -1, keepDims: true)
                    // The highest bar is the token's own logit, which a right draft sets.
                    let own = takeAlong(
                        limits.asType(.int32).transposed(), winner.asType(.int32) >> 2, axis: -1)
                    let counts = [
                        Self.broken(limits, keys),
                        (own .< takeAlong(keys, winner, axis: -1)).sum(),
                    ]
                    eval(counts)
                    broken += counts[0].item(Int.self)
                    lost += counts[1].item(Int.self)
                }
            }
            print(
                "[head-rounding] \(rows) inputs: \(broken) limits below a logit, \(lost) tokens lost"
            )
            #expect(broken == 0)
            #expect(lost == 0)
        }

        static func servedHead() throws -> QuantizedLinear {
            struct Index: Decodable {
                enum CodingKeys: String, CodingKey { case files = "weight_map" }
                let files: [String: String]
            }
            let folder = URL(
                fileURLWithPath: try #require(environment["DARKBLOOM_QWEN4_REAL_MODEL"]))
            let index = try JSONDecoder().decode(
                Index.self,
                from: Data(
                    contentsOf: folder.appendingPathComponent("model.safetensors.index.json")))
            func tensor(_ kind: String) throws -> MLXArray {
                let entry = try #require(
                    index.files.first {
                        $0.key.hasSuffix("lm_head.\(kind)") && !$0.key.hasPrefix("mtp")
                    })
                return try #require(
                    try loadArrays(url: folder.appendingPathComponent(entry.value))[entry.key])
            }
            return QuantizedLinear(
                weight: try tensor("weight"), bias: nil, scales: try tensor("scales"),
                biases: try tensor("biases"), groupSize: 64, bits: 6, mode: .affine)
        }

        static func worstInputs(rest: MLXArray, biases: MLXArray, seed: Int) -> MLXArray {
            let norms = sqrt((rest * rest).reshaped([32, 8, 256]).sum(axis: -1))
            let direction = rest / repeated(norms, count: 256, axis: 1) * Float(16)
            let laneBiases = repeated(biases, count: 8, axis: 1)
            let laneNorms = repeated(norms, count: 32, axis: 1)
            func lanes(_ v: MLXArray) -> MLXArray { v.reshaped([32, 256, 8]).sum(axis: -1) }
            func gain(_ x: MLXArray) -> MLXArray {
                let wide = x.asType(.float32)
                let four = x.reshaped([32, 256, 2, 4])
                let half =
                    ((four[.ellipsis, 0] + four[.ellipsis, 1]) + four[.ellipsis, 2])
                    + four[.ellipsis, 3]
                let lost = half.asType(.float32).sum(axis: -1) - lanes(wide)
                return lost * laneBiases + lanes(wide * rest) - laneNorms * lanes(wide * wide)
                    / Float(32)
            }
            var best = direction.asType(.bfloat16)
            var most = gain(best)
            for k in 0 ..< 400 {
                let noise = MLXRandom.normal(
                    [32, 2048], key: MLXRandom.key(UInt64(seed * 1000 + k)))
                let next = (direction * (1 + noise * Float(k % 2 == 0 ? 0.06 : 0.01))).asType(
                    .bfloat16)
                let value = gain(next)
                let better = value .> most
                most = which(better, value, most)
                best = which(repeated(better, count: 8, axis: 1), next, best)
                if k % 50 == 49 { eval(most, best) }
            }
            return best
        }
    }
}
#endif
