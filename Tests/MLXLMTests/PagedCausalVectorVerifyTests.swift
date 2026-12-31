import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// One causal vector-kernel SDPA over a verify window gives every column the
/// bits of a mask-free one-query call over that column's own prefix, at the
/// Qwen4 QSA geometry (16 query heads, 2 KV heads, head dim 256) for every
/// key count below the two-pass threshold.
@Suite("Paged causal vector verify", .serialized)
struct PagedCausalVectorVerifyTests {
    @Test(arguments: [2, 3, 4])
    func causalWindowKeepsEveryColumnsBits(_ width: Int) throws {
        let (heads, kvHeads, dim) = (16, 2, 256)
        let scale = Float(1) / Float(dim).squareRoot()
        var compared = 0
        for keys in [width, 7, 33, 100, 257, 511, 640, 1000, 1023] {
            let seed = UInt64(9100 + 37 * width + keys)
            let parts = MLXRandom.split(key: MLXRandom.key(seed), into: 3)
            // Production queries are a transposed [B, L, H, D] projection.
            let queries = (MLXRandom.normal([1, width, heads, dim], key: parts[0]) * 0.5)
                .asType(.bfloat16).transposed(0, 2, 1, 3)
            let k = MLXRandom.normal([1, kvHeads, keys, dim], key: parts[1]).asType(.bfloat16)
            let v = MLXRandom.normal([1, kvHeads, keys, dim], key: parts[2]).asType(.bfloat16)
            let window = MLXFast.scaledDotProductAttention(
                queries: queries, keys: k, values: v, scale: scale, mask: .causal)
            eval(window)
            for t in 0 ..< width {
                let visible = keys - (width - 1 - t)
                let column = MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., t ..< t + 1, 0...],
                    keys: k[0..., 0..., 0 ..< visible, 0...],
                    values: v[0..., 0..., 0 ..< visible, 0...],
                    scale: scale, mask: .none)
                eval(column)
                compared += 1
                #expect(
                    arrayEqual(window[0..., 0..., t ..< t + 1, 0...], column).item(Bool.self),
                    "width \(width) keys \(keys) column \(t) differs from its one-query call")
            }
        }
        #expect(compared > 0)
    }

    /// From 1,024 keys on for the first column: every length up to the QSA budget.
    @Test(.enabled(if: GPU.deviceInfo().architecture == "applegpu_g17d"))
    func twoPassWindowKeepsEveryColumnsBits() throws {
        let found = try PagedCausalVectorVerify.twoPassDifferences(
            firsts: Array(1_024 ... 1_060) + Array(stride(from: 1_061, to: 2_030, by: 13))
                + [1_400] + Array(2_030 ... 2_047))
        #expect(found.isEmpty, "\(found.prefix(8))")
        Memory.clearCache()
    }

    /// Only where every column takes the two-pass kernel by itself, and only after the check.
    @Test(.enabled(if: GPU.deviceInfo().architecture == "applegpu_g17d"))
    func twoPassAppliesFromTheFirstColumnOn() throws {
        typealias P = PagedCausalVectorVerify
        P.twoPassOverride = true
        defer { P.twoPassOverride = nil }
        #expect(try P.preCheckTwoPass() == true)
        func applies(_ width: Int, _ keys: Int, twoPass: Bool = true) -> Bool {
            P.applies(
                enabled: true, width: width, queryHeads: 16, kvHeads: 2, keysStart: 0, keys: keys,
                columnLengths: (0 ..< width).map { (0, keys - (width - 1 - $0)) },
                twoPass: twoPass)
        }
        for width in 2 ... 4 {
            #expect(applies(width, 1_023))
            for keys in 1_024 ..< 1_023 + width {
                #expect(!applies(width, keys), "\(width) \(keys)")
            }
            #expect(applies(width, 1_023 + width))
            #expect(applies(width, 2_048))
            #expect(!applies(width, 2_049))
            #expect(!applies(width, 1_400, twoPass: false))
        }
        P.twoPassOverride = false
        #expect(!applies(2, 1_400))
    }

    @Test func appliesOnlyToEligibleWindows() {
        typealias P = PagedCausalVectorVerify
        func columns(_ width: Int, _ keys: Int, start: Int = 5) -> [(start: Int, length: Int)] {
            (0 ..< width).map { (start, keys - (width - 1 - $0)) }
        }
        func applies(
            _ width: Int, _ keys: Int, heads: Int = 16, kv: Int = 2, layer: Bool = true,
            cols: [(start: Int, length: Int)]? = nil
        ) -> Bool {
            P.applies(
                enabled: layer, width: width, queryHeads: heads, kvHeads: kv, keysStart: 5,
                keys: keys, columnLengths: cols ?? columns(width, keys), override: true)
        }
        #expect(applies(2, 600))
        #expect(applies(4, 1023))
        #expect(!applies(4, 1024))  // two-pass kernel
        #expect(!applies(5, 600))  // 5 x GQA 8 > 32
        #expect(!applies(1, 600))
        #expect(!applies(3, 600, layer: false))
        #expect(!applies(3, 600, cols: columns(3, 600, start: 6)))  // moved start
        var shifted = columns(3, 600)
        shifted[1].length += 1
        #expect(!applies(3, 600, cols: shifted))
        #expect(
            !P.applies(
                enabled: true, width: 3, queryHeads: 16, kvHeads: 2, keysStart: 5, keys: 600,
                columnLengths: columns(3, 600), override: false))
    }
}
