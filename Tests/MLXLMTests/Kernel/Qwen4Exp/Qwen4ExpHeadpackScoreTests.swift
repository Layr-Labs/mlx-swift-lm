import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// W9C head-packed decode score kernels (`DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE`
    /// BN=32/SGS=4 and BN=64/SGS=8, plus W7F profiling aliases). Default OFF;
    /// when enabled for a single query row, every fp32 score must be bit-for-bit
    /// the stock wide selector kernel's score (same MMA chain, head-order ReLU
    /// sum, mask and scale) across ragged tails, masked tails, both activation
    /// dtypes and strided queries. Multi-row windows keep the stock path.
    @Suite(.serialized)
    struct Qwen4ExpHeadpackScoreTests {
        typealias Support = Qwen4ExpKernelSupport
        static let key = Qwen4ExpDecodeSelector.headpackScoreEnvFlag
        static let w7f4 = Qwen4ExpDecodeSelector.w7fHeadpack4EnvFlag
        static let w7f64 = Qwen4ExpDecodeSelector.w7fHeadpack64EnvFlag

        @Test func headpackVariantIsDefaultOffAndSelectsOnlyKnownVariants() {
            #expect(Self.key == "DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE")
            #expect(Self.w7f4 == "W7F_SCORE_HEADPACK4")
            #expect(Self.w7f64 == "W7F_SCORE_HEADPACK4_64")
            #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(environment: [:]) == nil)
            for off in ["", "0", "false", "no", "off", " OFF "] {
                #expect(
                    Qwen4ExpDecodeSelector.headpackScoreVariant(
                        environment: [Self.key: off]) == nil, "clean=\(off)")
            }
            for on in ["32", " 32 ", "1", "true", "yes", "on"] {
                #expect(
                    Qwen4ExpDecodeSelector.headpackScoreVariant(
                        environment: [Self.key: on]) == 32, "clean=\(on)")
            }
            for on in ["64", " 64 "] {
                #expect(
                    Qwen4ExpDecodeSelector.headpackScoreVariant(
                        environment: [Self.key: on]) == 64, "clean=\(on)")
            }
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.key: "bogus"]) == nil)
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.w7f4: "1"]) == 32)
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.w7f64: "1"]) == 64)
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.w7f4: "1", Self.w7f64: "1"]) == 64)
            // Unset or empty/whitespace clean key falls through to aliases.
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.key: "", Self.w7f4: "1"]) == 32)
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.key: "   ", Self.w7f64: "1"]) == 64)
            // Explicit clean-key off wins over aliases; unknown clean value is OFF.
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.key: "0", Self.w7f4: "1"]) == nil)
            #expect(
                Qwen4ExpDecodeSelector.headpackScoreVariant(
                    environment: [Self.key: "bogus", Self.w7f4: "1"]) == nil)
        }

        @Test func headpackScoresKeepTheStockWideKernelBits() throws {
            var mismatches = 0
            let variants: [(String, [String: String])] = [
                ("bn32", [Self.key: "32"]),
                ("bn64", [Self.key: "64"]),
                ("w7f4", [Self.w7f4: "1"]),
                ("w7f64", [Self.w7f64: "1"]),
            ]
            let blockCases = [1, 7, 31, 32, 33, 63, 64, 65, 513, 1109, 15_305, 75_001]
            for dtype in [DType.bfloat16, .float16] {
                for (n, blocks) in blockCases.enumerated() {
                    let seed = UInt64(0x9C00 + 37 * n + (dtype == .float16 ? 1 : 0))
                    let queries = Support.input([1, 1, 4, 128], dtype: dtype, seed: seed)
                    let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: seed + 101)
                    var offsets = [4 * blocks - 1]
                    if blocks > 40 { offsets.append(4 * blocks - 149) }
                    for offset in offsets {
                        let stock = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                v2: true, environment: [:], headpackVariant: nil))
                        #expect(stock.shape == [1, 1, blocks])
                        let stockBits = Support.bitPatterns(stock)
                        for (label, env) in variants {
                            let packed = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                    v2: true, environment: env,
                                    headpackVariant: Qwen4ExpDecodeSelector
                                        .headpackScoreVariant(environment: env)))
                            #expect(packed.shape == [1, 1, blocks])
                            let packedBits = Support.bitPatterns(packed)
                            if packedBits != stockBits {
                                mismatches += 1
                                var diffs = 0
                                for i in 0 ..< min(packedBits.count, stockBits.count)
                                where packedBits[i] != stockBits[i] {
                                    diffs += 1
                                }
                                Issue.record(
                                    "\(label) dtype=\(dtype) blocks=\(blocks) offset=\(offset): \(diffs) bit diffs, max abs \(Support.maxAbsDifference(packed, stock))"
                                )
                            }
                        }
                    }
                    Memory.clearCache()
                }
            }
            #expect(mismatches == 0)
        }

        @Test func headpackHandlesStridedQueriesLikeTheStockWideKernel() throws {
            let dtype = DType.bfloat16
            let blocks = 513
            let bank = Support.input([1, 1, 6, 128], dtype: dtype, seed: 0x9C51)
            let queries = bank[0..., 0..., 1 ..< 5, 0...]
            let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: 0x9C52)
            for offset in [4 * blocks - 1, 4 * blocks - 149] {
                let stock = try #require(
                    Qwen4ExpDecodeSelector.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset,
                        v2: true, environment: [:], headpackVariant: nil))
                let stockBits = Support.bitPatterns(stock)
                for (label, env) in [
                    ("bn32", [Self.key: "32"]), ("bn64", [Self.key: "64"]),
                ] {
                    let packed = try #require(
                        Qwen4ExpDecodeSelector.scores(
                            queries: queries, pooledKeys: pooled, maskQOffset: offset,
                            v2: true, environment: env,
                            headpackVariant: Qwen4ExpDecodeSelector
                                .headpackScoreVariant(environment: env)))
                    #expect(
                        Support.bitPatterns(packed) == stockBits,
                        "\(label) offset=\(offset)")
                }
            }
        }

        @Test func headpackLeavesMultiRowAndNonV2PathsUnchanged() throws {
            let dtype = DType.bfloat16
            let blocks = 513
            let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: 0x9C61)
            for rows in [2, 4, 7, 8] {
                let queries = Support.input([1, rows, 4, 128], dtype: dtype, seed: UInt64(0x9C70 + rows))
                let stock = try #require(
                    Qwen4ExpDecodeSelector.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: 4 * blocks - 1,
                        v2: true, environment: [:], headpackVariant: nil))
                for env in [
                    [Self.key: "32"], [Self.key: "64"],
                    [Self.w7f4: "1"], [Self.w7f64: "1"],
                ] {
                    let selected = try #require(
                        Qwen4ExpDecodeSelector.scores(
                            queries: queries, pooledKeys: pooled,
                            maskQOffset: 4 * blocks - 1, v2: true, environment: env,
                            headpackVariant: Qwen4ExpDecodeSelector
                                .headpackScoreVariant(environment: env)))
                    #expect(
                        Support.bitPatterns(selected) == Support.bitPatterns(stock),
                        "rows=\(rows)")
                }
            }
            let queries = Support.input([1, 1, 4, 128], dtype: dtype, seed: 0x9C71)
            let stockV1 = try #require(
                Qwen4ExpDecodeSelector.scores(
                    queries: queries, pooledKeys: pooled, maskQOffset: 4 * blocks - 1,
                    v2: false, environment: [:], headpackVariant: nil))
            for env in [[Self.key: "32"], [Self.key: "64"]] {
                let selectedV1 = try #require(
                    Qwen4ExpDecodeSelector.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: 4 * blocks - 1,
                        v2: false, environment: env,
                        headpackVariant: Qwen4ExpDecodeSelector
                            .headpackScoreVariant(environment: env)))
                #expect(Support.bitPatterns(selectedV1) == Support.bitPatterns(stockV1))
            }
        }
    }
}
