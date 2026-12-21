import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W11B plain/MTP taper candidates (default OFF, exact):
/// - `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE` extended from M=1 to M=1..8 so MTP
///   verify windows use the coalesced head-packed score kernel with the same
///   bits as the stock wide kernel;
/// - `DARKBLOOM_QWEN4_QSA_POOLED_INPLACE` appends completed pooled blocks in
///   place into the retained capacity bank with identical bytes and falls back
///   to the stock copy on every guard, growth or self-check mismatch.
@Suite("W11B 300K taper candidates (default OFF)")
struct Qwen4ExpW11BTaperTests {
    typealias Support = Qwen4ExpKernelSupport
    static let headpackKey = Qwen4ExpDecodeSelector.headpackScoreEnvFlag
    static let policyFlag = Qwen4ExpPooledIndex.pooledInPlaceFlag
    static let d = 128

    @Test func flagsDefaultOffAndKnownValuesOnly() {
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(environment: [:]) == nil)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "0"]) == nil)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "off"]) == nil)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "32"]) == 32)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "64"]) == 64)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "1"]) == 32)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: [Self.headpackKey: "37"]) == nil)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: ["W7F_SCORE_HEADPACK4": "1"]) == 32)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(
            environment: ["W7F_SCORE_HEADPACK4_64": "1"]) == 64)
        #expect(Qwen4ExpDecodeSelector.headpackScoreVariant(environment: [
            Self.headpackKey: "0", "W7F_SCORE_HEADPACK4": "1",
        ]) == nil)

        #expect(Qwen4ExpPooledIndex.pooledInPlaceEnabled(environment: [:]) == false)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceEnabled(
            environment: [Self.policyFlag: "1"]) == true)
        for raw in ["0", "false", "no", "off", "bogus", ""] {
            #expect(Qwen4ExpPooledIndex.pooledInPlaceEnabled(
                environment: [Self.policyFlag: raw]) == false, "raw=\(raw)")
        }
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "qwen4_moe", gpu: "Apple M5 Ultra", enabled: false) == false)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "qwen4_moe", gpu: "Apple M5 Ultra", enabled: true) == true)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "qwen4_moe_text", gpu: "Apple M5 Max", enabled: true) == true)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "gemma4", gpu: "Apple M5 Ultra", enabled: true) == false)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "qwen4_moe", gpu: "Apple M3 Ultra", enabled: true) == false)
    }

    @Test func headpackM2to8MatchesStockWideBits() throws {
        let blockCases = [1, 7, 31, 32, 33, 63, 64, 65, 513, 1109, 15_305]
        var mismatches = 0
        for dtype in [DType.float16, .bfloat16] {
            for rows in [1, 2, 3, 4, 5, 6, 7, 8] {
                for blocks in blockCases {
                    let queries = Support.input(
                        [1, rows, 4, 128], dtype: dtype,
                        seed: UInt64(0x11B0 + rows * 97 + blocks))
                    let pooled = Support.input(
                        [1, blocks, 128], dtype: dtype, seed: UInt64(0x11B1 + blocks))
                    var offsets = [4 * blocks - 1]
                    if blocks > 40 { offsets.append(4 * blocks - 149) }
                    for offset in offsets {
                        let stock = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                                environment: [:], headpackVariant: nil))
                        #expect(stock.shape == [1, rows, blocks])
                        let stockBits = Support.bitPatterns(stock)
                        for variant in [32, 64] {
                            let env = [Self.headpackKey: "\(variant)"]
                            let headpack = try #require(
                                Qwen4ExpDecodeSelector.scores(
                                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                    v2: true, environment: env,
                                    headpackVariant: Qwen4ExpDecodeSelector
                                        .headpackScoreVariant(environment: env)))
                            #expect(headpack.shape == stock.shape)
                            if Support.bitPatterns(headpack) != stockBits {
                                mismatches += 1
                                Issue.record(
                                    "M=\(rows) v=\(variant) blocks=\(blocks) offset=\(offset)")
                            }
                        }
                    }
                    Memory.clearCache()
                }
            }
        }
        #expect(mismatches == 0)
    }

    @Test func headpackHandlesStridedMultiRowQueries() throws {
        let dtype = DType.bfloat16
        let blocks = 513
        let bank = Support.input([1, 6, 4, 128], dtype: dtype, seed: 0x11B51)
        let queries = bank[0..., 1 ..< 5, 0..., 0...]
        let pooled = Support.input([1, blocks, 128], dtype: dtype, seed: 0x11B52)
        for offset in [4 * blocks - 1, 4 * blocks - 149] {
            let stock = try #require(
                Qwen4ExpDecodeSelector.scores(
                    queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                    environment: [:], headpackVariant: nil))
            let stockBits = Support.bitPatterns(stock)
            for variant in [32, 64] {
                let env = [Self.headpackKey: "\(variant)"]
                let packed = try #require(
                    Qwen4ExpDecodeSelector.scores(
                        queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                        environment: env,
                        headpackVariant: Qwen4ExpDecodeSelector.headpackScoreVariant(
                            environment: env)))
                #expect(Support.bitPatterns(packed) == stockBits, "v=\(variant) offset=\(offset)")
            }
        }
    }

    @Test func pooledInPlaceMatchesCopyPathBits() throws {
        let capacities = [8, 32, 64, 2048]
        var mismatches = 0
        for dtype in [DType.float16, .bfloat16] {
            for addedBlocks in [1, 2] {
                for capacity in capacities {
                    let bank = Support.input(
                        [1, capacity, Self.d], dtype: dtype, seed: UInt64(0x9200 + capacity))
                    let steps = stride(
                        from: 1, through: capacity - addedBlocks, by: max(1, capacity / 17))
                    for start in steps {
                        let suffix = Support.input(
                            [1, addedBlocks, Self.d], dtype: dtype,
                            seed: UInt64(0x9300 + start * 13 + addedBlocks))
                        let refBank = bank + 0
                        let altBank = bank + 0
                        eval(refBank, altBank, suffix)
                        var ref = refBank
                        ref[0..., start ..< (start + addedBlocks), 0...] = suffix
                        let candidate = try #require(
                            Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
                                bank: altBank, startBlock: start, stopBlock: start + addedBlocks,
                                suffix: suffix))
                        eval(ref, candidate)
                        if !all(
                            ref.view(dtype: .uint16) .== candidate.view(dtype: .uint16)
                        ).item(Bool.self) {
                            mismatches += 1
                            Issue.record(
                                "dtype=\(dtype) capacity=\(capacity) start=\(start) added=\(addedBlocks)")
                        }
                    }
                    Memory.clearCache()
                }
            }
        }
        #expect(mismatches == 0)
    }

    @Test func pooledInPlaceChainsLazyAppendsAndRewrittenFrontier() throws {
        let dtype = DType.bfloat16
        let capacity = 64
        let base = Support.input([1, capacity, Self.d], dtype: dtype, seed: 0x9401)
        let s1 = Support.input([1, 2, Self.d], dtype: dtype, seed: 0x9402)
        let s2 = Support.input([1, 1, Self.d], dtype: dtype, seed: 0x9403)
        let s3 = Support.input([1, 2, Self.d], dtype: dtype, seed: 0x9404)
        let refBank = base + 0
        let altBank = base + 0
        eval(refBank, altBank, s1, s2, s3)
        var ref = refBank
        ref[0..., 4 ..< 6, 0...] = s1
        ref[0..., 6 ..< 7, 0...] = s2
        var alt = try #require(
            Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
                bank: altBank, startBlock: 4, stopBlock: 6, suffix: s1))
        alt = try #require(
            Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
                bank: alt, startBlock: 6, stopBlock: 7, suffix: s2))
        // Rewind the logical frontier to block 6 and overwrite only the tail.
        ref = refBank
        ref[0..., 4 ..< 6, 0...] = s1
        ref[0..., 6 ..< 8, 0...] = s3
        alt = try #require(
            Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
                bank: alt, startBlock: 4, stopBlock: 6, suffix: s1))
        alt = try #require(
            Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
                bank: alt, startBlock: 6, stopBlock: 8, suffix: s3))
        eval(ref, alt)
        #expect(all(ref.view(dtype: .uint16) .== alt.view(dtype: .uint16)).item(Bool.self))
        // The untouched prefix stays bit-identical.
        #expect(
            all(
                ref[0..., 0 ..< 4, 0...].view(dtype: .uint16)
                    .== base[0..., 0 ..< 4, 0...].view(dtype: .uint16)
            ).item(Bool.self))
    }

    @Test func pooledInPlaceFallbackGuards() {
        let dtype = DType.bfloat16
        let bank = Support.input([1, 8, Self.d], dtype: dtype, seed: 0x9501)
        let suffix = Support.input([1, 1, Self.d], dtype: dtype, seed: 0x9502)
        // start == 0 (prefill/first block), growth (capacity too small),
        // shape mismatch and dtype mismatch all fall back to the copy path.
        #expect(Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
            bank: bank, startBlock: 0, stopBlock: 1, suffix: suffix) == nil)
        #expect(Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
            bank: bank, startBlock: 8, stopBlock: 9, suffix: suffix) == nil)
        #expect(Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
            bank: bank, startBlock: 2, stopBlock: 4, suffix: suffix) == nil)
        #expect(Qwen4ExpPooledIndex.appendPooledInPlaceForTesting(
            bank: bank, startBlock: 2, stopBlock: 3, suffix: suffix.asType(.float16)) == nil)
    }

    @Test func offPathDoesNotEnableCandidateScope() {
        #expect(Qwen4ExpPooledIndex.pooledInPlaceEnabled(environment: [:]) == false)
        #expect(Qwen4ExpPooledIndex.pooledInPlaceApplies(
            modelType: "qwen4_moe", gpu: "Apple M5 Ultra", enabled: false) == false)
    }
}
