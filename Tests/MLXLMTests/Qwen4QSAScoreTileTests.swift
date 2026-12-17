import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Past 128K keys the sparse-QSA prompt tile shrinks so one tile's fp32
/// indexer scores stay within 256 MiB (`Qwen4ExpGatheredQSA.scoreTileRows`),
/// with the same output bits as one tile.
final class Qwen4QSAScoreTileTests: XCTestCase {
    func testBalanceOnlyWhenBudgetReducesChunk() {
        typealias QSA = Qwen4ExpGatheredQSA
        for queries in [2_049, 2_064, 2_079] {
            for (keys, enabled, env) in [
                (65_536, true, [:]), (131_076, false, [:]),
                (131_076, true, [QSA.scoreTileEnvFlag: "0"]),
            ] {
                XCTAssertEqual(
                    QSA.queryChunk(
                        keyTokens: keys, native: true, scoreTile: enabled, queryTokens: queries,
                        environment: env), 2_048)
            }
        }
        func step(_ model: String, _ gpu: String, _ env: [String: String] = [:]) -> Int {
            QSA.queryChunk(
                keyTokens: 131_076, native: true,
                scoreTile: QSA.scoreTileApplies(modelType: model, environment: env),
                queryTokens: 2_048,
                qualifiedForBalance: Qwen4ExpInexactOptIn.qualified(modelType: model, gpu: gpu),
                environment: env)
        }
        XCTAssertEqual(step("qwen4_moe", "Apple M5"), 1_024)
        XCTAssertEqual(step("qwen4_moe", "Apple M5", [QSA.scoreTileEnvFlag: "0"]), 2_048)
        for off in ["0", "false", "no", "off"] {
            XCTAssertEqual(step("qwen4_moe", "Apple M5", [QSA.balanceFlag: off]), 1_984)
        }
        for gpu in ["Apple M4", ""] {
            XCTAssertEqual(step("qwen4_moe_text", gpu, [QSA.balanceFlag: "1"]), 1_984)
        }
        XCTAssertEqual(step("qwen4_exp", "Apple M5"), 2_048)
        XCTAssertEqual(step("qwen4_exp", "Apple M5", [QSA.scoreTileEnvFlag: "1"]), 1_984)
    }

    func testTheTileShrinksPast128KKeysOnly() {
        let flag = Qwen4ExpGatheredQSA.scoreTileEnvFlag
        func native(_ keys: Int, _ environment: [String: String] = [:]) -> Int {
            Qwen4ExpGatheredQSA.queryChunk(
                keyTokens: keys, compressRatio: 4, native: true, scoreTile: true,
                environment: environment)
        }
        XCTAssertEqual(native(4096), 2048)
        XCTAssertEqual(native(131_072), 2048, "128K: 2,048 rows x 32,768 blocks x 4 B = 256 MiB")
        XCTAssertEqual(native(262_144), 1024)
        XCTAssertEqual(native(524_288), 512)
        XCTAssertEqual(native(1_048_576), 256)
        XCTAssertEqual(native(1_048_576, [flag: "0"]), 2048, "the kill keeps the tile")
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.queryChunk(
                keyTokens: 1_048_576, compressRatio: 4, native: false, scoreTile: true,
                environment: [:]),
            64, "the portable path's four-head scores")
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.queryChunk(
                keyTokens: 1_048_576, compressRatio: 4, native: true, environment: [:]),
            2048, "a model that does not tile (Flash-Next by default)")
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.queryChunk(
                keyTokens: 50_000, compressRatio: 4, native: false, scoreTile: true,
                environment: [:]),
            128)
        XCTAssertTrue(
            Qwen4ExpGatheredQSA.scoreTileApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpGatheredQSA.scoreTileApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpGatheredQSA.scoreTileApplies(modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpGatheredQSA.scoreTileApplies(modelType: "qwen4_moe", environment: [flag: "0"]))
        XCTAssertTrue(Qwen4ExpGatheredQSA.scoreTileEnabled(environment: [:]))
        XCTAssertFalse(Qwen4ExpGatheredQSA.scoreTileEnabled(environment: [flag: "off"]))
        XCTAssertEqual(Qwen4ExpGatheredQSA.scoreTileRows(blocks: 1 << 30), 1)

        // Balanced splits past 128K avoid tiny tail tiles (e.g. 1984 + 64 -> 1024 + 1024).
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 2048, maxTileRows: 2048), 2048)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 2048, maxTileRows: 1984), 1024)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 2048, maxTileRows: 1280), 1024)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 4096, maxTileRows: 1984), 1408)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 4096, maxTileRows: 1280), 1024)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 8192, maxTileRows: 1280), 1216)
        XCTAssertEqual(
            Qwen4ExpGatheredQSA.balancedTileRows(queryTokens: 256, maxTileRows: 64), 64)
    }

    /// A3B geometry (16 query heads over 2 K/V heads of 256, four 128-wide
    /// index heads): a 256-row prompt tile over 4,096 keys (1,024 blocks, past
    /// the 512-block budget) in one tile, and in four 64-row tiles under a
    /// budget that fits 64 rows: the same output bits, with the native scores,
    /// top-k and sparse attention once per tile.
    func testFourTilesKeepTheOneTileBits() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let (keyTokens, queryTokens) = (4096, 256)
        let keys = MLXRandom.split(key: MLXRandom.key(7_411), into: 6)
        let queries = (MLXRandom.normal([1, 16, queryTokens, 256], key: keys[0]) * 0.3)
            .asType(.bfloat16)
        let k = (MLXRandom.normal([1, 2, keyTokens, 256], key: keys[1]) * 0.3).asType(.bfloat16)
        let v = (MLXRandom.normal([1, 2, keyTokens, 256], key: keys[2]) * 0.3).asType(.bfloat16)
        let indexQueries = (MLXRandom.normal([1, queryTokens, 4, 128], key: keys[3]) * 0.3)
            .asType(.bfloat16)
        let indexKeys = (MLXRandom.normal([1, keyTokens, 128], key: keys[4]) * 0.3)
            .asType(.bfloat16)
        let positions = MLXArray((0 ..< Int32(keyTokens)).map { $0 }).reshaped([1, keyTokens])
        eval(queries, k, v, indexQueries, indexKeys, positions)
        func attend() -> MLXArray {
            let output = Qwen4ExpGatheredQSA.attend(
                queries: queries, keys: k, values: v, indexQueries: indexQueries,
                indexKeys: indexKeys, indexPositionIds: positions, queryHeads: 16, kvHeads: 2,
                headDim: 256, indexerHeadDim: 128, compressRatio: 4, tokenBudget: 2048,
                indexKeyNorm: { $0 }, applyIndexRope: { states, _ in states },
                pooledIndexKeys: nil, scoreTile: true, inexactPrefill: true)
            eval(output)
            return output
        }
        Qwen4ExpQSAInvocation.reset()
        Qwen4ExpIndexerScoreInvocation.reset()
        let beforeOneNax = Qwen4ExpQSAIndexerNaxInvocation.snapshot()
        let one = attend()
        let oneTile = Qwen4ExpQSAInvocation.snapshot().native
        let oneScores = Qwen4ExpIndexerScoreInvocation.snapshot()
        let oneNax = Qwen4ExpQSAIndexerNaxInvocation.snapshot() - beforeOneNax
        Qwen4ExpQSAInvocation.reset()
        Qwen4ExpIndexerScoreInvocation.reset()
        let beforeFourNax = Qwen4ExpQSAIndexerNaxInvocation.snapshot()
        let budget = 64 * (keyTokens / 4) * MemoryLayout<Float>.size
        let four = Qwen4ExpGatheredQSA.$scoreTileBudgetOverride.withValue(budget) { attend() }
        let fourTiles = Qwen4ExpQSAInvocation.snapshot().native
        let fourScores = Qwen4ExpIndexerScoreInvocation.snapshot()
        let fourNax = Qwen4ExpQSAIndexerNaxInvocation.snapshot() - beforeFourNax
        let usesNax = Qwen4ExpHCPrefillNax.available && Qwen4ExpQSAIndexerNax.isEnabled()
        XCTAssertEqual(oneNax, usesNax ? 1 : 0)
        XCTAssertEqual(fourNax, usesNax ? 4 : 0)
        XCTAssertEqual(oneTile, 1, "one native sparse tile")
        XCTAssertEqual(fourTiles, 4, "four native sparse tiles")
        XCTAssertEqual(oneScores.jit + oneScores.steel + oneNax, 1)
        XCTAssertEqual(fourScores.jit + fourScores.steel + fourNax, 4)
        XCTAssertEqual(
            Qwen4ExpKernelSupport.bitPatterns(four), Qwen4ExpKernelSupport.bitPatterns(one))
    }
}
