import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// TESTAUDIT exactness audit (item 7), pooled incremental bank (8860649b,
/// with b5faf7dc's prompt chunks). Qwen4ExpQSATests walks one fixed lifecycle.
/// This drives the bank through random ones (six seeds, about 900 tokens
/// each):
/// - prompt chunks of 17-40 rows ending anywhere in a block;
/// - single decode steps;
/// - verification windows of 2-6 columns of which a random 0...W are accepted
///   (the rest rolled back with reconcileCommittedFrontier, sometimes dropping
///   two completed blocks, sometimes landing on a block edge);
/// - logical-frontier snapshots restored onto a cleared row;
/// - clears rebuilt from the raw keys.
/// After every pass the bank and its block count must equal a full re-pool of
/// the same logical keys, which is what the kill switch computes.
final class Qwen4PooledIndexLifecycleFuzzTests: XCTestCase {
    private struct SplitMix {
        var state: UInt64
        mutating func next(_ bound: Int) -> Int {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return Int((z ^ (z >> 31)) % UInt64(bound))
        }
    }

    func testRandomLifecyclesKeepTheFullRepoolBits() throws {
        for seed in UInt64(1) ... 6 {
            try run(seed: seed)
            Memory.clearCache()
        }
    }

    private func run(seed: UInt64) throws {
        let ratio = 4
        let width = 128
        let capacity = 1_200
        let source =
            (MLXRandom.normal([1, capacity, width], key: MLXRandom.key(52_000 + seed)) * 0.7)
            .asType(.bfloat16)
        let positions = MLXArray((0 ..< Int32(capacity)).map { $0 + 7 }).reshaped([1, capacity])
        let weight = MLXRandom.uniform(
            low: Float(0.5), high: Float(1.5), [width], key: MLXRandom.key(52_100 + seed)
        )
        .asType(.bfloat16)
        let bias = (MLXRandom.normal([width], key: MLXRandom.key(52_200 + seed)) * 0.1).asType(
            .bfloat16)
        eval(source, positions, weight, bias)
        let norm: (MLXArray) -> MLXArray = {
            MLXFast.layerNorm($0, weight: weight, bias: bias, eps: 1e-6)
        }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, pos in
            let angle =
                pos.asType(.float32).reshaped([1, 1, -1, 1])
                * MLXArray((0 ..< width).map { Float($0 + 1) * 1e-3 }).reshaped([1, 1, 1, width])
            return (states.asType(.float32) * cos(angle)).asType(states.dtype)
        }
        let cache = CBv2LayerCache(
            layerIndex: 0,
            kind: CBv2LayerKind(attention: .full, headDim: width, kvHeads: 1, queryHeads: 1))
        var rng = SplitMix(state: seed)
        var logical: [Int32] = []  // the source row at each logical position
        var used = 0  // source rows consumed
        var tokens = 0  // committed tokens
        var passes = 0

        func write(ids: [Int32], at offset: Int) {
            let rows = take(source, MLXArray(ids), axis: 1)
            cache.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                buffer: cache.qwen4IndexKeys, offset: offset, rows: rows)
            cache.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                buffer: cache.qwen4IndexPositionIds, offset: offset,
                rows: positions[0..., offset ..< offset + ids.count])
            cache.qwen4IndexTokenCount = offset + ids.count
            logical = Array(logical[0 ..< offset]) + ids
        }
        func fresh(_ n: Int) -> [Int32] {
            defer { used += n }
            return (used ..< used + n).map { Int32($0) }
        }
        func pass(_ count: Int, promptRows: Int = 0, _ label: String) {
            passes += 1
            let bank = Qwen4ExpPooledIndex.reuseOrCompute(
                cache: cache, compressRatio: ratio, logicalTokens: count,
                indexKeyNorm: norm, applyIndexRope: rope, promptRows: promptRows,
                incrementalDecode: true)
            let keys = take(source, MLXArray(Array(logical[0 ..< count])), axis: 1)
            let full = Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                indexKeys: keys, indexPositionIds: positions[0..., 0 ..< count],
                compressRatio: ratio, indexKeyNorm: norm, applyIndexRope: rope)
            eval(bank, full)
            XCTAssertEqual(cache.qwen4PooledIndexBlocks, count / ratio, "seed \(seed) \(label)")
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(bank), Qwen4ExpKernelSupport.bitPatterns(full),
                "seed \(seed) \(label) at \(count)")
        }

        // The first prompt chunk.
        let first = 17 + rng.next(24)
        write(ids: fresh(first), at: 0)
        pass(first, promptRows: first, "first prompt")
        tokens = first
        while used + 40 < capacity {
            switch rng.next(20) {
            case 0 ..< 2:
                let n = 17 + rng.next(24)
                write(ids: fresh(n), at: tokens)
                pass(tokens + n, promptRows: n, "prompt chunk of \(n)")
                tokens += n
            case 2 ..< 10:
                write(ids: fresh(1), at: tokens)
                pass(tokens + 1, "decode")
                tokens += 1
            case 10 ..< 18:
                let columns = 2 + rng.next(5)
                let accepted = rng.next(columns + 1)
                write(ids: fresh(columns), at: tokens)
                pass(tokens + columns, "window of \(columns)")
                Qwen4ExpPooledIndex.reconcileCommittedFrontier(
                    cache: cache, committedTokens: tokens + accepted, compressRatio: ratio)
                XCTAssertEqual(
                    cache.qwen4PooledIndexBlocks, (tokens + accepted) / ratio,
                    "seed \(seed) rollback \(columns) -> \(accepted)")
                tokens += accepted
            case 18:
                guard
                    let keys = Qwen4ExpIndexCapacity.logicalTokens(
                        cache.qwen4IndexKeys, length: tokens),
                    let bank = Qwen4ExpPooledIndex.logicalKeys(
                        cache.qwen4PooledIndexKeys, blocks: cache.qwen4PooledIndexBlocks)
                else { continue }
                let blocks = cache.qwen4PooledIndexBlocks
                cache.clearQwen4IndexerState()
                cache.qwen4IndexKeys = keys
                cache.qwen4IndexPositionIds = positions[0..., 0 ..< tokens]
                cache.qwen4IndexTokenCount = tokens
                cache.qwen4PooledIndexKeys = bank
                cache.qwen4PooledIndexBlocks = blocks
                write(ids: fresh(1), at: tokens)
                pass(tokens + 1, "restored decode")
                tokens += 1
            default:
                cache.clearQwen4IndexerState()
                cache.qwen4IndexKeys = nil
                write(ids: Array(logical[0 ..< tokens]), at: 0)
                pass(tokens, "rebuilt")
            }
        }
        XCTAssertGreaterThan(passes, 100, "seed \(seed)")
    }
}
