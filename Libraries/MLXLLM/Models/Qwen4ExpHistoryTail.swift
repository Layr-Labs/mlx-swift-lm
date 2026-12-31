// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// A prompt chunk read for the MTP drafter hands over the last layer's residual
/// of every row, but the drafter keeps only the newest `primeTokenLimit` pairs
/// (`trimColdBacklogIfNeeded`), and a prefix checkpoint stores the same number
/// before its boundary, always a chunk end. So the last layer's sparse
/// attention, its `o_proj` and its routed experts run over the chunk's last rows
/// only; the rows above take zeros and are never read. K, V and the index keys
/// still cover every row, and every other op keeps its full-window shape, kernel
/// and tiles, so the kept rows keep their bits: the target's tokens and the
/// drafter's proposals are unchanged.
///
/// Checked on this GPU at model load with the real last-layer weights
/// (`preCheck`: the kept rows of full windows against the tail alone, bit for
/// bit); a miss leaves it off. Kill: DARKBLOOM_QWEN4_LAST_LAYER_HISTORY_TAIL=0.
enum Qwen4ExpHistoryTail {
    static let envFlag = "DARKBLOOM_QWEN4_LAST_LAYER_HISTORY_TAIL"
    /// The tail starts on a tile boundary of every kernel that groups rows.
    static let rowAlignment = 64
    /// Shorter savings are not worth a second set of launch shapes.
    static let minimumDroppedRows = 512

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// One target's rows, set by each drafter that loads for it. Drafters that
    /// read different rows, or one whose check failed, leave every row.
    struct Policy: Sendable {
        private(set) var rows: Int?
        private var adopted = false

        mutating func adopt(_ next: Int?) {
            rows = adopted && rows != next ? nil : next
            adopted = true
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    /// Prompt chunks whose last layer ran over its tail only.
    static func snapshot() -> Int { lock.withLock { calls } }
    /// Logs the 1st, 2nd, 4th, 8th ... chunk, so a server log shows it at work.
    static func record(width: Int, kept: Int) {
        let count = lock.withLock { () -> Int in
            calls += 1
            return calls
        }
        guard count & (count - 1) == 0 else { return }
        let message =
            "[qwen4-last-layer-history-tail] \(count) prompt chunks, last kept \(kept) of \(width) rows\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// Residual rows a drafter reads before a chunk end: its newest `limit`
    /// pairs and the frontier. Nil where it may read every row.
    static func historyRows(limit: Int, trims: Bool) -> Int? {
        trims && limit > 0 && limit < Int.max ? limit + 1 : nil
    }

    /// Rows of a `width`-row chunk to keep, or 0 for all of them.
    static func rows(width: Int, history: Int?) -> Int {
        guard let history, history > 0, width - history >= minimumDroppedRows else { return 0 }
        let start = (width - history) / rowAlignment * rowAlignment
        return start >= minimumDroppedRows ? width - start : 0
    }

    static func active(width: Int, batch: Int, history: Int?) -> Int {
        guard batch == 1, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpStageRepeat.spec == nil
        else { return 0 }
        return rows(width: width, history: history)
    }

    static func preCheck(_ layer: Qwen4ExpDecoderLayer?, history: Int?) -> Bool {
        // Row lists form their own groups from a tile's first row.
        guard isEnabled(), let history, let layer, !layer.isLinear, !layer.hasPLE,
            let attention = layer.selfAttn, !attention.qsaRowLists,
            Device.defaultDevice().deviceType == .gpu
        else { return false }
        let start = DispatchTime.now().uptimeNanoseconds
        let hidden = layer.mlpHyperConnection.hiddenSize
        var checked = 0
        let ok =
            (try? withError { fault -> Bool in
                // Whole chunks, and last chunks whose final query tile is one row,
                // a few rows and most of a tile.
                for (index, width) in [2048, 4096, 4097, 2080, 3500].enumerated() {
                    let keep = rows(width: width, history: history)
                    guard keep > 0 else { continue }
                    let seed = UInt64(0x4854_0000 + index * 8)
                    let x = (MLXRandom.normal([1, width, hidden], key: MLXRandom.key(seed)) * 0.7)
                        .asType(.bfloat16)
                    guard
                        same(layer.routedMLP(x), layer.routedMLP(x, tailRows: keep), rows: keep),
                        let pair = attention.historyTailProbe(
                            width: width, keep: keep, seed: seed + 1),
                        same(pair.full, pair.tail, rows: keep)
                    else { return false }
                    try fault.check()
                    checked += 1
                }
                return checked > 0
            }) ?? false
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-history-tail] load-time self-check: \(ok ? "ok" : "off"), "
            + "\(checked) widths, \(history) rows kept, \(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
        return ok
    }

    /// The last `rows` rows of both windows, bit for bit.
    static func same(_ a: MLXArray, _ b: MLXArray, rows: Int) -> Bool {
        guard a.dtype == .bfloat16, b.dtype == .bfloat16, a.dim(1) >= rows, b.dim(1) >= rows,
            a.dim(2) == b.dim(2)
        else { return false }
        return arrayEqual(
            a[0..., (a.dim(1) - rows)..., 0...].view(dtype: .uint16),
            b[0..., (b.dim(1) - rows)..., 0...].view(dtype: .uint16)
        ).item(Bool.self)
    }
}

extension Qwen4ExpAttention {
    /// The sparse attention, gate and `o_proj` of a `width`-row chunk late in a
    /// prompt, over every row and over its last `keep` rows, on random inputs.
    func historyTailProbe(width: Int, keep: Int, seed: UInt64)
        -> (full: MLXArray, tail: MLXArray)?
    {
        let ratio = indexer.compressRatio
        guard ratio > 0, keep < width else { return nil }
        let keyTokens = width + 2 * indexer.tokenBudget + ratio - 1
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 6)
        func random(_ shape: [Int], _ index: Int) -> MLXArray {
            MLXRandom.normal(shape, key: keys[index]).asType(.bfloat16)
        }
        let queries = random([1, attentionHeads, width, headDim], 0)
        let k = random([1, kvHeads, keyTokens, headDim], 1)
        let v = random([1, kvHeads, keyTokens, headDim], 2)
        let indexQueries = random([1, width, indexer.nHeads, indexer.headDim], 3)
        let pooled = random([1, keyTokens / ratio, indexer.headDim], 4)
        let gate = random([1, width, attentionHeads, headDim], 5)
        eval(queries, k, v, indexQueries, pooled, gate)
        func run(_ rows: Int) -> MLXArray {
            let start = width - rows
            let attended = Qwen4ExpGatheredQSA.attend(
                queries: queries[0..., 0..., start..., 0...], keys: k, values: v,
                indexQueries: indexQueries[0..., start..., 0..., 0...],
                // Unread: the pooled keys are given.
                indexKeys: pooled, indexPositionIds: pooled,
                queryHeads: attentionHeads, kvHeads: kvHeads, headDim: headDim,
                indexerHeadDim: indexer.headDim, compressRatio: ratio,
                tokenBudget: indexer.tokenBudget,
                indexKeyNorm: { $0 }, applyIndexRope: { states, _ in states },
                pooledIndexKeys: pooled, leadingRows: start,
                scoreTile: scoreTile, inexactPrefill: inexactPrefill, selectorV2: selectorV2,
                qsaGQA8Depad: qsaGQA8Depad, rowListsEligible: qsaRowLists)
            return gateAndProject(
                attended.reshaped(1, rows, -1).asType(.bfloat16),
                gate: gate[0..., start..., 0..., 0...])
        }
        return (run(width), run(keep))
    }
}
