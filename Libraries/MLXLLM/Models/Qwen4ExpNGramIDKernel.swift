// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// `Qwen4ExpNGramIDs.gpuIds` (the PLE n-gram ids of a decode step or verify
/// window) in ONE launch for `qwen4_moe`. The MLX ops are about fifty int64
/// launches per PLE layer and step (the EOS cummax, the shifted gathers, the
/// multiplies, XORs and floor-mods), a serial chain on the step's critical
/// path (qd_gpu2). One thread per (row, position, head) computes the same
/// integers:
///   - the previous EOS strictly before position p (the cummax of EOS
///     positions at p - 1, -1 when none), the segment start one past it;
///   - shift k's token: `history[p - k]` when p's position in its segment is
///     at least k and p - k >= 0, else EOS (`gpuShiftRightIgnoreEOS`);
///   - `mixed = s0 * m0 ^ s1 * m1 ^ ...` in wrapping int64 (MLX's `Multiply`
///     and `BitwiseXor`), then MLX's signed `Remainder` by the head's vocab
///     size (sign of the divisor) plus the head's offset.
/// Integers, so the ids are equal by construction. Windows of up to
/// `maxWidth` positions (decode, verify), and prompt chunks of up to
/// `promptMaxWidth` (`DARKBLOOM_QWEN4_PLE_ID_KERNEL_PROMPT=0` keeps the ops
/// for those). `DARKBLOOM_QWEN4_PLE_ID_KERNEL=0` restores the MLX ops.
enum Qwen4ExpNGramIDKernel {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_ID_KERNEL"

    /// `environmentKey` as this process started with it. On unless
    /// `0/false/no/off`.
    static let enabledInProcess = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a model of `modelType` takes the launch (`qwen4_moe`, the
    /// switch on).
    static func applies(modelType: String?, enabled: Bool = enabledInProcess) -> Bool {
        guard enabled, let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Widest window the launch serves (each thread scans the window's
    /// history for the previous EOS).
    static let maxWidth = 16

    /// Widest prompt chunk the launch serves; each thread checks only the
    /// last `(n - 1) <= 7` positions in O(1) time.
    static let promptMaxWidth = 16_384
    static let promptEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_ID_KERNEL_PROMPT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    static var widthLimit: Int { promptEnabled ? promptMaxWidth : maxWidth }

    private struct TableOperandKey: Hashable {
        let multipliers: [Int64]
        let headVocabSizes: [Int]
        let headOffsets: [Int]
    }

    private struct TableOperands {
        let multipliers: MLXArray
        let headVocabSizes: MLXArray
        let headOffsets: MLXArray
    }

    private struct LaunchKey: Hashable {
        let ngramSize: Int
        let headsPerNgram: Int
        let eosTokenId: Int
        let heads: Int
        let inputWidth: Int
        let batch: Int
    }

    private struct DimsKey: Hashable {
        let length: Int
        let width: Int
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var operandCache: [TableOperandKey: TableOperands] = [:]
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var dimsCache: [DimsKey: MLXArray] = [:]

    private static func cachedDims(length: Int, width: Int) -> MLXArray {
        let key = DimsKey(length: length, width: width)
        return cacheLock.withLock {
            if let hit = dimsCache[key] { return hit }
            let arr = MLXArray([Int32(length), Int32(width)])
            eval(arr)
            if dimsCache.count < 128 { dimsCache[key] = arr }
            return arr
        }
    }

    private static func cachedOperands(for tables: Qwen4ExpNGramTables) -> TableOperands {
        let key = TableOperandKey(
            multipliers: tables.multipliers,
            headVocabSizes: tables.headVocabSizes,
            headOffsets: tables.headOffsets)
        return cacheLock.withLock {
            if let cached = operandCache[key] { return cached }
            let operands = TableOperands(
                multipliers: MLXArray(tables.multipliers),
                headVocabSizes: MLXArray(tables.headVocabSizes.map { Int64($0) }),
                headOffsets: MLXArray(tables.headOffsets.map { Int64($0) }))
            if operandCache.count < 64 {
                operandCache[key] = operands
            }
            return operands
        }
    }

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        cacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < 128 {
                launchCache[key] = launch
            }
            return launch
        }
    }

    /// `Qwen4ExpNGramIDs.gpuIds(history:inputWidth:tables:)`: `[B, W, heads]`
    /// int64, or nil where not covered.
    static func apply(
        history: MLXArray, inputWidth: Int, tables: Qwen4ExpNGramTables
    ) -> MLXArray? {
        let heads = tables.ngramHeads
        guard Device.defaultDevice().deviceType == .gpu, history.ndim == 2,
            history.dtype == .int64, tables.ngramSize >= 2, tables.ngramSize <= 8,
            tables.headsPerNgram >= 1, heads == (tables.ngramSize - 1) * tables.headsPerNgram,
            heads <= 1_024, tables.multipliers.count == tables.ngramSize,
            tables.headVocabSizes.count == heads, tables.headOffsets.count == heads,
            tables.headVocabSizes.allSatisfy({ $0 > 0 }),
            inputWidth >= 1, inputWidth <= widthLimit, inputWidth <= history.dim(1),
            history.dim(0) >= 1
        else { return nil }
        let batch = history.dim(0)
        let length = history.dim(1)
        let operands = cachedOperands(for: tables)
        let launch = cachedLaunch(
            for: LaunchKey(
                ngramSize: tables.ngramSize,
                headsPerNgram: tables.headsPerNgram,
                eosTokenId: tables.eosTokenId,
                heads: heads,
                inputWidth: inputWidth,
                batch: batch)
        ) {
            kernel.prepare(
                template: [
                    ("NG", tables.ngramSize), ("HPN", tables.headsPerNgram),
                    ("EOS", tables.eosTokenId),
                ],
                grid: (heads, inputWidth, batch), threadGroup: (heads, 1, 1),
                outputShapes: [[batch, inputWidth, heads]], outputDTypes: [.int64])
        }
        let outputs = launch([
            history,
            operands.multipliers,
            operands.headVocabSizes,
            operands.headOffsets,
            cachedDims(length: length, width: inputWidth),
        ])
        return outputs[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_ngram_ids",
        inputNames: ["history", "mult", "sizes", "offsets", "dims"],
        outputNames: ["ids"],
        source: """
            constexpr int H = (NG - 1) * HPN;
            const int h = int(thread_position_in_grid.x);
            const int t = int(thread_position_in_grid.y);
            const int b = int(thread_position_in_grid.z);
            if (h >= H) {
              return;
            }
            const int L = dims[0];
            const int W = dims[1];
            // `auto`: a decode step's history (fewer than eight values) is
            // bound in the constant address space.
            auto row = history + size_t(b) * size_t(L);
            const int p = L - W + t;
            const int64_t eos = int64_t(EOS);
            const int n = 2 + h / HPN;
            // O(1) backward EOS check: only EOS within the last (n - 1) <= 7
            // positions can invalidate a shift k in 1 ..< n.
            const int q_min = metal::max(0, p - (n - 1));
            int64_t previous_eos = int64_t(q_min) - 1;
            for (int q = p - 1; q >= q_min; --q) {
              if (row[q] == eos) {
                previous_eos = int64_t(q);
                break;
              }
            }
            const int64_t position_in_segment = int64_t(p) - (previous_eos + 1);
            int64_t mixed = 0;
            for (int k = 0; k < n; ++k) {
              int64_t token;
              if (k == 0) {
                token = row[p];
              } else {
                const int64_t source = int64_t(p) - int64_t(k);
                const bool valid = position_in_segment >= int64_t(k) && source >= 0;
                token = valid ? row[source] : eos;
              }
              // MLX's Multiply on int64: two's-complement wrapping.
              const int64_t term = int64_t(uint64_t(token) * uint64_t(mult[k]));
              mixed = k == 0 ? term : (mixed ^ term);
            }
            // MLX's signed Remainder: the result takes the divisor's sign.
            const int64_t size = sizes[h];
            int64_t r = mixed % size;
            if (r != 0 && (r < 0 != size < 0)) {
              r += size;
            }
            ids[(size_t(b) * size_t(W) + size_t(t)) * size_t(H) + size_t(h)] = r + offsets[h];
            """,
        ensureRowContiguous: true)
}
