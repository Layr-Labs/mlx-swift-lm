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
/// `maxWidth` positions (decode, verify); prompt chunks keep the ops.
/// `DARKBLOOM_QWEN4_PLE_ID_KERNEL=0` restores the MLX ops.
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
            inputWidth >= 1, inputWidth <= maxWidth, inputWidth <= history.dim(1),
            history.dim(0) >= 1
        else { return nil }
        let batch = history.dim(0)
        let length = history.dim(1)
        let outputs = kernel(
            [
                history,
                MLXArray(tables.multipliers),
                MLXArray(tables.headVocabSizes.map { Int64($0) }),
                MLXArray(tables.headOffsets.map { Int64($0) }),
                MLXArray([Int32(length), Int32(inputWidth)]),
            ],
            template: [
                ("NG", tables.ngramSize), ("HPN", tables.headsPerNgram),
                ("EOS", tables.eosTokenId),
            ],
            grid: (heads, inputWidth, batch), threadGroup: (heads, 1, 1),
            outputShapes: [[batch, inputWidth, heads]], outputDTypes: [.int64])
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
            // The cummax of EOS positions at p - 1 (-1 when none).
            int64_t previous_eos = -1;
            for (int q = 0; q < p; ++q) {
              if (row[q] == eos) {
                previous_eos = int64_t(q);
              }
            }
            const int64_t position_in_segment = int64_t(p) - (previous_eos + 1);
            const int n = 2 + h / HPN;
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
